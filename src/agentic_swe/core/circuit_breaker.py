"""Normalized error fingerprinting and sliding-window loop circuit breaker.

Implements the Phase 2 anti-infinite-loop safeguards:
1. Error normalization stripping volatile paths, timestamps, memory addresses, UUIDs,
   PIDs, ANSI codes, and shifting line numbers before SHA-256 fingerprinting.
2. Consecutive repeated-error detection.
3. Sliding-window A -> B -> A (and A -> ... -> A) oscillation cycle detection.
4. Net-zero progress / churn detection via workspace diff_hash tracking.
5. Bounded fix-round and wall-clock duration breakers.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from typing import Literal, get_args

from pydantic import BaseModel, Field

ErrorCategory = Literal[
    "syntax",
    "import",
    "assertion",
    "type",
    "runtime",
    "timeout",
    "lint",
    "security_audit",
    "unknown",
]

BreakerReason = Literal[
    "repeated_error",
    "oscillation_cycle",
    "no_progress_churn",
    "max_fix_rounds",
    "timeout",
    "budget_exceeded",
]

RecommendedAction = Literal["continue", "replan", "escalate_human"]

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_CLOCK_TS_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b")
_DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|sec|secs|seconds|s)\b", re.IGNORECASE)
_HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]{6,}\b")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*([^\\/:*?\"<>|\r\n]+)")
_WIN_SLASH_PATH_RE = re.compile(r"[A-Za-z]:/(?:[^/:*?\"<>|\r\n]+/)*([^/:*?\"<>|\r\n]+)")
_POSIX_VOLATILE_PATH_RE = re.compile(
    r"/(?:tmp|var|home|Users|private|opt|root|workspace)(?:/[^\s:'\"<>|]+)*/([^\s:'\"<>|/]+)"
)
_PY_LINE_RE = re.compile(r",\s*line\s+\d+")
_FILE_LINECOL_RE = re.compile(
    r"([A-Za-z0-9_.-]+\.(?:py|pyi|ts|tsx|js|jsx|rs|go|java|cpp|cc|c|h)):\d+(?::\d+)?"
)
_BARE_LINE_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_PID_RE = re.compile(r"\bpid\s*[=:]\s*\d+\b", re.IGNORECASE)
_TMP_TOKEN_RE = re.compile(r"\btmp[_-]?[a-zA-Z0-9]{5,}\b")
_MULTI_WS_RE = re.compile(r"[ \t]+")

_NOISE_LINE_PATTERNS = (
    re.compile(r"^=+\s*.*\s*=+$"),
    re.compile(r"^-+\s*.*\s*-+$"),
    re.compile(r"^platform\s+", re.IGNORECASE),
    re.compile(r"^(?:rootdir|configfile|cachedir|plugins):", re.IGNORECASE),
    re.compile(r"^collected\s+\d+\s+item", re.IGNORECASE),
    re.compile(r"^\d+\s+failed(?:,\s*\d+\s+passed)?", re.IGNORECASE),
)

_SALIENT_LINE_PATTERNS = (
    re.compile(r"^FAILED\s+"),
    re.compile(r"^ERROR\s+"),
    re.compile(r"^E\s{2,}"),
    re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning)\b.*:"),
    re.compile(
        r"\b(?:SyntaxError|IndentationError|ImportError|ModuleNotFoundError|AssertionError|TypeError|ValueError|KeyError|AttributeError|ZeroDivisionError|RuntimeError|NameError)\b"
    ),
    re.compile(r"\[SECURITY AUDIT VIOLATION\]"),
    re.compile(r"\berror:\s+", re.IGNORECASE),
    re.compile(r"\b[A-Z]\d{3,4}\b"),
)


# Type checker lines look like "file.py:12: error: msg  [error-code]"; Ruff rules like "I001 [*] ...".
_MYPY_ERROR_RE = re.compile(r":\d+: error: .*\[[a-z][a-z-]+\]\s*$", re.MULTILINE)
_RULE_CODE_LINE_RE = re.compile(r"^[A-Z]{1,4}\d{3,4}\s", re.MULTILINE)


def classify_error_category(text: str) -> ErrorCategory:
    """Heuristically classify raw or normalized error text into a coarse category."""
    low = text.lower()
    if "[security audit violation]" in low or "unauthorized file modification" in low:
        return "security_audit"
    if "timed out" in low or "timeoutexpired" in low or "timeout error" in low:
        return "timeout"
    if "syntaxerror" in low or "indentationerror" in low or "taberror" in low:
        return "syntax"
    if "modulenotfounderror" in low or "importerror" in low:
        return "import"
    if (
        "assertionerror" in low
        or "\ne       assert " in low
        or "assert " in low
        and "failed" in low
    ):
        return "assertion"
    if (
        "typeerror" in low
        or "mypy" in low
        or "incompatible" in low
        or "[typecheck]" in low
        or "[pyright]" in low
        or "pyright" in low
        or _MYPY_ERROR_RE.search(text)
    ):
        return "type"
    if (
        "ruff" in low
        or "[linter]" in low
        or _RULE_CODE_LINE_RE.search(text)
        or re.search(r"\b[EFW]\d{3}\b", text)
    ):
        return "lint"
    if re.search(r"\b[A-Za-z]+(?:Error|Exception)\b", text):
        return "runtime"
    return "unknown"


def normalize_error_text(raw_text: str) -> str:
    """Strip volatile artifacts (paths, timestamps, addresses, line numbers) from an error."""
    if not raw_text:
        return ""

    text = _ANSI_RE.sub("", raw_text).replace("\r\n", "\n").replace("\r", "\n")
    text = _ISO_TS_RE.sub("<TS>", text)
    text = _CLOCK_TS_RE.sub("<TIME>", text)
    text = _DURATION_RE.sub("<DUR>", text)
    text = _HEX_ADDR_RE.sub("<ADDR>", text)
    text = _UUID_RE.sub("<UUID>", text)
    text = _WIN_PATH_RE.sub(r"<PATH>/\1", text)
    text = _WIN_SLASH_PATH_RE.sub(r"<PATH>/\1", text)
    text = _POSIX_VOLATILE_PATH_RE.sub(r"<PATH>/\1", text)
    text = _PY_LINE_RE.sub(", line <LINE>", text)
    text = _FILE_LINECOL_RE.sub(r"\1:<LINE>", text)
    text = _BARE_LINE_RE.sub("line <LINE>", text)
    text = _PID_RE.sub("pid=<PID>", text)
    text = _TMP_TOKEN_RE.sub("<TMP>", text)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = _MULTI_WS_RE.sub(" ", raw_line).strip()
        if not stripped:
            continue
        if any(p.match(stripped) for p in _NOISE_LINE_PATTERNS):
            continue
        cleaned_lines.append(stripped)

    if not cleaned_lines:
        return ""

    salient: list[str] = []
    seen: set[str] = set()
    for line in cleaned_lines:
        if any(p.search(line) for p in _SALIENT_LINE_PATTERNS) and line not in seen:
            seen.add(line)
            salient.append(line)

    selected = salient[:12] if salient else cleaned_lines[-10:]
    return "\n".join(selected)


class ErrorFingerprint(BaseModel):
    """Stable hash & metadata for a normalized error observation."""

    fingerprint_id: str
    category: ErrorCategory = "unknown"
    normalized_text: str
    summary: str = ""


def compute_error_fingerprint(raw_error: str) -> ErrorFingerprint:
    """Normalize raw error text and produce a deterministic SHA-256 fingerprint."""
    normalized = normalize_error_text(raw_error)
    canonical = normalized.lower().strip()
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    category = classify_error_category(raw_error)
    first_line = normalized.splitlines()[0] if normalized else "(empty error)"
    return ErrorFingerprint(
        fingerprint_id=digest,
        category=category,
        normalized_text=normalized,
        summary=first_line[:200],
    )


def compute_diff_hash(diff_text: str) -> str:
    """Compute a stable SHA-256 hash of a workspace diff to detect zero-progress churn."""
    normalized = diff_text.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


class AttemptRecord(BaseModel):
    """Single failed micro-loop attempt stored inside the circuit breaker history."""

    round_num: int
    fingerprint_id: str
    category: ErrorCategory
    normalized_text: str
    diff_hash: str | None = None
    failed_count: int | None = None
    elapsed_sec: float = 0.0
    carried_over: bool = False


class CircuitBreakerConfig(BaseModel):
    """Configurable thresholds for loop termination and escalation."""

    max_fix_rounds: int = Field(default=5, ge=1)
    max_consecutive_same_error: int = Field(default=3, ge=2)
    oscillation_window: int = Field(default=6, ge=3)
    max_no_progress_rounds: int = Field(default=2, ge=2)
    max_node_duration_sec: float = Field(default=1800.0, gt=0.0)


class BreakerDecision(BaseModel):
    """Outcome emitted by LoopCircuitBreaker after each failed round."""

    tripped: bool
    reason: BreakerReason | None = None
    recommended_action: RecommendedAction = "continue"
    fingerprint: ErrorFingerprint | None = None
    evidence: str = ""
    round_num: int = 0


class LoopCircuitBreaker:
    """Stateful per-node anti-deadlock & oscillation circuit breaker."""

    def __init__(
        self,
        config: CircuitBreakerConfig | None = None,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or CircuitBreakerConfig()
        self._clock = clock_fn
        self._started_at = self._clock()
        self._history: list[AttemptRecord] = []

    @property
    def history(self) -> list[AttemptRecord]:
        return list(self._history)

    @property
    def elapsed_sec(self) -> float:
        return max(0.0, self._clock() - self._started_at)

    def reset(self) -> None:
        self._started_at = self._clock()
        self._history.clear()

    def carry_over_failure(self, fingerprint_id: str, category: str = "unknown") -> None:
        """Seed the failure that stopped the previous attempt (e.g. before a soft restart).

        The restarted node still gets a fresh attempt, but repeating the identical failure
        trips the repeated-error fuse sooner instead of spending a full set of rounds.
        """
        known: ErrorCategory = next(
            (c for c in get_args(ErrorCategory) if c == category), "unknown"
        )
        self._history.append(
            AttemptRecord(
                round_num=0,
                fingerprint_id=fingerprint_id,
                category=known,
                normalized_text="(carried over from the previous attempt)",
                carried_over=True,
            )
        )

    def record_failure(
        self,
        raw_error: str,
        *,
        diff_hash: str | None = None,
        failed_count: int | None = None,
    ) -> BreakerDecision:
        """Record a failed attempt and evaluate all breaker fuses."""
        fp = compute_error_fingerprint(raw_error)
        round_num = sum(1 for r in self._history if not r.carried_over) + 1
        elapsed = self.elapsed_sec

        self._history.append(
            AttemptRecord(
                round_num=round_num,
                fingerprint_id=fp.fingerprint_id,
                category=fp.category,
                normalized_text=fp.normalized_text,
                diff_hash=diff_hash,
                failed_count=failed_count,
                elapsed_sec=round(elapsed, 3),
            )
        )

        # Fuse 1: Wall-clock node timeout
        if elapsed > self.config.max_node_duration_sec:
            return BreakerDecision(
                tripped=True,
                reason="timeout",
                recommended_action="escalate_human",
                fingerprint=fp,
                round_num=round_num,
                evidence=(
                    f"Node elapsed {elapsed:.1f}s exceeded max_node_duration_sec="
                    f"{self.config.max_node_duration_sec:.1f}s."
                ),
            )

        # Fuse 2: Sliding-window oscillation cycle (e.g. A -> B -> A or A -> B -> C -> A)
        window_fps = [r.fingerprint_id for r in self._history[-self.config.oscillation_window :]]
        if (
            len(window_fps) >= 3
            and window_fps[-1] != window_fps[-2]
            and window_fps[-1] in window_fps[:-2]
        ):
            prior_idx = len(window_fps) - 3
            while prior_idx > 0 and window_fps[prior_idx] != window_fps[-1]:
                prior_idx -= 1
            cycle_chain = " -> ".join(window_fps[prior_idx:])
            return BreakerDecision(
                tripped=True,
                reason="oscillation_cycle",
                recommended_action="replan",
                fingerprint=fp,
                round_num=round_num,
                evidence=(
                    f"Error oscillation cycle detected within sliding window "
                    f"(size={self.config.oscillation_window}): {cycle_chain} "
                    f"(latest: {fp.summary})."
                ),
            )

        # Fuse 3: Consecutive identical normalized error fingerprint
        repeat_n = self.config.max_consecutive_same_error
        if len(self._history) >= repeat_n:
            recent_fps = [r.fingerprint_id for r in self._history[-repeat_n:]]
            if len(set(recent_fps)) == 1:
                return BreakerDecision(
                    tripped=True,
                    reason="repeated_error",
                    recommended_action="replan",
                    fingerprint=fp,
                    round_num=round_num,
                    evidence=(
                        f"Identical normalized error fingerprint '{fp.fingerprint_id}' "
                        f"repeated {repeat_n} consecutive rounds ({fp.summary})."
                    ),
                )

        # Fuse 4: Net-zero progress / churn (unchanged workspace diff or reverted diff state)
        if diff_hash is not None:
            no_prog_n = self.config.max_no_progress_rounds
            if len(self._history) >= no_prog_n:
                recent_diffs = [r.diff_hash for r in self._history[-no_prog_n:]]
                if all(d is not None and d == diff_hash for d in recent_diffs):
                    return BreakerDecision(
                        tripped=True,
                        reason="no_progress_churn",
                        recommended_action="replan",
                        fingerprint=fp,
                        round_num=round_num,
                        evidence=(
                            f"No net workspace progress detected: identical diff_hash "
                            f"'{diff_hash}' across {no_prog_n} consecutive failed rounds."
                        ),
                    )

            diff_window = [
                r.diff_hash
                for r in self._history[-self.config.oscillation_window :]
                if r.diff_hash is not None
            ]
            if (
                len(diff_window) >= 3
                and diff_window[-1] != diff_window[-2]
                and diff_window[-1] in diff_window[:-2]
            ):
                return BreakerDecision(
                    tripped=True,
                    reason="no_progress_churn",
                    recommended_action="replan",
                    fingerprint=fp,
                    round_num=round_num,
                    evidence=(
                        f"Workspace state churn detected: diff_hash '{diff_hash}' "
                        f"reverted to an earlier failing state in window ({' -> '.join(diff_window)})."
                    ),
                )

        # Fuse 5: Bounded node fix rounds
        if round_num >= self.config.max_fix_rounds:
            return BreakerDecision(
                tripped=True,
                reason="max_fix_rounds",
                recommended_action="replan",
                fingerprint=fp,
                round_num=round_num,
                evidence=(
                    f"Reached max_fix_rounds limit ({self.config.max_fix_rounds}) "
                    f"without passing verification (latest: {fp.summary})."
                ),
            )

        return BreakerDecision(
            tripped=False,
            reason=None,
            recommended_action="continue",
            fingerprint=fp,
            round_num=round_num,
            evidence=f"Attempt {round_num}/{self.config.max_fix_rounds} failed ({fp.category}: {fp.summary}).",
        )
