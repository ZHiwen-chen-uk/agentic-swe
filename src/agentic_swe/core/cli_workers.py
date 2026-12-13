"""VIP Subscription CLI Workers, Rolling Quota Ledger & Zero-Stall Cooldown Manager.

Supports delegating isolated Worktree coding turns to locally installed official CLIs
that consume the user's membership subscription instead of pay-per-token API billing:
1. Antigravity CLI (`agy`)      - Google membership
2. OpenAI Codex CLI (`codex`)   - ChatGPT membership
3. Claude Code CLI (`claude`)   - Claude membership (disabled by default; 1-click enable)

Provides:
- 3-Layer local quota tracking (5h rolling window calls, daily calls, parsed token usage)
- Automatic rate-limit / quota / auth failure classification & reset-time cooldown registry
- Process-level non-interactive execution with hard timeout + idle-output watchdog + tree kill
- Seamless candidate selection so pipelines fail over to backup VIP CLIs or API CoderAgent
  without ever stalling.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_swe.tools.scrubber import win_subprocess_kwargs

logger = logging.getLogger(__name__)

CLIStatusKind = Literal["ready", "cooldown", "disabled", "not_installed"]
CLIRoutingMode = Literal["cli_first", "api_first"]
CLIFailureKind = Literal[
    "none",
    "rate_limit",
    "auth_error",
    "timeout",
    "idle_timeout",
    "not_installed",
    "aborted",
    "empty_diff",
    "execution_error",
]


@dataclass(frozen=True)
class CLISeatSpec:
    """Static metadata for one official subscription CLI coding seat."""

    seat_id: str
    title: str
    short_label: str
    brand: str
    provider_name: str
    binary_names: tuple[str, ...]
    default_enabled: bool
    default_window_limit: int
    default_window_hours: float
    login_command: str
    install_command: str


CLI_SEAT_SPECS: tuple[CLISeatSpec, ...] = (
    CLISeatSpec(
        seat_id="cli_antigravity",
        title="Antigravity CLI",
        short_label="AGY CLI",
        brand="gemini",
        provider_name="Google 会员",
        binary_names=("agy.exe", "agy"),
        default_enabled=True,
        default_window_limit=20,
        default_window_hours=5.0,
        login_command="agy",
        install_command="irm https://antigravity.google/cli/install.ps1 | iex",
    ),
    CLISeatSpec(
        seat_id="cli_codex",
        title="Codex CLI",
        short_label="Codex CLI",
        brand="gpt",
        provider_name="ChatGPT 会员",
        binary_names=("codex.cmd", "codex.exe", "codex"),
        default_enabled=True,
        default_window_limit=20,
        default_window_hours=5.0,
        login_command="codex login",
        install_command="npm install -g @openai/codex",
    ),
    CLISeatSpec(
        seat_id="cli_claude",
        title="Claude Code CLI",
        short_label="Claude CLI",
        brand="claude",
        provider_name="Claude 会员",
        binary_names=("claude.exe", "claude.cmd", "claude"),
        default_enabled=False,
        default_window_limit=20,
        default_window_hours=5.0,
        login_command="claude login",
        install_command="npm install -g @anthropic-ai/claude-code",
    ),
)

CLI_SEAT_SPEC_MAP: dict[str, CLISeatSpec] = {spec.seat_id: spec for spec in CLI_SEAT_SPECS}


class CLISeatState(BaseModel):
    """Persisted configuration & cooldown state for a single VIP CLI seat."""

    enabled: bool = True
    window_limit: int = Field(default=20, ge=1, le=5000)
    window_hours: float = Field(default=5.0, gt=0.1, le=168.0)
    binary_override: str = ""
    cooldown_until: str | None = None
    cooldown_reason: str = ""
    last_used_at: str | None = None
    last_error: str = ""


class CLIUsageEvent(BaseModel):
    """One recorded invocation of a VIP subscription CLI seat."""

    timestamp: str
    seat_id: str
    node_id: str = ""
    success: bool = True
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_tokens: int = 0
    error_kind: CLIFailureKind = "none"
    error_summary: str = ""


class CLISubscriptionLedger(BaseModel):
    """Serialized JSON ledger for all 3 VIP CLI seats."""

    version: int = 1
    routing_mode: CLIRoutingMode = "cli_first"
    seats: dict[str, CLISeatState] = Field(default_factory=dict)
    events: list[CLIUsageEvent] = Field(default_factory=list)


class CLITurnResult(BaseModel):
    """Structured outcome returned after running one CLI coding turn."""

    seat_id: str
    title: str
    ok: bool
    summary: str = ""
    returncode: int = 0
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_tokens: int = 0
    failure_kind: CLIFailureKind = "none"
    error: str = ""
    cooldown_applied_sec: int = 0
    cooldown_until: str | None = None
    stdout_excerpt: str = ""
    stderr_excerpt: str = ""


@dataclass(frozen=True)
class RawCLIRunOutcome:
    """Low-level process execution output (injectable in unit tests)."""

    returncode: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False
    idle_timed_out: bool = False
    aborted: bool = False


CLIRunnerFn = Callable[[str, list[str], Path, str | None, float, float], RawCLIRunOutcome]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def resolve_cli_binary(seat_id: str, binary_override: str = "") -> str | None:
    """Locate the installed binary path for a VIP CLI seat (PATH + standard OS install dirs)."""
    if binary_override and binary_override.strip():
        override_path = Path(binary_override.strip()).expanduser()
        if _safe_is_file(override_path):
            return str(override_path.resolve())
        found_override = shutil.which(binary_override.strip())
        if found_override:
            return str(Path(found_override).resolve())

    spec = CLI_SEAT_SPEC_MAP.get(seat_id)
    if spec is None:
        return None

    for name in spec.binary_names:
        try:
            hit = shutil.which(name)
        except OSError:
            hit = None
        if hit:
            return str(Path(hit).resolve())

    # Check common Windows/POSIX user install locations even when active shell PATH hasn't reloaded
    home = Path.home()
    local_app = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
    roaming_app = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
    search_dirs = [
        local_app / "agy" / "bin",
        roaming_app / "npm",
        home / ".local" / "bin",
        home / ".npm-global" / "bin",
        Path("/usr/local/bin"),
    ]
    for directory in search_dirs:
        for name in spec.binary_names:
            cand = directory / name
            if _safe_is_file(cand):
                return str(cand.resolve())
    return None


_RATE_LIMIT_PATTERNS = (
    r"rate[\s_-]*limit",
    r"usage[\s_-]*limit",
    r"quota[\s_-]*(exceeded|reached|exhausted|limit)",
    r"too\s+many\s+requests",
    r"\b429\b",
    r"resource[\s_-]*exhausted",
    r"capacity[\s_-]*(exhausted|reached|limit)",
    r"5[\s-]*hour\s+limit",
    r"weekly\s+limit",
    r"credit\s+balance\s+is\s+too\s+low",
    r"hit\s+your\s+(?:usage|message|rate)\s+limit",
    r"try\s+again\s+in\s+\d+",
)

_AUTH_ERROR_PATTERNS = (
    r"not\s+logged\s+in",
    r"login\s+required",
    r"please\s+(?:sign|log)\s+in",
    r"unauthenticated",
    r"\b401\b",
    r"unauthorized",
    r"authentication\s+(?:failed|required|error)",
    r"invalid[_\s-]*api[_\s-]*key",
    r"run\s+[`'\"]?(?:codex\s+login|claude\s+login|agy)[`'\"]?",
    r"no\s+credentials?\s+found",
    r"oauth\s+token\s+expired",
)


def parse_cooldown_seconds(error_text: str, *, default_sec: int = 1800) -> int:
    """Extract a retry/reset duration from CLI error output, clamped to [60s, 6h]."""
    text = error_text.lower()
    # e.g. "in 1 hour 20 minutes", "in 2h 15m"
    hm = re.search(
        r"(?:in|after|wait)\s+(\d+)\s*(?:hours?|hrs?|h)\s*(?:and\s*)?(\d+)\s*(?:minutes?|mins?|m)\b",
        text,
    )
    if hm:
        secs = int(hm.group(1)) * 3600 + int(hm.group(2)) * 60
        return max(60, min(21_600, secs))

    hrs = re.search(r"(?:in|after|wait|resets?\s+in)\s+(\d+)\s*(?:hours?|hrs?|h)\b", text)
    if hrs:
        return max(60, min(21_600, int(hrs.group(1)) * 3600))

    mins = re.search(r"(?:in|after|wait|resets?\s+in)\s+(\d+)\s*(?:minutes?|mins?|m)\b", text)
    if mins:
        return max(60, min(21_600, int(mins.group(1)) * 60))

    secs_m = re.search(r"(?:retry[_\s-]*after|in|wait)\s+(\d+)\s*(?:seconds?|secs?|s)\b", text)
    if secs_m:
        return max(60, min(21_600, int(secs_m.group(1))))

    return default_sec


_NON_FATAL_STDERR_PREFIXES = (
    "warning: proceeding, even though",
    "error codex_core::tools::router: error=exec_command failed: createprocess",
)


def _filter_non_fatal_stderr(stderr: str) -> str:
    """Strip benign CLI sandbox chatter that should never trigger false cooldowns."""
    kept: list[str] = []
    for line in stderr.splitlines():
        low = line.strip().lower()
        if not low:
            continue
        if any(prefix in low for prefix in _NON_FATAL_STDERR_PREFIXES):
            continue
        kept.append(line)
    return "\n".join(kept)


def _extract_structured_cli_errors(stdout: str) -> str:
    """Extract explicit error messages from CLI JSON / NDJSON payloads without scanning source dumps."""
    raw = stdout.strip()
    if not raw:
        return ""
    errors: list[str] = []

    def _collect(obj: dict[str, Any]) -> None:
        err = obj.get("error")
        if isinstance(err, str) and err.strip():
            errors.append(err.strip())
        elif isinstance(err, dict):
            msg = err.get("message") or err.get("detail") or err.get("code")
            if isinstance(msg, str) and msg.strip():
                errors.append(msg.strip())
        ev_type = str(obj.get("type") or "").lower()
        if obj.get("is_error") is True or ev_type in ("error", "turn.failed", "run.failed"):
            for k in ("message", "result", "detail", "response", "text"):
                val = obj.get(k)
                if isinstance(val, str) and val.strip():
                    errors.append(val.strip())

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            _collect(parsed)
            return "\n".join(errors)
    except json.JSONDecodeError:
        pass

    for line in raw.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            _collect(obj)
    return "\n".join(errors)


def classify_cli_failure(
    *,
    returncode: int,
    stdout: str,
    stderr: str,
    timed_out: bool = False,
    idle_timed_out: bool = False,
    aborted: bool = False,
) -> tuple[CLIFailureKind, int, str]:
    """Classify a CLI invocation failure and determine recommended cooldown seconds.

    IMPORTANT: When `returncode == 0`, NEVER regex-scan raw `stdout` because coding transcripts
    frequently quote repository source files containing literals like `"401"`, `"429"`,
    `"unauthorized"`, or `"codex login"`. Only inspect filtered `stderr` and explicit
    JSON error envelopes (`is_error: true`, `error`, `turn.failed`) on clean exit 0.
    """
    if aborted:
        return "aborted", 0, "Operator aborted the run."
    if idle_timed_out:
        return "idle_timeout", 300, "CLI produced no output before idle timeout watchdog triggered."
    if timed_out:
        return "timeout", 300, "CLI exceeded hard execution timeout."

    clean_stderr = _filter_non_fatal_stderr(stderr)
    structured_errors = _extract_structured_cli_errors(stdout)

    if returncode == 0:
        # On clean exit 0, inspect ONLY explicit stderr errors and structured JSON error events.
        surface = f"{clean_stderr}\n{structured_errors}".strip()
        if not surface:
            return "none", 0, ""
        lower = surface.lower()
        for pat in _RATE_LIMIT_PATTERNS:
            if re.search(pat, lower):
                cd = parse_cooldown_seconds(surface, default_sec=1800)
                excerpt = _first_meaningful_line(surface) or "CLI usage/rate limit reached"
                return "rate_limit", cd, excerpt[:240]
        for pat in _AUTH_ERROR_PATTERNS:
            if re.search(pat, lower):
                excerpt = _first_meaningful_line(surface) or "CLI authentication required"
                return "auth_error", 600, excerpt[:240]
        return "none", 0, ""

    # Non-zero exit: check filtered stderr + structured JSON errors + bounded tail of stdout
    stdout_tail = stdout[-2500:] if stdout else ""
    combined = f"{clean_stderr}\n{structured_errors}\n{stdout_tail}".strip()
    lower = combined.lower()

    for pat in _RATE_LIMIT_PATTERNS:
        if re.search(pat, lower):
            cd = parse_cooldown_seconds(combined, default_sec=1800)
            excerpt = (
                _first_meaningful_line(clean_stderr)
                or _first_meaningful_line(structured_errors)
                or _first_meaningful_line(stdout_tail)
                or "CLI usage/rate limit reached"
            )
            return "rate_limit", cd, excerpt[:240]

    for pat in _AUTH_ERROR_PATTERNS:
        if re.search(pat, lower):
            excerpt = (
                _first_meaningful_line(clean_stderr)
                or _first_meaningful_line(structured_errors)
                or _first_meaningful_line(stdout_tail)
                or "CLI authentication required"
            )
            return "auth_error", 600, excerpt[:240]

    excerpt = (
        _first_meaningful_line(clean_stderr)
        or _first_meaningful_line(structured_errors)
        or _first_meaningful_line(stderr)
        or _first_meaningful_line(stdout_tail)
        or f"CLI exited with code {returncode}"
    )
    return "execution_error", 120, excerpt[:240]


def _first_meaningful_line(text: str) -> str:
    fallback = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not fallback:
            fallback = stripped
        low = stripped.lower()
        if any(prefix in low for prefix in _NON_FATAL_STDERR_PREFIXES):
            continue
        return stripped
    return fallback


def parse_cli_output(seat_id: str, stdout: str) -> tuple[str, int, int, int]:
    """Parse JSON or NDJSON output from agy / codex / claude into (summary, in_tok, out_tok, cache_tok)."""
    raw = stdout.strip()
    if not raw:
        return "", 0, 0, 0

    in_tok = 0
    out_tok = 0
    cache_tok = 0
    summaries: list[str] = []

    def _harvest_dict(obj: dict[str, Any]) -> None:
        nonlocal in_tok, out_tok, cache_tok
        # Usage objects across Codex NDJSON, Claude JSON, Gemini/Antigravity JSON
        usage = obj.get("usage") or obj.get("usageMetadata")
        if isinstance(usage, dict):
            in_tok = max(
                in_tok,
                int(
                    usage.get("input_tokens")
                    or usage.get("prompt_tokens")
                    or usage.get("promptTokenCount")
                    or 0
                ),
            )
            out_tok = max(
                out_tok,
                int(
                    usage.get("output_tokens")
                    or usage.get("completion_tokens")
                    or usage.get("candidatesTokenCount")
                    or 0
                ),
            )
            cache_tok = max(
                cache_tok,
                int(
                    usage.get("cached_input_tokens")
                    or usage.get("cache_read_input_tokens")
                    or usage.get("cachedContentTokenCount")
                    or 0
                ),
            )
        # Nested Codex item payload
        item = obj.get("item")
        if isinstance(item, dict):
            if item.get("type") in ("agent_message", "message") and isinstance(
                item.get("text"), str
            ):
                summaries.append(item["text"].strip())
            if isinstance(item.get("content"), str):
                summaries.append(item["content"].strip())

        for key in (
            "result",
            "response",
            "text",
            "message",
            "summary",
            "output",
            "final_response",
            "assistant_message",
            "content",
        ):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                summaries.append(val.strip())
            elif isinstance(val, dict):
                for sub_key in ("text", "content", "summary", "message"):
                    sv = val.get(sub_key)
                    if isinstance(sv, str) and sv.strip():
                        summaries.append(sv.strip())
            elif isinstance(val, list):
                part_texts = [
                    p.get("text", "").strip()
                    for p in val
                    if isinstance(p, dict)
                    and isinstance(p.get("text"), str)
                    and p.get("text", "").strip()
                ]
                if part_texts:
                    summaries.append("\n".join(part_texts))

        # Gemini / Antigravity candidates[0].content.parts[].text envelope
        candidates = obj.get("candidates")
        if isinstance(candidates, list) and candidates:
            first = candidates[0]
            if isinstance(first, dict):
                content = first.get("content")
                if isinstance(content, dict) and isinstance(content.get("parts"), list):
                    part_texts = [
                        p.get("text", "").strip()
                        for p in content["parts"]
                        if isinstance(p, dict)
                        and isinstance(p.get("text"), str)
                        and p.get("text", "").strip()
                    ]
                    if part_texts:
                        summaries.append("\n".join(part_texts))

    # First try parsing full stdout as a single JSON object (claude / agy --output-format json)
    try:
        parsed_whole = json.loads(raw)
        if isinstance(parsed_whole, dict):
            _harvest_dict(parsed_whole)
            summary = summaries[-1] if summaries else ""
            return summary[:600], in_tok, out_tok, cache_tok
    except json.JSONDecodeError:
        pass

    # Next try NDJSON line-by-line (codex exec --json / stream-json)
    parsed_any = False
    for line in raw.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            parsed_any = True
            _harvest_dict(obj)

    if parsed_any:
        summary = summaries[-1] if summaries else ""
        return summary[:600], in_tok, out_tok, cache_tok

    # Fallback: plain text stdout
    return raw[-600:], 0, 0, 0


def build_cli_command(
    seat_id: str,
    binary_path: str,
    worktree_path: Path,
    prompt: str,
) -> tuple[list[str], str | None]:
    """Build non-interactive `(argv, stdin_payload)` for the given official CLI."""
    if seat_id == "cli_codex":
        # Codex CLI 0.172+: read prompt from stdin via '-' so Windows cmd.exe never truncates/mangles quotes
        argv = [
            binary_path,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "workspace-write",
            "-C",
            str(worktree_path),
            "-",
        ]
        return argv, prompt

    if seat_id == "cli_antigravity":
        argv = [
            binary_path,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mode",
            "accept-edits",
            "--print-timeout",
            "300s",
        ]
        return argv, None

    if seat_id == "cli_claude":
        argv = [
            binary_path,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--permission-mode",
            "acceptEdits",
        ]
        return argv, None

    raise ValueError(f"Unsupported CLI seat_id: {seat_id}")


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Force-terminate a subprocess and all of its child processes cleanly."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
                check=False,
                **win_subprocess_kwargs(),
            )
        else:
            proc.kill()
    except (OSError, subprocess.SubprocessError):
        try:
            proc.kill()
        except OSError:
            pass


def _default_subprocess_runner(
    seat_id: str,
    argv: list[str],
    cwd: Path,
    stdin_payload: str | None,
    hard_timeout_sec: float,
    idle_timeout_sec: float,
    abort_check: Callable[[], bool] | None = None,
) -> RawCLIRunOutcome:
    """Execute CLI non-interactively with streaming output watchdog & clean tree termination."""
    t0 = time.monotonic()
    last_activity = [t0]
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    proc = subprocess.Popen(
        argv,
        cwd=str(cwd),
        stdin=subprocess.PIPE if stdin_payload is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **win_subprocess_kwargs(),
    )

    if stdin_payload is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_payload)
            proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def _drain(stream: Any, target: list[str]) -> None:
        if stream is None:
            return
        try:
            for line in stream:
                target.append(line)
                last_activity[0] = time.monotonic()
        except OSError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    idle_timed_out = False
    aborted = False

    while proc.poll() is None:
        now = time.monotonic()
        if abort_check is not None and abort_check():
            aborted = True
            _kill_process_tree(proc)
            break
        if (now - t0) > hard_timeout_sec:
            timed_out = True
            _kill_process_tree(proc)
            break
        if (now - last_activity[0]) > idle_timeout_sec:
            idle_timed_out = True
            _kill_process_tree(proc)
            break
        time.sleep(0.2)

    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)

    duration_ms = int((time.monotonic() - t0) * 1000)
    return RawCLIRunOutcome(
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout="".join(stdout_chunks),
        stderr="".join(stderr_chunks),
        duration_ms=duration_ms,
        timed_out=timed_out,
        idle_timed_out=idle_timed_out,
        aborted=aborted,
    )


class CLISubscriptionManager:
    """Manages the 3 VIP subscription CLI coding seats, rolling usage ledger & cooldowns."""

    def __init__(
        self,
        *,
        storage_path: str | Path,
        hard_timeout_sec: float = 300.0,
        idle_timeout_sec: float = 90.0,
        runner_fn: CLIRunnerFn | None = None,
        binary_resolver_fn: Callable[[str, str], str | None] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.storage_path = Path(storage_path).resolve()
        self.hard_timeout_sec = hard_timeout_sec
        self.idle_timeout_sec = idle_timeout_sec
        self._runner_fn = runner_fn
        self._binary_resolver = binary_resolver_fn or resolve_cli_binary
        self._now_fn = now_fn or _utc_now
        self._lock = threading.RLock()
        self._rr_cursor = 0
        self._official_quotas: dict[str, dict[str, Any]] = {}
        self._ledger = self._load_ledger()

    def update_official_quotas(self, quotas_by_seat: dict[str, dict[str, Any]]) -> None:
        """Attach latest official quota readings from AgentHudService to VIP CLI seats."""
        with self._lock:
            self._official_quotas = {k: dict(v) for k, v in quotas_by_seat.items()}

    def get_binary_overrides(self) -> dict[str, str]:
        """Return user-configured binary overrides per VIP CLI seat."""
        with self._lock:
            return {
                sid: st.binary_override
                for sid, st in self._ledger.seats.items()
                if st.binary_override.strip()
            }

    def _default_seat_state(self, spec: CLISeatSpec) -> CLISeatState:
        return CLISeatState(
            enabled=spec.default_enabled,
            window_limit=spec.default_window_limit,
            window_hours=spec.default_window_hours,
        )

    def _load_ledger(self) -> CLISubscriptionLedger:
        ledger = CLISubscriptionLedger()
        if self.storage_path.is_file():
            try:
                raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
                ledger = CLISubscriptionLedger.model_validate(raw)
            except (OSError, ValueError) as exc:
                logger.warning("Failed to load CLI usage ledger %s: %s", self.storage_path, exc)
                ledger = CLISubscriptionLedger()
        for spec in CLI_SEAT_SPECS:
            if spec.seat_id not in ledger.seats:
                ledger.seats[spec.seat_id] = self._default_seat_state(spec)
        return ledger

    def _save_ledger(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep rolling history bounded
        if len(self._ledger.events) > 1000:
            self._ledger.events = self._ledger.events[-800:]
        payload = self._ledger.model_dump_json(indent=2)
        tmp_path = self.storage_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self.storage_path)

    def _prune_expired_cooldowns_locked(self, now: datetime) -> bool:
        changed = False
        for st in self._ledger.seats.values():
            if st.cooldown_until:
                dt = _parse_iso_utc(st.cooldown_until)
                if dt is None or now >= dt:
                    st.cooldown_until = None
                    st.cooldown_reason = ""
                    changed = True
        return changed

    def get_routing_mode(self) -> CLIRoutingMode:
        """Return current coding dispatch priority ('cli_first' or 'api_first')."""
        with self._lock:
            return self._ledger.routing_mode

    def set_routing_mode(self, mode: str) -> dict[str, Any]:
        """Switch between 'cli_first' (VIP CLIs primary) and 'api_first' (API Coders primary)."""
        norm = mode.strip().lower()
        if norm not in ("cli_first", "api_first"):
            raise ValueError(
                f"Unsupported routing_mode '{mode}'. Expected 'cli_first' or 'api_first'."
            )
        with self._lock:
            self._ledger.routing_mode = norm  # type: ignore[assignment]
            self._save_ledger()
            return self.build_status_snapshot()

    def configure_seat(
        self,
        *,
        seat_id: str,
        enabled: bool | None = None,
        window_limit: int | None = None,
        window_hours: float | None = None,
        binary_override: str | None = None,
        clear_cooldown: bool = False,
        reset_usage: bool = False,
        trigger_cooldown_sec: int | None = None,
        cooldown_reason: str = "",
    ) -> dict[str, Any]:
        """Update VIP seat settings, clear cooldown, or reset local rolling usage counters."""
        if seat_id not in CLI_SEAT_SPEC_MAP:
            raise ValueError(f"Unknown CLI seat '{seat_id}'.")
        with self._lock:
            st = self._ledger.seats[seat_id]
            if enabled is not None:
                st.enabled = bool(enabled)
            if window_limit is not None:
                st.window_limit = max(1, min(5000, int(window_limit)))
            if window_hours is not None:
                st.window_hours = max(0.25, min(168.0, float(window_hours)))
            if binary_override is not None:
                st.binary_override = binary_override.strip()
            if clear_cooldown:
                st.cooldown_until = None
                st.cooldown_reason = ""
                st.last_error = ""
            if trigger_cooldown_sec is not None and trigger_cooldown_sec > 0:
                until = self._now_fn() + timedelta(seconds=int(trigger_cooldown_sec))
                st.cooldown_until = _iso_utc(until)
                st.cooldown_reason = cooldown_reason.strip() or "手动触发冷却测试"
            if reset_usage:
                self._ledger.events = [e for e in self._ledger.events if e.seat_id != seat_id]
            self._save_ledger()
            return self.build_status_snapshot()

    def mark_cooldown(self, seat_id: str, *, duration_sec: int, reason: str) -> str:
        """Mark a VIP CLI seat as cooling down until `now + duration_sec`."""
        with self._lock:
            st = self._ledger.seats[seat_id]
            until_dt = self._now_fn() + timedelta(seconds=max(30, int(duration_sec)))
            until_iso = _iso_utc(until_dt)
            st.cooldown_until = until_iso
            st.cooldown_reason = reason[:240]
            st.last_error = reason[:240]
            self._save_ledger()
            return until_iso

    def record_usage(
        self,
        *,
        seat_id: str,
        node_id: str,
        success: bool,
        duration_ms: int,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_tokens: int = 0,
        error_kind: CLIFailureKind = "none",
        error_summary: str = "",
    ) -> None:
        with self._lock:
            now_iso = _iso_utc(self._now_fn())
            self._ledger.events.append(
                CLIUsageEvent(
                    timestamp=now_iso,
                    seat_id=seat_id,
                    node_id=node_id,
                    success=success,
                    duration_ms=max(0, duration_ms),
                    input_tokens=max(0, input_tokens),
                    output_tokens=max(0, output_tokens),
                    cache_tokens=max(0, cache_tokens),
                    error_kind=error_kind,
                    error_summary=error_summary[:240],
                )
            )
            st = self._ledger.seats[seat_id]
            st.last_used_at = now_iso
            if success:
                st.last_error = ""
            elif error_summary:
                st.last_error = error_summary[:240]
            self._save_ledger()

    def build_status_snapshot(self) -> dict[str, Any]:
        """Compute full UI status snapshot for all 3 VIP CLI seats."""
        with self._lock:
            now = self._now_fn()
            if self._prune_expired_cooldowns_locked(now):
                self._save_ledger()

            today_prefix = now.astimezone(UTC).strftime("%Y-%m-%d")
            seats_out: list[dict[str, Any]] = []
            ready_cnt = 0
            cd_cnt = 0
            installed_cnt = 0
            total_win_calls = 0
            total_today_calls = 0

            for spec in CLI_SEAT_SPECS:
                st = self._ledger.seats[spec.seat_id]
                bin_path = self._binary_resolver(spec.seat_id, st.binary_override)
                installed = bin_path is not None
                if installed:
                    installed_cnt += 1

                cd_rem = 0
                if st.cooldown_until:
                    cd_dt = _parse_iso_utc(st.cooldown_until)
                    if cd_dt is not None and cd_dt > now:
                        cd_rem = int((cd_dt - now).total_seconds())

                win_cutoff = now - timedelta(hours=st.window_hours)
                win_calls = 0
                today_calls = 0
                total_calls = 0
                win_in = 0
                win_out = 0
                win_cache = 0
                today_tok = 0

                for ev in self._ledger.events:
                    if ev.seat_id != spec.seat_id:
                        continue
                    total_calls += 1
                    ev_dt = _parse_iso_utc(ev.timestamp)
                    if ev.timestamp.startswith(today_prefix):
                        today_calls += 1
                        today_tok += ev.input_tokens + ev.output_tokens + ev.cache_tokens
                    if ev_dt is not None and ev_dt >= win_cutoff:
                        win_calls += 1
                        win_in += ev.input_tokens
                        win_out += ev.output_tokens
                        win_cache += ev.cache_tokens

                # Determine seat status
                status: CLIStatusKind
                status_label: str
                if not installed:
                    status = "not_installed"
                    status_label = "未安装"
                elif not st.enabled:
                    status = "disabled"
                    status_label = "未启用"
                elif cd_rem > 0:
                    status = "cooldown"
                    status_label = f"冷却中 {max(1, (cd_rem + 59) // 60)}m"
                    cd_cnt += 1
                else:
                    status = "ready"
                    status_label = "就绪"
                    ready_cnt += 1

                total_win_calls += win_calls
                total_today_calls += today_calls
                win_pct = round(min(100.0, (win_calls / max(1, st.window_limit)) * 100.0), 1)

                off_q = self._official_quotas.get(spec.seat_id) or {}
                off_wins = off_q.get("windows") if isinstance(off_q.get("windows"), list) else []
                off_status = str(off_q.get("status") or "stale")
                off_used_raw = off_q.get("tightest_used_pct")
                off_used = (
                    round(float(off_used_raw), 1)
                    if isinstance(off_used_raw, (int, float))
                    else None
                )
                live_exhausted = (
                    status == "ready"
                    and off_status != "stale"
                    and off_used is not None
                    and off_used >= 98.0
                )

                seats_out.append(
                    {
                        "seat_id": spec.seat_id,
                        "title": spec.title,
                        "short_label": spec.short_label,
                        "brand": spec.brand,
                        "provider_name": spec.provider_name,
                        "installed": installed,
                        "binary_path": bin_path,
                        "binary_override": st.binary_override,
                        "enabled": st.enabled,
                        "status": status,
                        "status_label": status_label,
                        "cooldown_until": st.cooldown_until,
                        "cooldown_remaining_sec": cd_rem,
                        "cooldown_reason": st.cooldown_reason,
                        "window_calls": win_calls,
                        "window_limit": st.window_limit,
                        "window_hours": st.window_hours,
                        "window_pct": win_pct,
                        "today_calls": today_calls,
                        "total_calls": total_calls,
                        "window_input_tokens": win_in,
                        "window_output_tokens": win_out,
                        "window_cache_tokens": win_cache,
                        "window_total_tokens": win_in + win_out + win_cache,
                        "today_total_tokens": today_tok,
                        "login_command": spec.login_command,
                        "install_command": spec.install_command,
                        "last_used_at": st.last_used_at,
                        "last_error": st.last_error,
                        "official_used_pct": off_used,
                        "official_status": off_status,
                        "official_plan": off_q.get("plan"),
                        "official_account": off_q.get("account_label"),
                        "official_notice": off_q.get("notice") or "",
                        "official_source": off_q.get("source") or "none",
                        "official_windows": off_wins,
                        "official_exhausted": live_exhausted,
                    }
                )

            return {
                "routing_mode": self._ledger.routing_mode,
                "seats": seats_out,
                "active_ready_count": ready_cnt,
                "cooldown_count": cd_cnt,
                "installed_count": installed_cnt,
                "total_window_calls": total_win_calls,
                "total_today_calls": total_today_calls,
            }

    def get_candidate_seats(self, preferred_seat_id: str | None = None) -> list[dict[str, Any]]:
        """Return currently ready (enabled + installed + non-cooldown) VIP CLI seats in dispatch order."""
        with self._lock:
            snap = self.build_status_snapshot()
            # Proactively skip seats whose live official quota is >=98% exhausted
            ready = [
                s
                for s in snap["seats"]
                if s["status"] == "ready" and not s.get("official_exhausted")
            ]
            if not ready:
                return []
            if preferred_seat_id:
                preferred = [s for s in ready if s["seat_id"] == preferred_seat_id]
                others = [s for s in ready if s["seat_id"] != preferred_seat_id]
                return preferred + others
            # Rotate start index for balanced round-robin, placing >=90% critical seats last
            start = self._rr_cursor % len(ready)
            self._rr_cursor += 1
            rotated = ready[start:] + ready[:start]
            healthy_first = [s for s in rotated if s.get("official_status") != "critical"]
            critical_last = [s for s in rotated if s.get("official_status") == "critical"]
            return healthy_first + critical_last

    def mark_empty_diff_failure(
        self,
        *,
        seat_id: str,
        node_id: str,
        duration_ms: int,
        detail: str,
        cooldown_sec: int = 120,
    ) -> str:
        """Apply short protective cooldown when a VIP CLI exits 0 without modifying any permitted src/ files."""
        reason = (
            detail.strip() or "CLI exited 0 without producing any permitted file edits under src/."
        )
        cd_until = self.mark_cooldown(seat_id, duration_sec=cooldown_sec, reason=reason)
        self.record_usage(
            seat_id=seat_id,
            node_id=node_id,
            success=False,
            duration_ms=duration_ms,
            error_kind="empty_diff",
            error_summary=reason,
        )
        return cd_until

    def build_coding_prompt(
        self,
        *,
        goal: str,
        node_id: str,
        node_title: str,
        node_description: str,
        target_files: list[str],
        test_files: list[str],
        acceptance_criteria: list[str],
        context_text: str,
        round_num: int,
        git_diff: str = "",
        failure_feedback: str = "",
        amendment_notes: str = "",
        global_rules_prompt: str = "",
    ) -> str:
        """Assemble a tightly scoped, non-interactive coding prompt for VIP CLI workers."""
        parts = [
            f"You are executing a focused software engineering coding turn for DAG node `{node_id}`: {node_title}.",
            f"Overall Project Goal: {goal}",
            f"Task Description: {node_description}",
            f"Round: {round_num}",
            "",
            "STRICT WORKSPACE RULES:",
            f"1. You MAY ONLY create or modify files under `src/` or these target files: {target_files}.",
            f"2. DO NOT modify any test files ({test_files} or `tests/`). Any edits outside target files will be automatically reverted by the Harness audit.",
            "3. Make clean, well-typed, minimal production code edits directly on disk in the current working directory.",
            "4. Do NOT ask interactive questions; apply the actual file edits before exiting with a brief summary.",
            "5. Returning only a text plan without writing changes to disk will be treated as a failed empty-diff turn.",
        ]
        if global_rules_prompt.strip():
            parts.append(f"\n{global_rules_prompt.strip()}")
        if acceptance_criteria:
            parts.append(
                "\nAcceptance Criteria:\n" + "\n".join(f"- {c}" for c in acceptance_criteria)
            )
        if amendment_notes:
            parts.append(f"\nContract Amendment Notes:\n{amendment_notes}")
        if failure_feedback:
            parts.append(f"\nPrevious Failure Feedback to Fix:\n{failure_feedback[:4000]}")
        if git_diff:
            parts.append(f"\nCurrent src/ Diff:\n{git_diff[:4000]}")
        if context_text:
            parts.append(f"\nRelevant Context Slices:\n{context_text[:9000]}")
        if "简体中文" in global_rules_prompt:
            parts.append(
                "\n【工作台语言硬约束】完成代码修改后，请使用简洁的简体中文输出你的最终改动摘要（代码符号与文件路径原样保留）。"
            )
        return "\n".join(parts)

    def execute_coding_turn(
        self,
        *,
        seat_id: str,
        worktree_path: str | Path,
        node_id: str,
        prompt: str,
        abort_check: Callable[[], bool] | None = None,
        hard_timeout_sec: float | None = None,
    ) -> CLITurnResult:
        """Execute a single non-interactive coding turn on the specified VIP CLI seat.

        ``hard_timeout_sec`` lets the caller shrink the seat's hard limit to the time the
        node actually has left; it never extends the configured limit.
        """
        spec = CLI_SEAT_SPEC_MAP.get(seat_id)
        if spec is None:
            raise ValueError(f"Unknown CLI seat '{seat_id}'.")

        with self._lock:
            st = self._ledger.seats[seat_id]
            bin_path = self._binary_resolver(seat_id, st.binary_override)

        if not bin_path:
            return CLITurnResult(
                seat_id=seat_id,
                title=spec.title,
                ok=False,
                failure_kind="not_installed",
                error=f"{spec.title} binary is not installed.",
            )

        wt = Path(worktree_path).resolve()
        argv, stdin_payload = build_cli_command(seat_id, bin_path, wt, prompt)
        hard_limit = (
            self.hard_timeout_sec
            if hard_timeout_sec is None
            else max(1.0, min(self.hard_timeout_sec, hard_timeout_sec))
        )
        idle_limit = min(self.idle_timeout_sec, hard_limit)

        try:
            if self._runner_fn is not None:
                raw = self._runner_fn(
                    seat_id,
                    argv,
                    wt,
                    stdin_payload,
                    hard_limit,
                    idle_limit,
                )
            else:
                raw = _default_subprocess_runner(
                    seat_id,
                    argv,
                    wt,
                    stdin_payload,
                    hard_limit,
                    idle_limit,
                    abort_check=abort_check,
                )
        except OSError as exc:
            err_msg = f"Failed to launch {spec.title}: {exc}"
            launch_cd_until = self.mark_cooldown(seat_id, duration_sec=300, reason=err_msg)
            self.record_usage(
                seat_id=seat_id,
                node_id=node_id,
                success=False,
                duration_ms=0,
                error_kind="execution_error",
                error_summary=err_msg,
            )
            return CLITurnResult(
                seat_id=seat_id,
                title=spec.title,
                ok=False,
                returncode=-1,
                failure_kind="execution_error",
                error=err_msg,
                cooldown_applied_sec=300,
                cooldown_until=launch_cd_until,
            )

        summary, in_tok, out_tok, cache_tok = parse_cli_output(seat_id, raw.stdout)
        fail_kind, cd_sec, fail_reason = classify_cli_failure(
            returncode=raw.returncode,
            stdout=raw.stdout,
            stderr=raw.stderr,
            timed_out=raw.timed_out,
            idle_timed_out=raw.idle_timed_out,
            aborted=raw.aborted,
        )

        if fail_kind != "none":
            cd_until: str | None = None
            if cd_sec > 0 and fail_kind != "aborted":
                cd_until = self.mark_cooldown(seat_id, duration_sec=cd_sec, reason=fail_reason)
            self.record_usage(
                seat_id=seat_id,
                node_id=node_id,
                success=False,
                duration_ms=raw.duration_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_tokens=cache_tok,
                error_kind=fail_kind,
                error_summary=fail_reason,
            )
            return CLITurnResult(
                seat_id=seat_id,
                title=spec.title,
                ok=False,
                summary=summary,
                returncode=raw.returncode,
                duration_ms=raw.duration_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_tokens=cache_tok,
                failure_kind=fail_kind,
                error=fail_reason,
                cooldown_applied_sec=cd_sec,
                cooldown_until=cd_until,
                stdout_excerpt=raw.stdout[-600:],
                stderr_excerpt=raw.stderr[-600:],
            )

        self.record_usage(
            seat_id=seat_id,
            node_id=node_id,
            success=True,
            duration_ms=raw.duration_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_tokens=cache_tok,
        )
        return CLITurnResult(
            seat_id=seat_id,
            title=spec.title,
            ok=True,
            summary=summary or f"{spec.title} completed coding turn in {raw.duration_ms}ms.",
            returncode=raw.returncode,
            duration_ms=raw.duration_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_tokens=cache_tok,
            stdout_excerpt=raw.stdout[-600:],
            stderr_excerpt=raw.stderr[-600:],
        )
