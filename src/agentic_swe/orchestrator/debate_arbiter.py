"""Anti-capitulation debate guardrails, shared exploration cache, and zero-tool neutral Arbiter.

Implements Harness Engineering safeguards against Proposer-to-Critic capitulation & token waste:
1. `ExplorationCache` / `CachingReadExecutor`: shares verbatim `read_file` slices read during
   Architect drafting with Critic & revision turns so agents do not re-read the same files.
2. `filter_critic_findings`: deterministic Blocker admission gate that downgrades out-of-gate tool
   demands, hallucinated paths/line numbers, and single-file gate-delegable syntax nitpicks to
   advisory `Major` notes before Architect ever sees them.
3. `validate_plan_revision`: deterministic anti-bloat & node-isolation check preventing unjustified
   edits to unrelated nodes and blocking local-variable code dictation inside `interface_contracts`.
4. `DebateArbiter`: single-call, zero-tool neutral judge (`temperature=0.0`) fed with verbatim
   repo slices and neighbor contracts extracted deterministically by Python. Burden of proof rests
   on Critic; scope creep and gate-covered details are ruled `sustain_architect`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from agentic_swe.agents.architect import (
    ArchitectPlan,
    BlockerDisposition,
    PlanRevision,
    TaskNodeSpec,
)
from agentic_swe.agents.base_agent import _extract_json_candidate
from agentic_swe.agents.critic import ALLOWED_BLOCKER_CATEGORIES, CriticFinding, CriticReview
from agentic_swe.core.llm_router import LLMMessage, LLMRequest, LLMRouter
from agentic_swe.core.state import DebateDisputeItem
from agentic_swe.tools.executor import BaseExecutor
from agentic_swe.tools.schemas import ToolDefinition, ToolResult

_EXTERNAL_CHECKERS: frozenset[str] = frozenset(
    {
        "pyright",
        "basedpyright",
        "pylint",
        "flake8",
        "black",
        "isort",
        "bandit",
        "pylama",
        "tox",
        "nox",
        "pre-commit",
        "semgrep",
    }
)

_FILE_LINE_RE = re.compile(
    r"(?P<path>[A-Za-z0-9_./\\-]+\.(?:py|pyi|toml|yaml|yml|json|md|ts|tsx|js|jsx|go|rs))"
    r"(?::(?P<start>\d+)(?:-(?P<end>\d+))?)?"
)

_GATE_DELEGABLE_NITPICK_RE = re.compile(
    r"(?:@(?:t\.|typing\.)?overload\b|\bE501\b|\bI001\b|\bW29\d\b|\bdocstring\b|"
    r"type:\s*ignore|pyright:\s*ignore)",
    re.IGNORECASE,
)

_CODE_DICTATION_IN_CONTRACT_RE = re.compile(
    r"(?:```|\b(?:now|res|ret|tmp|idx)\s*=\s*self\.|\bfor\s+[a-z_]+\s+in\s+self\.)",
    re.IGNORECASE,
)


def _norm_rel(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/").removeprefix("./")
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    return PurePosixPath(*parts).as_posix() if parts else ""


def blocker_fingerprint(finding: CriticFinding) -> str:
    """Stable normalized fingerprint for detecting repeated unresolved Blocker claims."""
    norm_claim = re.sub(r"\s+", " ", finding.claim.strip().lower())
    norm_claim = re.sub(r"\d+", "#", norm_claim)
    key = f"{finding.node_id or 'global'}|{_norm_rel(finding.location)}|{norm_claim[:180]}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


@dataclass
class ExplorationSlice:
    path: str
    start_line: int
    end_line: int
    output: str


@dataclass
class ExplorationCache:
    """Bounded in-memory cache of verbatim `read_file` slices collected during planning."""

    max_entries: int = 16
    max_total_chars: int = 14_000
    _entries: dict[tuple[str, int, int], ExplorationSlice] = field(default_factory=dict)
    _total_chars: int = 0

    def get(self, path: str, start_line: int, end_line: int) -> str | None:
        key = (_norm_rel(path), int(start_line), int(end_line))
        hit = self._entries.get(key)
        return hit.output if hit is not None else None

    def put(self, path: str, start_line: int, end_line: int, output: str) -> None:
        norm = _norm_rel(path)
        if not norm or not output.strip():
            return
        key = (norm, int(start_line), int(end_line))
        if key in self._entries:
            return
        if len(self._entries) >= self.max_entries:
            return
        trimmed = output.strip()
        if len(trimmed) > 2_400:
            trimmed = trimmed[:2_400].rstrip() + "\n... [cached slice truncated]"
        if self._total_chars + len(trimmed) > self.max_total_chars:
            return
        self._entries[key] = ExplorationSlice(
            path=norm, start_line=int(start_line), end_line=int(end_line), output=trimmed
        )
        self._total_chars += len(trimmed)

    def render_prompt_digest(self, *, max_chars: int = 7_500) -> str:
        if not self._entries:
            return ""
        blocks: list[str] = []
        used = 0
        for sl in self._entries.values():
            header = f"### `{sl.path}` (lines {sl.start_line}-{sl.end_line})\n```\n{sl.output}\n```"
            if used + len(header) > max_chars:
                break
            blocks.append(header)
            used += len(header)
        return "\n\n".join(blocks)


class CachingReadExecutor(BaseExecutor):
    """Transparent read-caching proxy around a read-only executor."""

    def __init__(self, inner: BaseExecutor, cache: ExplorationCache) -> None:
        super().__init__(policy=inner.policy, mcp_bridge=inner.mcp_bridge)
        self._inner = inner
        self.cache = cache

    @property
    def log_dir(self) -> Path | None:
        return getattr(self._inner, "log_dir", None)

    def get_tool_definitions(self) -> list[ToolDefinition]:
        return self._inner.get_tool_definitions()

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolResult:
        cached = self.cache.get(path, start_line, end_line)
        if cached is not None:
            return ToolResult(tool="read_file", ok=True, output=cached)
        res = self._inner.read_file(path, start_line=start_line, end_line=end_line)
        if res.ok and res.output:
            self.cache.put(path, start_line, end_line, res.output)
        return res

    def list_dir(self, path: str = ".", max_depth: int = 2) -> ToolResult:
        return self._inner.list_dir(path=path, max_depth=max_depth)

    def ripgrep_search(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        max_results: int = 50,
    ) -> ToolResult:
        return self._inner.ripgrep_search(
            pattern=pattern, path=path, glob=glob, max_results=max_results
        )

    def search_and_replace(self, path: str, old_text: str, new_text: str) -> ToolResult:
        return self._inner.search_and_replace(path, old_text, new_text)

    def create_file(self, path: str, content: str) -> ToolResult:
        return self._inner.create_file(path, content)

    def overwrite_file(self, path: str, content: str, reason: str = "") -> ToolResult:
        return self._inner.overwrite_file(path, content, reason=reason)

    def run_shell(
        self, command: str, timeout_sec: float | None = None, cwd: str | None = None
    ) -> ToolResult:
        return self._inner.run_shell(command, timeout_sec=timeout_sec, cwd=cwd)

    def git_audit_changed_files(self, *, enforce_restore_forbidden: bool = True) -> ToolResult:
        return self._inner.git_audit_changed_files(
            enforce_restore_forbidden=enforce_restore_forbidden
        )

    def git_snapshot(self, message: str = "agentic-swe checkpoint") -> ToolResult:
        return self._inner.git_snapshot(message=message)

    def git_rollback(self, commit_sha: str) -> ToolResult:
        return self._inner.git_rollback(commit_sha)

    def git_diff(
        self,
        base_ref: str | None = None,
        paths: list[str] | None = None,
        *,
        include_untracked: bool = True,
    ) -> ToolResult:
        return self._inner.git_diff(
            base_ref=base_ref, paths=paths, include_untracked=include_untracked
        )

    def git_squash_checkpoint(
        self, base_sha: str, message: str = "agentic-swe node checkpoint"
    ) -> ToolResult:
        return self._inner.git_squash_checkpoint(base_sha, message=message)


@dataclass
class FilteredCriticReview:
    """Result of passing `CriticReview` through the deterministic Blocker admission gate."""

    surviving_blockers: list[CriticFinding]
    downgraded_blockers: list[tuple[CriticFinding, str]]
    majors: list[CriticFinding]
    minors: list[CriticFinding]
    node_notes: dict[str, list[str]]
    global_notes: list[str]


def _planned_file_set(plan: ArchitectPlan) -> set[str]:
    planned: set[str] = set()
    for node in plan.nodes:
        for p in (*node.target_files, *node.test_files):
            norm = _norm_rel(p)
            if norm:
                planned.add(norm)
    return planned


def _check_blocker_admission(
    finding: CriticFinding,
    *,
    goal: str,
    plan: ArchitectPlan,
    workspace_root: Path,
    verification_tools: set[str],
    planned_files: set[str],
) -> str | None:
    """Return a deterministic downgrade reason if `finding` is an invalid Plan Blocker, else None."""
    blob = f"{finding.claim}\n{finding.counterexample}\n{finding.recommendation}"
    goal_low = goal.lower()

    # 1. Out-of-gate external checker demand (e.g. demanding `pyright` when gate doesn't run it
    #    and user goal never requested it).
    for tool in _EXTERNAL_CHECKERS:
        if (
            re.search(rf"\b{re.escape(tool)}\b", blob, flags=re.IGNORECASE)
            and tool not in verification_tools
            and tool not in goal_low
        ):
            return (
                f"Demands external checker '{tool}' not active in deterministic gate "
                f"({sorted(verification_tools)}) and not requested in user goal."
            )

    # 2. Location existence & line-range sanity check (when location names an explicit repo file).
    loc = finding.location.strip()
    if loc:
        m = _FILE_LINE_RE.search(loc)
        if m:
            rel = _norm_rel(m.group("path"))
            if rel and ".." not in rel.split("/"):
                disk_file = (workspace_root / rel).resolve()
                exists_on_disk = disk_file.is_file()
                if not exists_on_disk and rel not in planned_files:
                    return (
                        f"Cited location '{rel}' does not exist in workspace and is not a planned file."
                    )
                if exists_on_disk and m.group("start"):
                    try:
                        line_no = int(m.group("start"))
                        line_count = len(
                            disk_file.read_text(encoding="utf-8", errors="replace").splitlines()
                        )
                        if line_no > max(1, line_count) + 5:
                            return (
                                f"Cited line {line_no} in '{rel}' exceeds file length ({line_count} lines)."
                            )
                    except OSError:
                        pass

    # 3. Single-file gate-delegable syntax/annotation nitpicks without cross-node impact.
    if finding.category not in ALLOWED_BLOCKER_CATEGORIES and _GATE_DELEGABLE_NITPICK_RE.search(blob):
        mentioned_nodes = [
            n.id for n in plan.nodes if n.id and re.search(rf"\b{re.escape(n.id)}\b", blob)
        ]
        if len(mentioned_nodes) <= 1 and len(plan.nodes) == 1:
            return "Single-node type-annotation/lint detail is enforced directly by deterministic gate."

    return None


def filter_critic_findings(
    review: CriticReview,
    *,
    goal: str,
    plan: ArchitectPlan,
    workspace_root: Path,
    verification_tools: list[str] | None = None,
) -> FilteredCriticReview:
    """Apply deterministic Blocker admission rules and collect non-binding advisory notes."""
    active_tools = {t.strip().lower() for t in (verification_tools or []) if t.strip()}
    planned_files = _planned_file_set(plan)

    surviving_blockers: list[CriticFinding] = []
    downgraded: list[tuple[CriticFinding, str]] = []
    majors: list[CriticFinding] = []
    minors: list[CriticFinding] = []
    node_notes: dict[str, list[str]] = {}
    global_notes: list[str] = []

    b_idx = 0
    for raw_f in review.findings:
        if raw_f.severity == "Blocker":
            b_idx += 1
            fid = raw_f.finding_id.strip() or f"B{b_idx}"
            f = raw_f.model_copy(update={"finding_id": fid})
            reason = _check_blocker_admission(
                f,
                goal=goal,
                plan=plan,
                workspace_root=workspace_root,
                verification_tools=active_tools,
                planned_files=planned_files,
            )
            if reason is not None:
                demoted = f.model_copy(update={"severity": "Major"})
                downgraded.append((demoted, reason))
                majors.append(demoted)
                note = f"[Advisory from Critic] {demoted.claim}" + (
                    f" (counterexample: {demoted.counterexample})" if demoted.counterexample else ""
                )
                if demoted.node_id:
                    node_notes.setdefault(demoted.node_id, []).append(note)
                else:
                    global_notes.append(note)
            else:
                surviving_blockers.append(f)
        elif raw_f.severity == "Major":
            majors.append(raw_f)
            note = f"[Advisory] {raw_f.claim}" + (
                f" ({raw_f.counterexample})" if raw_f.counterexample else ""
            )
            if raw_f.node_id:
                node_notes.setdefault(raw_f.node_id, []).append(note)
            else:
                global_notes.append(note)
        else:
            minors.append(raw_f)

    return FilteredCriticReview(
        surviving_blockers=surviving_blockers,
        downgraded_blockers=downgraded,
        majors=majors,
        minors=minors,
        node_notes=node_notes,
        global_notes=global_notes,
    )


def attach_advisory_notes(
    plan: ArchitectPlan,
    *,
    node_notes: dict[str, list[str]],
    global_notes: list[str],
    dispositions: list[BlockerDisposition] | None = None,
    blockers_by_id: dict[str, CriticFinding] | None = None,
    max_notes_per_node: int = 5,
) -> ArchitectPlan:
    """Attach non-binding execution notes onto `TaskNodeSpec.execution_notes` without mutating contracts."""
    extra_by_node: dict[str, list[str]] = {k: list(v) for k, v in node_notes.items()}
    extra_global = list(global_notes)

    if dispositions and blockers_by_id:
        for disp in dispositions:
            if disp.disposition != "accept_note":
                continue
            src_b = blockers_by_id.get(disp.finding_id)
            note_body = (disp.execution_note or disp.rationale or (src_b.claim if src_b else "")).strip()
            if not note_body:
                continue
            formatted = f"[Edge-Case Note] {note_body}"
            if src_b and src_b.node_id:
                extra_by_node.setdefault(src_b.node_id, []).append(formatted)
            else:
                extra_global.append(formatted)

    updated_nodes: list[TaskNodeSpec] = []
    for idx, spec in enumerate(plan.nodes):
        merged = list(spec.execution_notes)
        candidates = list(extra_by_node.get(spec.id, []))
        if idx == 0:
            candidates = extra_global + candidates
        for c in candidates:
            if c not in merged and len(merged) < max_notes_per_node:
                merged.append(c)
        updated_nodes.append(spec.model_copy(update={"execution_notes": merged}))

    return plan.model_copy(update={"nodes": updated_nodes})


@dataclass
class RevisionHygieneResult:
    valid: bool
    unchanged_without_rebuttal: bool = False
    errors: list[str] = field(default_factory=list)


def validate_plan_revision(
    *,
    prev_plan: ArchitectPlan,
    merged_plan: ArchitectPlan,
    revision: PlanRevision,
    surviving_blockers: list[CriticFinding],
) -> RevisionHygieneResult:
    """Enforce anti-capitulation & anti-bloat invariants on an Architect `PlanRevision`."""
    errors: list[str] = []
    prev_by_id = {n.id: n for n in prev_plan.nodes}
    merged_by_id = {n.id: n for n in merged_plan.nodes}

    has_rebut_or_note = any(
        d.disposition in ("rebut", "accept_note") for d in revision.dispositions
    )
    plans_identical = prev_plan.model_dump() == merged_plan.model_dump()
    if plans_identical and not has_rebut_or_note and surviving_blockers:
        return RevisionHygieneResult(
            valid=False,
            unchanged_without_rebuttal=True,
            errors=["Plan is identical to previous draft and no structured rebuttal was provided."],
        )

    # When explicit incremental dispositions are used, verify untouched nodes were not gratuitously rewritten
    if revision.dispositions and revision.upsert_nodes:
        blocker_nodes: set[str] = set()
        has_global_patch = False
        accepted_ids = {
            d.finding_id for d in revision.dispositions if d.disposition == "accept_patch"
        }
        for b in surviving_blockers:
            if b.finding_id in accepted_ids:
                if b.node_id:
                    blocker_nodes.add(b.node_id)
                else:
                    has_global_patch = True

        if not has_global_patch and blocker_nodes:
            # Allow patching targeted nodes plus direct upstream/downstream neighbors
            allowed_edit_ids = set(blocker_nodes)
            for n in prev_plan.nodes:
                if n.id in blocker_nodes:
                    allowed_edit_ids.update(n.depends_on)
                if any(dep in blocker_nodes for dep in n.depends_on):
                    allowed_edit_ids.add(n.id)
            for up in revision.upsert_nodes:
                if (
                    up.id in prev_by_id
                    and up.id not in allowed_edit_ids
                    and up.model_dump() != prev_by_id[up.id].model_dump()
                ):
                    errors.append(
                        f"Node '{up.id}' was modified without an `accept_patch` disposition "
                        f"(allowed affected nodes: {sorted(allowed_edit_ids)})."
                    )

    # Guard against implementation-code dictation newly stuffed into `interface_contracts`
    for nid, spec in merged_by_id.items():
        prev_spec = prev_by_id.get(nid)
        prev_contract_blobs = (
            {
                "\n".join([c.description, *c.invariants])
                for c in prev_spec.interface_contracts
            }
            if prev_spec is not None
            else set()
        )
        for contract in spec.interface_contracts:
            blob = "\n".join([contract.description, *contract.invariants])
            if blob in prev_contract_blobs:
                continue
            if _CODE_DICTATION_IN_CONTRACT_RE.search(blob):
                errors.append(
                    f"Node '{nid}' contract '{contract.name}' dictates internal code/variable "
                    "assignments; specify observable input/output/exception invariants only."
                )

    return RevisionHygieneResult(valid=len(errors) == 0, errors=errors)


class ArbiterItemRuling(BaseModel):
    """Neutral Arbiter verdict on a single disputed or patched Blocker."""

    finding_id: str
    ruling: Literal["sustain_architect", "sustain_critic"]
    rationale: str = Field(..., min_length=1)
    minimal_fix_hint: str = ""


class ArbiterVerdict(BaseModel):
    """Batch stateless verdict returned by `DebateArbiter`."""

    summary: str = Field(..., min_length=1)
    rulings: list[ArbiterItemRuling] = Field(default_factory=list)


ARBITER_SYSTEM_PROMPT = """\
You are the Neutral Debate Arbiter in a software engineering harness.
You have NO tools; verbatim source slices from disk and neighbor contracts are already provided below.

Constitutional Rules (STRICT — Burden of Proof is on Critic):
1. Scope Ceiling: The User's Engineering Goal is the absolute scope ceiling. Any Critic claim
   demanding extra features, unrequested tools, or refactors NOT required by the Engineering Goal
   and NOT needed to preserve existing public API / test compatibility MUST be ruled `sustain_architect`.
2. Gate Delegation: Single-file implementation or type-annotation details (e.g. exact `@overload`
   spelling, lint layout, private helper structure) that `pytest`/`mypy`/`ruff` catch automatically
   during node execution MUST be ruled `sustain_architect`.
3. Empirical Falsification Only: Rule `sustain_critic` ONLY when the verbatim source slices prove
   that Critic's concrete counterexample causes a fatal cross-node contract mismatch, breaks existing
   public API callers, targets the wrong file/symbol, or violates an explicit clause of the
   Engineering Goal, AND Architect's updated plan fails to prevent it.
4. Return ONLY valid JSON matching `ArbiterVerdict`.
"""


def slice_cited_repo_evidence(
    workspace_root: Path,
    texts: list[str],
    *,
    context_radius: int = 15,
    max_total_chars: int = 4_500,
) -> str:
    """Deterministically slice verbatim lines around every `path` / `path:line` cited by either side."""
    seen: set[tuple[str, int, int]] = set()
    blocks: list[str] = []
    used = 0

    for txt in texts:
        if not txt:
            continue
        for m in _FILE_LINE_RE.finditer(txt):
            rel = _norm_rel(m.group("path"))
            if not rel or ".." in rel.split("/"):
                continue
            fpath = (workspace_root / rel).resolve()
            try:
                fpath.relative_to(workspace_root.resolve())
            except ValueError:
                continue
            if not fpath.is_file():
                continue
            try:
                lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            if not lines:
                continue
            if m.group("start"):
                s_raw = int(m.group("start"))
                e_raw = int(m.group("end")) if m.group("end") else s_raw
                lo = max(1, s_raw - context_radius)
                hi = min(len(lines), max(s_raw, e_raw) + context_radius)
            else:
                lo = 1
                hi = min(len(lines), 60)
            key = (rel, lo, hi)
            if key in seen:
                continue
            seen.add(key)
            numbered = "\n".join(f"{ln_no:4d}: {lines[ln_no - 1]}" for ln_no in range(lo, hi + 1))
            snippet = f"### `{rel}:{lo}-{hi}`\n```\n{numbered}\n```"
            if used + len(snippet) > max_total_chars:
                return "\n\n".join(blocks)
            blocks.append(snippet)
            used += len(snippet)

    return "\n\n".join(blocks)


def select_cross_family_arbiter_override(router: LLMRouter) -> str | None:
    """Pick an explicit neutral arbiter model when configured without hijacking Architect's own seat."""
    reg = router.registry
    if "critic" not in reg.roles:
        return None
    critic_primary = reg.get_model(reg.roles["critic"].primary)
    arch_alias = reg.roles["architect"].primary if "architect" in reg.roles else None
    health = router.model_health

    def _usable(alias: str) -> bool:
        return True if health is None else health.is_usable(alias)

    # Check Critic's configured fallbacks for a healthy model from a distinct provider family
    # that is NOT the Architect proposer itself (preserving Debater != Judge independence).
    for fb_alias in reg.roles["critic"].fallbacks:
        if fb_alias == arch_alias:
            continue
        cfg = reg.models.get(fb_alias)
        if (
            cfg is not None
            and cfg.provider != critic_primary.provider
            and _usable(fb_alias)
            and not cfg.is_local_free()
            and cfg.resolve_api_key() is not None
        ):
            return fb_alias
    return None


class DebateArbiter:
    """Zero-tool, single-call neutral judge settling Architect vs Critic disputes."""

    def __init__(self, router: LLMRouter, workspace_root: Path) -> None:
        self.router = router
        self.workspace_root = workspace_root.resolve()

    def adjudicate(
        self,
        *,
        goal: str,
        prev_plan: ArchitectPlan,
        merged_plan: ArchitectPlan,
        blockers: list[CriticFinding],
        dispositions: list[BlockerDisposition],
    ) -> tuple[ArbiterVerdict, list[DebateDisputeItem]]:
        disp_by_id = {d.finding_id: d for d in dispositions}
        prev_nodes = {n.id: n for n in prev_plan.nodes}
        merged_nodes = {n.id: n for n in merged_plan.nodes}

        # Collect cited texts for deterministic repo slicing
        cited_texts: list[str] = [goal]
        touched_node_ids: set[str] = set()
        case_lines: list[str] = []

        for idx, b in enumerate(blockers, start=1):
            fid = b.finding_id or f"B{idx}"
            d = disp_by_id.get(fid)
            if b.node_id:
                touched_node_ids.add(b.node_id)
            cited_texts.extend([b.location, b.claim, b.counterexample, b.verified_evidence])
            if d is not None:
                cited_texts.extend([d.rationale, d.cited_evidence])
            case_lines.append(
                f"### Case `{fid}` (node=`{b.node_id or 'global'}`, category=`{b.category}`, loc=`{b.location}`)\n"
                f"- Critic Claim: {b.claim}\n"
                + (f"- Critic Counterexample: {b.counterexample}\n" if b.counterexample else "")
                + f"- Critic Evidence: {b.verified_evidence}\n"
                + (
                    f"- Architect Disposition: `{d.disposition}` (reason=`{d.rebuttal_reason}`)\n"
                    f"  Rationale: {d.rationale}\n"
                    f"  Cited Evidence: {d.cited_evidence}"
                    if d is not None
                    else "- Architect Disposition: `accept_patch` (plan updated directly)"
                )
            )

        for nid in list(touched_node_ids):
            if nid in merged_nodes:
                cited_texts.extend(merged_nodes[nid].target_files)

        repo_slices = slice_cited_repo_evidence(self.workspace_root, cited_texts)

        # Extract v1 vs v2 node specs + neighbor contracts
        node_diff_blocks: list[str] = []
        neighbor_ids: set[str] = set()
        for n in merged_plan.nodes:
            if not touched_node_ids or n.id in touched_node_ids or prev_nodes.get(n.id) != n:
                before_json = (
                    prev_nodes[n.id].model_dump_json(indent=2) if n.id in prev_nodes else "(new node)"
                )
                node_diff_blocks.append(
                    f"#### Node `{n.id}`\nBefore:\n```json\n{before_json}\n```\n"
                    f"After:\n```json\n{n.model_dump_json(indent=2)}\n```"
                )
                neighbor_ids.update(n.depends_on)
            elif any(dep in touched_node_ids for dep in n.depends_on):
                neighbor_ids.add(n.id)

        neighbor_contracts: list[str] = []
        for nid in sorted(neighbor_ids - touched_node_ids):
            nb = merged_nodes.get(nid)
            if nb and nb.interface_contracts:
                neighbor_contracts.append(
                    f"- Neighbor `{nid}` contracts: "
                    + json.dumps([c.model_dump() for c in nb.interface_contracts], ensure_ascii=False)
                )

        user_sections = [
            f"# Immutable User Engineering Goal\n{goal.strip()}",
            "## Disputed / Patched Blocker Cases\n" + "\n\n".join(case_lines),
            "## Touched Node Specs (Before vs After)\n"
            + ("\n\n".join(node_diff_blocks) or "(plan unchanged)"),
        ]
        if neighbor_contracts:
            user_sections.append("## Neighbor Node Contracts\n" + "\n".join(neighbor_contracts))
        if repo_slices:
            user_sections.append("## Verbatim Repository Slices From Disk\n" + repo_slices)
        user_sections.append(
            "## Output Requirement\n"
            "Rule on EVERY `finding_id` above (`sustain_architect` or `sustain_critic`) and return "
            "ONLY valid JSON matching `ArbiterVerdict`."
        )

        role_to_use = "arbiter" if "arbiter" in self.router.registry.roles else "critic"
        override = (
            None
            if role_to_use == "arbiter"
            else select_cross_family_arbiter_override(self.router)
        )
        req = LLMRequest(
            messages=[
                LLMMessage(role="system", content=ARBITER_SYSTEM_PROMPT),
                LLMMessage(role="user", content="\n\n".join(user_sections)),
            ],
            tools=[],
            temperature=0.0,
            max_tokens=2048,
            json_schema=ArbiterVerdict.model_json_schema(),
        )
        resp = self.router.complete_for_role(
            role_to_use,
            req,
            node_id="debate_arbiter",
            model_override=override,
        )
        verdict = self._parse_verdict(resp.content, blockers)

        ruling_map = {r.finding_id: r for r in verdict.rulings}
        disputes: list[DebateDisputeItem] = []
        for idx, b in enumerate(blockers, start=1):
            fid = b.finding_id or f"B{idx}"
            d = disp_by_id.get(fid)
            r = ruling_map.get(fid)
            disputes.append(
                DebateDisputeItem(
                    finding_id=fid,
                    node_id=b.node_id,
                    category=b.category,
                    location=b.location,
                    critic_claim=b.claim,
                    critic_counterexample=b.counterexample,
                    critic_evidence=b.verified_evidence,
                    architect_disposition=d.disposition if d is not None else "accept_patch",
                    rebuttal_reason=d.rebuttal_reason if d is not None else "none",
                    architect_rationale=d.rationale if d is not None else "",
                    architect_evidence=d.cited_evidence if d is not None else "",
                    arbiter_ruling=r.ruling if r is not None else "sustain_architect",
                    arbiter_rationale=r.rationale if r is not None else verdict.summary,
                )
            )
        return verdict, disputes

    @staticmethod
    def _parse_verdict(raw_content: str, blockers: list[CriticFinding]) -> ArbiterVerdict:
        candidate = _extract_json_candidate(raw_content)
        try:
            verdict = ArbiterVerdict.model_validate_json(candidate)
            if verdict.rulings:
                return verdict
        except ValidationError:
            pass

        # Graceful compatibility if a mock or model emits CriticReview-shaped JSON (`approved` + `findings`)
        try:
            legacy = CriticReview.model_validate_json(candidate)
            ruling_val: Literal["sustain_architect", "sustain_critic"] = (
                "sustain_architect" if (legacy.approved or not legacy.has_blockers) else "sustain_critic"
            )
            return ArbiterVerdict(
                summary=legacy.summary,
                rulings=[
                    ArbiterItemRuling(
                        finding_id=b.finding_id or f"B{idx}",
                        ruling=ruling_val,
                        rationale=legacy.summary,
                    )
                    for idx, b in enumerate(blockers, start=1)
                ],
            )
        except ValidationError:
            return ArbiterVerdict(
                summary="Arbiter output unparseable; defaulting to validated Architect plan under burden-of-proof rule.",
                rulings=[
                    ArbiterItemRuling(
                        finding_id=b.finding_id or f"B{idx}",
                        ruling="sustain_architect",
                        rationale="Burden of proof not met due to malformed arbiter output.",
                    )
                    for idx, b in enumerate(blockers, start=1)
                ],
            )
