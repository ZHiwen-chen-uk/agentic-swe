"""Difficulty triage (L0-L3), topology profiles, L0 direct planning, and monotonic escalation.

Maps task complexity & risk signals onto proportionate multi-agent topologies:
- L0 (Trivial / Localized internal fix): 0 Architect calls, 0 Critic calls, AST-verified Tester skip
  when existing tests run non-empty in the gate and public signatures are unchanged.
- L1 (Small single-module feature): Architect-Lite (<=5 steps, fast model), 0 plan debate, gate-only delivery.
- L2 (Medium cross-module / public API): Standard Architect + 1-pass anti-capitulation Critic review +
  Arbiter on dispute (with 1 minimal <=2-step final patch chance if `sustain_critic`) + selective
  delivery review on public-API / risk-tagged nodes.
- L3 (Heavyweight / security / core architecture): Frontier Architect + Frontier Critic + mandatory
  neutral Arbiter verification + side-by-side human escalation on unresolved flaws + full delivery review.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from agentic_swe.agents.architect import ArchitectPlan, TaskNodeSpec
from agentic_swe.agents.base_agent import _extract_json_candidate
from agentic_swe.core.llm_router import LLMMessage, LLMRequest, LLMRouter, LLMRouterError
from agentic_swe.core.state import (
    ContextRefs,
    DifficultyAssessment,
    FileSliceRef,
    ProjectState,
    TaskNode,
    TopologyEscalationRecord,
    TopologyMode,
    TopologyTier,
)
from agentic_swe.tools.layout import ProjectLayout
from agentic_swe.tools.schemas import is_excluded_dir_name, is_test_infrastructure

_TIER_ORDER: dict[TopologyTier, int] = {"L0": 0, "L1": 1, "L2": 2, "L3": 3}
_ORDER_TO_TIER: dict[int, TopologyTier] = {0: "L0", 1: "L1", 2: "L2", 3: "L3"}

# Split identifier components as well as prose. ASCII boundaries intentionally let
# "修复auth_token" match but keep "author" and "authorship" out of the risk floor.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_RISK_TERM = re.compile(
    r"(?<![a-z])(?:"
    r"security|vulnerabilit(?:y|ies)|cve|crypto(?:graphy|graphic|graphically)?|"
    r"(?:en|de)crypt(?:s|ed|ing|ion|ors?)?|hmac|signatures?|signers?|"
    r"(?:un)?auth(?:n|z|enticat(?:e|es|ed|ing|ion|ors?)|ori[sz](?:e|es|ed|ing|ation))?|"
    r"oauth|jwt|permissions?|sandbox(?:es|ed|ing)?|docker(?:file)?|scrubbers?|"
    r"secrets?|migrations?|deadlocks?|race[ _-]+conditions?"
    r")(?![a-z])"
)
_CHINESE_RISK_TERMS = (
    "安全",
    "漏洞",
    "加密",
    "解密",
    "鉴权",
    "权限",
    "签名",
    "密钥",
    "沙箱",
    "脱敏",
    "并发锁",
    "竞态",
    "迁移",
)


def _risk_terms(text: str) -> list[str]:
    words = _CAMEL_BOUNDARY.sub(" ", text).lower()
    terms = dict.fromkeys(_RISK_TERM.findall(words))
    return [*terms, *(kw for kw in _CHINESE_RISK_TERMS if kw in text)]


_PUBLIC_API_KEYWORDS: tuple[str, ...] = (
    "__all__",
    "__init__.py",
    "public api",
    "public export",
    "backward compat",
    "backwards compat",
    "公开导出",
    "公共入口",
    "公共接口",
    "公开接口",
    "向后兼容",
)

_BUGFIX_CUES: tuple[str, ...] = (
    "traceback",
    "error:",
    "exception",
    "bug",
    "fix",
    "typo",
    "regression",
    "报错",
    "异常",
    "修复",
    "微调",
)

_PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_./\\-]+\.(?:py|pyi|toml|yaml|yml|json|ts|tsx|js)")
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


def max_tier(a: TopologyTier, b: TopologyTier) -> TopologyTier:
    return a if _TIER_ORDER[a] >= _TIER_ORDER[b] else b


def next_higher_tier(tier: TopologyTier) -> TopologyTier:
    return _ORDER_TO_TIER[min(3, _TIER_ORDER[tier] + 1)]


class TopologyProfile(BaseModel):
    """Concrete orchestrator execution & review knobs for a `TopologyTier`."""

    tier: TopologyTier
    skip_architect: bool = False
    architect_max_steps: int = 15
    architect_prefer_fast_model: bool = False
    enable_plan_debate: bool = True
    critic_max_steps: int = 10
    always_invoke_arbiter: bool = False
    allow_final_patch_on_sustain_critic: bool = True
    enable_parallel_worktrees: bool = True
    compact_sequential_dag: bool = False
    skip_tester_on_covered_internal_fix: bool = False
    tester_max_steps: int = 15
    delivery_review_mode: Literal["off", "public_or_risk_only", "all"] = "all"
    require_plan_approval_override: bool | None = None
    max_planning_budget_ratio: float = 0.25

    @classmethod
    def for_tier(
        cls,
        tier: TopologyTier,
        *,
        assessment: DifficultyAssessment | None = None,
    ) -> TopologyProfile:
        seq_only = bool(
            assessment is not None
            and assessment.sequential_reasoning
            and assessment.parallelizable_parts <= 1
        )
        if tier == "L0":
            return cls(
                tier="L0",
                skip_architect=True,
                architect_max_steps=0,
                architect_prefer_fast_model=True,
                enable_plan_debate=False,
                critic_max_steps=0,
                always_invoke_arbiter=False,
                allow_final_patch_on_sustain_critic=True,
                enable_parallel_worktrees=False,
                compact_sequential_dag=True,
                skip_tester_on_covered_internal_fix=True,
                tester_max_steps=6,
                delivery_review_mode="off",
                max_planning_budget_ratio=0.05,
            )
        if tier == "L1":
            return cls(
                tier="L1",
                skip_architect=False,
                architect_max_steps=5,
                architect_prefer_fast_model=True,
                enable_plan_debate=False,
                critic_max_steps=0,
                always_invoke_arbiter=False,
                allow_final_patch_on_sustain_critic=True,
                enable_parallel_worktrees=False,
                compact_sequential_dag=True,
                skip_tester_on_covered_internal_fix=False,
                tester_max_steps=10,
                delivery_review_mode="off",
                max_planning_budget_ratio=0.10,
            )
        if tier == "L2":
            return cls(
                tier="L2",
                skip_architect=False,
                architect_max_steps=12,
                architect_prefer_fast_model=False,
                enable_plan_debate=True,
                critic_max_steps=8,
                always_invoke_arbiter=False,
                allow_final_patch_on_sustain_critic=True,
                enable_parallel_worktrees=not seq_only,
                compact_sequential_dag=seq_only,
                skip_tester_on_covered_internal_fix=False,
                tester_max_steps=15,
                delivery_review_mode="public_or_risk_only",
                max_planning_budget_ratio=0.20,
            )
        return cls(
            tier="L3",
            skip_architect=False,
            architect_max_steps=15,
            architect_prefer_fast_model=False,
            enable_plan_debate=True,
            critic_max_steps=12,
            always_invoke_arbiter=True,
            allow_final_patch_on_sustain_critic=False,
            enable_parallel_worktrees=not seq_only,
            compact_sequential_dag=seq_only,
            skip_tester_on_covered_internal_fix=False,
            tester_max_steps=15,
            delivery_review_mode="all",
            max_planning_budget_ratio=0.25,
        )


def _walk_workspace_files(
    workspace_root: Path, layout: ProjectLayout
) -> tuple[list[str], list[str]]:
    src_files: list[str] = []
    test_files: list[str] = []
    for root_dir, dirs, filenames in os.walk(workspace_root):
        dirs[:] = sorted(d for d in dirs if not is_excluded_dir_name(d))
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            full = Path(root_dir) / fname
            rel = PurePosixPath(full.relative_to(workspace_root)).as_posix()
            if layout.is_test(rel):
                if not is_test_infrastructure(rel):
                    test_files.append(rel)
            elif layout.is_source(rel):
                src_files.append(rel)
    return src_files, test_files


def _match_test_files_for_sources(localized_sources: list[str], all_tests: list[str]) -> list[str]:
    matched: list[str] = []
    stems = {Path(s).stem.lower() for s in localized_sources if Path(s).stem != "__init__"}
    for tf in all_tests:
        tname = Path(tf).stem.lower()
        if any(tname == f"test_{st}" or tname == f"{st}_test" or st in tname for st in stems):
            matched.append(tf)
    if not matched and len(all_tests) == 1:
        matched.append(all_tests[0])
    return matched[:3]


def compute_deterministic_assessment(
    goal: str,
    workspace_root: Path,
    *,
    layout: ProjectLayout | None = None,
    project_memory_prompt: str = "",
) -> DifficultyAssessment:
    """Zero-LLM deterministic triage establishing the minimum safe `TopologyTier`."""
    eff_layout = layout or ProjectLayout.detect(workspace_root)
    src_files, test_files = _walk_workspace_files(workspace_root, eff_layout)
    goal_low = goal.lower()

    risk_flags = [f"risk_keyword:{term}" for term in _risk_terms(goal)]

    touches_public_api = any(kw in goal_low for kw in _PUBLIC_API_KEYWORDS)

    # Localize mentioned paths in goal
    mentioned_paths: list[str] = []
    src_set = set(src_files)
    test_set = set(test_files)
    by_basename: dict[str, list[str]] = {}
    for s in src_files:
        by_basename.setdefault(Path(s).name, []).append(s)

    for raw_m in _PATH_TOKEN_RE.findall(goal):
        norm = raw_m.strip().replace("\\", "/").removeprefix("./")
        if norm in src_set and norm not in mentioned_paths:
            mentioned_paths.append(norm)
        elif norm not in test_set and Path(norm).name in by_basename:
            cands = by_basename[Path(norm).name]
            if len(cands) == 1 and cands[0] not in mentioned_paths:
                mentioned_paths.append(cands[0])

    # Symbol fallback localization when no explicit path was named
    if not mentioned_paths and len(src_files) <= 120:
        idents = [
            tok
            for tok in _IDENT_TOKEN_RE.findall(goal)
            if len(tok) >= 4 and (tok[0].isupper() or "_" in tok)
        ][:8]
        if idents:
            hit_files: list[str] = []
            for sf in src_files:
                try:
                    txt = (workspace_root / sf).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if any(
                    re.search(rf"\b(?:def|class)\s+{re.escape(ident)}\b", txt) for ident in idents
                ):
                    hit_files.append(sf)
            for hf in hit_files[:6]:
                if hf not in mentioned_paths:
                    mentioned_paths.append(hf)

    if not mentioned_paths and len(src_files) == 1:
        mentioned_paths = [src_files[0]]

    if any(Path(p).name == "__init__.py" for p in mentioned_paths):
        touches_public_api = True

    matched_tests = _match_test_files_for_sources(mentioned_paths, test_files)

    # Determine deterministic floor
    reasons: list[str] = []
    if not src_files:
        floor: TopologyTier = "L2"
        reasons.append("empty/greenfield workspace requires architecture scaffolding")
    elif risk_flags:
        floor = "L3"
        reasons.append(f"high-risk domain signals ({', '.join(risk_flags[:3])})")
    elif len(mentioned_paths) > 3:
        floor = "L2"
        reasons.append(f"goal spans {len(mentioned_paths)} source files")
    elif touches_public_api or len(mentioned_paths) >= 2:
        # Check if multiple top-level packages or public API
        pkgs = {
            p.split("/")[1] if p.startswith("src/") and "/" in p[4:] else p.split("/")[0]
            for p in mentioned_paths
        }
        if touches_public_api or len(pkgs) >= 2 or len(mentioned_paths) >= 3:
            floor = "L2"
            reasons.append("touches public API surface or cross-module boundaries")
        else:
            floor = "L1"
            reasons.append("localized 2-file single-module scope")
    elif len(mentioned_paths) == 1 and any(cue in goal_low for cue in _BUGFIX_CUES):
        floor = "L0"
        reasons.append(f"single localized file ({mentioned_paths[0]}) with explicit bug/fix cue")
    elif len(mentioned_paths) == 1 and len(goal.strip()) <= 160 and len(src_files) <= 20:
        floor = "L0"
        reasons.append(f"compact single-file change ({mentioned_paths[0]})")
    else:
        floor = "L1"
        reasons.append("standard single-module scope")

    # Bump floor by 1 tier if workspace memory indicates prior circuit-breaker escalations
    mem_low = project_memory_prompt.lower()
    if floor in ("L0", "L1") and (
        "escalated" in mem_low or "熔断" in mem_low or "circuit_breaker" in mem_low
    ):
        bumped = next_higher_tier(floor)
        reasons.append(f"upgraded {floor}->{bumped} due to prior workspace escalation history")
        floor = bumped

    est_files = max(1, len(mentioned_paths)) if src_files else 2
    return DifficultyAssessment(
        mode="auto",
        deterministic_floor=floor,
        tier=floor,
        estimated_files=est_files,
        parallelizable_parts=1 if est_files <= 2 else min(4, est_files // 2 + 1),
        sequential_reasoning=est_files <= 2,
        ambiguity="low" if mentioned_paths else "medium",
        touches_public_api=touches_public_api,
        risk_flags=risk_flags[:6],
        localized_files=mentioned_paths[:6],
        localized_test_files=matched_tests,
        rationale="; ".join(reasons),
    )


class _LLMTriageOutput(BaseModel):
    tier: TopologyTier
    estimated_files: int = Field(default=1, ge=1)
    parallelizable_parts: int = Field(default=1, ge=1)
    sequential_reasoning: bool = False
    ambiguity: Literal["low", "medium", "high"] = "low"
    rationale: str = ""


def select_fast_model_override(router: LLMRouter, *, for_role: str = "architect") -> str | None:
    """Pick a strictly cheaper usable model from active role routes (never unassigned presets)."""
    reg = router.registry
    health = router.model_health
    role_unit_cost: float | None = None
    if for_role in reg.roles:
        primary_cfg = reg.get_model(reg.roles[for_role].primary)
        role_unit_cost = primary_cfg.pricing_per_1m.input + primary_cfg.pricing_per_1m.output
        if role_unit_cost <= 0.0:
            # All-zero pricing (e.g. local or deterministic test mocks): keep role's configured route.
            return None

    assigned_aliases: set[str] = set()
    for route in reg.roles.values():
        assigned_aliases.add(route.primary)
        assigned_aliases.update(route.fallbacks)

    candidates: list[tuple[float, str]] = []
    for alias in sorted(assigned_aliases):
        cfg = reg.models.get(alias)
        if cfg is None:
            continue
        if health is not None and not health.is_usable(alias):
            continue
        if cfg.is_local_free():
            # Do not opportunistically switch a cloud role onto a local Ollama endpoint unless
            # that role already routes to it directly.
            continue
        if cfg.resolve_api_key() is None:
            continue
        unit_cost = cfg.pricing_per_1m.input + cfg.pricing_per_1m.output
        if unit_cost <= 0.0:
            continue
        if role_unit_cost is not None and unit_cost >= role_unit_cost:
            continue
        candidates.append((unit_cost, alias))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def assess_task_difficulty(
    *,
    goal: str,
    workspace_root: Path,
    router: LLMRouter | None = None,
    mode: TopologyMode = "auto",
    enable_llm_triage: bool = True,
    layout: ProjectLayout | None = None,
    project_memory_prompt: str = "",
) -> DifficultyAssessment:
    """Compute final `DifficultyAssessment` (`final_tier = max(deterministic_floor, llm_tier)`)."""
    base = compute_deterministic_assessment(
        goal,
        workspace_root,
        layout=layout,
        project_memory_prompt=project_memory_prompt,
    )
    if mode in ("L0", "L1", "L2", "L3"):
        return base.model_copy(
            update={
                "mode": mode,
                "tier": mode,
                "rationale": f"User explicitly selected tier {mode} ({base.rationale})",
            }
        )

    if not enable_llm_triage or router is None or base.deterministic_floor == "L3":
        return base

    role_to_use = (
        "triage"
        if "triage" in router.registry.roles
        else (
            "librarian"
            if "librarian" in router.registry.roles
            else next(iter(router.registry.roles), "")
        )
    )
    if not role_to_use:
        return base

    fast_override = select_fast_model_override(router)
    sys_prompt = (
        "You are a fast software engineering task triage classifier.\n"
        "Classify the task into one tier:\n"
        "- L0: Trivial single-file bug fix or small tweak with clear target.\n"
        "- L1: Small 1-3 file single-module feature or localized refactor.\n"
        "- L2: Medium cross-module change (2-6 components) or public API addition.\n"
        "- L3: Heavy architectural redesign, >6 files, high ambiguity, or security/crypto/concurrency.\n"
        "Also flag `sequential_reasoning: true` when steps tightly depend on one another sequentially.\n"
        "Return ONLY valid JSON matching the schema."
    )
    user_prompt = (
        f"Goal:\n{goal.strip()}\n\n"
        f"Deterministic Signals:\n"
        f"- Floor: {base.deterministic_floor}\n"
        f"- Localized files: {base.localized_files}\n"
        f"- Public API flag: {base.touches_public_api}\n"
        f"- Risk flags: {base.risk_flags}\n"
    )
    try:
        resp = router.complete_for_role(
            role_to_use,
            LLMRequest(
                messages=[
                    LLMMessage(role="system", content=sys_prompt),
                    LLMMessage(role="user", content=user_prompt),
                ],
                tools=[],
                temperature=0.0,
                max_tokens=400,
                json_schema=_LLMTriageOutput.model_json_schema(),
            ),
            node_id="topology_triage",
            model_override=fast_override,
        )
        parsed = _LLMTriageOutput.model_validate_json(_extract_json_candidate(resp.content))
        final_tier = max_tier(base.deterministic_floor, parsed.tier)
        return base.model_copy(
            update={
                "llm_suggested_tier": parsed.tier,
                "tier": final_tier,
                "estimated_files": max(base.estimated_files, parsed.estimated_files),
                "parallelizable_parts": parsed.parallelizable_parts,
                "sequential_reasoning": parsed.sequential_reasoning,
                "ambiguity": parsed.ambiguity,
                "rationale": f"{base.rationale} | LLM={parsed.tier}: {parsed.rationale}".strip(
                    " |"
                ),
            }
        )
    except (LLMRouterError, ValidationError, ValueError):
        return base


def build_l0_single_node_plan(
    goal: str,
    assessment: DifficultyAssessment,
    workspace_root: Path,
) -> ArchitectPlan | None:
    """Deterministically synthesize a 1-node `ArchitectPlan` for L0 tasks (0 Architect LLM calls)."""
    if not assessment.localized_files:
        return None
    targets = list(assessment.localized_files[:2])
    slices: list[FileSliceRef] = []
    for rel in targets:
        fpath = workspace_root / rel
        if fpath.is_file():
            slices.append(
                FileSliceRef(path=rel, start_line=1, end_line=160, reason="L0 localized target")
            )

    spec = TaskNodeSpec(
        id="node_l0_direct",
        title=f"Direct fix in {', '.join(Path(p).name for p in targets)}",
        description=goal.strip(),
        depends_on=[],
        target_files=targets,
        test_files=list(assessment.localized_test_files[:2]),
        context_refs=ContextRefs(file_slices=slices),
        acceptance_criteria=[
            f"Fulfill requested change in {', '.join(targets)}: {goal.strip()[:240]}",
            "All existing and relevant tests pass without regression.",
        ],
        touches_public_api=assessment.touches_public_api,
        risk_tagged=bool(assessment.risk_flags),
    )
    return ArchitectPlan(
        summary=f"[L0 Direct] {goal.strip()[:160]}",
        nodes=[spec],
    )


def annotate_plan_node_risk_metadata(
    plan: ArchitectPlan,
    assessment: DifficultyAssessment | None = None,
) -> ArchitectPlan:
    """Tag `touches_public_api` and `risk_tagged` on nodes for selective L2 delivery review."""
    global_risk = bool(assessment and assessment.risk_flags)
    updated: list[TaskNodeSpec] = []
    for spec in plan.nodes:
        blob = f"{spec.title}\n{spec.description}\n" + "\n".join(spec.acceptance_criteria)
        blob_low = blob.lower()
        is_pub = (
            spec.touches_public_api
            or any(Path(f).name == "__init__.py" for f in spec.target_files)
            or any(kw in blob_low for kw in _PUBLIC_API_KEYWORDS)
            or bool(spec.interface_contracts and len(plan.nodes) > 1)
        )
        is_risk = spec.risk_tagged or global_risk or bool(_risk_terms(blob))
        updated.append(
            spec.model_copy(update={"touches_public_api": is_pub, "risk_tagged": is_risk})
        )
    return plan.model_copy(update={"nodes": updated})


def should_review_node_delivery(
    node: TaskNode,
    *,
    delivery_mode: Literal["off", "public_or_risk_only", "all"],
) -> bool:
    if delivery_mode == "off":
        return False
    if delivery_mode == "all":
        return True
    return bool(
        node.touches_public_api
        or node.risk_tagged
        or any(Path(f).name == "__init__.py" for f in node.target_files)
    )


def _extract_public_signatures(py_source: str) -> dict[str, list[str]]:
    """Keep public declaration ASTs, including every overload, without implementation bodies."""
    signatures: dict[str, list[str]] = {}

    def collect(body: list[ast.stmt], prefix: str = "") -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = stmt.name
                if name.startswith("_") and not (prefix and name.endswith("__")):
                    continue
                if isinstance(stmt, ast.ClassDef):
                    collect(stmt.body, f"{prefix}{name}.")
                    # Dataclasses generate constructors from annotated fields in declaration
                    # order. Keep them even when the decorator was imported under an alias.
                    stmt.body = [field for field in stmt.body if isinstance(field, ast.AnnAssign)]
                else:
                    # Strip implementation only. Keep defaults, decorators, parameter kinds,
                    # annotations and the sync/async distinction.
                    stmt.body = []
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if prefix or not any(
                    isinstance(t, ast.Name) and t.id == "__all__" for t in targets
                ):
                    continue
                name = "__all__"
            else:
                continue
            signatures.setdefault(prefix + name, []).append(ast.dump(stmt))

    collect(ast.parse(py_source).body)
    return signatures


def has_public_signature_addition_or_change(
    *,
    before_sources: dict[str, str],
    after_sources: dict[str, str],
) -> bool:
    """Require Tester for API changes or when the comparison cannot establish an internal fix."""
    if not before_sources or before_sources.keys() != after_sources.keys():
        return True
    for path, before in before_sources.items():
        if not path.endswith((".py", ".pyi")):
            return True
        try:
            if _extract_public_signatures(before) != _extract_public_signatures(
                after_sources[path]
            ):
                return True
        except (SyntaxError, ValueError, RecursionError):
            return True
    return False


def escalate_state_topology(
    state: ProjectState,
    *,
    trigger: str,
    reason: str,
    node_id: str | None = None,
) -> TopologyEscalationRecord | None:
    """Monotonically upgrade `state.active_tier` by 1 level (never downgrades)."""
    if state.active_tier is None or state.active_tier == "L3":
        return None
    old_tier = state.active_tier
    new_tier = next_higher_tier(old_tier)
    rec = TopologyEscalationRecord(
        from_tier=old_tier,
        to_tier=new_tier,
        trigger=trigger,
        node_id=node_id,
        reason=reason[:300],
    )
    state.active_tier = new_tier
    state.topology_escalations.append(rec)
    return rec
