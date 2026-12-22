"""Tests for Batch 11: anti-capitulation debate governance, stateless Arbiter, and L0-L3 topology."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic_swe.agents.architect import (
    ArchitectPlan,
    BlockerDisposition,
    PlanRevision,
    TaskNodeSpec,
    apply_plan_revision,
)
from agentic_swe.agents.critic import CriticFinding, CriticReview
from agentic_swe.config import ModelConfig, ModelPricing, ModelsRegistry, RoleRouteConfig
from agentic_swe.core.cost_tracker import CostTracker, TokenUsage
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import BaseLLMAdapter, LLMRequest, LLMResponse, LLMRouter, ToolCall
from agentic_swe.core.state import InterfaceContract, ProjectState, TaskNode
from agentic_swe.orchestrator.debate_arbiter import (
    CachingReadExecutor,
    ExplorationCache,
    filter_critic_findings,
    validate_plan_revision,
)
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.orchestrator.topology import (
    annotate_plan_node_risk_metadata,
    assess_task_difficulty,
    has_public_signature_addition_or_change,
)
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy


class _MockAdapter(BaseLLMAdapter):
    def __init__(self, handler: Callable[[str, LLMRequest], LLMResponse]) -> None:
        self._handler = handler

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        return self._handler(model.alias, request)


def _make_router(
    handler: Callable[[str, LLMRequest], LLMResponse],
    *,
    budget_usd: float = 5.0,
) -> tuple[LLMRouter, CostTracker]:
    models = {
        "m-arch": ModelConfig(
            alias="m-arch",
            provider="openai_compatible",
            model_id="arch",
            pricing_per_1m=ModelPricing(input=2.0, output=8.0),
        ),
        "m-critic": ModelConfig(
            alias="m-critic",
            provider="openai_compatible",
            model_id="critic",
            pricing_per_1m=ModelPricing(input=1.5, output=6.0),
        ),
        "m-coder": ModelConfig(
            alias="m-coder",
            provider="openai_compatible",
            model_id="coder",
            pricing_per_1m=ModelPricing(input=0.5, output=2.0),
        ),
        "m-tester": ModelConfig(
            alias="m-tester",
            provider="openai_compatible",
            model_id="tester",
            pricing_per_1m=ModelPricing(input=0.3, output=1.0),
        ),
        "m-fast": ModelConfig(
            alias="m-fast",
            provider="openai_compatible",
            model_id="fast",
            pricing_per_1m=ModelPricing(input=0.1, output=0.4),
        ),
    }
    roles = {
        "architect": RoleRouteConfig(primary="m-arch"),
        "critic": RoleRouteConfig(primary="m-critic"),
        "coder": RoleRouteConfig(primary="m-coder"),
        "tester": RoleRouteConfig(primary="m-tester"),
        "librarian": RoleRouteConfig(primary="m-fast"),
    }
    tracker = CostTracker(run_id="test_b11", budget_usd=budget_usd)
    router = LLMRouter(
        registry=ModelsRegistry(models=models, roles=roles),
        cost_tracker=tracker,
        adapters={"openai_compatible": _MockAdapter(handler)},
    )
    return router, tracker


def _init_calc_repo(repo: Path, *, with_test: bool = True, broken_impl: bool = False) -> None:
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "tests").mkdir(parents=True, exist_ok=True)
    body = "return a - b" if broken_impl else "return a + b"
    (repo / "src" / "calc.py").write_text(
        f"def add(a: int, b: int) -> int:\n    {body}\n",
        encoding="utf-8",
    )
    if with_test:
        (repo / "tests" / "test_calc.py").write_text(
            "from calc import add\n\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@example.com"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_blocker_gate_downgrades_unlisted_tools_and_bad_locations(tmp_path: Path) -> None:
    """Reproduces run_594e5c5229: Critic demanding unlisted `pyright` or nonexistent line is auto-downgraded."""
    _init_calc_repo(tmp_path)
    plan = ArchitectPlan(
        summary="Update add",
        nodes=[
            TaskNodeSpec(
                id="n_calc",
                title="Calc",
                description="Fix add",
                target_files=["src/calc.py"],
                test_files=["tests/test_calc.py"],
            )
        ],
    )
    review = CriticReview(
        approved=False,
        summary="Three blockers",
        findings=[
            CriticFinding(
                severity="Blocker",
                category="other",
                node_id="n_calc",
                location="src/calc.py:1",
                claim="Acceptance criteria must require pyright strict check.",
                verified_evidence="tox.ini mentions pyright",
            ),
            CriticFinding(
                severity="Blocker",
                category="wrong_file_or_symbol",
                node_id="n_calc",
                location="src/calc.py:999",
                claim="Line 999 has broken symbol",
                verified_evidence="Read src/calc.py:999",
            ),
            CriticFinding(
                severity="Blocker",
                category="public_api_breaking_change",
                node_id="n_calc",
                location="src/calc.py:1",
                claim="Changing parameter order breaks callers.",
                counterexample="add(a=1, b=2)",
                verified_evidence="src/calc.py:1 defines add(a, b)",
            ),
        ],
    )
    filtered = filter_critic_findings(
        review,
        goal="Fix arithmetic bug in src/calc.py",
        plan=plan,
        workspace_root=tmp_path,
        verification_tools=["pytest", "mypy", "ruff"],
    )
    assert len(filtered.surviving_blockers) == 1
    assert filtered.surviving_blockers[0].category == "public_api_breaking_change"
    assert len(filtered.downgraded_blockers) == 2
    assert len(filtered.majors) == 2


def test_anti_bloat_revision_hygiene_blocks_unrelated_edits_and_code_dictation() -> None:
    """Reproduces run_c8831ace63: forbids local-variable dictation in contracts & unrelated node drift."""
    base = ArchitectPlan(
        summary="Two-node plan",
        nodes=[
            TaskNodeSpec(id="n1", title="N1", description="A", target_files=["src/a.py"]),
            TaskNodeSpec(id="n2", title="N2", description="B", target_files=["src/b.py"]),
        ],
    )
    blockers = [
        CriticFinding(
            finding_id="B1",
            severity="Blocker",
            category="public_api_breaking_change",
            node_id="n1",
            location="src/a.py:1",
            claim="Missing negative guard",
        )
    ]

    # 1. Gratuitous modification of unrelated node n2 is rejected
    rev_drift = PlanRevision(
        dispositions=[BlockerDisposition(finding_id="B1", disposition="accept_patch")],
        upsert_nodes=[
            TaskNodeSpec(id="n1", title="N1 v2", description="A fixed", target_files=["src/a.py"]),
            TaskNodeSpec(
                id="n2", title="N2 drifted", description="Drifted!", target_files=["src/b.py"]
            ),
        ],
    )
    merged_drift = apply_plan_revision(base, rev_drift)
    res_drift = validate_plan_revision(
        prev_plan=base, merged_plan=merged_drift, revision=rev_drift, surviving_blockers=blockers
    )
    assert not res_drift.valid
    assert any("n2" in err for err in res_drift.errors)

    # 2. Stuffing `now = self.get_timestamp()` local-variable dictation into contract is rejected
    rev_dictation = PlanRevision(
        dispositions=[BlockerDisposition(finding_id="B1", disposition="accept_patch")],
        upsert_nodes=[
            TaskNodeSpec(
                id="n1",
                title="N1 v2",
                description="A fixed",
                target_files=["src/a.py"],
                interface_contracts=[
                    InterfaceContract(
                        name="unsign",
                        file_path="src/a.py",
                        signature="def unsign(self) -> bytes",
                        invariants=["Must call now = self.get_timestamp() once and compute age"],
                    )
                ],
            )
        ],
    )
    merged_dict = apply_plan_revision(base, rev_dictation)
    res_dict = validate_plan_revision(
        prev_plan=base, merged_plan=merged_dict, revision=rev_dictation, surviving_blockers=blockers
    )
    assert not res_dict.valid
    assert any("internal code/variable" in err for err in res_dict.errors)


def test_caching_read_executor_eliminates_duplicate_disk_reads(tmp_path: Path) -> None:
    _init_calc_repo(tmp_path)
    inner = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("architect"))
    cache = ExplorationCache()
    wrapped = CachingReadExecutor(inner, cache)

    r1 = wrapped.read_file("src/calc.py", 1, 50)
    assert r1.ok
    # Delete file on disk to prove second read comes straight from ExplorationCache
    (tmp_path / "src" / "calc.py").unlink()
    r2 = wrapped.read_file("src/calc.py", 1, 50)
    assert r2.ok and "def add" in r2.output
    assert "src/calc.py" in cache.render_prompt_digest()


def test_rebuttal_settled_by_zero_tool_arbiter_without_capitulation(tmp_path: Path) -> None:
    """Architect rebuts Critic's scope-creep Blocker; zero-tool Arbiter sustains Architect in 1 call."""
    repo = tmp_path / "repo"
    _init_calc_repo(repo)
    arbiter_saw_tools: list[int] = []

    def _handler(alias: str, req: LLMRequest) -> LLMResponse:
        sys_txt = req.messages[0].content
        if alias == "m-arch":
            if "incremental, anti-capitulation" in sys_txt:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "dispositions": [
                                {
                                    "finding_id": "B1",
                                    "disposition": "rebut",
                                    "rebuttal_reason": "scope_creep",
                                    "rationale": "Goal only asks for subtract(); async batch API is out of scope.",
                                    "cited_evidence": "src/calc.py:1",
                                }
                            ],
                            "upsert_nodes": [],
                        }
                    ),
                    usage=TokenUsage(input_tokens=200, output_tokens=80),
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "summary": "Add subtract(a, b) to src/calc.py",
                        "nodes": [
                            {
                                "id": "n_sub",
                                "title": "Add subtract",
                                "description": "Implement subtract(a, b)",
                                "target_files": ["src/calc.py"],
                                "test_files": ["tests/test_calc.py"],
                            }
                        ],
                    }
                ),
                usage=TokenUsage(input_tokens=300, output_tokens=100),
            )
        if alias == "m-critic":
            if "Neutral Debate Arbiter" in sys_txt:
                arbiter_saw_tools.append(len(req.tools))
                # Verify verbatim repo slice was deterministically injected into Arbiter prompt!
                assert "def add(a: int, b: int)" in req.messages[1].content
                return LLMResponse(
                    content=json.dumps(
                        {
                            "summary": "Sustained Architect: async batch API is outside User Goal.",
                            "rulings": [
                                {
                                    "finding_id": "B1",
                                    "ruling": "sustain_architect",
                                    "rationale": "Scope creep beyond user goal.",
                                }
                            ],
                        }
                    ),
                    usage=TokenUsage(input_tokens=250, output_tokens=60),
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "approved": False,
                        "summary": "Missing async batch support",
                        "findings": [
                            {
                                "finding_id": "B1",
                                "severity": "Blocker",
                                "category": "goal_contradiction",
                                "node_id": "n_sub",
                                "location": "src/calc.py:1",
                                "claim": "Must also add async batch_subtract()",
                                "counterexample": "await batch_subtract([(1, 2)])",
                                "verified_evidence": "src/calc.py:1 only has sync functions",
                            }
                        ],
                    }
                ),
                usage=TokenUsage(input_tokens=300, output_tokens=90),
            )
        if alias == "m-coder":
            if not any(m.role == "tool" for m in req.messages):
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="overwrite_file",
                            arguments={
                                "path": "src/calc.py",
                                "content": "def add(a: int, b: int) -> int:\n    return a + b\n\n\ndef subtract(a: int, b: int) -> int:\n    return a - b\n",
                                "reason": "add subtract",
                            },
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"summary": "Added subtract"}))
        if alias == "m-tester":
            if not any(m.role == "tool" for m in req.messages):
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="run_shell",
                            arguments={"command": "pytest -q"},
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"passed": True, "summary": "All green"}))
        raise AssertionError(f"Unexpected alias: {alias}")

    router, tracker = _make_router(_handler)
    pipeline = ParallelDAGPipeline(
        workspace_root=repo,
        router=router,
        run_dir=tmp_path / "run",
        config=ParallelPipelineConfig(
            topology_mode="L2",
            enable_triage_llm=False,
            enable_critic_review=True,
            review_delivery=False,
        ),
    )
    res = pipeline.run("Add subtract(a, b) to src/calc.py")
    assert res.status == "completed"
    assert arbiter_saw_tools == [0]
    assert len(res.state.debate_history) == 2
    assert res.state.debate_history[1].rebutted_count == 1
    assert res.state.debate_history[1].arbiter_invoked is True
    assert res.state.debate_history[1].approved is True

    # Phase-level cost accounting check
    cost_sum = tracker.summary()
    assert cost_sum["by_phase_usd"]["planning"] > 0
    assert cost_sum["by_phase_usd"]["plan_debate"] > 0
    assert cost_sum["planning_cost_usd"] > 0


def test_l2_sustain_critic_grants_one_final_minimal_patch_while_l3_escalates(
    tmp_path: Path,
) -> None:
    """Choice 1A: L2 gives Architect one <=2-step minimal patch when Arbiter sustains Critic; L3 escalates."""
    for tier, expect_status in (("L2", "completed"), ("L3", "waiting_for_approval")):
        repo = tmp_path / f"repo_{tier}"
        _init_calc_repo(repo)
        rev_calls = [0]

        def _handler(alias: str, req: LLMRequest, *, _rc: list[int] = rev_calls) -> LLMResponse:
            sys_txt = req.messages[0].content
            user_txt = req.messages[1].content
            if alias == "m-arch":
                if "incremental, anti-capitulation" in sys_txt:
                    _rc[0] += 1
                    if _rc[0] == 1:
                        # Weak rebuttal first
                        return LLMResponse(
                            content=json.dumps(
                                {
                                    "dispositions": [
                                        {
                                            "finding_id": "B1",
                                            "disposition": "rebut",
                                            "rebuttal_reason": "false_positive",
                                            "rationale": "Probably fine",
                                        }
                                    ]
                                }
                            )
                        )
                    # Second revision (Choice 1A final minimal patch after Arbiter directive!)
                    assert "Neutral Arbiter Binding Ruling" in user_txt
                    return LLMResponse(
                        content=json.dumps(
                            {
                                "dispositions": [
                                    {
                                        "finding_id": "B1",
                                        "disposition": "accept_patch",
                                        "rationale": "Added zero-division invariant",
                                    }
                                ],
                                "upsert_nodes": [
                                    {
                                        "id": "n_div",
                                        "title": "Safe div v2",
                                        "description": "Implement div(a, b) raising ValueError on b==0",
                                        "target_files": ["src/calc.py"],
                                        "test_files": ["tests/test_calc.py"],
                                    }
                                ],
                            }
                        )
                    )
                return LLMResponse(
                    content=json.dumps(
                        {
                            "summary": "Implement div",
                            "nodes": [
                                {
                                    "id": "n_div",
                                    "title": "Div",
                                    "description": "Implement div(a, b)",
                                    "target_files": ["src/calc.py"],
                                    "test_files": ["tests/test_calc.py"],
                                }
                            ],
                        }
                    )
                )
            if alias == "m-critic":
                if "Neutral Debate Arbiter" in sys_txt:
                    return LLMResponse(
                        content=json.dumps(
                            {
                                "summary": "Critic counterexample b=0 is valid.",
                                "rulings": [
                                    {
                                        "finding_id": "B1",
                                        "ruling": "sustain_critic",
                                        "rationale": "div(1, 0) crashes without specified contract.",
                                    }
                                ],
                            }
                        )
                    )
                return LLMResponse(
                    content=json.dumps(
                        {
                            "approved": False,
                            "summary": "Zero divisor contract missing",
                            "findings": [
                                {
                                    "finding_id": "B1",
                                    "severity": "Blocker",
                                    "category": "public_api_breaking_change",
                                    "node_id": "n_div",
                                    "location": "src/calc.py:1",
                                    "claim": "div(a, 0) behavior unspecified",
                                    "counterexample": "div(1, 0)",
                                    "verified_evidence": "src/calc.py:1",
                                }
                            ],
                        }
                    )
                )
            if alias == "m-coder":
                return LLMResponse(content=json.dumps({"summary": "Done"}))
            if alias == "m-tester":
                return LLMResponse(content=json.dumps({"passed": True, "summary": "Green"}))
            raise AssertionError(alias)

        router, _ = _make_router(_handler)
        pipeline = ParallelDAGPipeline(
            workspace_root=repo,
            router=router,
            run_dir=tmp_path / f"run_{tier}",
            config=ParallelPipelineConfig(
                topology_mode=tier,  # type: ignore[arg-type]
                enable_triage_llm=False,
                enable_critic_review=True,
                review_delivery=False,
                gate=IntegrationGateConfig(preflight_environment=False),
            ),
        )
        res = pipeline.run("Add div(a, b) to src/calc.py")
        assert res.status == expect_status
        if tier == "L3":
            assert len(res.state.pending_disputes) == 1
            assert res.state.pending_disputes[0].arbiter_ruling == "sustain_critic"


def test_triage_deterministic_floor_prevents_llm_downgrading_security_tasks(tmp_path: Path) -> None:
    _init_calc_repo(tmp_path)

    def _optimistic_llm(_alias: str, _req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "tier": "L0",
                    "estimated_files": 1,
                    "parallelizable_parts": 1,
                    "sequential_reasoning": True,
                    "ambiguity": "low",
                    "rationale": "Looks tiny!",
                }
            )
        )

    router, _ = _make_router(_optimistic_llm)
    sec_assess = assess_task_difficulty(
        goal="在 src/calc.py 增加 HMAC 签名鉴权校验逻辑",
        workspace_root=tmp_path,
        router=router,
        mode="auto",
        enable_llm_triage=True,
    )
    assert sec_assess.deterministic_floor == "L3"
    assert sec_assess.tier == "L3"


@pytest.mark.parametrize(
    "term, high_risk",
    [
        ("author name", False),
        ("authorship", False),
        ("getAuthorName", False),
        ("contributor", False),
        ("authentication", True),
        ("unauthorized", True),
        ("auth_token", True),
        ("checkAuthToken", True),
        ("OAuth2", True),
        ("修复JWT校验", True),
        ("权限检查", True),
        ("race_condition", True),
        ("encryption", True),
        ("Dockerfile", True),
    ],
)
def test_risk_terms_match_identifiers_and_prose_consistently(
    tmp_path: Path, term: str, high_risk: bool
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/calc.py").touch()
    goal = f"Fix typo in src/calc.py {term}"
    assessment = assess_task_difficulty(goal=goal, workspace_root=tmp_path, enable_llm_triage=False)
    assert assessment.deterministic_floor == ("L3" if high_risk else "L0")
    plan = ArchitectPlan(
        summary="Change", nodes=[TaskNodeSpec(id="n", title="Fix", description=goal)]
    )
    assert annotate_plan_node_risk_metadata(plan).nodes[0].risk_tagged is high_risk


@pytest.mark.parametrize(
    "before, after",
    [
        ("def f(a=1): pass", ""),
        ("def f(a=1): pass", "def f(a=2): pass"),
        ("def f(*, a=1): pass", "def f(*, a): pass"),
        ("def f(): pass", "async def f(): pass"),
        ("class A:\n    def f(self): pass", "class A: pass"),
        ("class A:\n    def __init__(self): pass", "class A: pass"),
        ("@dataclass\nclass A:\n    x: int", "@dataclass\nclass A:\n    x: int\n    y: int"),
        ("@dc\nclass A:\n    x: int\n    y: int", "@dc\nclass A:\n    y: int\n    x: int"),
        (
            "@dataclasses.dataclass\nclass A:\n    x: int = 1",
            "@dataclasses.dataclass\nclass A:\n    x: int = 2",
        ),
        ("@overload\ndef f(x: int): ...\ndef f(x): pass", "def f(x): pass"),
        ("__all__ = ['calc']", "__all__ = []"),
        ("def f(a): pass", "def f("),
    ],
)
def test_l0_requires_tester_for_changed_or_unreadable_public_contract(before, after):
    assert has_public_signature_addition_or_change(
        before_sources={"src/calc.py": before}, after_sources={"src/calc.py": after}
    )


def test_l0_checks_removed_files_and_ignores_private_implementation_changes():
    before = {"calc.py": "def _helper(x): pass\ndef f(a=1): return _helper(a)"}
    assert has_public_signature_addition_or_change(before_sources=before, after_sources={})
    assert not has_public_signature_addition_or_change(
        before_sources=before, after_sources={"calc.py": "def f(a = 1): return a"}
    )


@pytest.mark.parametrize("flag", ["touches_public_api", "risk_tagged"])
def test_explicit_l0_does_not_skip_tester_on_flagged_nodes(tmp_path, monkeypatch, flag):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_calc.py").touch()
    node = TaskNode(
        id="n",
        title="Fix",
        description="Change",
        target_files=["src/calc.py"],
        test_files=["tests/test_calc.py"],
        **{flag: True},
    )
    router, _ = _make_router(lambda *_: pytest.fail("unexpected model call"))
    pipe = SerialPipeline(
        workspace_root=tmp_path, router=router, config=PipelineConfig(topology_mode="L0")
    )
    monkeypatch.setattr(pipe, "_run_git", lambda *_: pytest.fail("attempted fast track"))
    state = ProjectState(
        goal="g", workspace_root=str(tmp_path), active_tier="L0", topology_mode="L0"
    )
    assert pipe._maybe_fast_track_l0_gate(SimpleNamespace(state=state, node=node)) is None


def test_l0_skips_architect_and_tester_on_internal_bugfix_but_wakes_tester_on_new_api(
    tmp_path: Path,
) -> None:
    """Choice 2A: L0 internal fix runs 0 Architect + 0 Tester calls; adding a new public func wakes Tester."""
    # Case A: Pure internal fix (a - b -> a + b) with existing passing test
    repo_a = tmp_path / "repo_internal"
    _init_calc_repo(repo_a, with_test=True, broken_impl=True)
    called_roles_a: list[str] = []

    def _handler_a(alias: str, req: LLMRequest) -> LLMResponse:
        called_roles_a.append(alias)
        if alias == "m-coder":
            if not any(m.role == "tool" for m in req.messages):
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="fix1",
                            name="overwrite_file",
                            arguments={
                                "path": "src/calc.py",
                                "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                                "reason": "fix bug",
                            },
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"summary": "Fixed add sign bug"}))
        raise AssertionError(f"L0 internal fix should NOT call {alias}!")

    router_a, _ = _make_router(_handler_a)
    pipe_a = SerialPipeline(
        workspace_root=repo_a,
        router=router_a,
        run_dir=tmp_path / "run_a",
        config=PipelineConfig(topology_mode="auto", enable_triage_llm=False),
    )
    res_a = pipe_a.run("Fix bug in src/calc.py where add subtracts instead of adding")
    assert res_a.status == "completed"
    assert res_a.state.active_tier == "L0"
    assert set(called_roles_a) == {"m-coder"}
    node_a = res_a.state.nodes["node_l0_direct"]
    assert node_a.verification_evidence.get("l0_tester_skipped") is True

    # Case B: Public signature change check (`has_public_signature_addition_or_change`)
    assert not has_public_signature_addition_or_change(
        before_sources={"src/calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n"},
        after_sources={"src/calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n"},
    )
    assert has_public_signature_addition_or_change(
        before_sources={"src/calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n"},
        after_sources={
            "src/calc.py": (
                "def add(a: int, b: int) -> int:\n    return a + b\n\n"
                "def mul(a: int, b: int) -> int:\n    return a * b\n"
            )
        },
    )

    # A green add() smoke test alone cannot certify removal of another public function.
    repo_b = tmp_path / "repo_api"
    _init_calc_repo(repo_b, with_test=True, broken_impl=True)
    with (repo_b / "src/calc.py").open("a", encoding="utf-8") as f:
        f.write("\n\ndef subtract(a: int, b: int) -> int:\n    return a - b\n")
    subprocess.run(["git", "commit", "-am", "existing API"], cwd=repo_b, check=True)
    tester_calls = []

    def _handler_b(alias: str, req: LLMRequest) -> LLMResponse:
        if alias == "m-tester":
            tester_calls.append(alias)
            return LLMResponse(content=json.dumps({"passed": True, "summary": "Checked add"}))
        return _handler_a(alias, req)

    router_b, _ = _make_router(_handler_b)
    pipe_b = SerialPipeline(
        workspace_root=repo_b, router=router_b, run_dir=tmp_path / "run_b", config=pipe_a.config
    )
    res_b = pipe_b.run("Fix bug in src/calc.py where add subtracts instead of adding")
    assert res_b.state.active_tier == "L0"
    assert tester_calls
    assert not res_b.state.nodes["node_l0_direct"].verification_evidence.get("l0_tester_skipped")


def test_dynamic_topology_escalation_on_out_of_scope_edit(tmp_path: Path) -> None:
    """When Coder attempts an out-of-scope source file edit, active_tier escalates monotonically."""
    repo = tmp_path / "repo_esc"
    _init_calc_repo(repo)
    (repo / "src" / "other.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add other"], cwd=repo, check=True, capture_output=True)

    coder_step = [0]

    def _handler(alias: str, _req: LLMRequest) -> LLMResponse:
        if alias == "m-coder":
            coder_step[0] += 1
            if coder_step[0] == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="bad1",
                            name="overwrite_file",
                            arguments={
                                "path": "src/other.py",
                                "content": "X = 2\n",
                                "reason": "touch other",
                            },
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"summary": "Done"}))
        if alias == "m-tester":
            return LLMResponse(content=json.dumps({"passed": True, "summary": "Verified under L1"}))
        raise AssertionError(alias)

    router, _ = _make_router(_handler)
    pipe = SerialPipeline(
        workspace_root=repo,
        router=router,
        run_dir=tmp_path / "run_esc",
        config=PipelineConfig(topology_mode="L0", enable_triage_llm=False),
    )
    res = pipe.run("Fix bug in src/calc.py")
    assert res.status == "completed"
    # Escalated from L0 -> L1 on out_of_scope_file_touch!
    assert res.state.active_tier == "L1"
    assert len(res.state.topology_escalations) == 1
    assert res.state.topology_escalations[0].from_tier == "L0"
    assert res.state.topology_escalations[0].to_tier == "L1"
    ev_types = [e.event_type for e in EventBus.read_events(res.events_path)]
    assert "TOPOLOGY_SELECTED" in ev_types
    assert "TOPOLOGY_ESCALATED" in ev_types


def test_dashboard_start_request_accepts_topology_mode_and_reports_planning_cost() -> None:
    from agentic_swe.dashboard.server import StartRunRequest

    req = StartRunRequest(goal="Fix calc", workspace_root=".")
    assert req.topology_mode == "auto"

    req_l3 = StartRunRequest(goal="Audit signer", workspace_root=".", topology_mode="L3")
    assert req_l3.topology_mode == "L3"
