"""Regression tests for Harness hardening, Gemini protocol fixes, and Windows console suppression."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentic_swe.agents.base_agent import BaseAgent
from agentic_swe.config import AppConfig, ModelConfig, ModelPricing, ModelsRegistry, RoleRouteConfig
from agentic_swe.core.billing import BillingService
from agentic_swe.core.cli_workers import (
    CLISubscriptionManager,
    RawCLIRunOutcome,
    classify_cli_failure,
    parse_cli_output,
)
from agentic_swe.core.cost_tracker import (
    BudgetExceededError,
    BudgetWarningContext,
    CostTracker,
    TokenUsage,
)
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.global_settings import GlobalSettingsStore
from agentic_swe.core.llm_router import (
    BaseLLMAdapter,
    GeminiAdapter,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    NonRetryableLLMError,
    ToolCall,
    _sanitize_gemini_schema,
)
from agentic_swe.core.state import ProjectState
from agentic_swe.core.steering import BudgetDecision, SteeringController, SteeringSignal
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateConfig
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy, get_tool_definitions_for_policy
from agentic_swe.tools.scrubber import resolve_console_python, win_subprocess_kwargs


def _collect_keys_recursive(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_keys_recursive(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_keys_recursive(item))
    return keys


def test_win_subprocess_kwargs_sets_create_no_window() -> None:
    kw = win_subprocess_kwargs()
    if os.name == "nt":
        no_win = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        assert kw["creationflags"] & no_win
        merged = win_subprocess_kwargs(subprocess.CREATE_NEW_PROCESS_GROUP)
        assert merged["creationflags"] & no_win
        assert merged["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert kw == {}


def test_gemini_schema_sanitizer_cleans_all_role_tools() -> None:
    forbidden = {
        "exclusiveMinimum",
        "exclusiveMaximum",
        "anyOf",
        "oneOf",
        "$defs",
        "definitions",
        "$ref",
        "default",
        "title",
        "additionalProperties",
    }
    for role in ("architect", "critic", "coder", "tester", "librarian"):
        policy = ExecutorPolicy.for_role(role)  # type: ignore[arg-type]
        tools = get_tool_definitions_for_policy(policy)
        for tool in tools:
            cleaned = _sanitize_gemini_schema(tool.parameters)
            present_keys = _collect_keys_recursive(cleaned)
            assert not (present_keys & forbidden), (
                f"Role '{role}' tool '{tool.name}' still contains unsupported keys: "
                f"{present_keys & forbidden}"
            )
            assert cleaned.get("type") == "object"

    # Specifically verify run_shell.timeout_sec (gt=0.0, float | None)
    tester_tools = {
        t.name: _sanitize_gemini_schema(t.parameters)
        for t in get_tool_definitions_for_policy(ExecutorPolicy.for_role("tester"))
    }
    timeout_prop = tester_tools["run_shell"]["properties"]["timeout_sec"]
    assert timeout_prop["type"] == "number"
    assert timeout_prop["nullable"] is True
    assert "> 0.0" in timeout_prop["description"]


def test_gemini_adapter_roundtrips_thought_signature_and_synthetic_fallback() -> None:
    captured_payloads: list[dict[str, Any]] = []
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": "thinking...", "thought": True},
                                    {
                                        "functionCall": {
                                            "name": "list_dir",
                                            "args": {"path": "."},
                                        },
                                        "thoughtSignature": "opaque_sig_gemini4_abc123",
                                    },
                                ],
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 50,
                        "candidatesTokenCount": 20,
                        "thoughtsTokenCount": 10,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "done"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 12},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = GeminiAdapter(client=client)
    model = ModelConfig(
        alias="gemini-4-neon",
        provider="gemini",
        model_id="gemini-4-neon",
        api_key_env="TEST_GEMINI_KEY",
    )
    os.environ["TEST_GEMINI_KEY"] = "AIzaTestKey1234567890"
    try:
        tester_tools = get_tool_definitions_for_policy(ExecutorPolicy.for_role("tester"))
        resp1 = adapter.complete(
            model,
            LLMRequest(
                messages=[LLMMessage(role="user", content="inspect repo")],
                tools=tester_tools,
            ),
            timeout_sec=10.0,
        )
        assert len(resp1.tool_calls) == 1
        assert resp1.tool_calls[0].thought_signature == "opaque_sig_gemini4_abc123"

        # Turn 2: replay Gemini's signed tool call + an unsigned cross-provider tool call
        unsigned_tc = ToolCall(name="read_file", arguments={"path": "README.md"})
        resp2 = adapter.complete(
            model,
            LLMRequest(
                messages=[
                    LLMMessage(role="user", content="inspect repo"),
                    LLMMessage(role="assistant", tool_calls=resp1.tool_calls),
                    LLMMessage(role="tool", tool_name="list_dir", content="src/"),
                    LLMMessage(role="assistant", tool_calls=[unsigned_tc]),
                    LLMMessage(role="tool", tool_name="read_file", content="# hi"),
                ],
                tools=tester_tools,
            ),
            timeout_sec=10.0,
        )
        assert resp2.content == "done"

        turn2_contents = captured_payloads[1]["contents"]
        model_turns = [c for c in turn2_contents if c["role"] == "model"]
        assert model_turns[0]["parts"][0]["thoughtSignature"] == "opaque_sig_gemini4_abc123"
        assert model_turns[1]["parts"][0]["thoughtSignature"] == "skip_thought_signature_validator"
    finally:
        os.environ.pop("TEST_GEMINI_KEY", None)
        client.close()


def test_router_model_override_preserves_role_fallback_chain() -> None:
    registry = ModelsRegistry(
        models={
            "gemini-3-flash": ModelConfig(
                alias="gemini-3-flash",
                provider="gemini",
                model_id="gemini-3-flash-preview",
                api_key_env="GEMINI_API_KEY",
            ),
            "gpt-5.4-mini": ModelConfig(
                alias="gpt-5.4-mini",
                provider="openai",
                model_id="gpt-5.4-mini",
                api_key_env="OPENAI_API_KEY",
            ),
        },
        roles={
            "tester": RoleRouteConfig(
                primary="gemini-3-flash",
                fallbacks=["gpt-5.4-mini"],
                temperature=0.05,
            )
        },
    )

    attempted: list[str] = []

    class _FailGemini(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            attempted.append(model.alias)
            raise NonRetryableLLMError("[gemini] HTTP 400: simulated error", status_code=400)

    class _OkOpenAI(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            attempted.append(model.alias)
            assert request.temperature == 0.05
            return LLMResponse(content="fallback_ok")

    router = LLMRouter(
        registry=registry,
        adapters={"gemini": _FailGemini(), "openai": _OkOpenAI()},
    )
    resp = router.complete_for_role(
        "tester",
        LLMRequest(messages=[LLMMessage(role="user", content="run tests")]),
        model_override="gemini-3-flash",
    )
    assert resp.content == "fallback_ok"
    assert attempted == ["gemini-3-flash", "gpt-5.4-mini"]


def test_base_agent_handles_llm_error_self_exit_and_post_llm_abort(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))

    registry = ModelsRegistry(
        models={
            "m1": ModelConfig(
                alias="m1", provider="openai", model_id="m1", api_key_env="OPENAI_API_KEY"
            )
        },
        roles={"coder": RoleRouteConfig(primary="m1")},
    )

    # 1. LLMRouterError is caught and returned cleanly as status="llm_error"
    class _BrokenAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            raise NonRetryableLLMError("all models failed", status_code=400)

    router_err = LLMRouter(registry=registry, adapters={"openai": _BrokenAdapter()})
    res_err = BaseAgent(role="coder", system_prompt="sys", router=router_err, executor=ex).run(
        "do task"
    )
    assert res_err.status == "llm_error"
    assert "all models failed" in (res_err.error or "")

    # 2. Repeated identical failing tool calls trigger self_exited before max_steps
    class _LoopingToolAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            return LLMResponse(
                tool_calls=[ToolCall(name="read_file", arguments={"path": "nonexistent.py"})]
            )

    router_loop = LLMRouter(registry=registry, adapters={"openai": _LoopingToolAdapter()})
    res_loop = BaseAgent(
        role="coder", system_prompt="sys", router=router_loop, executor=ex, max_steps=12
    ).run("do task")
    assert res_loop.status == "self_exited"
    assert res_loop.steps == 3

    # 3. Steering abort arriving during LLM call stops BEFORE tool execution
    poll_count = 0

    def _abort_after_llm(_step: int) -> SteeringSignal | None:
        nonlocal poll_count
        poll_count += 1
        if poll_count >= 2:
            return SteeringSignal(action="abort", hint="User clicked stop during LLM wait")
        return None

    res_abort = BaseAgent(
        role="coder", system_prompt="sys", router=router_loop, executor=ex, max_steps=5
    ).run("do task", steering_callback=_abort_after_llm)
    assert res_abort.status == "aborted"
    assert res_abort.tool_calls_count == 0


def test_pipeline_rolls_back_wip_commit_when_tester_hits_llm_error(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "app.py").write_text(
        "def greet() -> str:\n    return 'old'\n", encoding="utf-8"
    )

    registry = ModelsRegistry(
        models={
            "mock-arch": ModelConfig(
                alias="mock-arch", provider="openai", model_id="mock-arch", api_key_env="K"
            ),
            "mock-coder": ModelConfig(
                alias="mock-coder", provider="openai", model_id="mock-coder", api_key_env="K"
            ),
            "mock-tester": ModelConfig(
                alias="mock-tester", provider="gemini", model_id="mock-tester", api_key_env="K"
            ),
        },
        roles={
            "architect": RoleRouteConfig(primary="mock-arch"),
            "coder": RoleRouteConfig(primary="mock-coder"),
            "tester": RoleRouteConfig(primary="mock-tester"),
        },
    )

    coder_step = 0

    class _OpenAIMock(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            nonlocal coder_step
            if model.alias == "mock-arch":
                plan = {
                    "summary": "Update greet()",
                    "nodes": [
                        {
                            "id": "n1",
                            "title": "Update greet",
                            "description": "Change return value",
                            "depends_on": [],
                            "target_files": ["src/app.py"],
                            "test_files": ["tests/test_app.py"],
                            "acceptance_criteria": ["greet returns new"],
                            "context_refs": {
                                "file_slices": [
                                    {"path": "src/app.py", "start_line": 1, "end_line": 10}
                                ]
                            },
                        }
                    ],
                }
                return LLMResponse(content=json.dumps(plan))

            coder_step += 1
            if coder_step == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            name="search_and_replace",
                            arguments={
                                "path": "src/app.py",
                                "old_text": "return 'old'",
                                "new_text": "return 'new'",
                            },
                        )
                    ]
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "summary": "Updated greet()",
                        "modified_files": ["src/app.py"],
                    }
                )
            )

    class _FailingTesterGemini(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            raise NonRetryableLLMError("[gemini] HTTP 400: simulated schema crash", status_code=400)

    router = LLMRouter(
        registry=registry,
        cost_tracker=CostTracker(run_id="r_crash", budget_usd=5.0),
        adapters={"openai": _OpenAIMock(), "gemini": _FailingTesterGemini()},
    )
    run_dir = tmp_path / "run_artifacts"
    pipeline = SerialPipeline(
        workspace_root=repo,
        router=router,
        config=PipelineConfig(max_fix_rounds=2),
        run_dir=run_dir,
    )

    result = pipeline.run("Update greet to return new", run_id="r_crash")
    assert result.status == "escalated"

    # Verify the dirty [wip] commit was ATOMICALLY rolled back back to baseline!
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
        **win_subprocess_kwargs(),
    ).stdout.strip()
    assert head_sha == result.state.baseline_commit_sha
    assert "return 'old'" in (repo / "src" / "app.py").read_text(encoding="utf-8")

    # Verify persisted state.json is cleanly escalated (not stranded in "running")
    saved_state = ProjectState.load(run_dir / "state.json")
    assert saved_state.status == "escalated"
    assert saved_state.nodes["n1"].status == "failed"

    events = EventBus.read_events(run_dir / "events.jsonl")
    ev_types = [e.event_type for e in events]
    assert "CODER_FINISHED" in ev_types
    assert "TESTER_STARTED" in ev_types
    assert "ROLLBACK_EXECUTED" in ev_types
    assert "PIPELINE_ESCALATED" in ev_types


def test_cockpit_runs_reset_endpoint_clears_stuck_state(tmp_path: Path) -> None:
    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=tmp_path, models_yaml=models_yaml)
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=runtime)

    # Simulate an escalated crashed run sitting in memory
    runtime._active_run_id = "run_dead1234"
    runtime._last_error = "Simulated crash"

    before = app.handle("GET", "/api/cockpit/status").json()
    assert before["active_run_id"] == "run_dead1234"
    assert before["last_error"] == "Simulated crash"

    reset_resp = app.handle(
        "POST",
        "/api/runs/reset",
        json.dumps({"reason": "manual reset"}).encode("utf-8"),
    )
    assert reset_resp.status == 200
    payload = reset_resp.json()
    assert payload["ok"] is True
    assert payload["running"] is False

    after = app.handle("GET", "/api/cockpit/status").json()
    assert after["active_run_id"] is None
    assert after["last_error"] is None
    assert after["running"] is False


def test_resolve_console_python_and_win_startupinfo(tmp_path: Path) -> None:
    kw = win_subprocess_kwargs()
    if os.name == "nt":
        assert "startupinfo" in kw
        assert kw["startupinfo"].wShowWindow == 0
        py_exe = tmp_path / "python.exe"
        pyw_exe = tmp_path / "pythonw.exe"
        py_exe.write_bytes(b"")
        pyw_exe.write_bytes(b"")
        assert Path(resolve_console_python(str(pyw_exe))) == py_exe
        assert Path(resolve_console_python(str(py_exe))) == py_exe
    else:
        assert kw == {}


def test_router_propagates_role_max_tokens_and_honors_override() -> None:
    registry = ModelsRegistry(
        models={
            "m1": ModelConfig(
                alias="m1", provider="openai", model_id="m1", api_key_env="OPENAI_API_KEY"
            )
        },
        roles={"architect": RoleRouteConfig(primary="m1", max_tokens=16384)},
    )
    seen_max: list[int] = []

    class _CapAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            seen_max.append(request.max_tokens)
            return LLMResponse(content="ok")

    router = LLMRouter(registry=registry, adapters={"openai": _CapAdapter()})
    router.complete_for_role(
        "architect", LLMRequest(messages=[LLMMessage(role="user", content="plan")])
    )
    router.complete_for_role(
        "architect",
        LLMRequest(messages=[LLMMessage(role="user", content="plan")], max_tokens=32768),
    )
    assert seen_max == [16384, 32768]


def test_base_agent_truncation_boost_compaction_and_finalization_nudge(tmp_path: Path) -> None:
    from pydantic import BaseModel as _BaseModel

    class _MiniPlan(_BaseModel):
        summary: str

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "sample.py").write_text(
        'RE = r"\\[full_log:\\s*([^\\]]+)\\]"\n' + ("# pad line\n" * 60),
        encoding="utf-8",
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("architect"))
    registry = ModelsRegistry(
        models={
            "m1": ModelConfig(
                alias="m1", provider="gemini", model_id="m1", api_key_env="GEMINI_API_KEY"
            )
        },
        roles={"architect": RoleRouteConfig(primary="m1", max_tokens=16384)},
    )

    # 1. Truncated JSON triggers max_tokens boost + explicit truncation retry hint
    seen_reqs: list[LLMRequest] = []
    responses = [
        LLMResponse(content='{"summary": "cut off mid', stop_reason="MAX_TOKENS"),
        LLMResponse(content='{"summary": "complete"}', stop_reason="STOP"),
    ]

    class _SeqAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            seen_reqs.append(request.model_copy(deep=True))
            return responses.pop(0)

    steps_seen: list[dict[str, Any]] = []
    router = LLMRouter(registry=registry, adapters={"gemini": _SeqAdapter()})
    res = BaseAgent(role="architect", system_prompt="sys", router=router, executor=ex).run(
        "plan", output_model=_MiniPlan, step_callback=steps_seen.append
    )
    assert res.status == "completed"
    assert seen_reqs[0].max_tokens == 16384
    assert seen_reqs[1].max_tokens == 32768
    assert "[OUTPUT TRUNCATED" in seen_reqs[1].messages[-1].content
    assert len(steps_seen) == 2

    # 2. Compaction ignores literal regex inside source code and preserves header
    agent = BaseAgent(
        role="architect",
        system_prompt="sys",
        router=router,
        executor=ex,
        keep_recent_tool_messages=1,
        compact_trigger_chars=100,
        compact_char_threshold=100,
    )
    tail = [
        LLMMessage(
            role="tool",
            tool_name="read_file",
            content=(
                "[read_file] OK\nFile: src/sample.py (lines 1-50 of 50)\n"
                'code = re.search(r"\\[full_log:\\s*([^\\]]+)\\]", text)\n' + ("x" * 200)
            ),
        ),
        LLMMessage(role="tool", tool_name="list_dir", content="src/"),
    ]
    compacted, count = agent._compact_dynamic_tail(tail)
    assert count == 1
    assert "full_log=N/A" in compacted[0].content
    assert "File: src/sample.py" in compacted[0].content

    # 3. Finalization nudge disables tools on the last step so agent delivers JSON instead of max_steps
    nudge_reqs: list[LLMRequest] = []
    nudge_resps = [
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={})]),
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={})]),
        LLMResponse(content='{"summary": "finalized on step 3"}'),
    ]

    class _NudgeAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            nudge_reqs.append(request.model_copy(deep=True))
            return nudge_resps.pop(0)

    router_n = LLMRouter(registry=registry, adapters={"gemini": _NudgeAdapter()})
    res_n = BaseAgent(
        role="architect", system_prompt="sys", router=router_n, executor=ex, max_steps=3
    ).run("plan", output_model=_MiniPlan)
    assert res_n.status == "completed"
    assert nudge_reqs[2].tool_choice == "none" and nudge_reqs[2].tools == nudge_reqs[0].tools
    assert "[FINAL STEP BUDGET REACHED" in nudge_reqs[2].messages[-1].content


def test_read_only_audit_mode_and_cockpit_agent_traces(tmp_path: Path) -> None:
    repo = tmp_path / "audit_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")

    registry = ModelsRegistry(
        models={
            "arch": ModelConfig(alias="arch", provider="gemini", model_id="arch", api_key_env="K")
        },
        roles={"architect": RoleRouteConfig(primary="arch", max_tokens=16384)},
    )

    class _AuditAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            return LLMResponse(
                content="### 自检结论\n1. 架构清晰\n2. 建议增强测试覆盖",
                reasoning="Checked src/main.py layout and formulated audit report.",
            )

    router = LLMRouter(registry=registry, adapters={"gemini": _AuditAdapter()})
    run_dir = tmp_path / "audit_run"
    bus = EventBus(run_id="r_audit", events_path=run_dir / "events.jsonl")

    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=tmp_path, models_yaml=models_yaml)
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    bus.subscribe(runtime._on_event)

    pipe = SerialPipeline(
        workspace_root=repo,
        router=router,
        config=PipelineConfig(read_only_audit=True),
        run_dir=run_dir,
        event_bus=bus,
    )
    res = pipe.run("Self audit", run_id="r_audit")
    assert res.status == "completed"
    assert "自检结论" in res.state.plan_summary

    traces = runtime.cockpit_status()["agent_traces"]
    assert "architect" in traces
    assert "只读分析" in traces["architect"]["allocation_text"]
    assert "Checked src/main.py" in traces["architect"]["reasoning"]
    assert "自检结论" in traces["architect"]["output_summary"]

    # Verify IntegrationGate default timeout is raised to 180s
    assert IntegrationGateConfig().timeout_sec == 180.0
    gate = IntegrationGate(repo, config=IntegrationGateConfig(require_tests=False))
    assert gate.verify().passed is True

    # Verify Edit mode banner, Agent Inspector modal, and rich formatting hooks exist in index.html
    html = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "agentic_swe"
        / "dashboard"
        / "static"
        / "index.html"
    ).read_text(encoding="utf-8")
    for token in (
        'id="toggleEditModeBtn"',
        'id="studioEditBanner"',
        "🚧 编辑中",
        'id="agentInspectorModal"',
        "formatChatRichText",
        'id="optReadOnly"',
    ):
        assert token in html


def test_vip_cli_default_window_limit_is_20(tmp_path: Path) -> None:
    mgr = CLISubscriptionManager(
        storage_path=tmp_path / "cli_usage_20.json",
        binary_resolver_fn=lambda sid, _ov: f"/fake/{sid}",
    )
    snap = mgr.build_status_snapshot()
    limits = {s["seat_id"]: s["window_limit"] for s in snap["seats"]}
    assert limits == {
        "cli_antigravity": 20,
        "cli_codex": 20,
        "cli_claude": 20,
    }


def test_proactive_budget_warning_approval_decline_and_concurrency() -> None:
    model = ModelConfig(
        alias="m_exp",
        provider="openai",
        model_id="m_exp",
        api_key_env="OPENAI_API_KEY",
        pricing_per_1m=ModelPricing(input=1000.0, output=1000.0),  # $0.001 / token
    )
    seen_ctxs: list[BudgetWarningContext] = []

    def _approve_add_two(ctx: BudgetWarningContext) -> float | None:
        seen_ctxs.append(ctx)
        return 2.0

    tracker = CostTracker(
        run_id="r_budget_gate",
        budget_usd=1.0,
        budget_warn_ratio=0.85,
        budget_approval_callback=_approve_add_two,
    )

    # Spend $0.50 (50% < 85%) -> no warning yet
    tracker.record(
        role="architect",
        model=model,
        usage=TokenUsage(input_tokens=500),
        latency_ms=10,
    )
    assert len(seen_ctxs) == 0
    assert tracker.budget_usd == 1.0

    # Spend +$0.40 -> total $0.90 (90% >= 85%) -> triggers warning once, raises budget to $3.00!
    tracker.record(
        role="coder",
        model=model,
        usage=TokenUsage(input_tokens=400),
        latency_ms=10,
    )
    assert len(seen_ctxs) == 1
    assert seen_ctxs[0].pct_used >= 85.0
    assert seen_ctxs[0].exceeded is False
    assert "coder" in seen_ctxs[0].by_role_usd
    assert tracker.budget_usd == 3.0

    # Spend +$0.50 -> total $1.40 (46.7% of new $3.00 cap) -> no duplicate warning
    tracker.record(
        role="tester",
        model=model,
        usage=TokenUsage(input_tokens=500),
        latency_ms=10,
    )
    assert len(seen_ctxs) == 1

    # Concurrent threads hitting warning threshold simultaneously -> only ONE dialog callback fires!
    concurrent_calls = 0
    gate_started = threading.Event()
    gate_release = threading.Event()

    def _slow_approve(ctx: BudgetWarningContext) -> float | None:
        nonlocal concurrent_calls
        concurrent_calls += 1
        gate_started.set()
        gate_release.wait(timeout=2.0)
        return 2.0

    c_tracker = CostTracker(
        run_id="r_conc",
        budget_usd=1.0,
        budget_warn_ratio=0.85,
        budget_approval_callback=_slow_approve,
    )
    c_tracker.record(
        role="coder",
        model=model,
        usage=TokenUsage(input_tokens=860),
        latency_ms=10,
        enforce_budget=False,
    )
    t1 = threading.Thread(target=c_tracker.check_budget)
    t2 = threading.Thread(target=c_tracker.check_budget)
    t1.start()
    assert gate_started.wait(timeout=2.0)
    t2.start()
    time.sleep(0.05)
    gate_release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert concurrent_calls == 1
    assert c_tracker.budget_usd == 3.0

    # Declining at >= 85% immediately stops cleanly with BudgetExceededError
    d_tracker = CostTracker(
        run_id="r_decline",
        budget_usd=1.0,
        budget_warn_ratio=0.85,
        budget_approval_callback=lambda _ctx: None,
    )
    with pytest.raises(BudgetExceededError):
        d_tracker.record(
            role="architect",
            model=model,
            usage=TokenUsage(input_tokens=900),
            latency_ms=10,
        )


def test_steering_budget_wait_pause_resume_and_abort() -> None:
    ctrl = SteeringController()
    holder: dict[str, BudgetDecision] = {}

    def _waiter() -> None:
        holder["dec"] = ctrl.wait_for_budget_decision(
            {"spent_usd": 1.8, "budget_usd": 2.0, "stage_summary": "核心开发阶段"},
            timeout_sec=5.0,
        )

    th = threading.Thread(target=_waiter, daemon=True)
    th.start()
    deadline = time.time() + 2.0
    while not ctrl.has_pending_budget_request() and time.time() < deadline:
        time.sleep(0.02)

    snap = ctrl.status_snapshot()
    assert snap["waiting_budget_approval"] is True
    assert snap["paused"] is True
    assert snap["pending_budget_request"]["stage_summary"] == "核心开发阶段"

    assert ctrl.submit_budget_decision(BudgetDecision(approved=True, add_usd=3.0)) is True
    th.join(timeout=2.0)
    assert holder["dec"].approved is True
    assert holder["dec"].add_usd == 3.0
    assert ctrl.status_snapshot()["paused"] is False
    assert ctrl.status_snapshot()["waiting_budget_approval"] is False

    # Abort while waiting cleanly unblocks as declined
    holder2: dict[str, BudgetDecision] = {}

    def _waiter2() -> None:
        holder2["dec"] = ctrl.wait_for_budget_decision({"spent_usd": 1.9, "budget_usd": 2.0})

    th2 = threading.Thread(target=_waiter2, daemon=True)
    th2.start()
    while not ctrl.has_pending_budget_request():
        time.sleep(0.02)
    ctrl.abort("operator cancelled")
    th2.join(timeout=2.0)
    assert holder2["dec"].approved is False


def test_cockpit_budget_apis_mid_run_pause_dialog_and_ui_tokens(tmp_path: Path) -> None:
    repo = tmp_path / "budget_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=tmp_path, models_yaml=models_yaml)
    # Give architect a deterministic expensive unit price so 1st step hits >= 85% of $1.00
    arch_alias = cfg.registry.roles["architect"].primary
    cfg.registry.models[arch_alias].pricing_per_1m = ModelPricing(input=1000.0, output=1000.0)

    dialog_requests: list[dict[str, Any]] = []

    def _mock_win_dialog(
        req_info: dict[str, Any], should_close_fn: Any = None
    ) -> tuple[bool, float] | None:
        dialog_requests.append(dict(req_info))
        # Simulate user clicking "Allow +$2.50 & Continue" on the Windows popup!
        return (True, 2.5)

    class _TwoStepAuditAdapter(BaseLLMAdapter):
        def __init__(self) -> None:
            self.calls = 0

        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                # 900 tokens * $0.001 = $0.90 -> 90% of $1.00 triggers proactive pause + popup!
                return LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="list_dir", arguments={})],
                    usage=TokenUsage(input_tokens=900, output_tokens=0),
                )
            # 2nd step spends $0.50 -> total $1.40 (would have exceeded $1.00 without the +$2.50 boost!)
            return LLMResponse(
                content="### 预算追加后的完整只读报告\n运行成功完成。",
                usage=TokenUsage(input_tokens=500, output_tokens=0),
            )

    adapter = _TwoStepAuditAdapter()

    def _router_factory(app_cfg: AppConfig, tracker: CostTracker) -> LLMRouter:
        return LLMRouter(
            registry=app_cfg.registry,
            cost_tracker=tracker,
            adapters={
                "anthropic": adapter,
                "openai": adapter,
                "gemini": adapter,
                "openai_compatible": adapter,
            },
        )

    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=billing,
        router_factory=_router_factory,
        budget_dialog_fn=_mock_win_dialog,
    )
    app = DashboardApp(billing, runtime=runtime)

    # 1. Pre-run manual budget update via POST /api/runs/budget
    upd = app.handle(
        "POST",
        "/api/runs/budget",
        json.dumps({"budget_usd": 4.5}).encode("utf-8"),
    )
    assert upd.status == 200
    assert upd.json()["budget_usd"] == 4.5
    assert (
        app.handle("GET", "/api/cockpit/status").json()["live_budget"]["default_budget_usd"] == 4.5
    )

    # 2. Launch run with explicit $1.00 max budget -> hits 90% -> Windows dialog approves +$2.50 -> succeeds!
    start_resp = app.handle(
        "POST",
        "/api/runs/start",
        json.dumps(
            {
                "goal": "Read-only audit with proactive budget warning",
                "workspace_root": str(repo),
                "budget_usd": 1.0,
                "read_only_audit": True,
                "enable_critic": False,
            }
        ).encode("utf-8"),
    )
    assert start_resp.status == 200

    deadline = time.time() + 10.0
    while runtime.cockpit_status()["running"] and time.time() < deadline:
        time.sleep(0.05)

    final_status = runtime.cockpit_status()
    assert final_status["running"] is False
    assert final_status["state"]["status"] == "completed"
    assert final_status["live_budget"]["budget_usd"] == 3.5
    assert final_status["live_budget"]["spent_usd"] >= 1.39
    assert len(dialog_requests) == 1
    assert "阶段" in dialog_requests[0]["stage_summary"]

    ev_types = [e["event_type"] for e in runtime.recent_events(limit=100)]
    assert "BUDGET_WARNING" in ev_types
    assert "BUDGET_INCREASED" in ev_types

    # 3. Verify UI contains pre-run budget input, live pill, approval handler & VIP default 20
    html = app.handle("GET", "/").text
    for token in (
        'id="optBudgetUsd"',
        'id="liveBudgetPill"',
        "/api/runs/budget",
        "/api/approvals/budget",
        "decideBudget",
        "BUDGET_WARNING",
        "BUDGET_INCREASED",
        "0 / 20",
    ):
        assert token in html


def test_base_agent_final_step_schema_repair_and_unstructured_nudge(tmp_path: Path) -> None:
    from pydantic import BaseModel as _BaseModel

    class _StrictPlan(_BaseModel):
        summary: str
        node_count: int

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("architect"))
    registry = ModelsRegistry(
        models={
            "m1": ModelConfig(
                alias="m1", provider="gemini", model_id="m1", api_key_env="GEMINI_API_KEY"
            )
        },
        roles={"architect": RoleRouteConfig(primary="m1", max_tokens=16384)},
    )

    # 1. Step 3/3 emits schema-invalid JSON -> BaseAgent MUST allow tool-free repair step 4 instead of max_steps_exceeded!
    seen_reqs: list[LLMRequest] = []
    resps = [
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={})]),
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={})]),
        LLMResponse(content='{"summary": "missing node_count"}'),
        LLMResponse(content='{"summary": "fixed on repair step", "node_count": 2}'),
    ]

    class _RepairAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            seen_reqs.append(request.model_copy(deep=True))
            return resps.pop(0)

    router = LLMRouter(registry=registry, adapters={"gemini": _RepairAdapter()})
    res = BaseAgent(
        role="architect", system_prompt="sys", router=router, executor=ex, max_steps=3
    ).run("plan", output_model=_StrictPlan, max_validation_retries=2)
    assert res.status == "completed", res.error
    assert res.parsed is not None and res.parsed.node_count == 2
    assert len(seen_reqs) == 4
    assert seen_reqs[2].tool_choice == "none" and seen_reqs[2].tools == seen_reqs[0].tools
    assert seen_reqs[3].tool_choice == "none" and seen_reqs[3].tools == seen_reqs[0].tools
    assert "[SCHEMA VALIDATION ERROR]" in seen_reqs[3].messages[-1].content

    # 2. Exhausted repair retries at max_steps surfaces real validation_failed (never swallows under max_steps_exceeded)
    bad_resps = [
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={})]),
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={})]),
        LLMResponse(content='{"summary": "bad1"}'),
        LLMResponse(content='{"summary": "bad2"}'),
    ]

    class _AlwaysBadAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            return bad_resps.pop(0)

    res_bad = BaseAgent(
        role="architect",
        system_prompt="sys",
        router=LLMRouter(registry=registry, adapters={"gemini": _AlwaysBadAdapter()}),
        executor=ex,
        max_steps=3,
    ).run("plan", output_model=_StrictPlan, max_validation_retries=1)
    assert res_bad.status == "validation_failed"
    assert "node_count" in (res_bad.error or "")

    # 3. Unstructured audit (output_model=None) also gets tool-free finalization nudge on last step!
    audit_reqs: list[LLMRequest] = []
    audit_resps = [
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={})]),
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={})]),
        LLMResponse(content="### 最终只读自检报告\n完成。"),
    ]

    class _AuditNudgeAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            audit_reqs.append(request.model_copy(deep=True))
            return audit_resps.pop(0)

    res_audit = BaseAgent(
        role="architect",
        system_prompt="sys",
        router=LLMRouter(registry=registry, adapters={"gemini": _AuditNudgeAdapter()}),
        executor=ex,
        max_steps=3,
    ).run("audit", output_model=None)
    assert res_audit.status == "completed"
    assert audit_reqs[2].tool_choice == "none" and audit_reqs[2].tools == audit_reqs[0].tools
    assert "[FINAL STEP BUDGET REACHED" in audit_reqs[2].messages[-1].content


def test_dual_perspective_read_only_audit_with_critic_and_swap_api(tmp_path: Path) -> None:
    repo = tmp_path / "dual_audit_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "core.py").write_text("VALUE = 42\n", encoding="utf-8")

    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=tmp_path, models_yaml=models_yaml)
    # Use isolated copy of models.yaml so swap persist test never mutates repo models.yaml
    isolated_yaml = tmp_path / "models.yaml"
    isolated_yaml.write_text(models_yaml.read_text(encoding="utf-8"), encoding="utf-8")
    cfg.models_yaml_path = isolated_yaml

    class _DualAuditAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            if model.alias == cfg.registry.roles["critic"].primary:
                return LLMResponse(
                    content="### 反方核查与优化意见\n- [Major] 建议补充边界单测\n- [Minor] 优化日志格式",
                    reasoning="Verified src/core.py and challenged architect assumptions.",
                )
            return LLMResponse(
                content="### 决策层架构自检\n- 核心结构清晰，建议提升容错率",
                reasoning="Reviewed src/core.py architecture.",
            )

    adapter = _DualAuditAdapter()
    router = LLMRouter(
        registry=cfg.registry,
        adapters={
            "anthropic": adapter,
            "openai": adapter,
            "gemini": adapter,
            "openai_compatible": adapter,
        },
    )
    run_dir = tmp_path / "dual_run"
    bus = EventBus(run_id="r_dual_audit", events_path=run_dir / "events.jsonl")
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    bus.subscribe(runtime._on_event)

    pipe = ParallelDAGPipeline(
        workspace_root=repo,
        router=router,
        config=ParallelPipelineConfig(read_only_audit=True, enable_critic_review=True),
        run_dir=run_dir,
        event_bus=bus,
    )
    res = pipe.run("自我检查并由反方给出优化意见", run_id="r_dual_audit")
    assert res.status == "completed", res.message
    assert "决策层架构自检" in res.state.plan_summary
    assert "反方核查与优化意见" in res.state.plan_summary
    assert len(res.state.debate_history) == 1

    ev_types = [e.event_type for e in bus.events]
    assert "ARCHITECT_PLAN_CREATED" in ev_types
    assert "CRITIC_REVIEW_STARTED" in ev_types
    assert "CRITIC_REVIEW_FINISHED" in ev_types
    assert "PIPELINE_COMPLETED" in ev_types

    traces = runtime.cockpit_status()["agent_traces"]
    assert "architect" in traces and "critic" in traces
    assert "反方核查与优化意见" in traces["critic"]["output_summary"]

    # Test one-click Architect <-> Critic swap API (and persistence to isolated YAML)
    app = DashboardApp(billing, runtime=runtime)
    arch_before = cfg.registry.roles["architect"].primary
    crit_before = cfg.registry.roles["critic"].primary
    arch_temp_before = cfg.registry.roles["architect"].temperature
    crit_temp_before = cfg.registry.roles["critic"].temperature
    assert arch_before != crit_before

    sw1 = app.handle(
        "POST",
        "/api/cockpit/roster/swap",
        json.dumps({"role_a": "architect", "role_b": "critic", "persist": True}).encode("utf-8"),
    )
    assert sw1.status == 200
    d1 = sw1.json()
    assert d1["ok"] is True
    assert d1["swapped"] == {"architect": crit_before, "critic": arch_before}
    assert cfg.registry.roles["architect"].primary == crit_before
    assert cfg.registry.roles["critic"].primary == arch_before
    # Each role preserves its own temperature setting
    assert cfg.registry.roles["architect"].temperature == arch_temp_before
    assert cfg.registry.roles["critic"].temperature == crit_temp_before

    # Swapping a second time restores original assignment cleanly
    sw2 = app.handle(
        "POST",
        "/api/cockpit/roster/swap",
        json.dumps({"role_a": "architect", "role_b": "critic", "persist": True}).encode("utf-8"),
    )
    assert sw2.status == 200
    assert cfg.registry.roles["architect"].primary == arch_before
    assert cfg.registry.roles["critic"].primary == crit_before

    # Verify UI contains the Executive Swap button & handler
    html = app.handle("GET", "/").text
    for token in (
        'id="swapExecRolesBtn"',
        "swapExecutiveRoles",
        "/api/cockpit/roster/swap",
        "card-exec-swap-btn",
    ):
        assert token in html


def test_isolated_budget_dialog_subprocess_smoke() -> None:
    import sys

    py_exe = resolve_console_python(sys.executable)
    payload = json.dumps(
        {
            "spent_usd": 1.80,
            "budget_usd": 2.0,
            "pct_used": 90.0,
            "stage_summary": "方案规划阶段 · Step 14/15",
            "by_role_usd": {"architect": 1.32, "critic": 0.48},
        },
        ensure_ascii=False,
    )
    create_no_window = (
        int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)) if os.name == "nt" else 0
    )
    proc = subprocess.run(
        [py_exe, "-m", "agentic_swe.dashboard.budget_dialog", "--auto-close-ms", "120"],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        creationflags=create_no_window,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_classify_ignores_source_literals_on_exit_zero_and_parses_agy_output() -> None:
    # 1. Codex CLI quoting repo code containing "401", "429", "unauthorized", "codex login"
    #    plus benign Windows sandbox CreateProcess stderr chatter MUST NOT trigger false auth_error!
    codex_stdout = "\n".join(
        [
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "agent_message",
                        "text": "Edited cli_workers.py: handled 401 unauthorized, 429 rate limit, and `codex login`.",
                    },
                }
            ),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 550000, "output_tokens": 5800},
                }
            ),
        ]
    )
    codex_stderr = (
        "2026-11-28T20:49:10Z ERROR codex_core::tools::router: "
        'error=exec_command failed: CreateProcess { message: "Rejected(sandbox)" }\n'
    )
    kind, cd_sec, reason = classify_cli_failure(
        returncode=0, stdout=codex_stdout, stderr=codex_stderr
    )
    assert (kind, cd_sec, reason) == ("none", 0, "")

    # 2. Explicit structured JSON error envelope on exit 0 MUST still be classified accurately!
    err_kind, err_cd, err_reason = classify_cli_failure(
        returncode=0,
        stdout=json.dumps(
            {"is_error": True, "error": "Error 429: rate limit exceeded, try again in 10 minutes"}
        ),
        stderr="",
    )
    assert err_kind == "rate_limit"
    assert err_cd == 600
    assert "429" in err_reason

    # 3. Gemini/Antigravity nested candidates envelope extracts text & usage cleanly
    agy_payload = json.dumps(
        {
            "candidates": [{"content": {"parts": [{"text": "Updated src/calc.py cleanly."}]}}],
            "usageMetadata": {
                "promptTokenCount": 1800,
                "candidatesTokenCount": 240,
                "cachedContentTokenCount": 600,
            },
        }
    )
    summary, in_t, out_t, cache_t = parse_cli_output("cli_antigravity", agy_payload)
    assert "src/calc.py" in summary
    assert (in_t, out_t, cache_t) == (1800, 240, 600)


def test_vip_cli_empty_diff_triggers_cooldown_and_failover_to_api_coder(tmp_path: Path) -> None:
    """When VIP CLIs exit 0 without modifying src/, pipeline marks empty_diff and fails over to API Coder."""
    ws = tmp_path / "repo_empty_diff"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "src" / "__init__.py").write_text("", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@local", "commit", "-m", "init"],
        cwd=str(ws),
        check=True,
        capture_output=True,
    )

    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])

    class _Adapter(BaseLLMAdapter):
        def __init__(self) -> None:
            self.api_coder_called = False
            self.steps: dict[str, int] = {}

        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            role_alias = model.alias
            self.steps[role_alias] = self.steps.get(role_alias, 0) + 1
            step = self.steps[role_alias]
            if role_alias == cfg.registry.roles["architect"].primary:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "summary": "实现加法函数模块",
                            "nodes": [
                                {
                                    "id": "n_add",
                                    "title": "实现加法函数",
                                    "description": "在 src/calc.py 中实现 add(a, b)",
                                    "target_files": ["src/calc.py"],
                                    "test_files": ["tests/test_calc.py"],
                                }
                            ],
                        }
                    )
                )
            if role_alias == cfg.registry.roles["coder"].primary:
                self.api_coder_called = True
                if step == 1:
                    return LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="c_add",
                                name="create_file",
                                arguments={
                                    "path": "src/calc.py",
                                    "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                                },
                            )
                        ]
                    )
                return LLMResponse(
                    content=json.dumps(
                        {"summary": "已完成 src/calc.py 编写", "modified_files": ["src/calc.py"]}
                    )
                )
            if role_alias == cfg.registry.roles["tester"].primary:
                if step == 1:
                    return LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="t_add",
                                name="create_file",
                                arguments={
                                    "path": "tests/test_calc.py",
                                    "content": "from calc import add\n\ndef test_add() -> None:\n    assert add(3, 4) == 7\n",
                                },
                            )
                        ]
                    )
                return LLMResponse(content=json.dumps({"passed": True, "summary": "全部测试通过"}))
            return LLMResponse(content="{}")

    adapter = _Adapter()
    router = LLMRouter(
        registry=cfg.registry,
        cost_tracker=CostTracker(run_id="r_empty_diff", budget_usd=5.0),
        adapters={
            "anthropic": adapter,
            "openai": adapter,
            "gemini": adapter,
            "openai_compatible": adapter,
        },
    )

    cli_calls: list[str] = []

    def _noop_cli_runner(
        seat_id: str,
        argv: list[str],
        cwd: Path,
        stdin_payload: str | None,
        hard_to: float,
        idle_to: float,
    ) -> RawCLIRunOutcome:
        cli_calls.append(seat_id)
        # Exits 0 cleanly but writes ZERO files under src/!
        return RawCLIRunOutcome(
            returncode=0,
            stdout=json.dumps({"response": "I suggest creating src/calc.py with add(a, b)."}),
            stderr="",
            duration_ms=450,
        )

    cli_mgr = CLISubscriptionManager(
        storage_path=tmp_path / "cli_usage_empty.json",
        runner_fn=_noop_cli_runner,
        binary_resolver_fn=lambda sid, _ov: f"/fake/{sid}",
    )
    bus = EventBus(run_id="r_empty_diff", events_path=tmp_path / "events_empty.jsonl")
    pipe = SerialPipeline(
        workspace_root=ws,
        router=router,
        config=PipelineConfig(
            max_fix_rounds=2,
            gate=IntegrationGateConfig(enable_ruff=False, enable_mypy=False),
        ),
        run_dir=tmp_path / "run_empty",
        event_bus=bus,
        cli_worker_manager=cli_mgr,
    )

    result = pipe.run("实现加法模块", run_id="r_empty_diff")
    assert result.status == "completed", result.message
    assert adapter.api_coder_called is True
    assert set(cli_calls) == {"cli_antigravity", "cli_codex"}

    cd_events = [e for e in bus.events if e.event_type == "CLI_WORKER_COOLDOWN"]
    assert len(cd_events) == 2
    assert all(e.data.get("failure_kind") == "empty_diff" for e in cd_events)
    failovers = [e for e in bus.events if e.event_type == "WORKER_FAILOVER"]
    assert any(e.data.get("to_worker_id") == "station_coder" for e in failovers)


def test_global_settings_persistence_prompt_injection_and_cockpit_apis(tmp_path: Path) -> None:
    store_path = tmp_path / "global_settings.json"
    store = GlobalSettingsStore(store_path)
    default_snap = store.snapshot()
    assert default_snap["enforce_chinese_ui_descriptions"] is True
    assert default_snap["allow_english_llm_reasoning"] is True
    assert default_snap["allow_english_error_messages"] is True
    assert "Simplified Chinese" in default_snap["prompt_addendum"]
    assert "original English" in default_snap["prompt_addendum"]

    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=tmp_path, models_yaml=models_yaml)
    cfg.paths.workspace_root = tmp_path / "ws_state"
    cfg.paths.workspace_root.mkdir(parents=True, exist_ok=True)
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=runtime)

    # 1. GET & POST /api/settings/global + persistence across reload
    r_get = app.handle("GET", "/api/settings/global")
    assert r_get.status == 200
    assert r_get.json()["enforce_chinese_ui_descriptions"] is True

    r_post = app.handle(
        "POST",
        "/api/settings/global",
        json.dumps(
            {
                "enforce_chinese_ui_descriptions": True,
                "allow_english_llm_reasoning": True,
                "allow_english_error_messages": True,
                "custom_global_instructions": "- 所有结论必须附带具体文件路径",
            }
        ).encode("utf-8"),
    )
    assert r_post.status == 200
    post_data = r_post.json()
    assert post_data["ok"] is True
    assert "所有结论必须附带具体文件路径" in post_data["settings"]["prompt_addendum"]

    reloaded = GlobalSettingsStore(cfg.paths.workspace_root / "global_settings.json")
    assert reloaded.get().custom_global_instructions == "- 所有结论必须附带具体文件路径"
    assert (
        runtime.cockpit_status()["global_settings"]["custom_global_instructions"]
        == "- 所有结论必须附带具体文件路径"
    )

    # 2. Verify ParallelDAGPipeline injects global_rules_prompt into both Architect and Critic system prompts!
    repo = tmp_path / "gs_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    seen_system_prompts: list[str] = []

    class _PromptCaptureAdapter(BaseLLMAdapter):
        def complete(
            self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
        ) -> LLMResponse:
            seen_system_prompts.append(request.messages[0].content)
            return LLMResponse(content="### 中文自检结论\n已检查 src/a.py。")

    cap_adapter = _PromptCaptureAdapter()
    router = LLMRouter(
        registry=cfg.registry,
        adapters={
            "anthropic": cap_adapter,
            "openai": cap_adapter,
            "gemini": cap_adapter,
            "openai_compatible": cap_adapter,
        },
    )
    pipe = ParallelDAGPipeline(
        workspace_root=repo,
        router=router,
        config=ParallelPipelineConfig(
            read_only_audit=True,
            enable_critic_review=True,
            global_rules_prompt=reloaded.build_prompt_addendum(),
        ),
        run_dir=tmp_path / "gs_run",
    )
    res = pipe.run("中文自检", run_id="r_gs_inject")
    assert res.status == "completed"
    assert len(seen_system_prompts) == 2
    for sys_p in seen_system_prompts:
        assert "[GLOBAL USER CONFIGURATION & WORKSTATION LANGUAGE RULES]" in sys_p
        assert "所有结论必须附带具体文件路径" in sys_p

    # 3. Reset restores clean defaults
    r_reset = app.handle(
        "POST", "/api/settings/global", json.dumps({"reset": True}).encode("utf-8")
    )
    assert r_reset.status == 200
    assert r_reset.json()["settings"]["custom_global_instructions"] == ""
    assert r_reset.json()["settings"]["enforce_chinese_ui_descriptions"] is True

    # 4. Verify Cockpit HTML contains Global Settings UI window & hooks
    html = app.handle("GET", "/").text
    for token in (
        'id="openGlobalSettingsBtn"',
        'id="globalSettingsModal"',
        'id="gsEnforceZhUi"',
        'id="gsAllowEnLlm"',
        'id="gsAllowEnErr"',
        'id="gsCustomRules"',
        "/api/settings/global",
        "PIPELINE_STATUS_LABELS",
    ):
        assert token in html
