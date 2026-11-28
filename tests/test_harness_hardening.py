"""Regression tests for Harness hardening, Gemini protocol fixes, and Windows console suppression."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import httpx

from agentic_swe.agents.base_agent import BaseAgent
from agentic_swe.config import AppConfig, ModelConfig, ModelsRegistry, RoleRouteConfig
from agentic_swe.core.billing import BillingService
from agentic_swe.core.cost_tracker import CostTracker
from agentic_swe.core.event_bus import EventBus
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
from agentic_swe.core.steering import SteeringSignal
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy, get_tool_definitions_for_policy
from agentic_swe.tools.scrubber import win_subprocess_kwargs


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
    (repo / "src" / "app.py").write_text("def greet() -> str:\n    return 'old'\n", encoding="utf-8")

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
