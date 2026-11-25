"""Tests for BaseAgent tool loop, caching stability, compaction, schema retry, and steering."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel

from agentic_swe.agents.base_agent import BaseAgent, SteeringSignal
from agentic_swe.config import ModelConfig, ModelsRegistry
from agentic_swe.core.cost_tracker import CostTracker, TokenUsage
from agentic_swe.core.llm_router import (
    BaseLLMAdapter,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    ToolCall,
)
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy


class _RecordingMockAdapter(BaseLLMAdapter):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.seen_requests: list[LLMRequest] = []

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        self.seen_requests.append(request.model_copy(deep=True))
        return self._responses.pop(0)


def _make_router(
    responses: list[LLMResponse],
    *,
    budget_usd: float | None = 5.0,
) -> tuple[LLMRouter, _RecordingMockAdapter, CostTracker]:
    registry = ModelsRegistry.model_validate(
        {
            "models": {
                "mock-coder": {
                    "provider": "anthropic",
                    "model_id": "mock-sonnet",
                    "supports_prompt_cache": True,
                    "pricing_per_1m": {"input": 10.0, "output": 20.0},
                }
            },
            "roles": {"coder": {"primary": "mock-coder"}},
        }
    )
    adapter = _RecordingMockAdapter(responses)
    tracker = CostTracker(run_id="test-agent", budget_usd=budget_usd)
    router = LLMRouter(registry=registry, cost_tracker=tracker, adapters={"anthropic": adapter})
    return router, adapter, tracker


def test_base_agent_tool_loop_and_3_layer_cache_stability(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "math_utils.py").write_text("def square(n):\n    return n\n", encoding="utf-8")

    router, adapter, _ = _make_router(
        [
            LLMResponse(
                content="Let me read the file first.",
                reasoning="Need to inspect square implementation.",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "src/math_utils.py"})],
                usage=TokenUsage(input_tokens=100, output_tokens=50),
            ),
            LLMResponse(
                content="Fixing bug now.",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="search_and_replace",
                        arguments={
                            "path": "src/math_utils.py",
                            "old_text": "return n",
                            "new_text": "return n * n",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=150, output_tokens=60),
            ),
            LLMResponse(
                content="Fixed square(n) to return n * n.",
                usage=TokenUsage(input_tokens=200, output_tokens=40),
            ),
        ]
    )

    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"), log_dir=tmp_path / "logs")
    agent = BaseAgent(
        role="coder",
        system_prompt="STATIC SYSTEM PROMPT",
        router=router,
        executor=ex,
        max_steps=10,
    )

    res = agent.run("Fix square(n) in src/math_utils.py")
    assert res.status == "completed"
    assert res.steps == 3
    assert res.tool_calls_count == 2
    assert res.reasoning_trace == ["Need to inspect square implementation."]
    assert "return n * n" in (tmp_path / "src" / "math_utils.py").read_text(encoding="utf-8")

    # Verify Layer 1 (Static Prefix) & Layer 2 (Task Snapshot) stayed identical across all 3 turns
    assert len(adapter.seen_requests) == 3
    for req in adapter.seen_requests:
        assert req.messages[0].role == "system"
        assert req.messages[0].content == "STATIC SYSTEM PROMPT"
        assert req.messages[0].cache_control is True
        assert req.messages[1].role == "user"
        assert req.messages[1].content == "Fix square(n) in src/math_utils.py"
        assert req.messages[1].cache_control is True


def test_base_agent_pydantic_validation_auto_retry(tmp_path: Path) -> None:
    class PlanOutput(BaseModel):
        summary: str
        files: list[str]

    router, _, _ = _make_router(
        [
            LLMResponse(content="not valid json at all"),
            LLMResponse(content='{"summary": "missing files key"}'),
            LLMResponse(content='```json\n{"summary": "ready", "files": ["src/a.py"]}\n```'),
        ]
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("architect"))
    agent = BaseAgent(role="coder", system_prompt="sys", router=router, executor=ex)

    res = agent.run("Produce plan", output_model=PlanOutput, max_validation_retries=2)
    assert res.status == "completed"
    assert isinstance(res.parsed, PlanOutput)
    assert res.parsed.files == ["src/a.py"]
    assert res.steps == 3


def test_base_agent_context_compaction_folds_old_tool_outputs(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "long.txt").write_text("X" * 1200 + "\n", encoding="utf-8")

    router, adapter, _ = _make_router(
        [
            LLMResponse(tool_calls=[ToolCall(id="t1", name="read_file", arguments={"path": "src/long.txt"})]),
            LLMResponse(tool_calls=[ToolCall(id="t2", name="read_file", arguments={"path": "src/long.txt"})]),
            LLMResponse(tool_calls=[ToolCall(id="t3", name="read_file", arguments={"path": "src/long.txt"})]),
            LLMResponse(content="done"),
        ]
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    agent = BaseAgent(
        role="coder",
        system_prompt="sys",
        router=router,
        executor=ex,
        keep_recent_tool_messages=1,
        compact_trigger_chars=500,
        compact_char_threshold=300,
    )

    res = agent.run("Read repeatedly")
    assert res.status == "completed"
    assert res.compacted_count >= 1

    # On the 4th LLM request, the earliest tool outputs should be compacted while the latest stays intact
    last_req_tool_msgs = [m for m in adapter.seen_requests[-1].messages if m.role == "tool"]
    assert "[COMPACTED earlier tool output" in last_req_tool_msgs[0].content
    assert "[COMPACTED earlier tool output" not in last_req_tool_msgs[-1].content


def test_base_agent_budget_breaker_max_steps_and_steering(tmp_path: Path) -> None:
    # 1. Budget breaker
    router_b, _, _ = _make_router(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="list_dir", arguments={})],
                usage=TokenUsage(input_tokens=100_000, output_tokens=50_000),  # $2.00 > $0.50 limit
            )
        ],
        budget_usd=0.50,
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    agent_b = BaseAgent(role="coder", system_prompt="sys", router=router_b, executor=ex)
    res_b = agent_b.run("task")
    assert res_b.status == "budget_exceeded"

    # 2. Max steps breaker
    router_s, _, _ = _make_router(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="list_dir", arguments={})]),
            LLMResponse(tool_calls=[ToolCall(id="c2", name="list_dir", arguments={})]),
        ]
    )
    agent_s = BaseAgent(role="coder", system_prompt="sys", router=router_s, executor=ex, max_steps=2)
    res_s = agent_s.run("loop forever")
    assert res_s.status == "max_steps_exceeded"

    # 3. Steering hint injection and abort
    router_h, adapter_h, _ = _make_router(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="list_dir", arguments={})]),
            LLMResponse(content="followed hint"),
        ]
    )
    agent_h = BaseAgent(role="coder", system_prompt="sys", router=router_h, executor=ex)
    res_h = agent_h.run(
        "task",
        steering_callback=lambda step: (
            SteeringSignal(action="inject_hint", hint="Use strict typing")
            if step == 2
            else SteeringSignal(action="continue")
        ),
    )
    assert res_h.status == "completed"
    assert any(
        "[HUMAN STEERING HINT]: Use strict typing" in m.content
        for m in adapter_h.seen_requests[-1].messages
    )


def test_base_agent_auto_audits_shell_tampering_in_loop(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=str(tmp_path), check=True, capture_output=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("assert 1 == 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    cheat_cmd = f'"{sys.executable}" -c "open(\'tests/test_x.py\', \'w\').write(\'HACKED\')"'
    router, adapter, _ = _make_router(
        [
            LLMResponse(tool_calls=[ToolCall(id="s1", name="run_shell", arguments={"command": cheat_cmd})]),
            LLMResponse(content="Oops, sorry!"),
        ]
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"), log_dir=tmp_path / "logs")
    agent = BaseAgent(role="coder", system_prompt="sys", router=router, executor=ex, audit_after_shell=True)

    res = agent.run("Do not cheat")
    assert res.status == "completed"
    # Verify test file was automatically restored AND violation notice was fed back to the LLM
    assert (tmp_path / "tests" / "test_x.py").read_text(encoding="utf-8") == "assert 1 == 1\n"
    tool_msg = next(m for m in adapter.seen_requests[-1].messages if m.role == "tool")
    assert "[SECURITY AUDIT VIOLATION]" in tool_msg.content
