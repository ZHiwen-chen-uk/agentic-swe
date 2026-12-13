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
    (tmp_path / "src" / "math_utils.py").write_text(
        "def square(n):\n    return n\n", encoding="utf-8"
    )

    router, adapter, _ = _make_router(
        [
            LLMResponse(
                content="Let me read the file first.",
                reasoning="Need to inspect square implementation.",
                tool_calls=[
                    ToolCall(id="c1", name="read_file", arguments={"path": "src/math_utils.py"})
                ],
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
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="read_file", arguments={"path": "src/long.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="t2", name="read_file", arguments={"path": "src/long.txt"})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="t3", name="read_file", arguments={"path": "src/long.txt"})]
            ),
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
        compact_batch_size=1,
    )

    res = agent.run("Read repeatedly")
    assert res.status == "completed"
    assert res.compacted_count >= 1

    # On the 4th LLM request, the earliest tool outputs should be compacted while the latest stays intact
    last_req_tool_msgs = [m for m in adapter.seen_requests[-1].messages if m.role == "tool"]
    assert "[COMPACTED earlier tool output" in last_req_tool_msgs[0].content
    assert "[COMPACTED earlier tool output" not in last_req_tool_msgs[-1].content


def test_base_agent_folding_is_sticky_and_batched_for_prompt_cache(tmp_path: Path) -> None:
    """The request prefix must only change when a fold batch lands, never on every step."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "long.txt").write_text("X" * 1200 + "\n", encoding="utf-8")

    n_reads = 10
    router, adapter, _ = _make_router(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id=f"t{i}", name="read_file", arguments={"path": "src/long.txt"})
                ]
            )
            for i in range(n_reads)
        ]
        + [LLMResponse(content="done")]
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    agent = BaseAgent(
        role="coder",
        system_prompt="sys",
        router=router,
        executor=ex,
        max_steps=n_reads + 2,
        keep_recent_tool_messages=2,
        compact_trigger_chars=500,
        compact_char_threshold=300,
        compact_batch_size=3,
    )
    res = agent.run("Read repeatedly")
    assert res.status == "completed"

    def _wire(req: LLMRequest) -> list[tuple[str, str]]:
        # cache_control is a marker, not content; compare what the provider hashes.
        return [(m.role, m.content) for m in req.messages]

    prefix_breaks = 0
    for prev, cur in zip(adapter.seen_requests, adapter.seen_requests[1:]):
        p, c = _wire(prev), _wire(cur)
        if c[: len(p)] != p:
            prefix_breaks += 1
    # 10 tool results, keep 2 verbatim, folds land in batches of 3 -> far fewer breaks than steps
    assert 1 <= prefix_breaks <= 3
    # Each message is folded once and counted once.
    final_tool_msgs = [m for m in adapter.seen_requests[-1].messages if m.role == "tool"]
    folded = [m for m in final_tool_msgs if m.content.startswith("[COMPACTED")]
    assert res.compacted_count == len(folded)
    assert not final_tool_msgs[-1].content.startswith("[COMPACTED")
    assert not final_tool_msgs[-2].content.startswith("[COMPACTED")


def test_base_agent_rolling_cache_breakpoint_on_tail(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hi\n", encoding="utf-8")
    router, adapter, _ = _make_router(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})]
            ),
            LLMResponse(content="done"),
        ]
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    BaseAgent(role="coder", system_prompt="sys", router=router, executor=ex).run("go")
    last = adapter.seen_requests[-1].messages
    assert last[-1].role == "tool" and last[-1].cache_control is True
    assert [m.cache_control for m in last[2:-1]] == [False] * (len(last) - 3)


def test_anthropic_payload_caches_tail_and_caps_breakpoints(monkeypatch) -> None:
    import httpx

    from agentic_swe.core.llm_router import AnthropicAdapter, LLMMessage, ToolDefinition

    captured: dict = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        captured.update(_json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "usage": {},
                "stop_reason": "end_turn",
            },
        )

    model = ModelConfig(
        alias="a",
        provider="anthropic",
        model_id="m",
        api_key_env="ANTHROPIC_TEST_KEY",
        supports_prompt_cache=True,
    )
    monkeypatch.setenv("ANTHROPIC_TEST_KEY", "test")
    adapter = AnthropicAdapter(client=httpx.Client(transport=httpx.MockTransport(_handler)))
    req = LLMRequest(
        messages=[
            LLMMessage(role="system", content="sys", cache_control=True),
            LLMMessage(role="user", content="task", cache_control=True),
            LLMMessage(role="user", content="stray", cache_control=True),
            LLMMessage(role="assistant", tool_calls=[ToolCall(id="c1", name="t", arguments={})]),
            LLMMessage(role="tool", tool_call_id="c1", content="out", cache_control=True),
        ],
        tools=[ToolDefinition(name="t", description="d", parameters={"type": "object"})],
        tool_choice="none",
    )
    adapter.complete(model, req, timeout_sec=5)

    assert captured["tool_choice"] == {"type": "none"}
    assert captured["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    msgs = captured["messages"]
    assert msgs[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}  # rolling tail
    assert "cache_control" in msgs[0]["content"][0]  # task snapshot kept
    assert "cache_control" not in msgs[1]["content"][0]  # surplus dropped to stay <= 4
    n = sum("cache_control" in b for b in captured["tools"] + captured["system"])
    n += sum("cache_control" in b for m in msgs for b in m["content"])
    assert n == 4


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
    agent_s = BaseAgent(
        role="coder", system_prompt="sys", router=router_s, executor=ex, max_steps=2
    )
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
    subprocess.run(
        ["git", "config", "user.name", "T"], cwd=str(tmp_path), check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@t"], cwd=str(tmp_path), check=True, capture_output=True
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("assert 1 == 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True
    )

    cheat_cmd = f"\"{sys.executable}\" -c \"open('tests/test_x.py', 'w').write('HACKED')\""
    router, adapter, _ = _make_router(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="s1", name="run_shell", arguments={"command": cheat_cmd})]
            ),
            LLMResponse(content="Oops, sorry!"),
        ]
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"), log_dir=tmp_path / "logs")
    agent = BaseAgent(
        role="coder", system_prompt="sys", router=router, executor=ex, audit_after_shell=True
    )

    res = agent.run("Do not cheat")
    assert res.status == "completed"
    # Verify test file was automatically restored AND violation notice was fed back to the LLM
    assert (tmp_path / "tests" / "test_x.py").read_text(encoding="utf-8") == "assert 1 == 1\n"
    tool_msg = next(m for m in adapter.seen_requests[-1].messages if m.role == "tool")
    assert "[SECURITY AUDIT VIOLATION]" in tool_msg.content


def test_transcript_recorder_and_offline_cache_replay(tmp_path: Path, monkeypatch) -> None:
    from agentic_swe.eval.cache_replay import build_requests, load_transcript, measure

    (tmp_path / "long.txt").write_text("Y" * 3000 + "\n", encoding="utf-8")
    tdir = tmp_path / "transcripts"
    monkeypatch.setenv("AGENT_TRANSCRIPT_DIR", str(tdir))
    n = 12
    router, _, _ = _make_router(
        [
            LLMResponse(
                tool_calls=[ToolCall(id=f"r{i}", name="read_file", arguments={"path": "long.txt"})]
            )
            for i in range(n)
        ]
        + [LLMResponse(content="done")]
    )
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    BaseAgent(
        role="coder",
        system_prompt="S" * 5000,
        router=router,
        executor=ex,
        max_steps=n + 2,
        keep_recent_tool_messages=3,
        compact_trigger_chars=10_000,
        compact_char_threshold=500,
    ).run("task")

    files = list(tdir.glob("*.jsonl"))
    assert len(files) == 1
    tr = load_transcript(files[0])
    assert tr is not None and len(tr.steps) == n + 1

    legacy = measure(build_requests(tr, "legacy", 3))
    sticky = measure(build_requests(tr, "sticky", 3))
    assert sticky.prefix_breaks < legacy.prefix_breaks
    assert sticky.auto_cached / sticky.prompt_chars > legacy.auto_cached / legacy.prompt_chars
    assert sticky.anth_cached / sticky.prompt_chars > legacy.anth_cached / legacy.prompt_chars
