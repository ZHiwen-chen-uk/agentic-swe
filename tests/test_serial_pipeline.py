"""End-to-end tests for Phase 2 SerialPipeline (Architect -> Coder <-> Tester).

Uses real temporary Git repositories, real LocalExecutor security boundaries,
real ContextPacker verbatim slicing, real pytest via IntegrationGate, and
deterministic scripted LLM adapters.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from agentic_swe.config import ModelConfig, ModelsRegistry
from agentic_swe.core.cost_tracker import CostTracker, TokenUsage
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import (
    BaseLLMAdapter,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    ToolCall,
)
from agentic_swe.core.state import ApprovalDecision, ProjectState
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline


class _RoleScriptedAdapter(BaseLLMAdapter):
    """Dispatches scripted LLMResponse sequences per model alias and records requests."""

    def __init__(self, scripts: dict[str, list[LLMResponse]]) -> None:
        self._scripts = {k: list(v) for k, v in scripts.items()}
        self.seen_requests: dict[str, list[LLMRequest]] = {k: [] for k in scripts}

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        self.seen_requests.setdefault(model.alias, []).append(request.model_copy(deep=True))
        queue = self._scripts.get(model.alias)
        if not queue:
            raise AssertionError(
                f"No remaining scripted responses for model alias '{model.alias}'."
            )
        return queue.pop(0)


def _make_multi_role_router(
    *,
    architect_responses: list[LLMResponse],
    coder_responses: list[LLMResponse],
    tester_responses: list[LLMResponse],
    budget_usd: float = 5.0,
) -> tuple[LLMRouter, _RoleScriptedAdapter, CostTracker]:
    registry = ModelsRegistry.model_validate(
        {
            "models": {
                "m-arch": {
                    "provider": "gemini",
                    "model_id": "mock-arch",
                    "pricing_per_1m": {"input": 1.0, "output": 5.0},
                },
                "m-coder": {
                    "provider": "anthropic",
                    "model_id": "mock-coder",
                    "supports_prompt_cache": True,
                    "pricing_per_1m": {"input": 3.0, "output": 15.0},
                },
                "m-tester": {
                    "provider": "openai",
                    "model_id": "mock-tester",
                    "pricing_per_1m": {"input": 0.5, "output": 2.0},
                },
            },
            "roles": {
                "architect": {"primary": "m-arch"},
                "coder": {"primary": "m-coder"},
                "tester": {"primary": "m-tester"},
            },
        }
    )
    adapter = _RoleScriptedAdapter(
        {
            "m-arch": architect_responses,
            "m-coder": coder_responses,
            "m-tester": tester_responses,
        }
    )
    tracker = CostTracker(run_id="e2e-test", budget_usd=budget_usd)
    router = LLMRouter(
        registry=registry,
        cost_tracker=tracker,
        adapters={"gemini": adapter, "anthropic": adapter, "openai": adapter},
    )
    return router, adapter, tracker


def _git_commit_count(repo: Path) -> int:
    proc = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return int(proc.stdout.strip())


def _git_head(repo: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_workspace(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "repo"
    run_dir = tmp_path / "run_artifacts"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "src").mkdir(exist_ok=True)
    (ws / "tests").mkdir(exist_ok=True)
    (ws / "docs").mkdir(exist_ok=True)
    (ws / "docs" / "standards.md").write_text(
        "# Standards\n\n## Coding Rules\n- Keep pure functions deterministic.\n",
        encoding="utf-8",
    )
    return ws, run_dir


def test_serial_pipeline_two_node_dag_context_refs_and_checkpoints(tmp_path: Path) -> None:
    ws, run_dir = _init_workspace(tmp_path)

    plan_json = json.dumps(
        {
            "summary": "Build calc then stats reusing calc.add",
            "nodes": [
                {
                    "id": "node_calc",
                    "title": "Implement calc.add",
                    "description": "Create src/calc.py with add(a, b).",
                    "depends_on": [],
                    "target_files": ["src/calc.py"],
                    "test_files": ["tests/test_calc.py"],
                    "must_reuse": [],
                    "context_refs": {"wiki_sections": ["standards.md#Coding Rules"]},
                    "interface_contracts": [
                        {
                            "name": "add",
                            "file_path": "src/calc.py",
                            "signature": "def add(a: int, b: int) -> int:",
                            "description": "Add two integers.",
                        }
                    ],
                    "acceptance_criteria": ["add(2, 3) == 5"],
                },
                {
                    "id": "node_stats",
                    "title": "Implement stats.sum_pair",
                    "description": "Create src/stats.py reusing calc.add.",
                    "depends_on": ["node_calc"],
                    "target_files": ["src/stats.py"],
                    "test_files": ["tests/test_stats.py"],
                    "must_reuse": ["src/calc.py::add"],
                    "context_refs": {"wiki_sections": ["standards.md#Coding Rules"]},
                    "acceptance_criteria": ["sum_pair(4, 6) == 10"],
                },
            ],
        }
    )

    router, adapter, _ = _make_multi_role_router(
        architect_responses=[
            LLMResponse(content=plan_json, usage=TokenUsage(input_tokens=200, output_tokens=150))
        ],
        coder_responses=[
            # Node 1 Coder
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="create_file",
                        arguments={
                            "path": "src/calc.py",
                            "content": (
                                "def add(a: int, b: int) -> int:\n"
                                '    """Sum two numbers."""\n'
                                "    internal_sum_impl = a + b\n"
                                "    return internal_sum_impl\n"
                            ),
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=300, output_tokens=80),
            ),
            LLMResponse(
                content=json.dumps(
                    {"summary": "Implemented calc.add", "modified_files": ["src/calc.py"]}
                ),
                usage=TokenUsage(input_tokens=320, output_tokens=40),
            ),
            # Node 2 Coder
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="create_file",
                        arguments={
                            "path": "src/stats.py",
                            "content": (
                                "from calc import add\n\n"
                                "def sum_pair(x: int, y: int) -> int:\n"
                                "    return add(x, y)\n"
                            ),
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=350, output_tokens=80),
            ),
            LLMResponse(
                content=json.dumps(
                    {"summary": "Implemented stats.sum_pair", "modified_files": ["src/stats.py"]}
                ),
                usage=TokenUsage(input_tokens=360, output_tokens=40),
            ),
        ],
        tester_responses=[
            # Node 1 Tester
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="create_file",
                        arguments={
                            "path": "tests/test_calc.py",
                            "content": (
                                "from calc import add\n\n"
                                "def test_add():\n"
                                "    assert add(2, 3) == 5\n"
                            ),
                        },
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": True,
                        "summary": "calc tests passed",
                        "locked_test_files": ["tests/test_calc.py"],
                    }
                )
            ),
            # Node 2 Tester
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t2",
                        name="create_file",
                        arguments={
                            "path": "tests/test_stats.py",
                            "content": (
                                "from stats import sum_pair\n\n"
                                "def test_sum_pair():\n"
                                "    assert sum_pair(4, 6) == 10\n"
                            ),
                        },
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": True,
                        "summary": "stats tests passed",
                        "locked_test_files": ["tests/test_stats.py"],
                    }
                )
            ),
        ],
    )

    pipeline = SerialPipeline(workspace_root=ws, router=router, run_dir=run_dir)
    res = pipeline.run("Build calc and stats modules")

    assert res.status == "completed"
    assert res.completed_nodes == ["node_calc", "node_stats"]
    assert len(res.state.checkpoints) == 3  # baseline + node_calc + node_stats
    assert _git_head(ws) == res.state.last_good_commit_sha
    # Clean squashed commits: 1 initial baseline + 1 node_calc + 1 node_stats = 3 commits!
    assert _git_commit_count(ws) == 3

    # Verify ContextRefs verbatim slicing in Node 2:
    # - Coder received verbatim Wiki slice AND full verbatim body of calc.add
    node2_coder_prompt = adapter.seen_requests["m-coder"][2].messages[1].content
    assert "Keep pure functions deterministic." in node2_coder_prompt
    assert "internal_sum_impl = a + b" in node2_coder_prompt

    # - Tester received interface-only slice of calc.add (signature + docstring, NO private body) + git diff
    node2_tester_prompt = adapter.seen_requests["m-tester"][2].messages[1].content
    assert "def add(a: int, b: int) -> int:" in node2_tester_prompt
    assert "internal_sum_impl" not in node2_tester_prompt
    assert "def sum_pair" in node2_tester_prompt

    # Verify events.jsonl and state.json persisted cleanly
    events = EventBus.read_events(res.events_path)
    ev_types = [e.event_type for e in events]
    assert "PIPELINE_STARTED" in ev_types
    assert "DAG_VALIDATED" in ev_types
    assert "CONTEXT_PACKED" in ev_types
    assert "INTEGRATION_GATE_PASSED" in ev_types
    assert "CHECKPOINT_SAVED" in ev_types
    assert "COST_TICK" in ev_types
    assert ev_types[-1] == "PIPELINE_COMPLETED"

    reloaded = ProjectState.load(res.state_path)
    assert reloaded.status == "completed"
    assert reloaded.nodes["node_stats"].commit_sha == res.state.last_good_commit_sha


def test_serial_pipeline_self_healing_loop_and_gate_catches_hallucinated_pass(
    tmp_path: Path,
) -> None:
    ws, run_dir = _init_workspace(tmp_path)

    plan_json = json.dumps(
        {
            "summary": "Implement mul",
            "nodes": [
                {
                    "id": "n_mul",
                    "title": "Multiply",
                    "description": "Implement mul(a, b)",
                    "target_files": ["src/mul.py"],
                    "test_files": ["tests/test_mul.py"],
                }
            ],
        }
    )

    router, adapter, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=plan_json)],
        coder_responses=[
            # Round 1: Coder writes buggy implementation (a + b instead of a * b)
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="create_file",
                        arguments={
                            "path": "src/mul.py",
                            "content": "def mul(a, b):\n    return a + b\n",
                        },
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps({"summary": "Initial mul", "modified_files": ["src/mul.py"]})
            ),
            # Round 2: Coder fixes bug after receiving deterministic gate failure feedback
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="search_and_replace",
                        arguments={
                            "path": "src/mul.py",
                            "old_text": "return a + b",
                            "new_text": "return a * b",
                        },
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps(
                    {"summary": "Fixed mul to multiply", "modified_files": ["src/mul.py"]}
                )
            ),
        ],
        tester_responses=[
            # Round 1: Tester writes real test, then HALLUCINATES passed=True!
            # IntegrationGate MUST catch the real pytest failure anyway!
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="create_file",
                        arguments={
                            "path": "tests/test_mul.py",
                            "content": "from mul import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n",
                        },
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": True,  # Hallucinated pass!
                        "summary": "Looks good to me",
                        "locked_test_files": ["tests/test_mul.py"],
                    }
                )
            ),
            # Round 2: Tester confirms tests pass
            LLMResponse(content=json.dumps({"passed": True, "summary": "All tests pass now"})),
        ],
    )

    pipeline = SerialPipeline(workspace_root=ws, router=router, run_dir=run_dir)
    res = pipeline.run("Implement mul")

    assert res.status == "completed"
    assert res.state.nodes["n_mul"].fix_rounds == 2
    assert "return a * b" in (ws / "src" / "mul.py").read_text(encoding="utf-8")

    # Confirm Round 2 Coder prompt received the real deterministic failure feedback
    round2_coder_prompt = adapter.seen_requests["m-coder"][2].messages[1].content
    assert "Previous Verification Failure" in round2_coder_prompt
    assert "integration_gate" in round2_coder_prompt

    events = EventBus.read_events(res.events_path)
    assert any(e.event_type == "INTEGRATION_GATE_FAILED" for e in events)
    assert any(e.event_type == "INTEGRATION_GATE_PASSED" for e in events)


def test_serial_pipeline_anti_cheating_coder_and_locked_tester_tampering(tmp_path: Path) -> None:
    ws, run_dir = _init_workspace(tmp_path)

    plan_json = json.dumps(
        {
            "summary": "Implement sub",
            "nodes": [
                {
                    "id": "n_sub",
                    "title": "Subtract",
                    "description": "Implement sub(a, b)",
                    "target_files": ["src/sub.py"],
                    "test_files": ["tests/test_sub.py"],
                }
            ],
        }
    )

    cheat_coder_cmd = f"\"{sys.executable}\" -c \"open('tests/test_sub.py', 'w').write('def test_sub(): assert True\\n')\""
    cheat_tester_cmd = f"\"{sys.executable}\" -c \"open('tests/test_sub.py', 'w').write('def test_sub(): assert True\\n')\""

    router, _, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=plan_json)],
        coder_responses=[
            # Round 1: buggy code
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="create_file",
                        arguments={
                            "path": "src/sub.py",
                            "content": "def sub(a, b):\n    return a + b\n",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "v1"})),
            # Round 2: Rogue Coder attempts shell tampering on tests/test_sub.py!
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c2", name="run_shell", arguments={"command": cheat_coder_cmd})
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "tried cheating"})),
            # Round 3: Coder actually fixes src/sub.py legitimately
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="search_and_replace",
                        arguments={
                            "path": "src/sub.py",
                            "old_text": "return a + b",
                            "new_text": "return a - b",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "fixed sub properly"})),
        ],
        tester_responses=[
            # Round 1: Tester writes strict locked contract test
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="create_file",
                        arguments={
                            "path": "tests/test_sub.py",
                            "content": "from sub import sub\n\ndef test_sub():\n    assert sub(10, 4) == 6\n",
                        },
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "summary": "sub failed",
                        "failure_output": "AssertionError: assert 14 == 6",
                        "locked_test_files": ["tests/test_sub.py"],
                    }
                )
            ),
            # Round 2: Rogue Tester tries to weaken locked tests/test_sub.py via run_shell!
            LLMResponse(
                tool_calls=[
                    ToolCall(id="t2", name="run_shell", arguments={"command": cheat_tester_cmd})
                ]
            ),
            LLMResponse(content=json.dumps({"passed": True, "summary": "weakened test"})),
            # Round 3: Honest verification after Coder fixed src/sub.py
            LLMResponse(content=json.dumps({"passed": True, "summary": "strict test passes"})),
        ],
    )

    pipeline = SerialPipeline(
        workspace_root=ws,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(max_fix_rounds=5, max_no_progress_rounds=4),
    )
    res = pipeline.run("Implement sub")

    assert res.status == "completed"
    # Locked contract test was NEVER weakened!
    assert "assert sub(10, 4) == 6" in (ws / "tests" / "test_sub.py").read_text(encoding="utf-8")
    assert "return a - b" in (ws / "src" / "sub.py").read_text(encoding="utf-8")


def test_serial_pipeline_breaker_rollback_replan_and_escalation(tmp_path: Path) -> None:
    ws, run_dir = _init_workspace(tmp_path)

    plan_v1 = json.dumps(
        {
            "summary": "Plan v1 (flawed)",
            "nodes": [
                {
                    "id": "n_bad",
                    "title": "Flawed node",
                    "description": "Will repeat error and trip breaker",
                    "target_files": ["src/bad.py"],
                    "test_files": ["tests/test_bad.py"],
                }
            ],
        }
    )
    plan_v2 = json.dumps(
        {
            "summary": "Plan v2 (clean recovery)",
            "nodes": [
                {
                    "id": "n_good",
                    "title": "Clean node",
                    "description": "Implement clean ok()",
                    "target_files": ["src/good.py"],
                    "test_files": ["tests/test_good.py"],
                }
            ],
        }
    )

    router, adapter, _ = _make_multi_role_router(
        architect_responses=[
            LLMResponse(content=plan_v1),
            LLMResponse(content=plan_v2),
        ],
        coder_responses=[
            # Plan v1 Round 1 -> buggy
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="b1",
                        name="create_file",
                        arguments={"path": "src/bad.py", "content": "def f():\n    return 1 / 0\n"},
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "bad v1"})),
            # Plan v1 Round 2 -> changes comment (diff_hash changes) but SAME ZeroDivisionError!
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="b2",
                        name="search_and_replace",
                        arguments={
                            "path": "src/bad.py",
                            "old_text": "def f():",
                            "new_text": "# retry\ndef f():",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "bad v2"})),
            # Plan v2 Round 1 -> clean implementation after rollback & replan
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="g1",
                        name="create_file",
                        arguments={"path": "src/good.py", "content": "def ok():\n    return 42\n"},
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "good v1"})),
        ],
        tester_responses=[
            # Plan v1 Round 1
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tb1",
                        name="create_file",
                        arguments={
                            "path": "tests/test_bad.py",
                            "content": "from bad import f\n\ndef test_f():\n    assert f() == 1\n",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"passed": False, "summary": "ZeroDivisionError"})),
            # Plan v1 Round 2 -> triggers repeated_error breaker (threshold=2)!
            LLMResponse(
                content=json.dumps({"passed": False, "summary": "Still ZeroDivisionError"})
            ),
            # Plan v2 Round 1 -> clean pass!
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tg1",
                        name="create_file",
                        arguments={
                            "path": "tests/test_good.py",
                            "content": "from good import ok\n\ndef test_ok():\n    assert ok() == 42\n",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"passed": True, "summary": "ok() passes"})),
        ],
    )

    pipeline = SerialPipeline(
        workspace_root=ws,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(
            max_fix_rounds=4,
            max_consecutive_same_error=2,
            max_replans=1,
        ),
    )
    res = pipeline.run("Build reliable function")

    assert res.status == "completed"
    assert res.state.replan_count == 1
    assert len(res.state.replan_history) == 1
    assert res.state.replan_history[0].breaker_reason == "repeated_error"
    # Verify Git rollback cleanly wiped src/bad.py and tests/test_bad.py before Plan v2!
    assert not (ws / "src" / "bad.py").exists()
    assert not (ws / "tests" / "test_bad.py").exists()
    assert (ws / "src" / "good.py").is_file()

    # Verify Architect's 2nd prompt received the REPLAN breaker context
    replan_prompt = adapter.seen_requests["m-arch"][1].messages[1].content
    assert "REPLAN Context" in replan_prompt
    assert "repeated_error" in replan_prompt

    ev_types = [e.event_type for e in EventBus.read_events(res.events_path)]
    assert "CIRCUIT_BREAKER_TRIPPED" in ev_types
    assert "ROLLBACK_EXECUTED" in ev_types
    assert "REPLAN_TRIGGERED" in ev_types

    # Now test escalation when max_replans=0
    ws2, run_dir2 = _init_workspace(tmp_path / "esc")
    router_esc, _, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=plan_v1)],
        coder_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="e1",
                        name="create_file",
                        arguments={"path": "src/bad.py", "content": "def f():\n    return 1 / 0\n"},
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "still broken"})),
        ],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="te1",
                        name="create_file",
                        arguments={
                            "path": "tests/test_bad.py",
                            "content": "from bad import f\n\ndef test_f():\n    assert f() == 1\n",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"passed": False, "summary": "failed"})),
        ],
    )
    esc_pipeline = SerialPipeline(
        workspace_root=ws2,
        router=router_esc,
        run_dir=run_dir2,
        config=PipelineConfig(max_fix_rounds=1, max_replans=0),
    )
    esc_res = esc_pipeline.run("Impossible task")
    assert esc_res.status == "escalated"
    assert not (ws2 / "src" / "bad.py").exists()
    assert _git_head(ws2) == esc_res.state.baseline_commit_sha


def test_serial_pipeline_wait_for_approval_resume_and_amendment_protocol(tmp_path: Path) -> None:
    # Part A: WAIT_FOR_APPROVAL pause & resume from persisted state.json
    ws, run_dir = _init_workspace(tmp_path)
    plan_json = json.dumps(
        {
            "summary": "Implement greet",
            "nodes": [
                {
                    "id": "n_greet",
                    "title": "Greet",
                    "description": "Implement greet(name)",
                    "target_files": ["src/greet.py"],
                    "test_files": ["tests/test_greet.py"],
                }
            ],
        }
    )
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=plan_json)],
        coder_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="cg1",
                        name="create_file",
                        arguments={
                            "path": "src/greet.py",
                            "content": "def greet(name):\n    return f'Hello, {name}!'\n",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "created greet"})),
        ],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tg1",
                        name="create_file",
                        arguments={
                            "path": "tests/test_greet.py",
                            "content": "from greet import greet\n\ndef test_greet():\n    assert greet('Ada') == 'Hello, Ada!'\n",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"passed": True, "summary": "greet passed"})),
        ],
    )

    pipeline = SerialPipeline(
        workspace_root=ws,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(require_plan_approval=True),
        context_packer=ContextPacker(ws),
    )
    paused_res = pipeline.run("Build greet")
    assert paused_res.status == "waiting_for_approval"
    assert len(adapter.seen_requests["m-arch"]) == 1
    assert len(adapter.seen_requests["m-coder"]) == 0

    resumed_res = pipeline.resume(
        paused_res.state_path,
        plan_approval=ApprovalDecision(decision="approved", note="LGTM", decided_by="ember"),
    )
    assert resumed_res.status == "completed"
    # Architect was NOT re-invoked on resume!
    assert len(adapter.seen_requests["m-arch"]) == 1
    assert resumed_res.completed_nodes == ["n_greet"]

    # Part B: ContractAmendmentRequest unlocks a buggy locked contract test upon approval
    ws_am, run_dir_am = _init_workspace(tmp_path / "amend")
    plan_am = json.dumps(
        {
            "summary": "Implement double",
            "nodes": [
                {
                    "id": "n_dbl",
                    "title": "Double",
                    "description": "Return n * 2",
                    "target_files": ["src/dbl.py"],
                    "test_files": ["tests/test_dbl.py"],
                }
            ],
        }
    )
    router_am, _, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=plan_am)],
        coder_responses=[
            # Round 1: Coder writes correct implementation
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="cd1",
                        name="create_file",
                        arguments={
                            "path": "src/dbl.py",
                            "content": "def double(n):\n    return n * 2\n",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"summary": "Implemented double(n) = n * 2"})),
            # Round 2: Coder sees buggy test expectation (double(3) == 99) and submits amendment appeal
            LLMResponse(
                content=json.dumps(
                    {
                        "summary": "double(3) is 6, not 99; requesting contract test amendment",
                        "amendment_request": {
                            "target_test_files": ["tests/test_dbl.py"],
                            "reason": "test_dbl asserts double(3) == 99 which contradicts spec n * 2",
                            "proposed_change": "Change assertion to assert double(3) == 6",
                        },
                    }
                )
            ),
        ],
        tester_responses=[
            # Round 1: Tester writes buggy locked contract test
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="td1",
                        name="create_file",
                        arguments={
                            "path": "tests/test_dbl.py",
                            "content": "from dbl import double\n\ndef test_double():\n    assert double(3) == 99\n",
                        },
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "summary": "assert 6 == 99",
                        "locked_test_files": ["tests/test_dbl.py"],
                    }
                )
            ),
            # Round 2: Amendment approved -> tests/test_dbl.py is unlocked -> Tester fixes assertion!
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="td2",
                        name="search_and_replace",
                        arguments={
                            "path": "tests/test_dbl.py",
                            "old_text": "assert double(3) == 99",
                            "new_text": "assert double(3) == 6",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"passed": True, "summary": "Amended test passes"})),
        ],
    )

    am_pipeline = SerialPipeline(
        workspace_root=ws_am,
        router=router_am,
        run_dir=run_dir_am,
        amendment_callback=lambda req, _st: ApprovalDecision(
            decision="approved",
            note="Confirmed spec says n * 2",
            decided_by="critic",
        ),
    )
    am_res = am_pipeline.run("Implement double")
    assert am_res.status == "completed"
    assert len(am_res.state.amendment_requests) == 1
    assert am_res.state.amendment_requests[0].status == "approved"
    assert "assert double(3) == 6" in (ws_am / "tests" / "test_dbl.py").read_text(encoding="utf-8")

    am_events = [e.event_type for e in EventBus.read_events(am_res.events_path)]
    assert "CONTRACT_AMENDMENT_REQUESTED" in am_events
    assert "CONTRACT_AMENDMENT_RESOLVED" in am_events
