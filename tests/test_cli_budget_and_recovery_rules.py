"""CLI turns respect the node's remaining time and keep usable work; one recovery rule set.

Regression for run_594e5c5229, where Codex CLI ran into its fixed 300 s hard timeout, all of
its edits were rolled back, and an API coder then redid the node from scratch.
"""

from __future__ import annotations

from pathlib import Path

from agentic_swe.config import AppConfig
from agentic_swe.core.cli_workers import CLISubscriptionManager, RawCLIRunOutcome
from agentic_swe.core.cost_tracker import CostTracker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import NodeFailureRecord, TaskNode
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.orchestrator.recovery_service import (
    PRESERVED_RECOVERY_MARKERS,
    preserves_work,
    preserving_failure_origin,
)
from tests.test_cli_subscription_workers import _FailoverMockAdapter, _init_git_repo

VALID = "def add(a: int, b: int) -> int:\n    return a + b\n"


def _pipeline(tmp_path: Path, runner, **config):
    ws = tmp_path / "repo"
    ws.mkdir()
    _init_git_repo(ws)
    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    adapter = _FailoverMockAdapter()
    router = LLMRouter(
        registry=cfg.registry,
        cost_tracker=CostTracker(run_id="r", budget_usd=5.0),
        adapters={k: adapter for k in ("anthropic", "openai", "gemini", "openai_compatible")},
    )
    manager = CLISubscriptionManager(
        storage_path=tmp_path / "cli.json",
        runner_fn=runner,
        binary_resolver_fn=lambda sid, _ov: f"/fake/{sid}",
    )
    bus = EventBus(run_id="r", events_path=tmp_path / "events.jsonl")
    pipeline = SerialPipeline(
        workspace_root=ws,
        router=router,
        run_dir=tmp_path / "run",
        event_bus=bus,
        cli_worker_manager=manager,
        config=PipelineConfig(
            max_fix_rounds=2,
            gate=IntegrationGateConfig(enable_ruff=False, enable_mypy=False),
            **config,
        ),
    )
    return pipeline, adapter, bus, ws


def test_timed_out_cli_keeps_syntax_valid_in_scope_work(tmp_path: Path) -> None:
    calls: list[str] = []

    def runner(seat_id, argv, cwd, stdin, hard_to, idle_to):
        calls.append(seat_id)
        (cwd / "src" / "calc.py").write_text(VALID, encoding="utf-8")
        return RawCLIRunOutcome(
            returncode=1, stdout="", stderr="", duration_ms=300_000, timed_out=True
        )

    pipeline, adapter, bus, ws = _pipeline(tmp_path, runner)
    result = pipeline.run("Implement calc.add", run_id="r")
    assert result.status == "completed", result.message
    assert calls == ["cli_antigravity"]  # no restart on the next seat
    assert not adapter.api_coder_called
    kept = [e for e in bus.events if e.event_type == "CLI_PARTIAL_WORK_KEPT"]
    assert kept and kept[0].data["files"] == ["src/calc.py"]
    assert "return a + b" in (ws / "src" / "calc.py").read_text(encoding="utf-8")


def test_timed_out_cli_with_broken_file_is_rolled_back_and_fails_over(tmp_path: Path) -> None:
    calls: list[str] = []

    def runner(seat_id, argv, cwd, stdin, hard_to, idle_to):
        calls.append(seat_id)
        if seat_id == "cli_antigravity":
            (cwd / "src" / "calc.py").write_text("def add(a, b:\n", encoding="utf-8")
            return RawCLIRunOutcome(
                returncode=1, stdout="", stderr="", duration_ms=300_000, timed_out=True
            )
        assert not (cwd / "src" / "calc.py").exists()
        (cwd / "src" / "calc.py").write_text(VALID, encoding="utf-8")
        return RawCLIRunOutcome(returncode=0, stdout="done", stderr="", duration_ms=900)

    pipeline, _, bus, _ = _pipeline(tmp_path, runner)
    result = pipeline.run("Implement calc.add", run_id="r")
    assert result.status == "completed", result.message
    assert calls == ["cli_antigravity", "cli_codex"]
    assert all(e.event_type != "CLI_PARTIAL_WORK_KEPT" for e in bus.events)


def test_cli_hard_timeout_is_capped_by_remaining_coder_time(tmp_path: Path) -> None:
    limits: list[tuple[float, float]] = []

    def runner(seat_id, argv, cwd, stdin, hard_to, idle_to):
        limits.append((hard_to, idle_to))
        (cwd / "src" / "calc.py").write_text(VALID, encoding="utf-8")
        return RawCLIRunOutcome(returncode=0, stdout="done", stderr="", duration_ms=900)

    pipeline, _, _, _ = _pipeline(tmp_path, runner, max_coder_phase_sec=120.0)
    assert pipeline.run("Implement calc.add", run_id="r").status == "completed"
    hard, idle = limits[0]
    assert 60.0 <= hard <= 120.0  # not the seat's 300 s default
    assert idle <= hard


def test_cli_is_skipped_when_too_little_time_remains(tmp_path: Path) -> None:
    def runner(seat_id, argv, cwd, stdin, hard_to, idle_to):  # pragma: no cover
        raise AssertionError("a CLI session must not start with < 60 s left")

    pipeline, adapter, bus, _ = _pipeline(tmp_path, runner, max_coder_phase_sec=30.0)
    result = pipeline.run("Implement calc.add", run_id="r")
    assert result.status == "completed", result.message
    assert adapter.api_coder_called
    assert any(
        e.event_type == "WORKER_FAILOVER" and e.data.get("failure_kind") == "insufficient_time"
        for e in bus.events
    )


def test_one_rule_decides_which_stops_keep_the_workspace() -> None:
    node = TaskNode(id="n", title="N", description="D")
    assert preserving_failure_origin(node) == "unknown"
    node.last_failure = NodeFailureRecord(round_num=1, source="coder", summary="boom")
    assert preserving_failure_origin(node) == "coder"
    assert not preserves_work("coder")
    for marker in PRESERVED_RECOVERY_MARKERS:
        node.verification_evidence["recovery_preserved"] = marker
        assert preserving_failure_origin(node) == marker
        assert preserves_work(marker)
    assert preserves_work("environment")
    assert preserves_work("coder", "ModuleNotFoundError: No module named 'pytest'")
