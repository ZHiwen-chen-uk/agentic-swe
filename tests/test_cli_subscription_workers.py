"""Tests for VIP Subscription CLI Workers, Rolling Quota Ledger, Zero-Stall Failover & APIs."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agentic_swe.config import AppConfig, ModelConfig
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.core.cli_workers import (
    CLISubscriptionManager,
    RawCLIRunOutcome,
    build_cli_command,
    classify_cli_failure,
    parse_cli_output,
    parse_cooldown_seconds,
)
from agentic_swe.core.cost_tracker import CostTracker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import BaseLLMAdapter, LLMRequest, LLMResponse, LLMRouter, ToolCall
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.knowledge.wiki_manager import WikiManager
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from tests.cockpit_assets import cockpit_bundle


def test_cli_output_parsers_and_rate_limit_classification() -> None:
    # 1. Codex NDJSON parsing
    codex_ndjson = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "t_1"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "Implemented src/calc.py cleanly."},
                }
            ),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 1200,
                        "cached_input_tokens": 800,
                        "output_tokens": 350,
                    },
                }
            ),
        ]
    )
    summary, in_t, out_t, cache_t = parse_cli_output("cli_codex", codex_ndjson)
    assert "src/calc.py" in summary
    assert (in_t, out_t, cache_t) == (1200, 350, 800)

    # 2. Claude JSON parsing
    claude_json = json.dumps(
        {
            "result": "Refactored module successfully.",
            "usage": {
                "input_tokens": 900,
                "cache_read_input_tokens": 400,
                "output_tokens": 250,
            },
        }
    )
    summary2, in2, out2, cache2 = parse_cli_output("cli_claude", claude_json)
    assert "Refactored" in summary2
    assert (in2, out2, cache2) == (900, 250, 400)

    # 3. Antigravity JSON parsing
    agy_json = json.dumps(
        {
            "response": "Added strict type annotations.",
            "usageMetadata": {
                "promptTokenCount": 500,
                "candidatesTokenCount": 180,
                "cachedContentTokenCount": 200,
            },
        }
    )
    summary3, in3, out3, cache3 = parse_cli_output("cli_antigravity", agy_json)
    assert "type annotations" in summary3
    assert (in3, out3, cache3) == (500, 180, 200)

    # 4. Rate-limit & reset duration extraction
    assert parse_cooldown_seconds("Rate limit reached, try again in 1 hour 15 minutes") == 4500
    assert parse_cooldown_seconds("Too many requests, resets in 20 minutes") == 1200
    assert parse_cooldown_seconds("Usage limit exceeded") == 1800

    kind, cd_sec, reason = classify_cli_failure(
        returncode=1,
        stdout="",
        stderr="Error 429: 5-hour limit reached, try again in 45 minutes.",
    )
    assert kind == "rate_limit"
    assert cd_sec == 2700
    assert "429" in reason

    auth_kind, auth_cd, _ = classify_cli_failure(
        returncode=1, stdout="", stderr="Not logged in. Please run `codex login`."
    )
    assert auth_kind == "auth_error"
    assert auth_cd == 600

    idle_kind, idle_cd, _ = classify_cli_failure(
        returncode=-1, stdout="", stderr="", idle_timed_out=True
    )
    assert idle_kind == "idle_timeout"
    assert idle_cd == 300


def test_cli_command_builders_and_rolling_quota_window(tmp_path: Path) -> None:
    cmd_codex, stdin_codex = build_cli_command("cli_codex", "/bin/codex", tmp_path, "do work")
    assert cmd_codex[:3] == ["/bin/codex", "exec", "--json"]
    assert "-s" in cmd_codex and "workspace-write" in cmd_codex
    assert cmd_codex[-1] == "-"
    assert stdin_codex == "do work"

    cmd_agy, stdin_agy = build_cli_command("cli_antigravity", "/bin/agy", tmp_path, "do work")
    assert "--output-format" in cmd_agy and "json" in cmd_agy
    assert "--mode" in cmd_agy and "accept-edits" in cmd_agy
    assert stdin_agy is None

    cmd_claude, stdin_claude = build_cli_command("cli_claude", "/bin/claude", tmp_path, "do work")
    assert "--permission-mode" in cmd_claude and "acceptEdits" in cmd_claude
    assert stdin_claude is None

    # Test rolling 5h window counting, default disabled claude, cooldown auto-expiry & persistence
    clock = [datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)]
    ledger_path = tmp_path / "cli_subscription_usage.json"
    mgr = CLISubscriptionManager(
        storage_path=ledger_path,
        binary_resolver_fn=lambda sid, _ov: f"/fake/{sid}",
        now_fn=lambda: clock[0],
    )
    snap0 = mgr.build_status_snapshot()
    by_id = {s["seat_id"]: s for s in snap0["seats"]}
    assert by_id["cli_antigravity"]["status"] == "ready"
    assert by_id["cli_codex"]["status"] == "ready"
    assert by_id["cli_claude"]["enabled"] is False
    assert by_id["cli_claude"]["status"] == "disabled"

    # Record usage and mark cooldown
    mgr.record_usage(
        seat_id="cli_codex",
        node_id="n1",
        success=True,
        duration_ms=1200,
        input_tokens=1000,
        output_tokens=200,
        cache_tokens=300,
    )
    mgr.mark_cooldown("cli_codex", duration_sec=1800, reason="HTTP 429 rate limit")

    # Reload from disk and verify persistence
    mgr2 = CLISubscriptionManager(
        storage_path=ledger_path,
        binary_resolver_fn=lambda sid, _ov: f"/fake/{sid}",
        now_fn=lambda: clock[0],
    )
    snap1 = {s["seat_id"]: s for s in mgr2.build_status_snapshot()["seats"]}
    assert snap1["cli_codex"]["status"] == "cooldown"
    assert snap1["cli_codex"]["window_calls"] == 1
    assert snap1["cli_codex"]["window_total_tokens"] == 1500
    assert snap1["cli_codex"]["cooldown_remaining_sec"] == 1800

    # Advance clock past 30m cooldown -> automatically returns to ready!
    clock[0] = clock[0] + timedelta(minutes=31)
    snap2 = {s["seat_id"]: s for s in mgr2.build_status_snapshot()["seats"]}
    assert snap2["cli_codex"]["status"] == "ready"
    assert snap2["cli_codex"]["cooldown_remaining_sec"] == 0

    # Advance clock past 5h rolling window -> window_calls drops to 0 while total_calls stays 1
    clock[0] = clock[0] + timedelta(hours=5)
    snap3 = {s["seat_id"]: s for s in mgr2.build_status_snapshot()["seats"]}
    assert snap3["cli_codex"]["window_calls"] == 0
    assert snap3["cli_codex"]["total_calls"] == 1


class _FailoverMockAdapter(BaseLLMAdapter):
    """Mock LLM adapter driving Architect, Tester, and fallback API Coder."""

    def __init__(self) -> None:
        self.api_coder_called = False
        self._steps: dict[str, int] = {}

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        sys_msg = request.messages[0].content if request.messages else ""
        if "Architect Agent" in sys_msg:
            role = "architect"
        elif "Coder Agent" in sys_msg:
            role = "coder"
        elif "Tester Agent" in sys_msg:
            role = "tester"
        else:
            role = model.alias
        self._steps[role] = self._steps.get(role, 0) + 1
        step = self._steps[role]

        if role == "architect":  # Architect
            return LLMResponse(
                content=json.dumps(
                    {
                        "summary": "Implement calc add function",
                        "nodes": [
                            {
                                "id": "n_calc",
                                "title": "Implement add",
                                "description": "Create src/calc.py with add(a, b)",
                                "target_files": ["src/calc.py"],
                                "test_files": ["tests/test_calc.py"],
                            }
                        ],
                    }
                )
            )
        if role == "coder":  # Standard API Coder fallback
            self.api_coder_called = True
            if step == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="api_c1",
                            name="create_file",
                            arguments={
                                "path": "src/calc.py",
                                "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                            },
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"summary": "API Coder fallback succeeded"}))
        if role == "tester":  # Tester
            if step == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="create_file",
                            arguments={
                                "path": "tests/test_calc.py",
                                "content": (
                                    "from calc import add\n\n"
                                    "def test_add() -> None:\n"
                                    "    assert add(2, 3) == 5\n"
                                ),
                            },
                        )
                    ]
                )
            return LLMResponse(
                content=json.dumps({"passed": True, "summary": "Contract tests created"})
            )
        return LLMResponse(content="{}")


def _init_git_repo(ws: Path) -> None:
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    (ws / "src" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "tests" / "test_locked.py").write_text(
        "def test_locked() -> None:\n    assert True\n", encoding="utf-8"
    )
    subprocess.run(["git", "init"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@local", "commit", "-m", "init"],
        cwd=str(ws),
        check=True,
        capture_output=True,
    )


def test_zero_stall_failover_cli_to_backup_cli_with_rollback_and_audit(tmp_path: Path) -> None:
    """Layer 2+3+4 test: 1st CLI writes partial garbage & hits 429 -> rolled back -> 2nd CLI wins & forbidden test edit is reverted!"""
    ws = tmp_path / "repo_a"
    ws.mkdir()
    _init_git_repo(ws)

    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    adapter = _FailoverMockAdapter()
    router = LLMRouter(
        registry=cfg.registry,
        cost_tracker=CostTracker(run_id="r_cli_failover", budget_usd=5.0),
        adapters={
            "anthropic": adapter,
            "openai": adapter,
            "gemini": adapter,
            "openai_compatible": adapter,
        },
    )

    calls: list[str] = []

    def _mock_cli_runner(
        seat_id: str,
        argv: list[str],
        cwd: Path,
        stdin_payload: str | None,
        hard_to: float,
        idle_to: float,
    ) -> RawCLIRunOutcome:
        calls.append(seat_id)
        if seat_id == "cli_antigravity":
            # Simulate partial dirty file written right before hitting 429 rate limit!
            (cwd / "src" / "calc.py").write_text("BROKEN PARTIAL SYNTAX (((", encoding="utf-8")
            (cwd / "src" / "stray_untracked.py").write_text("# junk\n", encoding="utf-8")
            return RawCLIRunOutcome(
                returncode=1,
                stdout="",
                stderr="Error 429: Quota exceeded, try again in 35 minutes.",
                duration_ms=420,
            )
        if seat_id == "cli_codex":
            # Verify atomic rollback already wiped the partial broken files from cli_antigravity!
            assert not (cwd / "src" / "calc.py").exists()
            assert not (cwd / "src" / "stray_untracked.py").exists()
            # Write valid src/calc.py AND attempt forbidden edit to tests/test_locked.py
            (cwd / "src" / "calc.py").write_text(
                "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
            )
            (cwd / "tests" / "test_locked.py").write_text("# TAMPERED!\n", encoding="utf-8")
            return RawCLIRunOutcome(
                returncode=0,
                stdout=json.dumps(
                    {
                        "type": "turn.completed",
                        "item": {"type": "agent_message", "text": "Codex CLI finished add()"},
                        "usage": {
                            "input_tokens": 600,
                            "output_tokens": 120,
                            "cached_input_tokens": 100,
                        },
                    }
                ),
                stderr="",
                duration_ms=980,
            )
        raise AssertionError(f"Unexpected CLI seat invoked: {seat_id}")

    cli_mgr = CLISubscriptionManager(
        storage_path=tmp_path / "cli_usage_a.json",
        runner_fn=_mock_cli_runner,
        binary_resolver_fn=lambda sid, _ov: f"/fake/{sid}",
    )
    bus = EventBus(run_id="r_cli_failover", events_path=tmp_path / "events_a.jsonl")
    pipeline = SerialPipeline(
        workspace_root=ws,
        router=router,
        config=PipelineConfig(
            max_fix_rounds=2,
            gate=IntegrationGateConfig(enable_ruff=False, enable_mypy=False),
        ),
        run_dir=tmp_path / "run_a",
        event_bus=bus,
        cli_worker_manager=cli_mgr,
    )

    result = pipeline.run("Implement calc.add", run_id="r_cli_failover")
    assert result.status == "completed", result.message
    assert calls == ["cli_antigravity", "cli_codex"]
    assert not adapter.api_coder_called

    # Verify Layer 4 Harness Audit restored the tampered locked test file!
    assert "assert True" in (ws / "tests" / "test_locked.py").read_text(encoding="utf-8")

    ev_types = [e.event_type for e in bus.events]
    assert "CLI_WORKER_COOLDOWN" in ev_types
    assert "WORKER_FAILOVER" in ev_types
    assert "AUDIT_VIOLATION" in ev_types

    snap = {s["seat_id"]: s for s in cli_mgr.build_status_snapshot()["seats"]}
    assert snap["cli_antigravity"]["status"] == "cooldown"
    assert snap["cli_codex"]["status"] == "ready"
    assert snap["cli_codex"]["window_calls"] == 1
    assert snap["cli_codex"]["window_total_tokens"] == 820


def test_zero_stall_failover_all_clis_exhausted_falls_back_to_api_coder(tmp_path: Path) -> None:
    """When every enabled VIP CLI hits rate limit / auth failure, pipeline seamlessly finishes via API CoderAgent!"""
    ws = tmp_path / "repo_b"
    ws.mkdir()
    _init_git_repo(ws)

    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    adapter = _FailoverMockAdapter()
    router = LLMRouter(
        registry=cfg.registry,
        cost_tracker=CostTracker(run_id="r_cli_to_api", budget_usd=5.0),
        adapters={
            "anthropic": adapter,
            "openai": adapter,
            "gemini": adapter,
            "openai_compatible": adapter,
        },
    )

    def _all_fail_runner(
        seat_id: str,
        argv: list[str],
        cwd: Path,
        stdin_payload: str | None,
        hard_to: float,
        idle_to: float,
    ) -> RawCLIRunOutcome:
        return RawCLIRunOutcome(
            returncode=1,
            stdout="",
            stderr="Rate limit reached: usage limit exceeded, try again in 30 minutes.",
            duration_ms=200,
        )

    cli_mgr = CLISubscriptionManager(
        storage_path=tmp_path / "cli_usage_b.json",
        runner_fn=_all_fail_runner,
        binary_resolver_fn=lambda sid, _ov: f"/fake/{sid}",
    )
    bus = EventBus(run_id="r_cli_to_api", events_path=tmp_path / "events_b.jsonl")
    pipeline = SerialPipeline(
        workspace_root=ws,
        router=router,
        config=PipelineConfig(
            max_fix_rounds=2,
            gate=IntegrationGateConfig(enable_ruff=False, enable_mypy=False),
        ),
        run_dir=tmp_path / "run_b",
        event_bus=bus,
        cli_worker_manager=cli_mgr,
    )

    result = pipeline.run("Implement calc.add via API failover", run_id="r_cli_to_api")
    assert result.status == "completed", result.message
    assert adapter.api_coder_called is True

    snap = {s["seat_id"]: s for s in cli_mgr.build_status_snapshot()["seats"]}
    assert snap["cli_antigravity"]["status"] == "cooldown"
    assert snap["cli_codex"]["status"] == "cooldown"

    failovers = [e for e in bus.events if e.event_type == "WORKER_FAILOVER"]
    assert any(e.data.get("to_worker_id") == "station_coder" for e in failovers)


def test_dashboard_cli_workers_endpoints_and_ui_elements(tmp_path: Path) -> None:
    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    cfg.paths.workspace_root = tmp_path / "ws_state"
    cfg.paths.workspace_root.mkdir(parents=True, exist_ok=True)
    service = BillingService(
        registry=cfg.registry,
        calibration_store=BillingCalibrationStore(tmp_path / "cal.json"),
        scan_roots=[tmp_path],
    )
    runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=service,
        wiki_manager=WikiManager(
            project_wiki_dir=tmp_path / "pw",
            global_wiki_dir=tmp_path / "gw",
        ),
    )
    app = DashboardApp(service, runtime=runtime)

    # 1. GET /api/cli_workers/status
    st_resp = app.handle("GET", "/api/cli_workers/status")
    assert st_resp.status == 200
    st_data = st_resp.json()
    seat_ids = [s["seat_id"] for s in st_data["seats"]]
    assert seat_ids == ["cli_antigravity", "cli_codex", "cli_claude"]
    claude_seat = next(s for s in st_data["seats"] if s["seat_id"] == "cli_claude")
    assert claude_seat["enabled"] is False

    # 2. POST /api/cli_workers/configure (enable Claude, set limit, trigger + clear cooldown)
    cfg_resp = app.handle(
        "POST",
        "/api/cli_workers/configure",
        json.dumps(
            {
                "seat_id": "cli_claude",
                "enabled": True,
                "window_limit": 60,
                "trigger_cooldown_sec": 900,
                "cooldown_reason": "测试冷却保护",
            }
        ).encode("utf-8"),
    )
    assert cfg_resp.status == 200
    cfg_data = cfg_resp.json()
    claude_after = next(s for s in cfg_data["cli_workers"]["seats"] if s["seat_id"] == "cli_claude")
    assert claude_after["enabled"] is True
    assert claude_after["window_limit"] == 60
    assert claude_after["cooldown_remaining_sec"] > 0

    clear_resp = app.handle(
        "POST",
        "/api/cli_workers/configure",
        json.dumps({"seat_id": "cli_claude", "clear_cooldown": True}).encode("utf-8"),
    )
    assert clear_resp.status == 200
    claude_cleared = next(
        s for s in clear_resp.json()["cli_workers"]["seats"] if s["seat_id"] == "cli_claude"
    )
    assert claude_cleared["cooldown_remaining_sec"] == 0

    # 3. POST /api/cli_workers/mode switches priority between cli_first and api_first
    assert st_data["routing_mode"] == "cli_first"
    mode_resp = app.handle(
        "POST",
        "/api/cli_workers/mode",
        json.dumps({"routing_mode": "api_first"}).encode("utf-8"),
    )
    assert mode_resp.status == 200
    assert mode_resp.json()["routing_mode"] == "api_first"
    assert mode_resp.json()["cli_workers"]["routing_mode"] == "api_first"

    # 4. GET /api/cockpit/roster embeds cli_workers with persisted routing_mode
    roster_resp = app.handle("GET", "/api/cockpit/roster")
    assert roster_resp.status == 200
    assert roster_resp.json()["cli_workers"]["routing_mode"] == "api_first"

    # 5. Cockpit HTML contains all new VIP CLI seats, priority toggle & side-facing QA layout
    html = cockpit_bundle(app)
    for token in (
        "cliSeatModal",
        "wheelVipStrip",
        "vipCliBillingGrid",
        "tierVipCli",
        "routingModeBar",
        "modeCliFirstBtn",
        "modeApiFirstBtn",
        "switchRoutingMode",
        "CLI_WORKER_COOLDOWN",
        "WORKER_FAILOVER",
        "会员 CLI 编码专席",
    ):
        assert token in html


def test_api_first_mode_runs_api_coder_before_vip_clis(tmp_path: Path) -> None:
    """When user picks api_first, API Coder executes directly without invoking ready VIP CLIs."""
    ws = tmp_path / "repo_api_first"
    ws.mkdir()
    _init_git_repo(ws)

    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    adapter = _FailoverMockAdapter()
    router = LLMRouter(
        registry=cfg.registry,
        cost_tracker=CostTracker(run_id="r_api_first", budget_usd=5.0),
        adapters={
            "anthropic": adapter,
            "openai": adapter,
            "gemini": adapter,
            "openai_compatible": adapter,
        },
    )

    cli_invocations: list[str] = []

    def _should_not_run(
        seat_id: str,
        argv: list[str],
        cwd: Path,
        stdin_payload: str | None,
        hard_to: float,
        idle_to: float,
    ) -> RawCLIRunOutcome:
        cli_invocations.append(seat_id)
        return RawCLIRunOutcome(returncode=0, stdout="", stderr="", duration_ms=10)

    cli_mgr = CLISubscriptionManager(
        storage_path=tmp_path / "cli_usage_api_first.json",
        runner_fn=_should_not_run,
        binary_resolver_fn=lambda sid, _ov: f"/fake/{sid}",
    )
    cli_mgr.set_routing_mode("api_first")
    assert cli_mgr.get_routing_mode() == "api_first"

    bus = EventBus(run_id="r_api_first", events_path=tmp_path / "events_api_first.jsonl")
    pipeline = SerialPipeline(
        workspace_root=ws,
        router=router,
        config=PipelineConfig(
            max_fix_rounds=2,
            gate=IntegrationGateConfig(enable_ruff=False, enable_mypy=False),
        ),
        run_dir=tmp_path / "run_api_first",
        event_bus=bus,
        cli_worker_manager=cli_mgr,
    )

    result = pipeline.run("Implement calc.add using API first", run_id="r_api_first")
    assert result.status == "completed", result.message
    assert adapter.api_coder_called is True
    assert cli_invocations == []
