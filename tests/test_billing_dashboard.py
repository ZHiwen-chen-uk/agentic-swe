"""Tests for Tier-3 BillingService, BalanceCalibrationStore, and DashboardServer."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentic_swe.config import AppConfig, ModelConfig, ModelsRegistry
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.core.cost_tracker import CostTracker, TokenUsage
from agentic_swe.core.event_bus import EventBus
from agentic_swe.dashboard.server import DashboardApp, DashboardServer


def _make_registry() -> ModelsRegistry:
    return ModelsRegistry.model_validate(
        {
            "models": {
                "gemini-2.5-pro": {
                    "provider": "gemini",
                    "model_id": "gemini-2.5-pro",
                    "api_key_env": "GEMINI_API_KEY",
                    "pricing_per_1m": {"input": 1.25, "output": 10.0, "cache_read": 0.31},
                },
                "gemini-2.5-flash": {
                    "provider": "gemini",
                    "model_id": "gemini-2.5-flash",
                    "api_key_env": "GEMINI_API_KEY",
                    "pricing_per_1m": {"input": 0.15, "output": 0.60, "cache_read": 0.04},
                },
                "claude-sonnet": {
                    "provider": "anthropic",
                    "model_id": "claude-sonnet-4",
                    "api_key_env": "ANTHROPIC_API_KEY",
                    "pricing_per_1m": {"input": 3.0, "output": 15.0, "cache_read": 0.30},
                    "billing": {"warn_threshold_usd": 5.0},
                },
                "local-qwen": {
                    "provider": "openai_compatible",
                    "model_id": "qwen2.5-coder:32b",
                    "base_url": "http://127.0.0.1:11434/v1",
                    "pricing_per_1m": {"input": 0.0, "output": 0.0},
                },
            },
            "roles": {
                "architect": {"primary": "gemini-2.5-pro"},
                "coder": {"primary": "claude-sonnet"},
                "tester": {"primary": "gemini-2.5-flash"},
            },
        }
    )


def test_model_config_billing_account_grouping_and_default_urls() -> None:
    registry = _make_registry()
    assert registry.get_model("gemini-2.5-pro").resolve_account_id() == "gemini"
    assert registry.get_model("gemini-2.5-flash").resolve_account_id() == "gemini"
    assert (
        registry.get_model("gemini-2.5-pro").resolve_billing_url()
        == "https://aistudio.google.com/spend"
    )
    assert registry.get_model("claude-sonnet").resolve_account_id() == "anthropic"
    assert registry.get_model("local-qwen").is_local_free() is True
    assert registry.get_model("local-qwen").resolve_account_id() == "local"

    # OpenRouter & DeepSeek openai_compatible auto-inference
    or_cfg = ModelConfig(
        alias="or-sonnet",
        provider="openai_compatible",
        model_id="anthropic/claude-sonnet",
        base_url="https://openrouter.ai/api/v1",
    )
    ds_cfg = ModelConfig(
        alias="ds-chat",
        provider="openai_compatible",
        model_id="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
    )
    assert or_cfg.resolve_account_id() == "openrouter"
    assert or_cfg.resolve_billing_url() == "https://openrouter.ai/credits"
    assert ds_cfg.resolve_account_id() == "deepseek"
    assert ds_cfg.resolve_billing_url() == "https://platform.deepseek.com/usage"


def test_billing_service_shared_wallet_deduction_cache_savings_and_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_secret = "AIzaSyDummySecretValueNeverExpose1234567"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    registry = _make_registry()
    now = datetime(2026, 11, 25, 18, 0, 0, tzinfo=UTC)
    cal_ts = (now - timedelta(hours=2)).isoformat()
    before_cal_ts = (now - timedelta(hours=5)).isoformat()
    after_cal_ts_1 = (now - timedelta(hours=1)).isoformat()
    after_cal_ts_2 = (now - timedelta(minutes=20)).isoformat()

    # Write mixed EventBus events.jsonl + direct CostTracker *_costs.jsonl
    run1_events = tmp_path / "runs" / "r1" / "events.jsonl"
    run1_events.parent.mkdir(parents=True)
    raw_lines = [
        # Pre-calibration tick on gemini-2.5-pro ($2.00) -> counts in total/today, NOT deducted from calibrated balance!
        {
            "event_id": "ev_pre",
            "event_type": "COST_TICK",
            "timestamp": before_cal_ts,
            "run_id": "r1",
            "role": "architect",
            "cost_usd": 2.0,
            "tokens": {
                "input": 800_000,
                "cache_read": 0,
                "cache_write": 0,
                "output": 100_000,
                "reasoning": 0,
            },
            "data": {
                "model_alias": "gemini-2.5-pro",
                "provider": "gemini",
                "model_id": "gemini-2.5-pro",
                "latency_ms": 500,
                "success": True,
            },
        },
        # Post-calibration tick on gemini-2.5-pro ($1.50) with 1M cached reads -> saves (1.25 - 0.31) = $0.94!
        {
            "event_id": "ev_post_pro",
            "event_type": "COST_TICK",
            "timestamp": after_cal_ts_1,
            "run_id": "r1",
            "role": "architect",
            "cost_usd": 1.5,
            "tokens": {
                "input": 200_000,
                "cache_read": 1_000_000,
                "cache_write": 0,
                "output": 94_000,
                "reasoning": 0,
            },
            "data": {
                "model_alias": "gemini-2.5-pro",
                "provider": "gemini",
                "model_id": "gemini-2.5-pro",
                "latency_ms": 400,
                "success": True,
            },
        },
        # Post-calibration tick on gemini-2.5-flash ($0.50) -> shares SAME "gemini" wallet!
        {
            "event_id": "ev_post_flash",
            "event_type": "COST_TICK",
            "timestamp": after_cal_ts_2,
            "run_id": "r1",
            "role": "tester",
            "cost_usd": 0.5,
            "tokens": {
                "input": 100_000,
                "cache_read": 0,
                "cache_write": 0,
                "output": 50_000,
                "reasoning": 0,
            },
            "data": {
                "model_alias": "gemini-2.5-flash",
                "provider": "gemini",
                "model_id": "gemini-2.5-flash",
                "latency_ms": 150,
                "success": True,
            },
        },
    ]
    run1_events.write_text("\n".join(json.dumps(row) for row in raw_lines) + "\n", encoding="utf-8")

    # Also test CostTracker direct CostRecord file compatibility
    direct_ledger = tmp_path / "logs" / "direct_costs.jsonl"
    tracker = CostTracker(run_id="r2", ledger_path=direct_ledger)
    tracker.record(
        role="coder",
        model=registry.get_model("claude-sonnet"),
        usage=TokenUsage(input_tokens=100_000, cache_read_tokens=100_000, output_tokens=20_000),
        latency_ms=300,
    )

    store = BillingCalibrationStore(tmp_path / "billing_baselines.json")
    store.upsert(
        account_id="gemini",
        balance_usd=10.0,
        calibrated_at=cal_ts,
        warn_threshold_usd=3.0,
        note="Initial $10 credit",
    )

    service = BillingService(
        registry,
        calibration_store=store,
        scan_roots=[tmp_path / "runs", tmp_path / "logs"],
    )
    snap = service.build_snapshot(now=now)

    # Verify API secret is NEVER leaked into snapshot
    assert fake_secret not in snap.model_dump_json()

    acc_by_id = {a.account_id: a for a in snap.accounts}
    gem = acc_by_id["gemini"]
    assert gem.api_key_configured is True
    assert set(gem.models) == {"gemini-2.5-pro", "gemini-2.5-flash"}
    assert gem.total_spend_usd == pytest.approx(4.0, abs=1e-6)
    # Only post-calibration spend ($1.50 + $0.50 = $2.00) deducted from $10.00 -> $8.00 remaining!
    assert gem.spend_since_calibration_usd == pytest.approx(2.0, abs=1e-6)
    assert gem.estimated_remaining_usd == pytest.approx(8.0, abs=1e-6)
    assert gem.remaining_pct == pytest.approx(80.0, abs=0.1)
    assert gem.status == "healthy"
    assert gem.cache_savings_usd == pytest.approx(0.94, abs=1e-4)

    anth = acc_by_id["anthropic"]
    assert anth.api_key_configured is False
    assert anth.status == "uncalibrated"
    assert anth.calls == 1
    assert anth.total_spend_usd > 0

    local = acc_by_id["local"]
    assert local.is_local_free is True
    assert local.status == "free"

    # Now calibrate gemini low ($2.50 with warn=$3.00 -> after $2.00 spend, $0.50 <= 0.4*3.0 -> critical!)
    store.upsert(
        account_id="gemini", balance_usd=2.50, calibrated_at=cal_ts, warn_threshold_usd=3.0
    )
    snap_crit = service.build_snapshot(now=now)
    gem_crit = next(a for a in snap_crit.accounts if a.account_id == "gemini")
    assert gem_crit.estimated_remaining_usd == pytest.approx(0.5, abs=1e-6)
    assert gem_crit.status == "critical"


def test_dashboard_http_server_summary_calibrate_and_security(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = AppConfig.load(project_root=project_root)

    # Seed one EventBus COST_TICK inside tmp_path
    events_file = tmp_path / "runs" / "demo" / "events.jsonl"
    bus = EventBus(run_id="demo", events_path=events_file)
    tracker = CostTracker(run_id="demo", on_record=bus.emit_cost_record)
    tracker.record(
        role="architect",
        model=cfg.registry.get_model("gemini-3.1-pro"),
        usage=TokenUsage(input_tokens=10_000, cache_read_tokens=40_000, output_tokens=2_000),
        latency_ms=210,
        node_id="n1",
    )

    store = BillingCalibrationStore(tmp_path / "billing_baselines.json")
    service = BillingService(cfg.registry, calibration_store=store, scan_roots=[tmp_path / "runs"])
    app = DashboardApp(service)

    # 1. HTML dashboard served cleanly
    r_html = app.handle("GET", "/")
    assert r_html.status == 200
    assert "Agentic SWE" in r_html.text

    # 2. Health endpoint
    r_health = app.handle("GET", "/api/health")
    assert r_health.status == 200
    assert r_health.json()["ok"] is True

    # 3. Initial summary reflects project models.yaml + seeded COST_TICK
    r_sum = app.handle("GET", "/api/billing/summary?days=14&limit=20")
    assert r_sum.status == 200
    body = r_sum.json()
    assert body["total_calls"] == 1
    assert any(a["account_id"] == "gemini" for a in body["accounts"])

    # 4. Reject unsafe javascript: URL on calibrate
    r_bad = app.handle(
        "POST",
        "/api/billing/calibrate",
        json.dumps(
            {
                "account_id": "gemini",
                "balance_usd": 15.0,
                "billing_url": "javascript:alert(1)",
            }
        ).encode("utf-8"),
    )
    assert r_bad.status == 400

    # 5. Valid calibration persists and returns updated snapshot
    r_cal = app.handle(
        "POST",
        "/api/billing/calibrate",
        json.dumps(
            {
                "account_id": "gemini",
                "balance_usd": 25.0,
                "warn_threshold_usd": 5.0,
                "monthly_budget_usd": 50.0,
                "billing_url": "https://aistudio.google.com/spend",
                "note": "Calibrated from console",
            }
        ).encode("utf-8"),
    )
    assert r_cal.status == 200
    cal_data = r_cal.json()
    assert cal_data["ok"] is True
    gem_acc = next(a for a in cal_data["snapshot"]["accounts"] if a["account_id"] == "gemini")
    assert gem_acc["baseline_balance_usd"] == 25.0
    assert gem_acc["estimated_remaining_usd"] == 25.0
    assert gem_acc["status"] == "healthy"
    assert (tmp_path / "billing_baselines.json").is_file()

    # 6. Delete calibration cleanly resets account back to uncalibrated
    r_del = app.handle("DELETE", "/api/billing/calibrate/gemini")
    assert r_del.status == 200
    assert r_del.json()["deleted"] is True
    gem_reset = next(a for a in r_del.json()["snapshot"]["accounts"] if a["account_id"] == "gemini")
    assert gem_reset["status"] == "uncalibrated"
    assert gem_reset["baseline_balance_usd"] is None

    # 7. Unknown route returns 404 & DashboardServer binds and shuts down cleanly
    assert app.handle("GET", "/api/does-not-exist").status == 404
    with DashboardServer(service, host="127.0.0.1", port=0) as srv:
        assert srv.port > 0
        assert srv.url.startswith("http://127.0.0.1:")
