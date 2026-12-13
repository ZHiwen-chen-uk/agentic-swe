"""Unit & integration tests for Agent HUD official quotas, live balances, and all-machine ledger."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agentic_swe.config import (
    AppConfig,
    ModelBillingConfig,
    ModelConfig,
    ModelPricing,
    ModelsRegistry,
)
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.core.cli_workers import CLISubscriptionManager
from agentic_swe.core.hud_accounts import (
    iso_utc,
    probe_live_balances,
    read_antigravity_quota,
    read_claude_quota,
    read_codex_quota,
)
from agentic_swe.core.hud_ledger import AgentHudService, HudSqliteLedger
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from tests.cockpit_assets import cockpit_bundle


def _make_test_registry() -> ModelsRegistry:
    return ModelsRegistry(
        models={
            "deepseek-chat": ModelConfig(
                provider="openai_compatible",
                model_id="deepseek-chat",
                api_key_env="DEEPSEEK_API_KEY",
                base_url="https://api.deepseek.com/v1",
                pricing_per_1m=ModelPricing(
                    input=0.27, output=1.1, cache_read=0.07, cache_write=0.27
                ),
            ),
            "or-claude": ModelConfig(
                provider="openai_compatible",
                model_id="anthropic/claude-sonnet-4.5",
                api_key_env="OPENROUTER_API_KEY",
                base_url="https://openrouter.ai/api/v1",
                pricing_per_1m=ModelPricing(
                    input=3.0, output=15.0, cache_read=0.3, cache_write=3.75
                ),
            ),
            "relay-gpt": ModelConfig(
                provider="openai_compatible",
                model_id="gpt-5.4",
                api_key_env="MY_RELAY_KEY",
                base_url="https://relay.example.com/v1",
                pricing_per_1m=ModelPricing(input=2.0, output=8.0),
                billing=ModelBillingConfig(account_group="my_relay"),
            ),
        },
        roles={},
    )


def test_claude_quota_fresh_cache_skips_subprocess_and_stale_falls_back(tmp_path: Path) -> None:
    now = datetime(2026, 12, 4, 18, 0, 0, tzinfo=UTC)
    now_ms = int(now.timestamp() * 1000)
    reset_5h = iso_utc(now + timedelta(hours=3))
    reset_7d = iso_utc(now + timedelta(days=4))

    claude_json = tmp_path / ".claude.json"
    claude_json.write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": "acc-123",
                    "emailAddress": "dev@example.com",
                    "organizationType": "claude_max",
                    "userRateLimitTier": "default_claude_max_5x",
                },
                "cachedUsageUtilization": {
                    "accountUuid": "acc-123",
                    "fetchedAtMs": now_ms - 15_000,
                    "utilization": {
                        "five_hour": {"utilization": 42.5, "resets_at": reset_5h},
                        "seven_day": {"utilization": 76.0, "resets_at": reset_7d},
                        "seven_day_opus": {"utilization": 91.0, "resets_at": reset_7d},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    called = False

    def _forbid_probe(*_args: Any) -> tuple[int, str, str]:
        nonlocal called
        called = True
        return 1, "", "should not run"

    res = read_claude_quota(home_dir=tmp_path, now=now, probe_fn=_forbid_probe)
    assert not called, "Fresh <60s cachedUsageUtilization must not spawn claude subprocess"
    assert res.source == "claude_cache"
    assert res.plan == "max_5x"
    assert res.account_label == "dev@example.com"
    assert res.status == "critical"  # 91% opus window >= 90%
    assert res.tightest_used_pct == 91.0
    assert res.shortest_used_pct == 42.5
    assert [w.short_label for w in res.windows] == ["5h", "7d", "Opus 7d"]

    # Make cache 10 minutes old -> engine probe runs and succeeds
    fake_bin = tmp_path / "claude.cmd"
    fake_bin.write_text("@echo off\n", encoding="utf-8")

    def _mock_engine_probe(
        argv: list[str], stdin_text: str | None, _env: dict[str, str], _timeout: float
    ) -> tuple[int, str, str]:
        assert "--input-format" in argv
        assert stdin_text is not None and '"get_usage"' in stdin_text
        reply = {
            "type": "control_response",
            "response": {
                "subtype": "success",
                "response": {
                    "rate_limits_available": True,
                    "rate_limits": {
                        "five_hour": {"utilization": 18.0, "resets_at": reset_5h},
                        "seven_day": {"utilization": 55.0, "resets_at": reset_7d},
                    },
                },
            },
        }
        return 0, json.dumps(reply) + "\n", ""

    res2 = read_claude_quota(
        home_dir=tmp_path,
        binary_override=str(fake_bin),
        now=now + timedelta(minutes=10),
        probe_fn=_mock_engine_probe,
    )
    assert res2.source == "claude_engine"
    assert res2.status == "healthy"
    assert res2.tightest_used_pct == 55.0


def test_codex_quota_app_server_and_session_log_fallback(tmp_path: Path) -> None:
    now = datetime(2026, 12, 4, 18, 0, 0, tzinfo=UTC)
    codex_home = tmp_path / ".codex"
    day_dir = codex_home / "sessions" / "2026" / "12" / "04"
    day_dir.mkdir(parents=True)
    rollout = day_dir / "rollout-2026-12-04T17-55-00-abc.jsonl"
    rollout.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session_meta",
                        "payload": {"id": "sess-1", "creator_account_id": "ws-1"},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": iso_utc(now - timedelta(minutes=3)),
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "rate_limits": {
                                "limit_id": "codex",
                                "plan_type": "plus",
                                "primary": {
                                    "used_percent": 34.0,
                                    "window_minutes": 300,
                                    "resets_at": iso_utc(now + timedelta(hours=2)),
                                },
                                "secondary": {
                                    "used_percent": 72.0,
                                    "window_minutes": 10080,
                                    "resets_at": iso_utc(now + timedelta(days=5)),
                                },
                            },
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Without binary or engine login, session log fallback still yields live 5h & 7d windows
    fallback_res = read_codex_quota(
        home_dir=tmp_path,
        codex_home=codex_home,
        allow_engine_probe=False,
        now=now,
    )
    assert fallback_res.source == "codex_session_log"
    assert fallback_res.plan == "plus"
    assert fallback_res.status == "warning"  # 72% >= 70%
    assert [w.short_label for w in fallback_res.windows] == ["5h", "7d"]
    assert fallback_res.windows[0].used_pct == 34.0
    assert fallback_res.windows[1].used_pct == 72.0


def test_antigravity_quota_only_runs_on_explicit_refresh_and_ignores_1970_reset(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 4, 18, 0, 0, tzinfo=UTC)
    cache_file = tmp_path / "antigravity_usage_cache.json"
    fake_agy = tmp_path / "agy.exe"
    fake_agy.write_bytes(b"MZ" + b"\x00" * 100_000)

    calls = 0

    def _mock_agy_probe(
        argv: list[str], _stdin: str | None, _env: dict[str, str], _timeout: float
    ) -> tuple[int, str, str]:
        nonlocal calls
        calls += 1
        assert argv[1:] == ["-p", "/usage", "--output-format", "json"]
        payload = {
            "status": "SUCCESS",
            "command": {
                "name": "usage",
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "name": "Weekly Limit Remaining",
                                    "window": "weekly",
                                    "remaining_fraction": 0.25,
                                    "reset_time": iso_utc(now + timedelta(days=2)),
                                },
                                {
                                    "id": "gemini-5h",
                                    "name": "Five Hour Limit Remaining",
                                    "window": "5h",
                                    "remaining_fraction": 1.0,
                                    "reset_time": "1970-01-01T00:00:00Z",
                                },
                            ],
                        }
                    ]
                },
            },
        }
        return 0, json.dumps(payload), ""

    # Background pass (explicit_refresh=False) must NOT invoke `agy`
    idle_read = read_antigravity_quota(
        cache_path=cache_file,
        binary_override=str(fake_agy),
        explicit_refresh=False,
        now=now,
        probe_fn=_mock_agy_probe,
    )
    assert calls == 0
    assert idle_read.windows == []

    # Explicit user refresh runs `agy -p /usage --output-format json` and caches result
    live_read = read_antigravity_quota(
        cache_path=cache_file,
        binary_override=str(fake_agy),
        explicit_refresh=True,
        now=now,
        probe_fn=_mock_agy_probe,
    )
    assert calls == 1
    assert len(live_read.windows) == 2
    assert live_read.windows[0].used_pct == 75.0
    assert live_read.windows[1].used_pct == 0.0
    assert live_read.windows[1].reset_at is None  # 1970 epoch filtered out


def test_live_api_and_newapi_relay_balance_probers(monkeypatch: Any) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test-123456")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-123456")
    monkeypatch.setenv("MY_RELAY_KEY", "sk-relay-test-123456")
    reg = _make_test_registry()

    def _fake_http(
        url: str, headers: dict[str, str], _timeout: float
    ) -> tuple[int, dict[str, Any] | None]:
        if url == "https://api.deepseek.com/user/balance":
            assert headers.get("Authorization") == "Bearer sk-deepseek-test-123456"
            return 200, {
                "is_available": True,
                "balance_infos": [
                    {
                        "currency": "CNY",
                        "total_balance": "58.40",
                        "granted_balance": "0.00",
                        "topped_up_balance": "58.40",
                    }
                ],
            }
        if url == "https://openrouter.ai/api/v1/credits":
            return 200, {"data": {"total_credits": 25.0, "total_usage": 10.25}}
        if url == "https://relay.example.com/api/status":
            return 200, {
                "data": {
                    "quota_per_unit": 500_000.0,
                    "quota_display_type": "USD",
                    "system_name": "Ember Relay",
                }
            }
        if url == "https://relay.example.com/api/usage/token/":
            return 200, {"data": {"total_available": 3_500_000.0, "unlimited_quota": False}}
        return 404, None

    bals = probe_live_balances(reg, http_get_fn=_fake_http)
    assert bals["deepseek"].currency == "CNY"
    assert bals["deepseek"].amount == 58.4
    assert bals["openrouter"].currency == "USD"
    assert bals["openrouter"].amount == 14.75
    assert bals["my_relay"].source_kind == "newapi_relay"
    assert bals["my_relay"].label == "Ember Relay"
    assert bals["my_relay"].amount == 7.0


def test_incremental_external_transcript_scanner_and_burn_rate_math(tmp_path: Path) -> None:
    now = datetime(2026, 12, 4, 18, 0, 0, tzinfo=UTC)
    home = tmp_path / "home"
    claude_proj = home / ".claude" / "projects" / "demo-app"
    codex_sess = home / ".codex" / "sessions" / "2026" / "12" / "04"
    claude_proj.mkdir(parents=True)
    codex_sess.mkdir(parents=True)

    # 1. Claude transcript with two streaming chunks sharing the SAME message.id -> must count ONCE!
    c_log = claude_proj / "sess-claude-1.jsonl"
    c_log.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "c-sess-1",
                        "timestamp": iso_utc(now - timedelta(minutes=30)),
                        "message": {
                            "id": "msg_01",
                            "model": "claude-opus-4-6",
                            "usage": {
                                "input_tokens": 1000,
                                "output_tokens": 120,
                                "cache_read_input_tokens": 4000,
                                "cache_creation_input_tokens": 500,
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "c-sess-1",
                        "timestamp": iso_utc(now - timedelta(minutes=30)),
                        "message": {
                            "id": "msg_01",
                            "model": "claude-opus-4-6",
                            "usage": {
                                "input_tokens": 1000,
                                "output_tokens": 500,
                                "cache_read_input_tokens": 4000,
                                "cache_creation_input_tokens": 500,
                            },
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Codex rollout with cumulative total_token_usage across two turns
    x_log = codex_sess / "rollout-2026-12-04-1.jsonl"
    x_log.write_text(
        "\n".join(
            [
                json.dumps(
                    {"type": "session_meta", "payload": {"id": "x-sess-1", "model": "gpt-5.4"}}
                ),
                json.dumps(
                    {
                        "timestamp": iso_utc(now - timedelta(minutes=20)),
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {
                                    "input_tokens": 3000,
                                    "cached_input_tokens": 2000,
                                    "cache_write_input_tokens": 0,
                                    "output_tokens": 400,
                                    "reasoning_output_tokens": 100,
                                }
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": iso_utc(now - timedelta(minutes=10)),
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {
                                    "input_tokens": 5500,
                                    "cached_input_tokens": 4000,
                                    "cache_write_input_tokens": 0,
                                    "output_tokens": 900,
                                    "reasoning_output_tokens": 250,
                                }
                            },
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ledger = HudSqliteLedger(tmp_path / "hud_ledger.sqlite3")
    indexed, pending = ledger.scan_external_transcripts(home_dir=home, now=now)
    assert indexed == 2
    assert pending == 0

    bars, tok_24h, usd_24h, ext = ledger.query_analytics(
        swe_ticks=[],
        vendors=[],
        indexed_files=indexed,
        pending_files=pending,
        now=now,
    )
    # Claude: 1000 + 500 + 4000 + 500 = 6000; Codex: 5500 total_in (1500 uncached + 4000 cached) + 900 out = 6400
    assert tok_24h == 12_400
    assert usd_24h > 0.0
    assert len(bars) == 24
    by_src = {s.source: s for s in ext.sources}
    assert by_src["claude"].today_tokens == 6000
    assert by_src["codex"].today_tokens == 6400

    # Append one more line to Codex log -> incremental seek reads ONLY the new delta!
    with x_log.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "timestamp": iso_utc(now - timedelta(minutes=2)),
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 6500,
                                "cached_input_tokens": 4500,
                                "cache_write_input_tokens": 0,
                                "output_tokens": 1100,
                                "reasoning_output_tokens": 250,
                            }
                        },
                    },
                }
            )
            + "\n"
        )
    ledger.scan_external_transcripts(home_dir=home, now=now)
    _, tok_after, _, _ = ledger.query_analytics(
        swe_ticks=[], vendors=[], indexed_files=2, pending_files=0, now=now
    )
    assert tok_after == 12_400 + 1200  # +1000 input (+500 uncached, +500 cache) + 200 output

    # Verify burn-rate & before-reset forecast across two quota samples
    claude_json = home / ".claude.json"
    reset_5h = iso_utc(now + timedelta(hours=3))  # 2h into a 5h cycle (40% expected budget)
    for step_dt, used_val in ((now - timedelta(minutes=30), 50.0), (now, 65.0)):
        claude_json.write_text(
            json.dumps(
                {
                    "oauthAccount": {"accountUuid": "u1", "organizationType": "claude_pro"},
                    "cachedUsageUtilization": {
                        "accountUuid": "u1",
                        "fetchedAtMs": int(step_dt.timestamp() * 1000) - 5000,
                        "utilization": {
                            "five_hour": {"utilization": used_val, "resets_at": reset_5h}
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        r = read_claude_quota(home_dir=home, allow_engine_probe=False, now=step_dt)
        enriched = ledger.record_and_enrich_quotas([r], now=step_dt)

    win = enriched[0].windows[0]
    # +15% over 0.5h => 30.0%/h burn rate; 35% remaining => exhausts in ~1.16h (< 3h reset) -> before_reset=True!
    assert win.burn_rate_pct_per_hour == 30.0
    assert win.before_reset is True
    assert win.expected_used_pct == 40.0
    assert win.pace_status == "ahead"


def test_dashboard_hud_endpoints_and_proactive_cli_seat_failover(tmp_path: Path) -> None:
    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    cfg.paths.workspace_root = tmp_path / ".agent_workspace"
    cfg.paths.ensure_dirs()

    cli_mgr = CLISubscriptionManager(
        storage_path=cfg.paths.workspace_root / "cli.json",
        binary_resolver_fn=lambda seat_id, _ov: f"/fake/{seat_id}",
    )
    cli_mgr.configure_seat(seat_id="cli_claude", enabled=True)

    # Mark Codex official quota as 99% exhausted -> candidate selection must proactively skip it!
    cli_mgr.update_official_quotas(
        {
            "cli_codex": {
                "status": "critical",
                "tightest_used_pct": 99.0,
                "windows": [{"window_id": "codex:5h", "used_pct": 99.0}],
            },
            "cli_antigravity": {
                "status": "healthy",
                "tightest_used_pct": 20.0,
                "windows": [{"window_id": "agy:5h", "used_pct": 20.0}],
            },
            "cli_claude": {
                "status": "critical",
                "tightest_used_pct": 92.0,
                "windows": [{"window_id": "claude:5h", "used_pct": 92.0}],
            },
        }
    )
    cands = cli_mgr.get_candidate_seats()
    cand_ids = [c["seat_id"] for c in cands]
    assert "cli_codex" not in cand_ids, ">=98% exhausted official quota seat should be skipped"
    assert cand_ids[0] == "cli_antigravity", (
        "Healthy seat should be prioritized ahead of >=90% critical seat"
    )
    assert cand_ids[1] == "cli_claude"

    hud_srv = AgentHudService(
        workspace_root=cfg.paths.workspace_root,
        registry=_make_test_registry(),
        home_dir=tmp_path / "empty_home",
        probe_fn=lambda *_a: (1, "", "offline"),
        http_get_fn=lambda url, _h, _t: (
            (200, {"data": {"total_credits": 20.0, "total_usage": 5.0}})
            if "openrouter.ai" in url
            else (404, None)
        ),
        enable_background_probes=False,
    )
    billing_srv = BillingService(
        _make_test_registry(),
        calibration_store=BillingCalibrationStore(cfg.paths.workspace_root / "cal.json"),
        scan_roots=[cfg.paths.workspace_root],
    )
    cfg.registry = _make_test_registry()
    runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=billing_srv,
        cli_workers=cli_mgr,
        hud_service=hud_srv,
        enable_hud_background_probes=False,
    )
    app = DashboardApp(billing_srv, runtime=runtime, auth_token="tok-secret")

    # GET /api/hud/summary
    r_hud = app.handle("GET", "/api/hud/summary")
    assert r_hud.status == 200
    assert len(r_hud.json()["hourly_bars_24h"]) == 24

    # POST /api/hud/refresh updates live balances & returns unified payload
    import os

    os.environ["OPENROUTER_API_KEY"] = "sk-or-live-check"
    try:
        r_ref = app.handle(
            "POST",
            "/api/hud/refresh",
            b'{"include_agy": false}',
            headers={"X-Cockpit-Token": "tok-secret"},
        )
        assert r_ref.status == 200
        body = r_ref.json()
        assert body["ok"] is True
        or_acc = next(a for a in body["billing"]["accounts"] if a["account_id"] == "openrouter")
        assert or_acc["mode"] == "live_api"
        assert or_acc["live_balance"] == 15.0
    finally:
        os.environ.pop("OPENROUTER_API_KEY", None)

    # Verify Cockpit HTML contains upgraded Agent HUD elements
    html = cockpit_bundle(app)
    for expected_id in (
        "agentHudEdgeDock",
        "hudHoverPopover",
        "hud24hFullChart",
        "billingWheelSvg",
        "wheelVipStrip",
        "vipCliBillingGrid",
    ):
        assert expected_id in html
