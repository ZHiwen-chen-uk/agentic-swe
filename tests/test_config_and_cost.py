"""Tests for AppConfig, ModelsRegistry, CostTracker, and LLMRouter retry/fallback."""

from __future__ import annotations

import ast
import importlib
import json
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_swe.config import AppConfig, ModelConfig, ModelPricing, ModelsRegistry
from agentic_swe.core.cost_tracker import BudgetExceededError, CostTracker, TokenUsage
from agentic_swe.core.llm_router import (
    BaseLLMAdapter,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    NonRetryableLLMError,
    RetryableLLMError,
)


def test_declared_python_minimum_and_entry_points() -> None:
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    major, minor = map(int, project["requires-python"].removeprefix(">=").split("."))
    for path in (root / "src" / "agentic_swe").rglob("*.py"):
        ast.parse(
            path.read_text(encoding="utf-8"), filename=str(path), feature_version=(major, minor)
        )
    for entry_point in project["scripts"].values():
        module, name = entry_point.split(":")
        assert callable(getattr(importlib.import_module(module), name))


def test_app_config_loads_project_models_yaml() -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = AppConfig.load(project_root=project_root)

    assert "gemini-4-neon" in cfg.registry.models
    assert "gemini-4-carbon" in cfg.registry.models
    assert "gemini-3.1-pro" in cfg.registry.models
    assert "gpt-5.5" in cfg.registry.models
    assert "gpt-5.4-mini" in cfg.registry.models
    assert "local-qwen-coder" in cfg.registry.models
    arch_primary = cfg.registry.roles["architect"].primary
    critic_primary = cfg.registry.roles["critic"].primary
    assert arch_primary in cfg.registry.models
    assert critic_primary in cfg.registry.models
    assert arch_primary != critic_primary
    coder_chain = cfg.registry.get_role_chain("coder")
    assert [m.alias for m in coder_chain] == [
        "gpt-5.4-mini",
        "gemini-3-flash",
        "gpt-5.4",
        "local-qwen-coder",
    ]
    assert cfg.registry.get_model("local-qwen-coder").provider == "openai_compatible"


def test_models_registry_rejects_dangling_fallback() -> None:
    with pytest.raises(ValidationError):
        ModelsRegistry.model_validate(
            {
                "models": {
                    "m1": {"provider": "openai", "model_id": "gpt-4o"},
                },
                "roles": {
                    "coder": {"primary": "m1", "fallbacks": ["non_existent_model"]},
                },
            }
        )


def test_cost_tracker_accounting_jsonl_and_budget_breaker(tmp_path: Path) -> None:
    ledger = tmp_path / "events.jsonl"
    tracker = CostTracker(run_id="run-1", budget_usd=0.05, ledger_path=ledger)
    model = ModelConfig(
        alias="claude-sonnet",
        provider="anthropic",
        model_id="claude-sonnet-4",
        pricing_per_1m=ModelPricing(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75),
    )

    rec = tracker.record(
        role="coder",
        model=model,
        usage=TokenUsage(input_tokens=1_000, cache_read_tokens=9_000, output_tokens=1_000),
        latency_ms=420,
    )
    # (1000*3 + 9000*0.3 + 1000*15) / 1e6 = (3000 + 2700 + 15000) / 1e6 = 0.0207
    assert rec.cost_usd == pytest.approx(0.0207, abs=1e-6)
    summary = tracker.summary()
    assert summary["cache_hit_rate"] == pytest.approx(0.9, abs=1e-4)
    assert ledger.is_file()
    written = json.loads(ledger.read_text(encoding="utf-8").strip())
    assert written["event_type"] == "COST_TICK"
    assert written["role"] == "coder"

    # Second expensive call breaches $0.05 budget
    with pytest.raises(BudgetExceededError):
        tracker.record(
            role="coder",
            model=model,
            usage=TokenUsage(input_tokens=10_000, output_tokens=5_000),
            latency_ms=500,
        )


class _ScriptedAdapter(BaseLLMAdapter):
    def __init__(self, outcomes: list[LLMResponse | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[str] = []

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        self.calls.append(model.alias)
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_llm_router_backoff_retry_and_fallback() -> None:
    registry = ModelsRegistry.model_validate(
        {
            "defaults": {"max_retries": 2, "backoff_base_sec": 0.1, "backoff_max_sec": 1.0},
            "models": {
                "primary": {
                    "provider": "anthropic",
                    "model_id": "claude-x",
                    "pricing_per_1m": {"input": 3.0, "output": 15.0},
                },
                "backup": {
                    "provider": "openai",
                    "model_id": "gpt-x",
                    "pricing_per_1m": {"input": 1.0, "output": 2.0},
                },
            },
            "roles": {"coder": {"primary": "primary", "fallbacks": ["backup"]}},
        }
    )

    sleeps: list[float] = []
    anth_adapter = _ScriptedAdapter(
        [
            RetryableLLMError("429 rate limited", status_code=429),
            RetryableLLMError("529 overloaded", status_code=529),
            RetryableLLMError("still down", status_code=529),
        ]
    )
    oai_adapter = _ScriptedAdapter(
        [
            LLMResponse(
                content="fallback succeeded",
                usage=TokenUsage(input_tokens=500, output_tokens=100),
                latency_ms=120,
            )
        ]
    )
    tracker = CostTracker(run_id="r-fb", budget_usd=5.0)
    router = LLMRouter(
        registry=registry,
        cost_tracker=tracker,
        adapters={"anthropic": anth_adapter, "openai": oai_adapter},
        sleep_fn=sleeps.append,
    )

    resp = router.complete_for_role(
        "coder",
        LLMRequest(messages=[LLMMessage(role="user", content="hi")]),
    )
    assert resp.content == "fallback succeeded"
    assert resp.model_alias == "backup"
    assert anth_adapter.calls == ["primary", "primary", "primary"]
    assert sleeps == [0.1, 0.2]
    assert oai_adapter.calls == ["backup"]
    assert len(tracker.records) == 2
    assert tracker.records[0].success is False
    assert tracker.records[1].success is True


def test_llm_router_immediate_failover_on_non_retryable() -> None:
    registry = ModelsRegistry.model_validate(
        {
            "defaults": {"max_retries": 3},
            "models": {
                "p1": {"provider": "anthropic", "model_id": "c"},
                "p2": {"provider": "openai", "model_id": "g"},
            },
            "roles": {"coder": {"primary": "p1", "fallbacks": ["p2"]}},
        }
    )
    a1 = _ScriptedAdapter([NonRetryableLLMError("401 invalid key", status_code=401)])
    a2 = _ScriptedAdapter([LLMResponse(content="ok from p2")])
    router = LLMRouter(registry=registry, adapters={"anthropic": a1, "openai": a2})

    resp = router.complete_for_role(
        "coder", LLMRequest(messages=[LLMMessage(role="user", content="ping")])
    )
    assert resp.content == "ok from p2"
    assert len(a1.calls) == 1


def test_model_config_auto_inherits_vendor_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-shared-openai")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-shared-deepseek")

    oai_new = ModelConfig(alias="gpt-4.1", provider="openai", model_id="gpt-4.1", api_key_env="")
    assert oai_new.resolve_api_key_env() == "OPENAI_API_KEY"
    assert oai_new.resolve_api_key() == "sk-shared-openai"
    assert oai_new.resolve_account_id() == "openai"

    ds_new = ModelConfig(
        alias="deepseek-v3",
        provider="openai_compatible",
        model_id="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key_env="",
    )
    assert ds_new.resolve_api_key_env() == "DEEPSEEK_API_KEY"
    assert ds_new.resolve_api_key() == "sk-shared-deepseek"
    assert ds_new.resolve_account_id() == "deepseek"
