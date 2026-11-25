"""Token, cache, latency, and USD cost ledger with budget circuit breaker."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agentic_swe.config import ModelConfig, ModelPricing

logger = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised when cumulative LLM spend hits or exceeds the configured budget."""

    def __init__(self, spent_usd: float, budget_usd: float) -> None:
        self.spent_usd = spent_usd
        self.budget_usd = budget_usd
        super().__init__(
            f"Budget exceeded: spent ${spent_usd:.4f} >= limit ${budget_usd:.4f}"
        )


class TokenUsage(BaseModel):
    """Normalized token accounting across heterogeneous LLM providers.

    Convention (to prevent double billing):
    - input_tokens: uncached prompt input tokens
    - cache_read_tokens: prompt tokens served from provider prompt cache
    - cache_write_tokens: prompt tokens written to provider prompt cache
    - output_tokens: completion tokens (including reasoning if billed as output)
    - reasoning_tokens: informational subset when provider exposes thinking tokens
    """

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens


class CostRecord(BaseModel):
    """Immutable audit record for a single LLM invocation."""

    event_type: str = "COST_TICK"
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    run_id: str
    node_id: str | None = None
    role: str
    model_alias: str
    provider: str
    model_id: str
    usage: TokenUsage
    latency_ms: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    success: bool = True
    error: str | None = None


def compute_cost_usd(usage: TokenUsage, pricing: ModelPricing) -> float:
    """Calculate USD cost from normalized usage and per-1M pricing."""
    cost = (
        (usage.input_tokens * pricing.input)
        + (usage.output_tokens * pricing.output)
        + (usage.cache_read_tokens * pricing.cache_read)
        + (usage.cache_write_tokens * pricing.cache_write)
    ) / 1_000_000.0
    return round(cost, 8)


class CostTracker:
    """Thread-safe cost ledger with optional JSONL append and budget breaker."""

    def __init__(
        self,
        run_id: str = "default",
        budget_usd: float | None = None,
        ledger_path: str | Path | None = None,
        on_record: Callable[[CostRecord], None] | None = None,
    ) -> None:
        self.run_id = run_id
        self.budget_usd = budget_usd
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._on_record = on_record
        self._lock = threading.Lock()
        self._records: list[CostRecord] = []

    @property
    def records(self) -> list[CostRecord]:
        with self._lock:
            return list(self._records)

    @property
    def total_cost_usd(self) -> float:
        with self._lock:
            return round(sum(r.cost_usd for r in self._records), 8)

    @property
    def remaining_budget_usd(self) -> float | None:
        if self.budget_usd is None:
            return None
        return max(0.0, round(self.budget_usd - self.total_cost_usd, 8))

    def check_budget(self) -> None:
        if self.budget_usd is None:
            return
        spent = self.total_cost_usd
        if spent >= self.budget_usd:
            raise BudgetExceededError(spent_usd=spent, budget_usd=self.budget_usd)

    def record(
        self,
        *,
        role: str,
        model: ModelConfig,
        usage: TokenUsage,
        latency_ms: int,
        node_id: str | None = None,
        success: bool = True,
        error: str | None = None,
        enforce_budget: bool = True,
    ) -> CostRecord:
        cost = compute_cost_usd(usage, model.pricing_per_1m)
        rec = CostRecord(
            run_id=self.run_id,
            node_id=node_id,
            role=role,
            model_alias=model.alias or model.model_id,
            provider=model.provider,
            model_id=model.model_id,
            usage=usage,
            latency_ms=max(0, int(latency_ms)),
            cost_usd=cost,
            success=success,
            error=error,
        )
        with self._lock:
            self._records.append(rec)
            if self.ledger_path is not None:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec.model_dump(), ensure_ascii=False) + "\n")

        if self._on_record is not None:
            try:
                self._on_record(rec)
            except Exception:
                logger.debug("CostTracker on_record callback raised an exception.", exc_info=True)

        if enforce_budget:
            self.check_budget()
        return rec

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total_input = sum(r.usage.input_tokens for r in self._records)
            total_cache_read = sum(r.usage.cache_read_tokens for r in self._records)
            total_cache_write = sum(r.usage.cache_write_tokens for r in self._records)
            total_output = sum(r.usage.output_tokens for r in self._records)
            total_reasoning = sum(r.usage.reasoning_tokens for r in self._records)
            total_cost = round(sum(r.cost_usd for r in self._records), 6)

            all_in = total_input + total_cache_read + total_cache_write
            cache_hit_rate = round(total_cache_read / all_in, 4) if all_in > 0 else 0.0

            by_role: dict[str, float] = {}
            by_model: dict[str, float] = {}
            for r in self._records:
                by_role[r.role] = round(by_role.get(r.role, 0.0) + r.cost_usd, 6)
                by_model[r.model_alias] = round(
                    by_model.get(r.model_alias, 0.0) + r.cost_usd, 6
                )

            return {
                "run_id": self.run_id,
                "calls": len(self._records),
                "total_cost_usd": total_cost,
                "budget_usd": self.budget_usd,
                "cache_hit_rate": cache_hit_rate,
                "tokens": {
                    "input": total_input,
                    "cache_read": total_cache_read,
                    "cache_write": total_cache_write,
                    "output": total_output,
                    "reasoning": total_reasoning,
                },
                "by_role_usd": by_role,
                "by_model_usd": by_model,
            }
