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
    phase: str = ""
    model_alias: str
    provider: str
    model_id: str
    usage: TokenUsage
    latency_ms: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    success: bool = True
    error: str | None = None


def infer_cost_phase(role: str, node_id: str | None, explicit_phase: str = "") -> str:
    """Classify an LLM call into a pipeline cost phase for planning/debate governance."""
    if explicit_phase.strip():
        return explicit_phase.strip()
    rk = (role or "").strip().lower()
    nid = (node_id or "").strip().lower()
    if rk == "triage" or nid.startswith("topology_triage"):
        return "triage"
    if rk == "arbiter" or nid.startswith("debate_arbiter"):
        return "plan_debate"
    if rk == "architect":
        if nid.startswith("architect_audit"):
            return "audit"
        return "planning"
    if rk == "critic":
        if nid.startswith("critic_delivery"):
            return "delivery_review"
        if nid.startswith("critic_arbitrate"):
            return "amendment"
        if nid.startswith("critic_audit"):
            return "audit"
        return "plan_debate"
    if rk in ("coder", "tester"):
        return "execution"
    if rk == "librarian":
        return "distillation"
    return "general"


def compute_cost_usd(usage: TokenUsage, pricing: ModelPricing) -> float:
    """Calculate USD cost from normalized usage and per-1M pricing."""
    cost = (
        (usage.input_tokens * pricing.input)
        + (usage.output_tokens * pricing.output)
        + (usage.cache_read_tokens * pricing.cache_read)
        + (usage.cache_write_tokens * pricing.cache_write)
    ) / 1_000_000.0
    return round(cost, 8)


class BudgetWarningContext(BaseModel):
    """Snapshot delivered to interactive budget-approval handlers near or at budget cap."""

    run_id: str
    spent_usd: float
    budget_usd: float
    pct_used: float
    warn_ratio: float
    exceeded: bool = False
    calls: int = 0
    by_role_usd: dict[str, float] = Field(default_factory=dict)
    by_phase_usd: dict[str, float] = Field(default_factory=dict)


class CostTracker:
    """Thread-safe cost ledger with optional JSONL append, warning hook, and budget breaker."""

    def __init__(
        self,
        run_id: str = "default",
        budget_usd: float | None = None,
        ledger_path: str | Path | None = None,
        on_record: Callable[[CostRecord], None] | None = None,
        budget_warn_ratio: float = 0.85,
        budget_approval_callback: Callable[[BudgetWarningContext], float | None] | None = None,
    ) -> None:
        self.run_id = run_id
        self.budget_usd = budget_usd
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._on_record = on_record
        self.budget_warn_ratio = min(1.0, max(0.5, float(budget_warn_ratio)))
        self._budget_approval_callback = budget_approval_callback
        self._lock = threading.Lock()
        self._approval_lock = threading.Lock()
        self._records: list[CostRecord] = []
        self._active_phase: str = ""
        self._warned_budget_level: float = 0.0
        self._budget_declined_at: float | None = None

    def set_phase(self, phase: str) -> None:
        """Set default active pipeline phase for subsequent cost records."""
        with self._lock:
            self._active_phase = phase.strip()

    @property
    def planning_cost_usd(self) -> float:
        """Total USD spent across triage, planning, and plan-debate phases."""
        with self._lock:
            return round(
                sum(
                    r.cost_usd
                    for r in self._records
                    if (r.phase or infer_cost_phase(r.role, r.node_id))
                    in ("triage", "planning", "plan_debate")
                ),
                8,
            )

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
        with self._lock:
            if self.budget_usd is None:
                return None
            spent = round(sum(r.cost_usd for r in self._records), 8)
            return max(0.0, round(self.budget_usd - spent, 8))

    def set_budget(self, new_budget_usd: float) -> float:
        """Update the active run budget limit thread-safely and clear prior warning latches."""
        if new_budget_usd <= 0:
            raise ValueError("budget_usd must be positive.")
        with self._lock:
            self.budget_usd = round(float(new_budget_usd), 6)
            self._warned_budget_level = 0.0
            self._budget_declined_at = None
            return self.budget_usd

    def increase_budget(self, add_usd: float) -> float:
        """Increase active budget limit by `add_usd` thread-safely."""
        if add_usd <= 0:
            raise ValueError("add_usd must be positive.")
        with self._lock:
            base = self.budget_usd or 0.0
            self.budget_usd = round(base + float(add_usd), 6)
            self._warned_budget_level = 0.0
            self._budget_declined_at = None
            return self.budget_usd

    def _by_role_unlocked(self) -> dict[str, float]:
        by_role: dict[str, float] = {}
        for r in self._records:
            by_role[r.role] = round(by_role.get(r.role, 0.0) + r.cost_usd, 6)
        return by_role

    def _by_phase_unlocked(self) -> dict[str, float]:
        by_phase: dict[str, float] = {}
        for r in self._records:
            ph = r.phase or infer_cost_phase(r.role, r.node_id)
            by_phase[ph] = round(by_phase.get(ph, 0.0) + r.cost_usd, 6)
        return by_phase

    def check_budget(self) -> None:
        with self._lock:
            limit = self.budget_usd
            if limit is None:
                return
            spent = round(sum(r.cost_usd for r in self._records), 8)
            warn_threshold = round(limit * self.budget_warn_ratio, 8)
            needs_prompt = (
                self._budget_approval_callback is not None
                and self._budget_declined_at != limit
                and (
                    spent >= limit
                    or (spent >= warn_threshold and self._warned_budget_level < limit)
                )
            )

        if needs_prompt:
            with self._approval_lock:
                with self._lock:
                    limit = self.budget_usd
                    if limit is None:
                        return
                    spent = round(sum(r.cost_usd for r in self._records), 8)
                    warn_threshold = round(limit * self.budget_warn_ratio, 8)
                    still_needs = (
                        self._budget_declined_at != limit
                        and (
                            spent >= limit
                            or (spent >= warn_threshold and self._warned_budget_level < limit)
                        )
                    )
                    ctx: BudgetWarningContext | None = None
                    if still_needs:
                        ctx = BudgetWarningContext(
                            run_id=self.run_id,
                            spent_usd=spent,
                            budget_usd=limit,
                            pct_used=round((spent / limit) * 100.0, 1) if limit > 0 else 100.0,
                            warn_ratio=self.budget_warn_ratio,
                            exceeded=(spent >= limit),
                            calls=len(self._records),
                            by_role_usd=self._by_role_unlocked(),
                            by_phase_usd=self._by_phase_unlocked(),
                        )

                if ctx is not None and self._budget_approval_callback is not None:
                    added = self._budget_approval_callback(ctx)
                    with self._lock:
                        if added is not None and added > 0:
                            self.budget_usd = round((self.budget_usd or 0.0) + float(added), 6)
                            self._warned_budget_level = 0.0
                            self._budget_declined_at = None
                        else:
                            self._warned_budget_level = limit
                            self._budget_declined_at = limit
                            raise BudgetExceededError(spent_usd=spent, budget_usd=limit)

        with self._lock:
            if self.budget_usd is not None:
                spent = round(sum(r.cost_usd for r in self._records), 8)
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
        phase: str = "",
        success: bool = True,
        error: str | None = None,
        enforce_budget: bool = True,
    ) -> CostRecord:
        cost = compute_cost_usd(usage, model.pricing_per_1m)
        with self._lock:
            active_ph = self._active_phase
        resolved_phase = infer_cost_phase(role, node_id, phase or active_ph)
        rec = CostRecord(
            run_id=self.run_id,
            node_id=node_id,
            role=role,
            phase=resolved_phase,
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
            by_phase: dict[str, float] = {}
            for r in self._records:
                by_role[r.role] = round(by_role.get(r.role, 0.0) + r.cost_usd, 6)
                by_model[r.model_alias] = round(
                    by_model.get(r.model_alias, 0.0) + r.cost_usd, 6
                )
                ph = r.phase or infer_cost_phase(r.role, r.node_id)
                by_phase[ph] = round(by_phase.get(ph, 0.0) + r.cost_usd, 6)

            planning_cost = round(
                by_phase.get("triage", 0.0)
                + by_phase.get("planning", 0.0)
                + by_phase.get("plan_debate", 0.0),
                6,
            )
            planning_share_pct = (
                round((planning_cost / total_cost) * 100.0, 1) if total_cost > 0 else 0.0
            )

            return {
                "run_id": self.run_id,
                "calls": len(self._records),
                "total_cost_usd": total_cost,
                "budget_usd": self.budget_usd,
                "planning_cost_usd": planning_cost,
                "planning_share_pct": planning_share_pct,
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
                "by_phase_usd": by_phase,
            }
