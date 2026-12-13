"""Tier-3 Billing Ledger, Balance Calibration Store, and Dashboard Analytics.

Aggregates COST_TICK records across persisted `events.jsonl` ledgers, reconciles
spend against user-calibrated per-provider balance baselines, computes prompt-cache
savings, and supplies official billing console deep-links for every configured model.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, ValidationError

from agentic_swe.config import AppConfig, ModelConfig, ModelsRegistry

logger = logging.getLogger(__name__)

AccountStatus = Literal["healthy", "warning", "critical", "uncalibrated", "free"]

_ACCOUNT_DISPLAY_NAMES: dict[str, str] = {
    "openai": "OpenAI",
    "anthropic": "Anthropic (Claude)",
    "gemini": "Google Gemini",
    "openrouter": "OpenRouter",
    "deepseek": "DeepSeek",
    "siliconflow": "SiliconFlow",
    "local": "Local LLM (Ollama / vLLM)",
}


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        cleaned = ts.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def validate_console_url(url: str | None) -> str | None:
    """Allow only http/https billing console links (prevents javascript: XSS)."""
    if not url:
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("billing_url must be a valid http:// or https:// URL.")
    return cleaned


class BalanceBaseline(BaseModel):
    """User-calibrated account credit baseline persisted locally."""

    account_id: str
    balance_usd: float = Field(..., ge=0.0)
    calibrated_at: str = Field(default_factory=lambda: _utc_now().isoformat())
    monthly_budget_usd: float | None = Field(default=None, ge=0.0)
    warn_threshold_usd: float | None = Field(default=None, ge=0.0)
    billing_url: str | None = None
    note: str = ""


class NormalizedCostTick(BaseModel):
    """Unified view of a COST_TICK read from either EventBus or CostTracker JSONL."""

    dedup_key: str
    timestamp: str
    run_id: str
    node_id: str | None = None
    role: str
    model_alias: str
    provider: str
    model_id: str
    cost_usd: float = 0.0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: int = 0
    success: bool = True


class ModelUsageSummary(BaseModel):
    """Aggregated token & spend stats for one model alias."""

    model_alias: str
    model_id: str
    provider: str
    account_id: str
    calls: int = 0
    total_spend_usd: float = 0.0
    today_spend_usd: float = 0.0
    month_spend_usd: float = 0.0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_hit_rate: float = 0.0
    cache_savings_usd: float = 0.0


class RoleUsageSummary(BaseModel):
    """Aggregated spend & call share for an agent role."""

    role: str
    calls: int = 0
    total_spend_usd: float = 0.0
    share_pct: float = 0.0
    output_tokens: int = 0


class DailySpendPoint(BaseModel):
    """Single day bucket for the dashboard spend bar chart."""

    date: str
    spend_usd: float = 0.0
    calls: int = 0


class AccountBillingSummary(BaseModel):
    """Card payload for one provider billing account (grouping shared-wallet models)."""

    account_id: str
    display_name: str
    provider: str
    models: list[str] = Field(default_factory=list)
    api_key_envs: list[str] = Field(default_factory=list)
    api_key_configured: bool = False
    is_local_free: bool = False
    billing_url: str | None = None
    currency: str = "USD"
    mode: Literal["local_ledger", "local_free", "live_api"] = "local_ledger"

    # Live vendor/relay API balance & burn-rate forecast (Agent HUD)
    live_balance: float | None = None
    live_currency: str | None = None
    live_source: str | None = None
    live_checked_at: str | None = None
    burn_rate_usd_per_day: float | None = None
    runs_out_at: str | None = None

    # Calibration & estimated remaining balance
    baseline_balance_usd: float | None = None
    calibrated_at: str | None = None
    calibration_note: str = ""
    spend_since_calibration_usd: float = 0.0
    estimated_remaining_usd: float | None = None
    remaining_pct: float | None = None
    overdrawn: bool = False
    monthly_budget_usd: float | None = None
    warn_threshold_usd: float | None = None
    status: AccountStatus = "uncalibrated"

    # Spend & token metrics
    calls: int = 0
    today_spend_usd: float = 0.0
    month_spend_usd: float = 0.0
    total_spend_usd: float = 0.0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cache_hit_rate: float = 0.0
    cache_savings_usd: float = 0.0


class BillingDashboardSnapshot(BaseModel):
    """Complete JSON payload served to the visualization dashboard."""

    generated_at: str = Field(default_factory=lambda: _utc_now().isoformat())
    total_remaining_usd: float | None = None
    calibrated_accounts_count: int = 0
    total_spend_usd: float = 0.0
    today_spend_usd: float = 0.0
    month_spend_usd: float = 0.0
    total_cache_savings_usd: float = 0.0
    overall_cache_hit_rate: float = 0.0
    total_calls: int = 0
    scanned_files: list[str] = Field(default_factory=list)
    accounts: list[AccountBillingSummary] = Field(default_factory=list)
    models: list[ModelUsageSummary] = Field(default_factory=list)
    roles: list[RoleUsageSummary] = Field(default_factory=list)
    daily_spend: list[DailySpendPoint] = Field(default_factory=list)
    recent_ticks: list[NormalizedCostTick] = Field(default_factory=list)
    hud: dict[str, Any] | None = None


class BillingCalibrationStore:
    """Thread-safe atomic JSON store for user-calibrated balance baselines."""

    def __init__(self, store_path: str | Path) -> None:
        self.store_path = Path(store_path).resolve()
        self._lock = threading.Lock()

    def load_all(self) -> dict[str, BalanceBaseline]:
        with self._lock:
            if not self.store_path.is_file():
                return {}
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                logger.warning("Failed to parse billing baselines at %s", self.store_path)
                return {}
            if not isinstance(raw, dict):
                return {}
            result: dict[str, BalanceBaseline] = {}
            for key, val in raw.items():
                try:
                    item = BalanceBaseline.model_validate(val)
                    result[key] = item
                except ValidationError:
                    continue
            return result

    def _atomic_save(self, data: dict[str, BalanceBaseline]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            {k: v.model_dump() for k, v in sorted(data.items())},
            indent=2,
            ensure_ascii=False,
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=".billing_", suffix=".tmp", dir=str(self.store_path.parent)
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(serialized.encode("utf-8"))
            os.replace(tmp_name, self.store_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def upsert(
        self,
        *,
        account_id: str,
        balance_usd: float,
        calibrated_at: str | None = None,
        monthly_budget_usd: float | None = None,
        warn_threshold_usd: float | None = None,
        billing_url: str | None = None,
        note: str = "",
    ) -> BalanceBaseline:
        safe_url = validate_console_url(billing_url) if billing_url else None
        ts = calibrated_at or _utc_now().isoformat()
        if _parse_iso(ts) is None:
            raise ValueError(f"Invalid ISO timestamp: '{ts}'")

        baseline = BalanceBaseline(
            account_id=account_id.strip(),
            balance_usd=round(float(balance_usd), 6),
            calibrated_at=ts,
            monthly_budget_usd=(
                round(float(monthly_budget_usd), 6) if monthly_budget_usd is not None else None
            ),
            warn_threshold_usd=(
                round(float(warn_threshold_usd), 6) if warn_threshold_usd is not None else None
            ),
            billing_url=safe_url,
            note=note.strip(),
        )
        with self._lock:
            existing: dict[str, BalanceBaseline] = {}
            if self.store_path.is_file():
                try:
                    raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        for k, v in raw.items():
                            try:
                                existing[k] = BalanceBaseline.model_validate(v)
                            except ValidationError:
                                continue
                except (OSError, json.JSONDecodeError):
                    existing = {}
            existing[baseline.account_id] = baseline
            self._atomic_save(existing)
        return baseline

    def delete(self, account_id: str) -> bool:
        with self._lock:
            if not self.store_path.is_file():
                return False
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            if not isinstance(raw, dict) or account_id not in raw:
                return False
            remaining: dict[str, BalanceBaseline] = {}
            for k, v in raw.items():
                if k == account_id:
                    continue
                try:
                    remaining[k] = BalanceBaseline.model_validate(v)
                except ValidationError:
                    continue
            self._atomic_save(remaining)
            return True


def _parse_cost_tick_line(raw_obj: dict[str, Any]) -> NormalizedCostTick | None:
    """Parse a JSONL line from either EventBus (`PipelineEvent`) or CostTracker (`CostRecord`)."""
    if raw_obj.get("event_type") != "COST_TICK":
        return None

    ts = str(raw_obj.get("timestamp") or "")
    run_id = str(raw_obj.get("run_id") or "default")
    node_id = raw_obj.get("node_id")
    role = str(raw_obj.get("role") or "unknown")
    cost_usd = float(raw_obj.get("cost_usd") or 0.0)

    # EventBus format puts model/provider under `data` and token counts under `tokens`
    if isinstance(raw_obj.get("data"), dict) and "tokens" in raw_obj:
        data = raw_obj["data"]
        tokens = raw_obj.get("tokens") or {}
        model_alias = str(data.get("model_alias") or data.get("model_id") or "unknown")
        provider = str(data.get("provider") or "unknown")
        model_id = str(data.get("model_id") or model_alias)
        latency_ms = int(data.get("latency_ms") or 0)
        success = bool(data.get("success", True))
        dedup_key = str(raw_obj.get("event_id") or f"{ts}|{run_id}|{role}|{model_alias}|{cost_usd}")
        return NormalizedCostTick(
            dedup_key=dedup_key,
            timestamp=ts,
            run_id=run_id,
            node_id=node_id,
            role=role,
            model_alias=model_alias,
            provider=provider,
            model_id=model_id,
            cost_usd=cost_usd,
            input_tokens=int(tokens.get("input") or 0),
            cache_read_tokens=int(tokens.get("cache_read") or 0),
            cache_write_tokens=int(tokens.get("cache_write") or 0),
            output_tokens=int(tokens.get("output") or 0),
            reasoning_tokens=int(tokens.get("reasoning") or 0),
            latency_ms=latency_ms,
            success=success,
        )

    # Direct CostTracker CostRecord format puts token counts under `usage`
    usage = raw_obj.get("usage") or {}
    model_alias = str(raw_obj.get("model_alias") or raw_obj.get("model_id") or "unknown")
    provider = str(raw_obj.get("provider") or "unknown")
    model_id = str(raw_obj.get("model_id") or model_alias)
    dedup_key = f"{ts}|{run_id}|{role}|{model_alias}|{cost_usd}|{usage.get('input_tokens', 0)}|{usage.get('output_tokens', 0)}"
    return NormalizedCostTick(
        dedup_key=dedup_key,
        timestamp=ts,
        run_id=run_id,
        node_id=node_id,
        role=role,
        model_alias=model_alias,
        provider=provider,
        model_id=model_id,
        cost_usd=cost_usd,
        input_tokens=int(usage.get("input_tokens") or 0),
        cache_read_tokens=int(usage.get("cache_read_tokens") or 0),
        cache_write_tokens=int(usage.get("cache_write_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        reasoning_tokens=int(usage.get("reasoning_tokens") or 0),
        latency_ms=int(raw_obj.get("latency_ms") or 0),
        success=bool(raw_obj.get("success", True)),
    )


def scan_cost_ticks(scan_roots: list[Path]) -> tuple[list[NormalizedCostTick], list[str]]:
    """Discover and parse COST_TICK entries across all events.jsonl / cost ledger files."""
    jsonl_files: list[Path] = []
    seen_paths: set[Path] = set()

    for root in scan_roots:
        resolved = root.resolve()
        if resolved.is_file() and resolved.suffix == ".jsonl":
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                jsonl_files.append(resolved)
            continue
        if not resolved.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(resolved):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in (".git", ".venv", "venv", "__pycache__", "node_modules")
            ]
            for fname in sorted(filenames):
                if fname == "events.jsonl" or fname.endswith("_costs.jsonl"):
                    fpath = (Path(dirpath) / fname).resolve()
                    if fpath not in seen_paths:
                        seen_paths.add(fpath)
                        jsonl_files.append(fpath)

    ticks: list[NormalizedCostTick] = []
    seen_keys: set[str] = set()

    for fpath in sorted(jsonl_files):
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped or "COST_TICK" not in stripped:
                continue
            try:
                raw_obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(raw_obj, dict):
                continue
            tick = _parse_cost_tick_line(raw_obj)
            if tick is not None and tick.dedup_key not in seen_keys:
                seen_keys.add(tick.dedup_key)
                ticks.append(tick)

    ticks.sort(key=lambda t: t.timestamp)
    return ticks, [str(p) for p in sorted(jsonl_files)]


class BillingService:
    """Computes unified Tier-3 account balances, spend breakdowns, and daily charts."""

    def __init__(
        self,
        registry: ModelsRegistry,
        *,
        calibration_store: BillingCalibrationStore,
        scan_roots: list[Path] | None = None,
    ) -> None:
        self.registry = registry
        self.calibration_store = calibration_store
        self.scan_roots = list(scan_roots or [])

    @classmethod
    def from_app_config(
        cls,
        cfg: AppConfig,
        *,
        extra_scan_roots: list[Path] | None = None,
    ) -> BillingService:
        cfg.paths.ensure_dirs()
        store = BillingCalibrationStore(cfg.paths.workspace_root / "billing_baselines.json")
        roots: list[Path] = [
            cfg.paths.workspace_root,
            cfg.paths.log_dir,
            cfg.paths.project_root / ".agent_swe",
        ]
        if extra_scan_roots:
            roots.extend(extra_scan_roots)
        return cls(cfg.registry, calibration_store=store, scan_roots=roots)

    def _compute_cache_savings(self, tick: NormalizedCostTick) -> float:
        if tick.cache_read_tokens <= 0:
            return 0.0
        model_cfg = self.registry.models.get(tick.model_alias)
        if model_cfg is None:
            return 0.0
        delta_per_1m = max(
            0.0, model_cfg.pricing_per_1m.input - model_cfg.pricing_per_1m.cache_read
        )
        return (tick.cache_read_tokens * delta_per_1m) / 1_000_000.0

    def _resolve_tick_account(self, tick: NormalizedCostTick) -> str:
        model_cfg = self.registry.models.get(tick.model_alias)
        if model_cfg is not None:
            return model_cfg.resolve_account_id()
        if tick.provider in ("openai", "anthropic", "gemini"):
            return tick.provider
        return tick.model_alias or tick.provider or "unknown"

    def build_snapshot(
        self,
        *,
        now: datetime | None = None,
        daily_window_days: int = 14,
        recent_limit: int = 30,
        live_balances: dict[str, Any] | None = None,
        hud_payload: dict[str, Any] | None = None,
    ) -> BillingDashboardSnapshot:
        """Assemble full billing dashboard snapshot from models.yaml + baselines + ledgers."""
        now_utc = (now or _utc_now()).astimezone(UTC)
        today_str = now_utc.strftime("%Y-%m-%d")
        month_prefix = now_utc.strftime("%Y-%m-")
        week_cutoff = now_utc - timedelta(days=7)

        baselines = self.calibration_store.load_all()
        ticks, scanned_files = scan_cost_ticks(self.scan_roots)
        live_map = dict(live_balances or {})

        # 1. Seed accounts & models directly from configured models.yaml
        account_models: dict[str, list[ModelConfig]] = {}
        for cfg in self.registry.models.values():
            acc_id = cfg.resolve_account_id()
            account_models.setdefault(acc_id, []).append(cfg)

        # Also include any historical tick accounts or auto-discovered live API balance accounts
        for tick in ticks:
            acc_id = self._resolve_tick_account(tick)
            account_models.setdefault(acc_id, [])
        for live_acc_id in live_map:
            account_models.setdefault(live_acc_id, [])

        model_stats: dict[str, dict[str, Any]] = {}
        for alias, cfg in self.registry.models.items():
            model_stats[alias] = {
                "model_alias": alias,
                "model_id": cfg.model_id,
                "provider": cfg.provider,
                "account_id": cfg.resolve_account_id(),
                "calls": 0,
                "total_spend_usd": 0.0,
                "today_spend_usd": 0.0,
                "month_spend_usd": 0.0,
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "cache_savings_usd": 0.0,
            }

        role_stats: dict[str, dict[str, Any]] = {}
        daily_buckets: dict[str, dict[str, Any]] = {}
        for offset in range(daily_window_days - 1, -1, -1):
            day_label = (now_utc - timedelta(days=offset)).strftime("%Y-%m-%d")
            daily_buckets[day_label] = {"date": day_label, "spend_usd": 0.0, "calls": 0}

        account_agg: dict[str, dict[str, Any]] = {
            acc_id: {
                "calls": 0,
                "today_spend_usd": 0.0,
                "week_spend_usd": 0.0,
                "month_spend_usd": 0.0,
                "total_spend_usd": 0.0,
                "spend_since_calibration_usd": 0.0,
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "cache_savings_usd": 0.0,
            }
            for acc_id in account_models
        }

        calibrated_dt_map: dict[str, datetime | None] = {
            acc_id: _parse_iso(b.calibrated_at) for acc_id, b in baselines.items()
        }

        # 2. Aggregate all COST_TICK records
        total_spend = 0.0
        today_spend = 0.0
        month_spend = 0.0
        total_cache_savings = 0.0
        total_all_in = 0
        total_cache_read = 0

        for tick in ticks:
            acc_id = self._resolve_tick_account(tick)
            tick_dt = _parse_iso(tick.timestamp)
            day_str = tick_dt.strftime("%Y-%m-%d") if tick_dt is not None else ""
            savings = self._compute_cache_savings(tick)

            total_spend += tick.cost_usd
            total_cache_savings += savings
            total_all_in += tick.input_tokens + tick.cache_read_tokens + tick.cache_write_tokens
            total_cache_read += tick.cache_read_tokens

            is_today = day_str == today_str
            is_month = day_str.startswith(month_prefix)
            if is_today:
                today_spend += tick.cost_usd
            if is_month:
                month_spend += tick.cost_usd

            if day_str in daily_buckets:
                daily_buckets[day_str]["spend_usd"] += tick.cost_usd
                daily_buckets[day_str]["calls"] += 1

            # Per-account accumulation
            agg = account_agg[acc_id]
            agg["calls"] += 1
            agg["total_spend_usd"] += tick.cost_usd
            if is_today:
                agg["today_spend_usd"] += tick.cost_usd
            if tick_dt is not None and tick_dt >= week_cutoff:
                agg["week_spend_usd"] += tick.cost_usd
            if is_month:
                agg["month_spend_usd"] += tick.cost_usd
            agg["input_tokens"] += tick.input_tokens
            agg["cache_read_tokens"] += tick.cache_read_tokens
            agg["cache_write_tokens"] += tick.cache_write_tokens
            agg["output_tokens"] += tick.output_tokens
            agg["cache_savings_usd"] += savings

            cal_dt = calibrated_dt_map.get(acc_id)
            if cal_dt is not None and tick_dt is not None and tick_dt > cal_dt:
                agg["spend_since_calibration_usd"] += tick.cost_usd

            # Per-model accumulation
            m_entry = model_stats.setdefault(
                tick.model_alias,
                {
                    "model_alias": tick.model_alias,
                    "model_id": tick.model_id,
                    "provider": tick.provider,
                    "account_id": acc_id,
                    "calls": 0,
                    "total_spend_usd": 0.0,
                    "today_spend_usd": 0.0,
                    "month_spend_usd": 0.0,
                    "input_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "cache_savings_usd": 0.0,
                },
            )
            m_entry["calls"] += 1
            m_entry["total_spend_usd"] += tick.cost_usd
            if is_today:
                m_entry["today_spend_usd"] += tick.cost_usd
            if is_month:
                m_entry["month_spend_usd"] += tick.cost_usd
            m_entry["input_tokens"] += tick.input_tokens
            m_entry["cache_read_tokens"] += tick.cache_read_tokens
            m_entry["cache_write_tokens"] += tick.cache_write_tokens
            m_entry["output_tokens"] += tick.output_tokens
            m_entry["reasoning_tokens"] += tick.reasoning_tokens
            m_entry["cache_savings_usd"] += savings

            # Per-role accumulation
            r_entry = role_stats.setdefault(
                tick.role,
                {"role": tick.role, "calls": 0, "total_spend_usd": 0.0, "output_tokens": 0},
            )
            r_entry["calls"] += 1
            r_entry["total_spend_usd"] += tick.cost_usd
            r_entry["output_tokens"] += tick.output_tokens

        # 3. Build AccountBillingSummary cards
        accounts: list[AccountBillingSummary] = []
        calibrated_remaining_sum = 0.0
        calibrated_count = 0

        for acc_id, cfgs in account_models.items():
            agg = account_agg[acc_id]
            baseline = baselines.get(acc_id)

            provider = cfgs[0].provider if cfgs else acc_id
            model_names = [c.alias for c in cfgs]
            key_envs = sorted({c.api_key_env for c in cfgs if c.api_key_env})
            is_local_free = bool(cfgs) and all(c.is_local_free() for c in cfgs)
            key_ready = is_local_free or any(c.resolve_api_key() is not None for c in cfgs)

            # Resolve console URL (baseline override > models.yaml > provider default)
            cfg_url = next((c.resolve_billing_url() for c in cfgs if c.resolve_billing_url()), None)
            billing_url = baseline.billing_url if baseline and baseline.billing_url else cfg_url

            cfg_budget = next(
                (
                    c.billing.monthly_budget_usd
                    for c in cfgs
                    if c.billing.monthly_budget_usd is not None
                ),
                None,
            )
            monthly_budget = (
                baseline.monthly_budget_usd
                if baseline and baseline.monthly_budget_usd is not None
                else cfg_budget
            )

            cfg_warn = next(
                (
                    c.billing.warn_threshold_usd
                    for c in cfgs
                    if c.billing.warn_threshold_usd is not None
                ),
                None,
            )
            warn_threshold = (
                baseline.warn_threshold_usd
                if baseline and baseline.warn_threshold_usd is not None
                else cfg_warn
            )
            currency = cfgs[0].billing.currency if cfgs else "USD"

            est_remaining: float | None = None
            rem_pct: float | None = None
            overdrawn = False
            status: AccountStatus = "free" if is_local_free else "uncalibrated"
            acct_mode: Literal["local_ledger", "local_free", "live_api"] = (
                "local_free" if is_local_free else "local_ledger"
            )

            live_obj = live_map.get(acc_id)
            live_amt: float | None = None
            live_cur: str | None = None
            live_src: str | None = None
            live_chk: str | None = None
            live_avail = True
            if live_obj is not None:
                raw_d = live_obj.model_dump() if hasattr(live_obj, "model_dump") else dict(live_obj)
                if isinstance(raw_d.get("amount"), (int, float)):
                    live_amt = round(float(raw_d["amount"]), 4)
                    live_cur = str(raw_d.get("currency") or "USD")
                    live_src = str(raw_d.get("source_kind") or "official_api")
                    live_chk = str(raw_d.get("checked_at") or "") or None
                    live_avail = bool(raw_d.get("available", True))
                    key_ready = True

            burn_day: float | None = (
                round(agg["week_spend_usd"] / 7.0, 4) if agg["week_spend_usd"] > 0 else None
            )
            runs_out_iso: str | None = None

            if not is_local_free and baseline is not None:
                calibrated_count += 1
                raw_rem = baseline.balance_usd - agg["spend_since_calibration_usd"]
                overdrawn = raw_rem < 0.0
                est_remaining = round(max(0.0, raw_rem), 6)
                calibrated_remaining_sum += est_remaining
                if baseline.balance_usd > 0:
                    rem_pct = round(
                        max(0.0, min(100.0, (est_remaining / baseline.balance_usd) * 100.0)), 1
                    )
                else:
                    rem_pct = 0.0

                eff_warn = (
                    warn_threshold
                    if warn_threshold is not None
                    else round(baseline.balance_usd * 0.2, 4)
                )
                if (
                    overdrawn
                    or est_remaining <= 0.0
                    or (eff_warn > 0 and est_remaining <= eff_warn * 0.4)
                ):
                    status = "critical"
                elif est_remaining <= eff_warn:
                    status = "warning"
                else:
                    status = "healthy"
            elif not is_local_free and live_amt is not None and live_cur is not None:
                acct_mode = "live_api"
                currency = live_cur
                warn_line = (
                    10.0
                    if live_cur == "CNY"
                    else (warn_threshold if warn_threshold is not None else 2.0)
                )
                if not live_avail or live_amt <= 0.0:
                    status = "critical"
                elif live_amt <= warn_line:
                    status = "warning"
                else:
                    status = "healthy"
                if live_cur == "USD":
                    est_remaining = max(0.0, live_amt)
                    calibrated_count += 1
                    calibrated_remaining_sum += est_remaining
            elif not is_local_free and monthly_budget is not None and monthly_budget > 0:
                # Even without balance calibration, warn if monthly budget is approaching limit
                if agg["month_spend_usd"] >= monthly_budget:
                    status = "critical"
                elif agg["month_spend_usd"] >= monthly_budget * 0.8:
                    status = "warning"

            if burn_day and burn_day > 0 and est_remaining and est_remaining > 0:
                days_left = min(3650.0, est_remaining / burn_day)
                runs_out_iso = (now_utc + timedelta(days=days_left)).isoformat()

            acc_all_in = agg["input_tokens"] + agg["cache_read_tokens"] + agg["cache_write_tokens"]
            acc_hit_rate = (
                round(agg["cache_read_tokens"] / acc_all_in, 4) if acc_all_in > 0 else 0.0
            )

            accounts.append(
                AccountBillingSummary(
                    account_id=acc_id,
                    display_name=_ACCOUNT_DISPLAY_NAMES.get(
                        acc_id, acc_id.replace("-", " ").title()
                    ),
                    provider=provider,
                    models=model_names,
                    api_key_envs=key_envs,
                    api_key_configured=key_ready,
                    is_local_free=is_local_free,
                    billing_url=billing_url,
                    currency=currency,
                    mode=acct_mode,
                    live_balance=live_amt,
                    live_currency=live_cur,
                    live_source=live_src,
                    live_checked_at=live_chk,
                    burn_rate_usd_per_day=burn_day,
                    runs_out_at=runs_out_iso,
                    baseline_balance_usd=baseline.balance_usd if baseline else None,
                    calibrated_at=baseline.calibrated_at if baseline else None,
                    calibration_note=baseline.note if baseline else "",
                    spend_since_calibration_usd=round(agg["spend_since_calibration_usd"], 6),
                    estimated_remaining_usd=est_remaining,
                    remaining_pct=rem_pct,
                    overdrawn=overdrawn,
                    monthly_budget_usd=monthly_budget,
                    warn_threshold_usd=warn_threshold,
                    status=status,
                    calls=agg["calls"],
                    today_spend_usd=round(agg["today_spend_usd"], 6),
                    month_spend_usd=round(agg["month_spend_usd"], 6),
                    total_spend_usd=round(agg["total_spend_usd"], 6),
                    input_tokens=agg["input_tokens"],
                    cache_read_tokens=agg["cache_read_tokens"],
                    cache_write_tokens=agg["cache_write_tokens"],
                    output_tokens=agg["output_tokens"],
                    cache_hit_rate=acc_hit_rate,
                    cache_savings_usd=round(agg["cache_savings_usd"], 6),
                )
            )

        # Sort cloud accounts first (by spend desc, then name), local free at end
        accounts.sort(key=lambda a: (a.is_local_free, -a.total_spend_usd, a.account_id))

        # 4. Model & Role breakdowns
        model_summaries: list[ModelUsageSummary] = []
        for entry in model_stats.values():
            m_in = entry["input_tokens"] + entry["cache_read_tokens"] + entry["cache_write_tokens"]
            model_summaries.append(
                ModelUsageSummary(
                    model_alias=entry["model_alias"],
                    model_id=entry["model_id"],
                    provider=entry["provider"],
                    account_id=entry["account_id"],
                    calls=entry["calls"],
                    total_spend_usd=round(entry["total_spend_usd"], 6),
                    today_spend_usd=round(entry["today_spend_usd"], 6),
                    month_spend_usd=round(entry["month_spend_usd"], 6),
                    input_tokens=entry["input_tokens"],
                    cache_read_tokens=entry["cache_read_tokens"],
                    cache_write_tokens=entry["cache_write_tokens"],
                    output_tokens=entry["output_tokens"],
                    reasoning_tokens=entry["reasoning_tokens"],
                    cache_hit_rate=round(entry["cache_read_tokens"] / m_in, 4) if m_in > 0 else 0.0,
                    cache_savings_usd=round(entry["cache_savings_usd"], 6),
                )
            )
        model_summaries.sort(key=lambda m: (-m.total_spend_usd, m.model_alias))

        role_summaries: list[RoleUsageSummary] = []
        for r in role_stats.values():
            share = (
                round((r["total_spend_usd"] / total_spend) * 100.0, 1) if total_spend > 0 else 0.0
            )
            role_summaries.append(
                RoleUsageSummary(
                    role=r["role"],
                    calls=r["calls"],
                    total_spend_usd=round(r["total_spend_usd"], 6),
                    share_pct=share,
                    output_tokens=r["output_tokens"],
                )
            )
        role_summaries.sort(key=lambda r: (-r.total_spend_usd, r.role))

        daily_points = [
            DailySpendPoint(
                date=d["date"],
                spend_usd=round(d["spend_usd"], 6),
                calls=d["calls"],
            )
            for d in daily_buckets.values()
        ]

        return BillingDashboardSnapshot(
            generated_at=now_utc.isoformat(),
            total_remaining_usd=(
                round(calibrated_remaining_sum, 6) if calibrated_count > 0 else None
            ),
            calibrated_accounts_count=calibrated_count,
            total_spend_usd=round(total_spend, 6),
            today_spend_usd=round(today_spend, 6),
            month_spend_usd=round(month_spend, 6),
            total_cache_savings_usd=round(total_cache_savings, 6),
            overall_cache_hit_rate=(
                round(total_cache_read / total_all_in, 4) if total_all_in > 0 else 0.0
            ),
            total_calls=len(ticks),
            scanned_files=scanned_files,
            accounts=accounts,
            models=model_summaries,
            roles=role_summaries,
            daily_spend=daily_points,
            recent_ticks=list(reversed(ticks[-recent_limit:])),
            hud=hud_payload,
        )
