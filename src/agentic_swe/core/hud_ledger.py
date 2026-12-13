"""All-machine incremental transcript ledger, quota sample store, and Agent HUD coordinator.

Implements Agent HUD's local SQLite ledger (`hud_ledger.sqlite3`):
1. Incremental byte-offset (`seek`) streaming over external `~/.claude/projects/**/*.jsonl`
   and `~/.codex/sessions/**/*.jsonl` transcripts without re-reading unchanged history.
2. Exact deduplication of Claude multi-block streaming responses (`max` per `message.id`)
   and Codex cumulative `token_count` rollouts (`uncached_in = total_in - read - write`).
3. Time-series `quota_samples` persistence to compute `burn_rate_pct_per_hour`,
   `exhausts_at` (`before_reset`), and steady-pace `budget` (`ahead` / `behind` / `on_track`).
4. 24-hour stacked hourly token bars (SWE + Claude + Codex) and subscription Plan Value
   (equivalent API list-price savings vs monthly plan cost).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agentic_swe.config import ModelPricing, ModelsRegistry
from agentic_swe.core.billing import NormalizedCostTick, scan_cost_ticks
from agentic_swe.core.hud_accounts import (
    ForecastBasis,
    HttpGetJsonFn,
    LiveBalanceReading,
    QuotaRiskStatus,
    QuotaWindow,
    SubprocessProbeFn,
    VendorQuotaReading,
    iso_utc,
    parse_iso_utc,
    probe_live_balances,
    read_antigravity_quota,
    read_claude_quota,
    read_codex_quota,
    utc_now,
)

logger = logging.getLogger(__name__)

BUDGET_SLACK_PCT = 2.0
WINDOW_BASIS_FROM_RATIO = 0.03
QUOTA_SAMPLE_KEEP_MS = 31 * 86_400_000
DEFAULT_SCAN_BUDGET_BYTES = 24 * 1024 * 1024  # 24 MiB per incremental pass

# Monthly subscription list prices (USD) for Plan Value multiple calculation
_PLAN_MONTHLY_USD: dict[str, tuple[str, float]] = {
    "claude:pro": ("Claude Pro", 20.0),
    "claude:team": ("Claude Team", 30.0),
    "claude:max": ("Claude Max", 100.0),
    "claude:max_5x": ("Claude Max 5x", 100.0),
    "claude:max_20x": ("Claude Max 20x", 200.0),
    "codex:plus": ("ChatGPT Plus", 20.0),
    "codex:team": ("ChatGPT Team", 30.0),
    "codex:pro": ("ChatGPT Pro", 200.0),
}

# Built-in fallback API list prices per 1M tokens (input, output, cache_read, cache_write)
_FALLBACK_LIST_PRICES: tuple[tuple[str, ModelPricing], ...] = (
    ("opus", ModelPricing(input=15.0, output=75.0, cache_read=1.5, cache_write=18.75)),
    ("sonnet", ModelPricing(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75)),
    ("haiku", ModelPricing(input=0.8, output=4.0, cache_read=0.08, cache_write=1.0)),
    ("gpt-5.5", ModelPricing(input=2.5, output=10.0, cache_read=0.625, cache_write=2.5)),
    ("gpt-5.4-mini", ModelPricing(input=0.4, output=1.6, cache_read=0.1, cache_write=0.4)),
    ("gpt-5.4", ModelPricing(input=2.0, output=8.0, cache_read=0.5, cache_write=2.0)),
    ("codex-mini", ModelPricing(input=1.5, output=6.0, cache_read=0.375, cache_write=1.5)),
    ("gpt-5", ModelPricing(input=2.0, output=8.0, cache_read=0.5, cache_write=2.0)),
    ("o3-mini", ModelPricing(input=1.1, output=4.4, cache_read=0.55, cache_write=1.1)),
    ("o3", ModelPricing(input=2.0, output=8.0, cache_read=0.5, cache_write=2.0)),
    ("o4-mini", ModelPricing(input=1.1, output=4.4, cache_read=0.275, cache_write=1.1)),
    ("gpt-4o-mini", ModelPricing(input=0.15, output=0.6, cache_read=0.075, cache_write=0.15)),
    ("gpt-4o", ModelPricing(input=2.5, output=10.0, cache_read=1.25, cache_write=2.5)),
    ("flash-lite", ModelPricing(input=0.075, output=0.3, cache_read=0.02, cache_write=0.075)),
    ("flash", ModelPricing(input=0.15, output=0.6, cache_read=0.04, cache_write=0.15)),
    ("gemini", ModelPricing(input=1.25, output=10.0, cache_read=0.31, cache_write=1.25)),
    ("deepseek-reasoner", ModelPricing(input=0.55, output=2.19, cache_read=0.14, cache_write=0.55)),
    ("deepseek", ModelPricing(input=0.27, output=1.1, cache_read=0.07, cache_write=0.27)),
)


def estimate_list_cost_usd(
    model_name: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    registry: ModelsRegistry | None = None,
) -> float:
    """Estimate API list-price USD value of a token usage event."""
    low = (model_name or "").strip().lower()
    pricing: ModelPricing | None = None
    if registry is not None and low:
        if low in registry.models:
            pricing = registry.models[low].pricing_per_1m
        else:
            for cfg in registry.models.values():
                if cfg.model_id.lower() == low or cfg.alias.lower() == low:
                    pricing = cfg.pricing_per_1m
                    break
    if pricing is None:
        for kw, fb_price in _FALLBACK_LIST_PRICES:
            if kw in low:
                pricing = fb_price
                break
    if pricing is None:
        # Conservative default fallback when model name is unrecognized
        pricing = ModelPricing(input=1.5, output=6.0, cache_read=0.3, cache_write=1.5)
    cost = (
        input_tokens * pricing.input
        + output_tokens * pricing.output
        + cache_read_tokens * pricing.cache_read
        + cache_write_tokens * pricing.cache_write
    ) / 1_000_000.0
    return round(max(0.0, cost), 8)


def _short_path_hash(path: Path) -> str:
    norm = str(path.resolve()).lower() if os.name == "nt" else str(path.resolve())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


class HourlyTokenBar(BaseModel):
    """Single 1-hour bucket in the 24-hour all-machine HUD bar chart."""

    hour_iso: str
    hour_label: str
    swe_tokens: int = 0
    claude_tokens: int = 0
    codex_tokens: int = 0
    total_tokens: int = 0
    est_value_usd: float = 0.0


class ExternalSourceStats(BaseModel):
    """Token & equivalent API list-price summary for one external agent source."""

    source: str
    label: str
    sessions_count: int = 0
    active_sessions_24h: int = 0
    today_tokens: int = 0
    week_tokens: int = 0
    month_tokens: int = 0
    today_equiv_usd: float = 0.0
    month_equiv_usd: float = 0.0
    plan_name: str | None = None
    plan_monthly_usd: float | None = None
    plan_payback_multiple: float | None = None


class ExternalMachineSummary(BaseModel):
    """All-machine aggregated usage across SWE + external `~/.claude` & `~/.codex`."""

    enabled: bool = True
    indexed_files: int = 0
    pending_files: int = 0
    today_all_tokens: int = 0
    week_all_tokens: int = 0
    month_all_tokens: int = 0
    today_ext_equiv_usd: float = 0.0
    month_ext_equiv_usd: float = 0.0
    sources: list[ExternalSourceStats] = Field(default_factory=list)


class HudSnapshot(BaseModel):
    """Complete Agent HUD payload served to Cockpit wheel, hover popover, and Billing view."""

    generated_at: str = Field(default_factory=lambda: iso_utc(utc_now()))
    overall_status: QuotaRiskStatus = "healthy"
    vendors: list[VendorQuotaReading] = Field(default_factory=list)
    live_balances: dict[str, LiveBalanceReading] = Field(default_factory=dict)
    hourly_bars_24h: list[HourlyTokenBar] = Field(default_factory=list)
    tokens_24h_total: int = 0
    equiv_usd_24h_total: float = 0.0
    external: ExternalMachineSummary = Field(default_factory=ExternalMachineSummary)


class HudSqliteLedger:
    """Thread-safe SQLite store for incremental transcript offsets, events, and quota samples."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS file_checkpoints (
                    path TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    offset_bytes INTEGER NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    state_json TEXT NOT NULL DEFAULT '{}',
                    updated_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS external_usage_events (
                    event_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    at_ms INTEGER NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cache_read_tokens INTEGER NOT NULL,
                    cache_write_tokens INTEGER NOT NULL,
                    reasoning_tokens INTEGER NOT NULL,
                    est_cost_usd REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ext_events_at ON external_usage_events(at_ms);
                CREATE INDEX IF NOT EXISTS idx_ext_events_source_at ON external_usage_events(source, at_ms);
                CREATE TABLE IF NOT EXISTS quota_samples (
                    window_id TEXT NOT NULL,
                    at_ms INTEGER NOT NULL,
                    used_pct REAL NOT NULL,
                    reset_at_ms INTEGER,
                    plan TEXT,
                    PRIMARY KEY (window_id, at_ms)
                );
                """
            )

    # ------------------------------------------------------------------
    # Quota Samples & Burn-Rate / Forecast / Pace Math
    # ------------------------------------------------------------------

    def record_and_enrich_quotas(
        self,
        vendors: list[VendorQuotaReading],
        *,
        now: datetime,
    ) -> list[VendorQuotaReading]:
        now_ms = int(now.timestamp() * 1000)
        with self._lock, self._connect() as conn:
            for v in vendors:
                for w in v.windows:
                    if not w.stale:
                        obs_dt = parse_iso_utc(w.observed_at) or now
                        obs_ms = int(obs_dt.timestamp() * 1000)
                        rst_dt = parse_iso_utc(w.reset_at)
                        rst_ms = int(rst_dt.timestamp() * 1000) if rst_dt else None
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO quota_samples(window_id, at_ms, used_pct, reset_at_ms, plan)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (w.window_id, obs_ms, float(w.used_pct), rst_ms, v.plan),
                        )

            conn.execute(
                "DELETE FROM quota_samples WHERE at_ms < ?",
                (now_ms - QUOTA_SAMPLE_KEEP_MS,),
            )

            for v in vendors:
                for w in v.windows:
                    rows = conn.execute(
                        "SELECT at_ms, used_pct FROM quota_samples WHERE window_id = ? ORDER BY at_ms ASC",
                        (w.window_id,),
                    ).fetchall()
                    samples = [(int(r[0]), float(r[1])) for r in rows]
                    _apply_window_metrics(w, samples, now_ms=now_ms)
                # Re-evaluate vendor risk status if a live window is projected critical
                live_wins = [w for w in v.windows if not w.stale]
                if live_wins:
                    max_used = max(w.used_pct for w in live_wins)
                    if max_used >= 90.0:
                        v.status = "critical"
                    elif max_used >= 70.0 or any(w.before_reset for w in live_wins):
                        v.status = "warning"
                    else:
                        v.status = "healthy"
        return vendors

    # ------------------------------------------------------------------
    # Incremental External Transcript Scanner (`~/.claude` & `~/.codex`)
    # ------------------------------------------------------------------

    def scan_external_transcripts(
        self,
        *,
        home_dir: Path | None = None,
        claude_config_dir: Path | None = None,
        codex_home: Path | None = None,
        registry: ModelsRegistry | None = None,
        byte_budget: int = DEFAULT_SCAN_BUDGET_BYTES,
        now: datetime | None = None,
    ) -> tuple[int, int]:
        """Incrementally stream new JSONL lines from `~/.claude` and `~/.codex`."""
        now_dt = (now or utc_now()).astimezone(UTC)
        now_ms = int(now_dt.timestamp() * 1000)
        home = home_dir or Path.home()

        discovered: list[tuple[str, Path, int, int]] = []
        # 1. Discover Claude Code JSONL transcripts
        claude_roots: list[Path] = [
            home / ".claude" / "projects",
            home / ".config" / "claude" / "projects",
        ]
        env_claude = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
        if claude_config_dir is not None:
            claude_roots.append(claude_config_dir / "projects")
        elif env_claude:
            claude_roots.append(Path(env_claude).expanduser() / "projects")

        # 2. Discover Codex JSONL rollouts
        env_codex = os.environ.get("CODEX_HOME", "").strip()
        c_home = codex_home or (Path(env_codex).expanduser() if env_codex else (home / ".codex"))
        codex_roots: list[Path] = [
            c_home / "sessions",
            c_home / "archived_sessions",
        ]

        seen_files: set[Path] = set()
        for src_name, roots in (("claude", claude_roots), ("codex", codex_roots)):
            for root in roots:
                try:
                    is_dir = root.is_dir()
                except OSError:
                    is_dir = False
                if not is_dir:
                    continue
                for dirpath, _, filenames in os.walk(root):
                    for fname in filenames:
                        if not fname.endswith(".jsonl"):
                            continue
                        fpath = Path(dirpath) / fname
                        try:
                            resolved = fpath.resolve()
                            if resolved in seen_files:
                                continue
                            st = resolved.stat()
                            seen_files.add(resolved)
                            discovered.append((src_name, resolved, st.st_mtime_ns, st.st_size))
                        except OSError:
                            continue

        # Sort newest modified first so recent 24h/30d charts are always immediately current
        discovered.sort(key=lambda item: item[2], reverse=True)

        remaining_budget = max(64 * 1024, byte_budget)
        pending_count = 0

        with self._lock, self._connect() as conn:
            existing_rows = conn.execute(
                "SELECT path, mtime_ns, size_bytes, offset_bytes, session_id, state_json FROM file_checkpoints"
            ).fetchall()
            checkpoints: dict[str, tuple[int, int, int, str, str]] = {
                str(r[0]): (int(r[1]), int(r[2]), int(r[3]), str(r[4]), str(r[5]))
                for r in existing_rows
            }

            for src_name, fpath, mtime_ns, size_bytes in discovered:
                pkey = str(fpath)
                prev = checkpoints.get(pkey)
                if (
                    prev is not None
                    and prev[0] == mtime_ns
                    and prev[1] == size_bytes
                    and prev[2] >= size_bytes
                ):
                    continue
                if remaining_budget <= 0:
                    pending_count += 1
                    continue

                prev_offset = prev[2] if prev is not None else 0
                sess_id = prev[3] if prev is not None else fpath.stem
                raw_state = prev[4] if prev is not None else "{}"

                # If file shrunk/rewritten, wipe its prior events and restart from offset 0
                if size_bytes < prev_offset:
                    conn.execute("DELETE FROM external_usage_events WHERE file_path = ?", (pkey,))
                    prev_offset = 0
                    raw_state = "{}"

                try:
                    state_dict = json.loads(raw_state)
                    if not isinstance(state_dict, dict):
                        state_dict = {}
                except json.JSONDecodeError:
                    state_dict = {}

                consumed, new_offset, sess_id, new_events = _ingest_jsonl_slice(
                    source=src_name,
                    fpath=fpath,
                    start_offset=prev_offset,
                    max_bytes=remaining_budget,
                    session_id=sess_id,
                    state=state_dict,
                    registry=registry,
                    fallback_ms=int(mtime_ns // 1_000_000),
                )
                remaining_budget -= consumed
                if new_offset < size_bytes:
                    pending_count += 1

                if new_events:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO external_usage_events(
                            event_key, source, file_path, session_id, model, at_ms,
                            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                            reasoning_tokens, est_cost_usd
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        new_events,
                    )

                conn.execute(
                    """
                    INSERT OR REPLACE INTO file_checkpoints(
                        path, source, mtime_ns, size_bytes, offset_bytes, session_id, state_json, updated_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pkey,
                        src_name,
                        mtime_ns,
                        size_bytes,
                        new_offset,
                        sess_id,
                        json.dumps(state_dict, separators=(",", ":")),
                        now_ms,
                    ),
                )

        return len(discovered), pending_count

    def query_analytics(
        self,
        *,
        swe_ticks: list[NormalizedCostTick],
        vendors: list[VendorQuotaReading],
        indexed_files: int,
        pending_files: int,
        now: datetime,
    ) -> tuple[list[HourlyTokenBar], int, float, ExternalMachineSummary]:
        """Compute 24h stacked hourly bars and 1d/7d/30d external machine summaries."""
        now_utc = now.astimezone(UTC)
        now_ms = int(now_utc.timestamp() * 1000)
        cur_hour_dt = now_utc.replace(minute=0, second=0, microsecond=0)
        start_24h_dt = cur_hour_dt - timedelta(hours=23)
        start_24h_ms = int(start_24h_dt.timestamp() * 1000)

        today_start_dt = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
        today_ms = int(today_start_dt.timestamp() * 1000)
        week_ms = now_ms - 7 * 86_400_000
        month_ms = now_ms - 30 * 86_400_000

        hour_buckets: dict[int, dict[str, Any]] = {}
        for idx in range(24):
            h_dt = start_24h_dt + timedelta(hours=idx)
            h_ms = int(h_dt.timestamp() * 1000)
            hour_buckets[h_ms] = {
                "hour_iso": iso_utc(h_dt),
                "hour_label": h_dt.astimezone().strftime("%H:00"),
                "swe_tokens": 0,
                "claude_tokens": 0,
                "codex_tokens": 0,
                "est_value_usd": 0.0,
            }

        swe_today_tok = 0
        swe_week_tok = 0
        swe_month_tok = 0
        for t in swe_ticks:
            t_dt = parse_iso_utc(t.timestamp)
            if t_dt is None:
                continue
            t_ms = int(t_dt.timestamp() * 1000)
            tok = t.input_tokens + t.cache_read_tokens + t.cache_write_tokens + t.output_tokens
            if t_ms >= today_ms:
                swe_today_tok += tok
            if t_ms >= week_ms:
                swe_week_tok += tok
            if t_ms >= month_ms:
                swe_month_tok += tok
            if t_ms >= start_24h_ms:
                h_key = (t_ms // 3_600_000) * 3_600_000
                if h_key in hour_buckets:
                    hour_buckets[h_key]["swe_tokens"] += tok
                    hour_buckets[h_key]["est_value_usd"] += t.cost_usd

        with self._lock, self._connect() as conn:
            # 24h external hourly buckets
            rows_24h = conn.execute(
                """
                SELECT source, (at_ms / 3600000) * 3600000 AS h_ms,
                       SUM(input_tokens + output_tokens + cache_read_tokens + cache_write_tokens),
                       SUM(est_cost_usd)
                FROM external_usage_events
                WHERE at_ms >= ? AND at_ms <= ?
                GROUP BY source, h_ms
                """,
                (start_24h_ms, now_ms + 3_600_000),
            ).fetchall()
            for src, h_ms_raw, sum_tok, sum_usd in rows_24h:
                h_ms = int(h_ms_raw)
                if h_ms in hour_buckets:
                    col = "claude_tokens" if src == "claude" else "codex_tokens"
                    hour_buckets[h_ms][col] += int(sum_tok or 0)
                    hour_buckets[h_ms]["est_value_usd"] += float(sum_usd or 0.0)

            # Per-source 1d / 7d / 30d external summaries
            src_stats: list[ExternalSourceStats] = []
            vendor_by_name = {v.vendor: v for v in vendors}
            ext_today_tok = 0
            ext_week_tok = 0
            ext_month_tok = 0
            ext_today_usd = 0.0
            ext_month_usd = 0.0

            for src, label in (("claude", "Claude Code (全机)"), ("codex", "Codex (全机)")):
                agg_row = conn.execute(
                    """
                    SELECT
                        COUNT(DISTINCT session_id),
                        COUNT(DISTINCT CASE WHEN at_ms >= ? THEN session_id END),
                        COALESCE(SUM(CASE WHEN at_ms >= ? THEN input_tokens + output_tokens + cache_read_tokens + cache_write_tokens ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN at_ms >= ? THEN input_tokens + output_tokens + cache_read_tokens + cache_write_tokens ELSE 0 END), 0),
                        COALESCE(SUM(input_tokens + output_tokens + cache_read_tokens + cache_write_tokens), 0),
                        COALESCE(SUM(CASE WHEN at_ms >= ? THEN est_cost_usd ELSE 0.0 END), 0.0),
                        COALESCE(SUM(est_cost_usd), 0.0)
                    FROM external_usage_events
                    WHERE source = ? AND at_ms >= ?
                    """,
                    (start_24h_ms, today_ms, week_ms, today_ms, src, month_ms),
                ).fetchone()

                sess_total = int(agg_row[0] or 0) if agg_row else 0
                sess_24h = int(agg_row[1] or 0) if agg_row else 0
                t_day = int(agg_row[2] or 0) if agg_row else 0
                t_wk = int(agg_row[3] or 0) if agg_row else 0
                t_mo = int(agg_row[4] or 0) if agg_row else 0
                u_day = round(float(agg_row[5] or 0.0), 4) if agg_row else 0.0
                u_mo = round(float(agg_row[6] or 0.0), 4) if agg_row else 0.0

                ext_today_tok += t_day
                ext_week_tok += t_wk
                ext_month_tok += t_mo
                ext_today_usd += u_day
                ext_month_usd += u_mo

                v_read = vendor_by_name.get(src)
                plan_raw = (v_read.plan or "").lower() if v_read else ""
                plan_info = _PLAN_MONTHLY_USD.get(f"{src}:{plan_raw}")
                p_name = plan_info[0] if plan_info else (v_read.plan if v_read else None)
                p_price = plan_info[1] if plan_info else None
                payback = (
                    round(u_mo / p_price, 2) if (p_price and p_price > 0 and u_mo > 0) else None
                )

                src_stats.append(
                    ExternalSourceStats(
                        source=src,
                        label=label,
                        sessions_count=sess_total,
                        active_sessions_24h=sess_24h,
                        today_tokens=t_day,
                        week_tokens=t_wk,
                        month_tokens=t_mo,
                        today_equiv_usd=u_day,
                        month_equiv_usd=u_mo,
                        plan_name=p_name,
                        plan_monthly_usd=p_price,
                        plan_payback_multiple=payback,
                    )
                )

        bars: list[HourlyTokenBar] = []
        tot_24h_tok = 0
        tot_24h_usd = 0.0
        for h_ms in sorted(hour_buckets):
            b = hour_buckets[h_ms]
            tot = int(b["swe_tokens"]) + int(b["claude_tokens"]) + int(b["codex_tokens"])
            val = round(float(b["est_value_usd"]), 4)
            tot_24h_tok += tot
            tot_24h_usd += val
            bars.append(
                HourlyTokenBar(
                    hour_iso=b["hour_iso"],
                    hour_label=b["hour_label"],
                    swe_tokens=int(b["swe_tokens"]),
                    claude_tokens=int(b["claude_tokens"]),
                    codex_tokens=int(b["codex_tokens"]),
                    total_tokens=tot,
                    est_value_usd=val,
                )
            )

        ext_summary = ExternalMachineSummary(
            enabled=True,
            indexed_files=indexed_files,
            pending_files=pending_files,
            today_all_tokens=swe_today_tok + ext_today_tok,
            week_all_tokens=swe_week_tok + ext_week_tok,
            month_all_tokens=swe_month_tok + ext_month_tok,
            today_ext_equiv_usd=round(ext_today_usd, 4),
            month_ext_equiv_usd=round(ext_month_usd, 4),
            sources=src_stats,
        )
        return bars, tot_24h_tok, round(tot_24h_usd, 4), ext_summary


def _apply_window_metrics(
    w: QuotaWindow,
    samples: list[tuple[int, float]],
    *,
    now_ms: int,
) -> None:
    """Compute Agent HUD's burn rate, exhaustion forecast, and steady-pace budget."""
    rst_dt = parse_iso_utc(w.reset_at)
    rst_ms = int(rst_dt.timestamp() * 1000) if rst_dt else None
    dur_sec = float(w.window_seconds) if (w.window_seconds and w.window_seconds > 0) else None

    cycle: tuple[int, int, float] | None = None
    if rst_ms is not None and dur_sec is not None:
        start_ms = rst_ms - int(dur_sec * 1000)
        if start_ms <= now_ms < rst_ms:
            cycle = (start_ms, rst_ms, dur_sec)

    used = float(w.used_pct)
    rem = max(0.0, 100.0 - used)

    # 1. Steady-pace budget comparison
    elapsed_ratio: float | None = None
    if cycle is not None:
        start_ms, _, dur_s = cycle
        elapsed_ratio = max(0.0, min(1.0, (now_ms - start_ms) / (dur_s * 1000.0)))
        expected = round(elapsed_ratio * 100.0, 1)
        delta = round(used - expected, 1)
        w.expected_used_pct = expected
        w.pace_delta_pct = delta
        if delta > BUDGET_SLACK_PCT:
            w.pace_status = "ahead"
        elif delta < -BUDGET_SLACK_PCT:
            w.pace_status = "behind"
        else:
            w.pace_status = "on_track"

    # 2. Sampled recent burn rate within current cycle (never crossing a >=5% reset drop)
    sampled_rate: float | None = None
    if cycle is not None:
        start_ms, end_ms, dur_s = cycle
        cur_pts = [(at, u) for (at, u) in samples if start_ms <= at < end_ms and at <= now_ms]
        # Cut after any reset drop (>= 5.0 percentage points drop in used_pct)
        seg_start = 0
        for idx in range(len(cur_pts) - 1):
            if cur_pts[idx][1] - cur_pts[idx + 1][1] >= 5.0:
                seg_start = idx + 1
        cur_pts = cur_pts[seg_start:]

        interval_sec = 3600.0 if dur_s >= 86_400.0 else min(900.0, dur_s / 2.0)
        if len(cur_pts) >= 2:
            first_pt = cur_pts[0]
            last_pt = cur_pts[-1]
            span_sec = (last_pt[0] - first_pt[0]) / 1000.0
            if span_sec >= min(300.0, interval_sec * 0.5):
                pace_sec = (
                    7 * 86_400.0
                    if dur_s >= 28 * 86_400.0
                    else (86_400.0 if dur_s >= 7 * 86_400.0 else dur_s / 5.0)
                )
                cutoff_ms = last_pt[0] - int(pace_sec * 1000)
                anchor = first_pt
                for cand in reversed(cur_pts):
                    if cand[0] <= cutoff_ms:
                        anchor = cand
                        break
                hrs = (last_pt[0] - anchor[0]) / 3_600_000.0
                if hrs > 0.05:
                    sampled_rate = max(0.0, (last_pt[1] - anchor[1]) / hrs)

    pace_pair: tuple[float, ForecastBasis] | None = None
    if sampled_rate is not None:
        pace_pair = (round(sampled_rate, 2), "recent")
    elif (
        cycle is not None
        and elapsed_ratio is not None
        and elapsed_ratio >= WINDOW_BASIS_FROM_RATIO
        and used > 0.0
    ):
        hrs_since_start = (now_ms - cycle[0]) / 3_600_000.0
        if hrs_since_start > 0.05:
            pace_pair = (round(used / hrs_since_start, 2), "window")

    if pace_pair is not None:
        rate_hr, basis = pace_pair
        w.burn_rate_pct_per_hour = rate_hr
        w.basis = basis
        if rem <= 0.5:
            w.exhausts_at = iso_utc(datetime.fromtimestamp(now_ms / 1000.0, tz=UTC))
            w.before_reset = True
        elif rate_hr > 0.01 and rst_ms is not None:
            ms_to_empty = (rem / rate_hr) * 3_600_000.0
            exh_ms = now_ms + int(ms_to_empty)
            w.exhausts_at = iso_utc(datetime.fromtimestamp(exh_ms / 1000.0, tz=UTC))
            # Only raise `before_reset` warning on sampled recent rate or high window rate
            w.before_reset = exh_ms < rst_ms and basis == "recent"


def _ingest_jsonl_slice(
    *,
    source: str,
    fpath: Path,
    start_offset: int,
    max_bytes: int,
    session_id: str,
    state: dict[str, Any],
    registry: ModelsRegistry | None,
    fallback_ms: int,
) -> tuple[int, int, str, list[tuple[Any, ...]]]:
    """Read complete lines from `start_offset` up to `max_bytes` and emit normalized usage rows."""
    path_str = str(fpath)
    fhash = _short_path_hash(fpath)
    consumed = 0
    cur_offset = start_offset
    events_map: dict[str, tuple[Any, ...]] = {}

    try:
        with fpath.open("rb") as fh:
            fh.seek(start_offset)
            while consumed < max_bytes:
                line_start = cur_offset
                raw_line = fh.readline(4 * 1024 * 1024)
                if not raw_line:
                    break
                # Incomplete trailing line (client is still writing): wait for next pass
                if not raw_line.endswith(b"\n"):
                    break
                step_len = len(raw_line)
                cur_offset += step_len
                consumed += step_len

                if source == "claude" and (
                    b'"usage"' not in raw_line and b'"sessionId"' not in raw_line
                ):
                    continue
                if source == "codex" and (
                    b'"token_count"' not in raw_line
                    and b'"session_meta"' not in raw_line
                    and b'"turn_context"' not in raw_line
                ):
                    continue

                try:
                    obj = json.loads(raw_line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue

                if source == "claude":
                    sid = obj.get("sessionId")
                    if isinstance(sid, str) and sid.strip():
                        session_id = sid.strip()
                    if obj.get("type") != "assistant":
                        continue
                    msg = obj.get("message")
                    if not isinstance(msg, dict):
                        continue
                    usage = msg.get("usage")
                    if not isinstance(usage, dict):
                        continue
                    msg_id = str(msg.get("id") or obj.get("requestId") or f"o:{line_start}")
                    in_tok = max(0, int(usage.get("input_tokens") or 0))
                    out_tok = max(0, int(usage.get("output_tokens") or 0))
                    c_read = max(0, int(usage.get("cache_read_input_tokens") or 0))
                    c_write = max(0, int(usage.get("cache_creation_input_tokens") or 0))
                    details = usage.get("output_tokens_details")
                    reas = (
                        max(0, int(details.get("thinking_tokens") or 0))
                        if isinstance(details, dict)
                        else 0
                    )
                    if in_tok == 0 and out_tok == 0 and c_read == 0 and c_write == 0:
                        continue

                    seen_msgs = state.setdefault("msgs", {})
                    prev_vals = seen_msgs.get(msg_id, [0, 0, 0, 0, 0])
                    merged = [
                        max(int(prev_vals[0]), in_tok),
                        max(int(prev_vals[1]), out_tok),
                        max(int(prev_vals[2]), c_read),
                        max(int(prev_vals[3]), c_write),
                        max(int(prev_vals[4]), reas),
                    ]
                    if merged == prev_vals:
                        continue
                    seen_msgs[msg_id] = merged
                    # Keep state bounded to newest 200 message IDs per file
                    if len(seen_msgs) > 240:
                        for old_k in list(seen_msgs.keys())[:-180]:
                            seen_msgs.pop(old_k, None)

                    model_str = str(msg.get("model") or "claude-sonnet")
                    if model_str == "<synthetic>":
                        continue
                    ts_dt = parse_iso_utc(obj.get("timestamp"))
                    at_ms = int(ts_dt.timestamp() * 1000) if ts_dt else fallback_ms
                    ev_key = f"claude:{fhash}:{msg_id}"
                    cost = estimate_list_cost_usd(
                        model_str,
                        input_tokens=merged[0],
                        output_tokens=merged[1],
                        cache_read_tokens=merged[2],
                        cache_write_tokens=merged[3],
                        registry=registry,
                    )
                    events_map[ev_key] = (
                        ev_key,
                        "claude",
                        path_str,
                        session_id,
                        model_str,
                        at_ms,
                        merged[0],
                        merged[1],
                        merged[2],
                        merged[3],
                        merged[4],
                        cost,
                    )

                elif source == "codex":
                    ev_type = obj.get("type")
                    payload = obj.get("payload")
                    if not isinstance(payload, dict):
                        continue
                    if ev_type == "session_meta":
                        sid = payload.get("id")
                        if isinstance(sid, str) and sid.strip():
                            session_id = sid.strip()
                        mdl = payload.get("model")
                        if isinstance(mdl, str) and mdl.strip():
                            state["model"] = mdl.strip()
                        continue
                    if ev_type == "turn_context":
                        mdl = payload.get("model")
                        if isinstance(mdl, str) and mdl.strip():
                            state["model"] = mdl.strip()
                        continue
                    if ev_type != "event_msg" or payload.get("type") != "token_count":
                        continue
                    info = payload.get("info")
                    if not isinstance(info, dict):
                        continue
                    tot = info.get("total_token_usage")
                    if not isinstance(tot, dict):
                        continue
                    if not isinstance(tot.get("input_tokens"), int) or not isinstance(
                        tot.get("output_tokens"), int
                    ):
                        continue

                    cur_tot = [
                        max(0, int(tot.get("input_tokens") or 0)),
                        max(0, int(tot.get("output_tokens") or 0)),
                        max(0, int(tot.get("cached_input_tokens") or 0)),
                        max(0, int(tot.get("cache_write_input_tokens") or 0)),
                        max(0, int(tot.get("reasoning_output_tokens") or 0)),
                    ]
                    prev_tot = state.get("codex_tot")
                    is_reset = (
                        isinstance(prev_tot, list)
                        and len(prev_tot) == 5
                        and (
                            cur_tot[0] < int(prev_tot[0])
                            or cur_tot[1] < int(prev_tot[1])
                            or cur_tot[2] < int(prev_tot[2])
                        )
                    )
                    state["codex_tot"] = cur_tot

                    if isinstance(prev_tot, list) and len(prev_tot) == 5 and not is_reset:
                        delta = [max(0, cur_tot[i] - int(prev_tot[i])) for i in range(5)]
                    elif isinstance(info.get("last_token_usage"), dict):
                        last_u = info["last_token_usage"]
                        delta = [
                            max(0, int(last_u.get("input_tokens") or 0)),
                            max(0, int(last_u.get("output_tokens") or 0)),
                            max(0, int(last_u.get("cached_input_tokens") or 0)),
                            max(0, int(last_u.get("cache_write_input_tokens") or 0)),
                            max(0, int(last_u.get("reasoning_output_tokens") or 0)),
                        ]
                    else:
                        delta = cur_tot

                    if delta[0] == 0 and delta[1] == 0:
                        continue

                    # Codex `input_tokens` includes cached reads & writes; subtract to prevent double billing
                    uncached_in = max(0, delta[0] - delta[2] - delta[3])
                    out_tok = delta[1]
                    c_read = delta[2]
                    c_write = delta[3]
                    reas = delta[4]
                    model_str = str(state.get("model") or "gpt-5.4")
                    ts_dt = parse_iso_utc(obj.get("timestamp"))
                    at_ms = int(ts_dt.timestamp() * 1000) if ts_dt else fallback_ms
                    ev_key = f"codex:{fhash}:o{line_start}"
                    cost = estimate_list_cost_usd(
                        model_str,
                        input_tokens=uncached_in,
                        output_tokens=out_tok,
                        cache_read_tokens=c_read,
                        cache_write_tokens=c_write,
                        registry=registry,
                    )
                    events_map[ev_key] = (
                        ev_key,
                        "codex",
                        path_str,
                        session_id,
                        model_str,
                        at_ms,
                        uncached_in,
                        out_tok,
                        c_read,
                        c_write,
                        reas,
                        cost,
                    )
    except OSError:
        pass

    return consumed, cur_offset, session_id, list(events_map.values())


class AgentHudService:
    """Non-blocking Agent HUD coordinator for quotas, live API balances, and all-machine tokens."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        registry: ModelsRegistry,
        swe_scan_roots: list[Path] | None = None,
        home_dir: Path | None = None,
        claude_config_dir: Path | None = None,
        codex_home: Path | None = None,
        probe_fn: SubprocessProbeFn | None = None,
        http_get_fn: HttpGetJsonFn | None = None,
        enable_background_probes: bool = True,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        self.swe_scan_roots = list(swe_scan_roots or [self.workspace_root])
        self.home_dir = home_dir
        self.claude_config_dir = claude_config_dir
        self.codex_home = codex_home
        self._probe_fn = probe_fn
        self._http_get_fn = http_get_fn
        self.enable_background_probes = enable_background_probes

        self.ledger = HudSqliteLedger(self.workspace_root / "hud_ledger.sqlite3")
        self.agy_cache_path = self.workspace_root / "antigravity_usage_cache.json"

        self._state_lock = threading.Lock()
        self._refresh_gate = threading.Lock()
        self._cached_snapshot: HudSnapshot | None = None
        self._last_probe_mono: float = 0.0
        self._next_due_mono: float = 0.0
        self._refreshing = False
        self._binary_overrides: dict[str, str] = {}

    def set_binary_overrides(self, overrides: dict[str, str]) -> None:
        with self._state_lock:
            self._binary_overrides = dict(overrides)

    def get_snapshot(self, *, trigger_background: bool = True) -> HudSnapshot:
        """Return latest cached HUD snapshot immediately; schedule background probe if due."""
        now_mono = time.monotonic()
        with self._state_lock:
            snap = self._cached_snapshot
            due = now_mono >= self._next_due_mono and not self._refreshing

        if snap is None:
            # Fast initial pass without blocking on slow subprocesses/HTTP
            fast = self.refresh_now(
                allow_engine_probe=False,
                explicit_agy=False,
                probe_balances=False,
            )
            if trigger_background and self.enable_background_probes:
                self._spawn_background_refresh()
            return fast

        if due and trigger_background and self.enable_background_probes:
            self._spawn_background_refresh()
        return snap

    def _spawn_background_refresh(self) -> None:
        with self._state_lock:
            if self._refreshing:
                return
            self._refreshing = True

        def _worker() -> None:
            try:
                self.refresh_now(
                    allow_engine_probe=True,
                    explicit_agy=False,
                    probe_balances=True,
                )
            except Exception:
                logger.debug("Background Agent HUD refresh failed.", exc_info=True)
            finally:
                with self._state_lock:
                    self._refreshing = False

        threading.Thread(target=_worker, name="agentic-swe-hud-refresh", daemon=True).start()

    def notify_turn_finished(self) -> None:
        """Schedule a near-term quota refresh 8s after an active coding turn finishes."""
        with self._state_lock:
            soon = time.monotonic() + 8.0
            self._next_due_mono = min(self._next_due_mono, soon)

    def refresh_now(
        self,
        *,
        allow_engine_probe: bool = True,
        explicit_agy: bool = False,
        probe_balances: bool = True,
        now: datetime | None = None,
    ) -> HudSnapshot:
        """Execute one serialized HUD collection pass and update the shared snapshot."""
        with self._refresh_gate:
            now_dt = (now or utc_now()).astimezone(UTC)
            with self._state_lock:
                overrides = dict(self._binary_overrides)
                prev_snap = self._cached_snapshot

            claude_read = read_claude_quota(
                home_dir=self.home_dir,
                claude_config_dir=self.claude_config_dir,
                binary_override=overrides.get("cli_claude", ""),
                allow_engine_probe=allow_engine_probe,
                now=now_dt,
                probe_fn=self._probe_fn,
            )
            codex_read = read_codex_quota(
                home_dir=self.home_dir,
                codex_home=self.codex_home,
                binary_override=overrides.get("cli_codex", ""),
                allow_engine_probe=allow_engine_probe,
                now=now_dt,
                probe_fn=self._probe_fn,
            )
            agy_read = read_antigravity_quota(
                cache_path=self.agy_cache_path,
                binary_override=overrides.get("cli_antigravity", ""),
                explicit_refresh=explicit_agy,
                now=now_dt,
                probe_fn=self._probe_fn,
            )

            vendors = self.ledger.record_and_enrich_quotas(
                [claude_read, codex_read, agy_read],
                now=now_dt,
            )

            if probe_balances:
                live_bals = probe_live_balances(
                    self.registry,
                    now=now_dt,
                    http_get_fn=self._http_get_fn,
                )
                # Keep previous live balance if a transient network glitch skipped an account
                if prev_snap is not None:
                    merged_bals = dict(prev_snap.live_balances)
                    merged_bals.update(live_bals)
                    live_bals = merged_bals
            else:
                live_bals = dict(prev_snap.live_balances) if prev_snap is not None else {}

            indexed_cnt, pending_cnt = self.ledger.scan_external_transcripts(
                home_dir=self.home_dir,
                claude_config_dir=self.claude_config_dir,
                codex_home=self.codex_home,
                registry=self.registry,
                now=now_dt,
            )
            swe_ticks, _ = scan_cost_ticks(self.swe_scan_roots)
            bars_24h, tok_24h, usd_24h, ext_summary = self.ledger.query_analytics(
                swe_ticks=swe_ticks,
                vendors=vendors,
                indexed_files=indexed_cnt,
                pending_files=pending_cnt,
                now=now_dt,
            )

            overall = _compute_overall_risk(vendors, live_bals)
            snap = HudSnapshot(
                generated_at=iso_utc(now_dt),
                overall_status=overall,
                vendors=vendors,
                live_balances=live_bals,
                hourly_bars_24h=bars_24h,
                tokens_24h_total=tok_24h,
                equiv_usd_24h_total=usd_24h,
                external=ext_summary,
            )

            now_mono = time.monotonic()
            jitter = random.uniform(5.0, 35.0)
            cadence = 180.0 + jitter if (allow_engine_probe or probe_balances) else 2.0
            with self._state_lock:
                self._cached_snapshot = snap
                if allow_engine_probe or probe_balances:
                    self._last_probe_mono = now_mono
                self._next_due_mono = now_mono + cadence

            return snap


def _compute_overall_risk(
    vendors: list[VendorQuotaReading],
    live_balances: dict[str, LiveBalanceReading],
) -> QuotaRiskStatus:
    live_statuses: list[QuotaRiskStatus] = [v.status for v in vendors if v.status != "stale"]
    for bal in live_balances.values():
        warn_line = 10.0 if bal.currency == "CNY" else 2.0
        if not bal.available or bal.amount <= 0.0:
            live_statuses.append("critical")
        elif bal.amount <= warn_line:
            live_statuses.append("warning")
        else:
            live_statuses.append("healthy")

    if "critical" in live_statuses:
        return "critical"
    if "warning" in live_statuses:
        return "warning"
    if "healthy" in live_statuses:
        return "healthy"
    return "stale"
