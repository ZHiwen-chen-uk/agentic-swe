"""Official CLI quota readers and live vendor/relay API balance probers.

Implements Agent HUD's non-intrusive, zero-token-spend account inspection methods:
1. Claude Code: reads `.claude.json` `cachedUsageUtilization` (<60s fast path, <=30d fallback)
   and queries `claude -p --input-format stream-json ...` control `get_usage` without prompts.
2. Codex: queries `codex app-server --listen stdio://` (`account/rateLimits/read`) and
   supplements/falls back to `~/.codex/sessions/YYYY/MM/DD/*.jsonl` `token_count` headers.
3. Antigravity: reads cached `/usage` observations and executes `agy -p "/usage" --output-format json`
   strictly on explicit user refresh (never polled unattended).
4. Live API & Relay Balances: queries DeepSeek, OpenRouter, SiliconFlow, and NewAPI/OneAPI/Sub2API
   relay endpoints with HTTP redirects disabled and secrets scrubbed from all outputs.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from agentic_swe.config import ModelConfig, ModelsRegistry
from agentic_swe.core.cli_workers import resolve_cli_binary
from agentic_swe.tools.scrubber import scrub_secrets, win_subprocess_kwargs

logger = logging.getLogger(__name__)

QuotaRiskStatus = Literal["healthy", "warning", "critical", "stale"]
PaceStatus = Literal["ahead", "behind", "on_track", "unknown"]
ForecastBasis = Literal["recent", "window", "none"]

CLAUDE_CACHE_FRESH_MS = 60_000
CLAUDE_CACHE_KEEP_MS = 30 * 86_400_000
AGY_STALE_SEC = 300
AGY_KEEP_SEC = 30 * 86_400

_CLAUDE_FAMILIES = ("opus", "sonnet", "haiku", "fable", "mythos")


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(raw: str | float | None) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val <= 0 or not (val < 1e16):
            return None
        # Distinguish seconds vs milliseconds
        ts_sec = val / 1000.0 if val > 1e11 else val
        try:
            return datetime.fromtimestamp(ts_sec, tz=UTC)
        except (OSError, OverflowError, ValueError):
            return None
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def risk_status_for_used(used_pct: float, *, stale: bool = False) -> QuotaRiskStatus:
    """Map consumption percentage to Agent HUD's green / yellow (>=70%) / red (>=90%) levels."""
    if stale:
        return "stale"
    if used_pct >= 90.0:
        return "critical"
    if used_pct >= 70.0:
        return "warning"
    return "healthy"


def format_age_short(age_sec: float) -> str:
    sec = max(0, int(age_sec))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m"
    if sec < 86_400:
        return f"{sec // 3600}h"
    return f"{sec // 86_400}d"


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


class QuotaWindow(BaseModel):
    """Normalized subscription quota window (e.g. 5h rolling session or 7d weekly cap)."""

    window_id: str
    vendor: str
    seat_id: str
    name: str
    short_label: str
    used_pct: float = Field(..., ge=0.0, le=100.0)
    remaining_pct: float = Field(..., ge=0.0, le=100.0)
    reset_at: str | None = None
    window_seconds: int | None = None
    status: QuotaRiskStatus = "healthy"
    stale: bool = False
    source: str = ""
    observed_at: str = Field(default_factory=lambda: iso_utc(utc_now()))
    # The reading predates this window's reset: its old usage no longer applies (see
    # _void_elapsed_windows); the next real reading replaces it.
    reset_elapsed: bool = False

    # Enriched by HUD sample ledger (burn rate, exhaustion forecast, steady-pace budget)
    burn_rate_pct_per_hour: float | None = None
    basis: ForecastBasis = "none"
    exhausts_at: str | None = None
    before_reset: bool = False
    expected_used_pct: float | None = None
    pace_delta_pct: float | None = None
    pace_status: PaceStatus = "unknown"


class VendorQuotaReading(BaseModel):
    """Aggregated official quota state for one VIP CLI provider."""

    vendor: str
    seat_id: str
    title: str
    brand: str
    installed: bool = False
    account_label: str | None = None
    plan: str | None = None
    status: QuotaRiskStatus = "stale"
    tightest_used_pct: float | None = None
    shortest_used_pct: float | None = None
    windows: list[QuotaWindow] = Field(default_factory=list)
    notice: str = ""
    source: str = "none"
    checked_at: str = Field(default_factory=lambda: iso_utc(utc_now()))


class LiveBalanceReading(BaseModel):
    """Real-time balance returned by a supported API provider or relay."""

    account_id: str
    vendor: str
    label: str
    amount: float
    currency: Literal["USD", "CNY"] = "USD"
    available: bool = True
    source_kind: str = "official_api"
    checked_at: str = Field(default_factory=lambda: iso_utc(utc_now()))
    notice: str = ""


SubprocessProbeFn = Callable[[list[str], str | None, dict[str, str], float], tuple[int, str, str]]
HttpGetJsonFn = Callable[[str, dict[str, str], float], tuple[int, dict[str, Any] | None]]


def _default_subprocess_probe(
    argv: list[str],
    stdin_text: str | None,
    extra_env: dict[str, str],
    timeout_sec: float,
) -> tuple[int, str, str]:
    env = os.environ.copy()
    env.update(extra_env)
    try:
        proc = subprocess.run(
            argv,
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
            env=env,
            **win_subprocess_kwargs(),
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "Subprocess quota query timed out."
    except OSError as exc:
        return -1, "", f"Failed to execute CLI binary: {exc}"


def _jsonrpc_session_probe(
    argv: list[str],
    stdin_text: str | None,
    extra_env: dict[str, str],
    timeout_sec: float,
) -> tuple[int, str, str]:
    """Talk to a JSON-RPC stdio server one request at a time, keeping stdin open.

    `codex app-server` exits as soon as stdin reaches EOF, so writing every request and closing
    stdin at once (``subprocess.run(input=...)``) returns before any request is answered. Here
    each line is written in turn; a line carrying an ``id`` waits for the response with that
    id before the next is sent, and stdin is closed only at the end. Same contract as
    ``_default_subprocess_probe``: (returncode, stdout, stderr).
    """
    env = os.environ.copy()
    env.update(extra_env)
    deadline = time.monotonic() + timeout_sec
    out_lines: list[str] = []
    err_chunks: list[str] = []
    answered: set[Any] = set()
    lock = threading.Lock()
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            **win_subprocess_kwargs(),
        )
    except OSError as exc:
        return -1, "", f"Failed to execute CLI binary: {exc}"

    def _read_stdout() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            with lock:
                out_lines.append(line)
            if line.lstrip().startswith("{"):
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and "id" in msg:
                    with lock:
                        answered.add(msg["id"])

    def _read_stderr() -> None:
        assert proc.stderr is not None
        err_chunks.append(proc.stderr.read())

    threading.Thread(target=_read_stdout, daemon=True).start()
    threading.Thread(target=_read_stderr, daemon=True).start()
    timed_out = False
    try:
        assert proc.stdin is not None
        for raw in (stdin_text or "").splitlines():
            if not raw.strip():
                continue
            proc.stdin.write(raw + "\n")
            proc.stdin.flush()
            try:
                req_id = json.loads(raw).get("id")
            except (json.JSONDecodeError, AttributeError):
                req_id = None
            if req_id is None:
                continue
            while time.monotonic() < deadline and proc.poll() is None:
                with lock:
                    if req_id in answered:
                        break
                time.sleep(0.05)
            else:
                with lock:
                    if req_id not in answered:
                        timed_out = time.monotonic() >= deadline
                if timed_out or proc.poll() is not None:
                    break
    except (OSError, ValueError):
        pass  # the server went away mid-conversation; report whatever it answered
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)
    with lock:
        stdout = "\n".join(out_lines)
    stderr = "".join(err_chunks) + ("\nSubprocess quota query timed out." if timed_out else "")
    return (proc.returncode if proc.returncode is not None else -1), stdout, stderr


def _default_http_get_json(
    url: str,
    headers: dict[str, str],
    timeout_sec: float,
) -> tuple[int, dict[str, Any] | None]:
    # Never follow redirects carrying Authorization headers to another origin.
    with httpx.Client(follow_redirects=False, timeout=timeout_sec) as client:
        resp = client.get(url, headers=headers)
        if resp.status_code != 200:
            return resp.status_code, None
        data = resp.json()
        return resp.status_code, data if isinstance(data, dict) else None


def _void_elapsed_windows(windows: list[QuotaWindow], now: datetime) -> list[QuotaWindow]:
    """A window whose reset time has passed since it was read has been refilled.

    Showing the old percentage (with "resetting soon") is simply wrong; the honest statement
    is "reset, no newer reading". Such windows stay ``stale`` so they are never recorded as
    a quota sample and never mark a CLI seat as exhausted.
    """
    out: list[QuotaWindow] = []
    for w in windows:
        rst = parse_iso_utc(w.reset_at)
        obs = parse_iso_utc(w.observed_at)
        if rst is not None and rst <= now and (obs is None or obs < rst):
            w = w.model_copy(
                update={
                    "used_pct": 0.0,
                    "remaining_pct": 100.0,
                    "reset_at": None,
                    "status": "stale",
                    "stale": True,
                    "reset_elapsed": True,
                }
            )
        out.append(w)
    return out


def _finalize_vendor_reading(reading: VendorQuotaReading, now: datetime) -> VendorQuotaReading:
    reading.windows = _void_elapsed_windows(reading.windows, now)
    live_windows = [
        w
        for w in reading.windows
        if not w.stale and (w.reset_at is None or (parse_iso_utc(w.reset_at) or now) > now)
    ]
    pool = live_windows if live_windows else reading.windows
    if not pool:
        reading.status = "stale"
        reading.tightest_used_pct = None
        reading.shortest_used_pct = None
        return reading

    tightest = max(pool, key=lambda w: w.used_pct)
    reading.tightest_used_pct = round(tightest.used_pct, 1)

    timed = [w for w in pool if w.window_seconds and w.window_seconds > 0]
    if timed:
        shortest = min(timed, key=lambda w: (w.window_seconds or 0, -w.used_pct))
        reading.shortest_used_pct = round(shortest.used_pct, 1)
    else:
        reading.shortest_used_pct = reading.tightest_used_pct

    reading.status = "stale" if not live_windows else risk_status_for_used(tightest.used_pct)
    return reading


# ============================================================================
# 1. Claude Code Official Quota Reader
# ============================================================================


def _infer_claude_plan(oauth_account: dict[str, Any], fallback: str | None = None) -> str | None:
    org_type = str(oauth_account.get("organizationType") or "")
    tier = str(
        oauth_account.get("userRateLimitTier")
        or oauth_account.get("organizationRateLimitTier")
        or ""
    )
    mapped: str | None = None
    if org_type == "claude_max":
        if tier == "default_claude_max_5x":
            mapped = "max_5x"
        elif tier == "default_claude_max_20x":
            mapped = "max_20x"
        else:
            mapped = "max"
    elif org_type == "claude_pro":
        mapped = "pro"
    elif org_type == "claude_team":
        mapped = "team"
    elif org_type == "claude_enterprise":
        mapped = "enterprise"
    elif fallback:
        mapped = fallback
    else:
        for cand in ("max", "pro", "team", "enterprise"):
            if cand in tier.lower():
                mapped = cand
                break
    return mapped


def parse_claude_rate_limits(
    limits: dict[str, Any],
    *,
    observed_at: str,
    source: str,
    stale: bool = False,
) -> list[QuotaWindow]:
    """Parse Claude Code's `rate_limits` / `cachedUsageUtilization.utilization` object."""

    def _extract_win(obj: Any, val_key: str) -> tuple[float, str | None] | None:
        if not isinstance(obj, dict):
            return None
        raw_val = obj.get(val_key)
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
            return None
        pct = round(max(0.0, min(100.0, float(raw_val))), 1)
        rst_dt = parse_iso_utc(obj.get("resets_at"))
        return pct, (iso_utc(rst_dt) if rst_dt else None)

    session_win = _extract_win(limits.get("five_hour"), "utilization")
    week_win = _extract_win(limits.get("seven_day"), "utilization")
    if session_win is None and week_win is None:
        return []

    family_wins: dict[str, tuple[float, str | None]] = {}
    for fam in _CLAUDE_FAMILIES:
        found = _extract_win(limits.get(f"seven_day_{fam}"), "utilization")
        if found is not None:
            family_wins[fam] = found

    raw_scoped = limits.get("limits")
    if isinstance(raw_scoped, list):
        for entry in raw_scoped:
            if not isinstance(entry, dict) or entry.get("kind") != "weekly_scoped":
                continue
            model_info = (entry.get("scope") or {}).get("model") or {}
            if not isinstance(model_info, dict):
                continue
            disp = str(model_info.get("display_name") or model_info.get("id") or "").lower()
            fam_hit = next((f for f in _CLAUDE_FAMILIES if f in disp), None)
            key_name = fam_hit or disp.strip()
            if not key_name:
                continue
            found = _extract_win(entry, "percent")
            if found is not None:
                family_wins[key_name] = found

    out: list[QuotaWindow] = []
    if session_win is not None:
        pct, rst = session_win
        out.append(
            QuotaWindow(
                window_id="claude:5h",
                vendor="claude",
                seat_id="cli_claude",
                name="5h 会话限额",
                short_label="5h",
                used_pct=pct,
                remaining_pct=round(100.0 - pct, 1),
                reset_at=rst,
                window_seconds=5 * 3600,
                status=risk_status_for_used(pct, stale=stale),
                stale=stale,
                source=source,
                observed_at=observed_at,
            )
        )
    if week_win is not None:
        pct, rst = week_win
        out.append(
            QuotaWindow(
                window_id="claude:7d",
                vendor="claude",
                seat_id="cli_claude",
                name="7d 全模型周限额",
                short_label="7d",
                used_pct=pct,
                remaining_pct=round(100.0 - pct, 1),
                reset_at=rst,
                window_seconds=7 * 86_400,
                status=risk_status_for_used(pct, stale=stale),
                stale=stale,
                source=source,
                observed_at=observed_at,
            )
        )
    for fam in sorted(family_wins):
        pct, rst = family_wins[fam]
        cap = fam.capitalize()
        out.append(
            QuotaWindow(
                window_id=f"claude:7d:{fam}",
                vendor="claude",
                seat_id="cli_claude",
                name=f"7d 周限额 · {cap}",
                short_label=f"{cap} 7d",
                used_pct=pct,
                remaining_pct=round(100.0 - pct, 1),
                reset_at=rst,
                window_seconds=7 * 86_400,
                status=risk_status_for_used(pct, stale=stale),
                stale=stale,
                source=source,
                observed_at=observed_at,
            )
        )
    return out


def _claude_unavailable_notice(oauth_account: dict[str, Any], plan_tier: str | None) -> str:
    """Why no Claude windows are shown, without blaming API-key mode on a subscriber.

    A fresh `claude -p` process that has not made a model request reports
    ``rate_limits_available: false`` even for Pro/Max subscribers, so "unavailable" alone
    does not mean the account has no subscription.
    """
    billing = str(oauth_account.get("billingType") or "").lower()
    org_type = str(oauth_account.get("organizationType") or "").lower()
    subscribed = "subscription" in billing or org_type.startswith("claude_") or bool(plan_tier)
    if subscribed:
        plan = (plan_tier or org_type.replace("claude_", "") or "订阅").capitalize()
        return (
            f"Claude {plan} 订阅：Claude Code 在未发起对话的进程中不提供窗口用量，"
            "HUD 暂时无法离线读取；可在 Claude Code 中用 /usage 查看"
        )
    return "当前登录方式无订阅窗口限额（可能为 API Key 模式）"


def _read_claude_config_json(home_dir: Path, claude_config_dir: Path | None) -> dict[str, Any]:
    candidates: list[Path] = []
    if claude_config_dir is not None:
        candidates.append(claude_config_dir / ".claude.json")
    candidates.append(home_dir / ".claude.json")
    candidates.append(home_dir / ".claude" / ".claude.json")
    for path in candidates:
        if _safe_is_file(path):
            try:
                raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                if isinstance(raw, dict):
                    return raw
            except (OSError, json.JSONDecodeError):
                continue
    return {}


def read_claude_quota(
    *,
    home_dir: Path | None = None,
    claude_config_dir: Path | None = None,
    binary_override: str = "",
    allow_engine_probe: bool = True,
    now: datetime | None = None,
    probe_fn: SubprocessProbeFn | None = None,
) -> VendorQuotaReading:
    """Read Claude Code subscription windows from `.claude.json` cache or `get_usage` control RPC."""
    now_dt = (now or utc_now()).astimezone(UTC)
    now_ms = int(now_dt.timestamp() * 1000)
    now_iso = iso_utc(now_dt)
    home = home_dir or Path.home()
    cfg_dir_env = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    cfg_dir = claude_config_dir or (Path(cfg_dir_env).expanduser() if cfg_dir_env else None)

    bin_path = resolve_cli_binary("cli_claude", binary_override)
    config_doc = _read_claude_config_json(home, cfg_dir)
    oauth_acct = config_doc.get("oauthAccount")
    oauth_dict = oauth_acct if isinstance(oauth_acct, dict) else {}
    account_uuid = str(oauth_dict.get("accountUuid") or "").strip()
    email_label = str(oauth_dict.get("emailAddress") or "").strip() or None
    plan_tier = _infer_claude_plan(oauth_dict)

    reading = VendorQuotaReading(
        vendor="claude",
        seat_id="cli_claude",
        title="Claude Code",
        brand="claude",
        installed=bin_path is not None,
        account_label=email_label,
        plan=plan_tier,
        checked_at=now_iso,
    )

    # Check `.claude.json` cachedUsageUtilization
    cached_rec = config_doc.get("cachedUsageUtilization")
    cached_windows: list[QuotaWindow] = []
    cached_age_ms: int | None = None
    if isinstance(cached_rec, dict) and account_uuid:
        rec_uuid = str(cached_rec.get("accountUuid") or "").strip()
        fetched_ms_raw = cached_rec.get("fetchedAtMs")
        util_obj = cached_rec.get("utilization")
        if (
            rec_uuid == account_uuid
            and isinstance(fetched_ms_raw, (int, float))
            and isinstance(util_obj, dict)
        ):
            age_ms = now_ms - int(fetched_ms_raw)
            if 0 <= age_ms < CLAUDE_CACHE_KEEP_MS:
                cached_age_ms = age_ms
                obs_dt = datetime.fromtimestamp(float(fetched_ms_raw) / 1000.0, tz=UTC)
                is_fresh = age_ms < CLAUDE_CACHE_FRESH_MS
                cached_windows = parse_claude_rate_limits(
                    util_obj,
                    observed_at=iso_utc(obs_dt),
                    source="claude_cache",
                    stale=not is_fresh,
                )
                if is_fresh and cached_windows:
                    reading.windows = cached_windows
                    reading.source = "claude_cache"
                    return _finalize_vendor_reading(reading, now_dt)

    # Query `claude` engine control_request `get_usage` when allowed and installed
    engine_err = ""
    if allow_engine_probe and bin_path is not None:
        runner = probe_fn or _default_subprocess_probe
        extra_env = {"CLAUDE_CODE_ENTRYPOINT": "agentic-swe-hud"}
        if cfg_dir is not None:
            extra_env["CLAUDE_CONFIG_DIR"] = str(cfg_dir)
        argv = [
            bin_path,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--settings",
            '{"disableAllHooks":true}',
        ]
        req_line = (
            json.dumps(
                {
                    "type": "control_request",
                    "request_id": "agent-hud-usage",
                    "request": {"subtype": "get_usage", "skip_behaviors": True},
                }
            )
            + "\n"
        )
        rc, stdout, stderr = runner(argv, req_line, extra_env, 18.0)
        for line in stdout.splitlines():
            stripped = line.strip()
            if not stripped or "control_response" not in stripped:
                continue
            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict) or msg.get("type") != "control_response":
                continue
            resp_obj = msg.get("response") or {}
            if not isinstance(resp_obj, dict):
                continue
            if resp_obj.get("subtype") == "error":
                engine_err = scrub_secrets(str(resp_obj.get("error") or "get_usage failed"))
                break
            payload = resp_obj.get("response")
            if isinstance(payload, dict):
                rate_limits = payload.get("rate_limits")
                if isinstance(rate_limits, dict):
                    wins = parse_claude_rate_limits(
                        rate_limits,
                        observed_at=now_iso,
                        source="claude_engine",
                        stale=False,
                    )
                    if wins:
                        reading.windows = wins
                        reading.source = "claude_engine"
                        return _finalize_vendor_reading(reading, now_dt)
                if payload.get("rate_limits_available") is False:
                    engine_err = _claude_unavailable_notice(oauth_dict, plan_tier)
                break
        if not engine_err and rc != 0:
            engine_err = scrub_secrets((stderr or stdout).strip()[:160] or f"exit {rc}")

    # Fallback to stale `.claude.json` cached windows if available
    if cached_windows and cached_age_ms is not None:
        reading.windows = cached_windows
        reading.source = "claude_cache_stale"
        age_txt = format_age_short(cached_age_ms / 1000.0)
        reading.notice = f"显示 Claude 本地缓存记录（{age_txt}前）"
        if engine_err:
            reading.notice += f" · {engine_err}"
        return _finalize_vendor_reading(reading, now_dt)

    if not bin_path:
        reading.notice = "未检测到已安装的 Claude Code CLI"
    elif engine_err:
        reading.notice = engine_err
    elif not account_uuid:
        reading.notice = "Claude Code 尚未登录订阅账号"
    else:
        reading.notice = "暂无可用的官方配额读数（点击刷新探测）"
    return _finalize_vendor_reading(reading, now_dt)


# ============================================================================
# 2. Codex Official Quota Reader (app-server + session_limits fallback)
# ============================================================================


def _decode_jwt_email(token: str | None) -> str | None:
    if not token or "." not in token:
        return None
    parts = token.split(".")
    if len(parts) < 2:
        return None
    body = parts[1]
    pad = "=" * ((4 - len(body) % 4) % 4)
    try:
        decoded = base64.urlsafe_b64decode(body + pad).decode("utf-8", errors="replace")
        claims = json.loads(decoded)
        if isinstance(claims, dict):
            email = claims.get("email")
            if isinstance(email, str) and email.strip():
                return email.strip()
    except (ValueError, OSError):
        return None
    return None


def _read_codex_auth_identity(codex_home: Path) -> str | None:
    auth_file = codex_home / "auth.json"
    if not _safe_is_file(auth_file):
        return None
    try:
        raw = json.loads(auth_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    tokens = raw.get("tokens")
    if isinstance(tokens, dict):
        return _decode_jwt_email(tokens.get("id_token"))
    return None


def _window_labels_for_mins(
    bucket_id: str, bucket_name: str, mins: int | None, slot: str
) -> tuple[str, str, int | None]:
    prefix = "" if bucket_id == "codex" else f"{bucket_name} · "
    short_prefix = "" if bucket_id == "codex" else f"{bucket_name} "
    if mins is not None and mins > 0:
        secs = int(mins * 60)
        if 240 <= mins <= 360:
            return f"{prefix}5h 会话限额", f"{short_prefix}5h".strip(), secs
        if 10_000 <= mins <= 10_200:
            return f"{prefix}7d 周限额", f"{short_prefix}7d".strip(), secs
        if mins >= 1440:
            days = max(1, round(mins / 1440))
            return f"{prefix}{days}d 限额", f"{short_prefix}{days}d".strip(), secs
        hrs = max(1, round(mins / 60))
        return f"{prefix}{hrs}h 限额", f"{short_prefix}{hrs}h".strip(), secs
    if slot == "primary":
        return f"{prefix}5h 会话限额", f"{short_prefix}5h".strip(), 5 * 3600
    return f"{prefix}7d 周限额", f"{short_prefix}7d".strip(), 7 * 86_400


def parse_codex_limits_payload(
    limits_payload: dict[str, Any],
    *,
    observed_at: str,
    source: str,
    stale: bool = False,
) -> tuple[list[QuotaWindow], str | None]:
    """Parse Codex `account/rateLimits/read` or normalized session `rate_limits` object."""
    buckets: list[tuple[str, dict[str, Any]]] = []
    by_id = limits_payload.get("rateLimitsByLimitId")
    if isinstance(by_id, dict):
        for bid, bval in by_id.items():
            if isinstance(bval, dict):
                buckets.append((str(bid), bval))
    else:
        single = limits_payload.get("rateLimits")
        if isinstance(single, dict):
            bid = str(single.get("limitId") or single.get("limit_id") or "codex")
            buckets.append((bid, single))

    buckets.sort(key=lambda item: (0 if item[0] == "codex" else 1, item[0]))
    plan_type: str | None = None
    windows: list[QuotaWindow] = []

    for bid, bucket in buckets:
        if plan_type is None:
            raw_plan = bucket.get("planType") or bucket.get("plan_type")
            if isinstance(raw_plan, str) and raw_plan.strip():
                plan_type = raw_plan.strip()
        bname = str(bucket.get("limitName") or bucket.get("limit_name") or bid)
        for slot in ("primary", "secondary"):
            wobj = bucket.get(slot)
            if not isinstance(wobj, dict):
                continue
            raw_pct = wobj.get("usedPercent")
            if raw_pct is None:
                raw_pct = wobj.get("used_percent")
            if not isinstance(raw_pct, (int, float)) or isinstance(raw_pct, bool):
                continue
            pct = round(max(0.0, min(100.0, float(raw_pct))), 1)
            raw_mins = wobj.get("windowDurationMins")
            if raw_mins is None:
                raw_mins = wobj.get("window_minutes")
            mins = int(raw_mins) if isinstance(raw_mins, (int, float)) and raw_mins > 0 else None
            rst_dt = parse_iso_utc(wobj.get("resetsAt") or wobj.get("resets_at"))
            full_name, short_lbl, win_secs = _window_labels_for_mins(bid, bname, mins, slot)
            windows.append(
                QuotaWindow(
                    window_id=f"codex:{bid}:{slot}",
                    vendor="codex",
                    seat_id="cli_codex",
                    name=full_name,
                    short_label=short_lbl,
                    used_pct=pct,
                    remaining_pct=round(100.0 - pct, 1),
                    reset_at=iso_utc(rst_dt) if rst_dt else None,
                    window_seconds=win_secs,
                    status=risk_status_for_used(pct, stale=stale),
                    stale=stale,
                    source=source,
                    observed_at=observed_at,
                )
            )
    return windows, plan_type


def read_codex_session_limits(
    codex_home: Path, *, now: datetime
) -> tuple[list[QuotaWindow], str | None, str | None]:
    """Read latest rate limits recorded inside `~/.codex/sessions/YYYY/MM/DD/*.jsonl`."""
    sessions_dir = codex_home / "sessions"
    if not _safe_is_dir(sessions_dir):
        return [], None, None

    # A resumed session keeps appending to the file of the day it STARTED, so the newest
    # reading can sit in an old day directory: rank every session file by modification time.
    cand_files: list[tuple[float, Path]] = []
    try:
        for dirpath, dirnames, filenames in os.walk(sessions_dir):
            depth = len(Path(dirpath).relative_to(sessions_dir).parts)
            if depth >= 3:  # YYYY/MM/DD: files live here, nothing below
                dirnames[:] = []
            for fname in filenames:
                if fname.endswith(".jsonl"):
                    fpath = Path(dirpath) / fname
                    try:
                        cand_files.append((fpath.stat().st_mtime, fpath))
                    except OSError:
                        continue
    except OSError:
        return [], None, None

    cand_files.sort(key=lambda item: item[0], reverse=True)
    tail_limit = 256 * 1024
    best: tuple[datetime, list[QuotaWindow], str | None] | None = None

    for _, fpath in cand_files[:8]:
        try:
            fsize = fpath.stat().st_size
            with fpath.open("rb") as fh:
                if fsize > tail_limit:
                    fh.seek(fsize - tail_limit)
                    raw_tail = fh.read()
                    nl_idx = raw_tail.find(b"\n")
                    if nl_idx >= 0:
                        raw_tail = raw_tail[nl_idx + 1 :]
                else:
                    raw_tail = fh.read()
        except OSError:
            continue

        for raw_line in reversed(raw_tail.splitlines()):
            if b"token_count" not in raw_line or b"rate_limits" not in raw_line:
                continue
            try:
                ev = json.loads(raw_line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            payload = ev.get("payload")
            if not isinstance(payload, dict) or payload.get("type") != "token_count":
                continue
            rl = payload.get("rate_limits")
            if not isinstance(rl, dict):
                continue
            if not isinstance(rl.get("primary"), dict) and not isinstance(
                rl.get("secondary"), dict
            ):
                continue
            obs_dt = parse_iso_utc(ev.get("timestamp")) or now
            age_sec = (now - obs_dt).total_seconds()
            is_stale = age_sec > 900  # >15m old session log reading is marked stale
            wins, plan = parse_codex_limits_payload(
                {"rateLimits": rl},
                observed_at=iso_utc(obs_dt),
                source="codex_session_log",
                stale=is_stale,
            )
            if wins:
                # Newest reading in this file; keep it only if newer than other files' ones.
                if best is None or obs_dt > best[0]:
                    best = (obs_dt, wins, plan)
                break
    if best is None:
        return [], None, None
    return best[1], best[2], iso_utc(best[0])


def read_codex_quota(
    *,
    home_dir: Path | None = None,
    codex_home: Path | None = None,
    binary_override: str = "",
    allow_engine_probe: bool = True,
    now: datetime | None = None,
    probe_fn: SubprocessProbeFn | None = None,
) -> VendorQuotaReading:
    """Read Codex subscription windows via `codex app-server` with session-log fallback."""
    now_dt = (now or utc_now()).astimezone(UTC)
    now_iso = iso_utc(now_dt)
    home = home_dir or Path.home()
    env_codex = os.environ.get("CODEX_HOME", "").strip()
    c_home = codex_home or (Path(env_codex).expanduser() if env_codex else (home / ".codex"))

    bin_path = resolve_cli_binary("cli_codex", binary_override)
    email_label = _read_codex_auth_identity(c_home)
    reading = VendorQuotaReading(
        vendor="codex",
        seat_id="cli_codex",
        title="Codex CLI",
        brand="gpt",
        installed=bin_path is not None,
        account_label=email_label,
        checked_at=now_iso,
    )

    engine_err = ""
    if allow_engine_probe and bin_path is not None:
        # app-server answers only while stdin stays open (it exits on EOF).
        runner = probe_fn or _jsonrpc_session_probe
        rpc_input = (
            "\n".join(
                [
                    json.dumps(
                        {
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "clientInfo": {
                                    "name": "agentic_swe_hud",
                                    "title": "Agentic SWE HUD",
                                    "version": "1.1",
                                }
                            },
                        }
                    ),
                    json.dumps({"method": "initialized"}),
                    json.dumps({"id": 2, "method": "account/rateLimits/read"}),
                    json.dumps({"id": 3, "method": "account/read", "params": {}}),
                ]
            )
            + "\n"
        )
        rc, stdout, stderr = runner(
            [bin_path, "app-server", "--listen", "stdio://"],
            rpc_input,
            {"CODEX_HOME": str(c_home)},
            14.0,
        )
        limits_result: dict[str, Any] | None = None
        acct_result: dict[str, Any] | None = None
        for line in stdout.splitlines():
            stripped = line.strip()
            if not stripped or not stripped.startswith("{"):
                continue
            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            msg_id = msg.get("id")
            if msg_id == 2:
                if isinstance(msg.get("result"), dict):
                    limits_result = msg["result"]
                elif isinstance(msg.get("error"), dict):
                    engine_err = scrub_secrets(str(msg["error"].get("message") or ""))
            elif msg_id == 3 and isinstance(msg.get("result"), dict):
                acct_obj = msg["result"].get("account")
                acct_result = acct_obj if isinstance(acct_obj, dict) else msg["result"]

        if acct_result:
            rep_email = acct_result.get("email")
            if isinstance(rep_email, str) and rep_email.strip():
                reading.account_label = rep_email.strip()
            rep_plan = acct_result.get("planType")
            if isinstance(rep_plan, str) and rep_plan.strip():
                reading.plan = rep_plan.strip()

        if limits_result is not None:
            wins, plan = parse_codex_limits_payload(
                limits_result,
                observed_at=now_iso,
                source="codex_app_server",
                stale=False,
            )
            if plan and not reading.plan:
                reading.plan = plan
            if wins:
                reading.windows = wins
                reading.source = "codex_app_server"
                return _finalize_vendor_reading(reading, now_dt)

        if not engine_err and rc != 0:
            engine_err = scrub_secrets((stderr or stdout).strip()[:160] or f"exit {rc}")

    # Supplement / fallback to `~/.codex/sessions` latest `token_count` rate_limits
    sess_wins, sess_plan, sess_obs = read_codex_session_limits(c_home, now=now_dt)
    if sess_wins:
        reading.windows = sess_wins
        if sess_plan and not reading.plan:
            reading.plan = sess_plan
        reading.source = "codex_session_log"
        obs_dt = parse_iso_utc(sess_obs) or now_dt
        age_txt = format_age_short((now_dt - obs_dt).total_seconds())
        reading.notice = f"来自 Codex 最近会话记录（{age_txt}前）"
        return _finalize_vendor_reading(reading, now_dt)

    if not bin_path:
        reading.notice = "未检测到已安装的 Codex CLI"
    elif engine_err:
        reading.notice = engine_err
    else:
        reading.notice = "暂无可用的官方配额读数（登录 Codex 或发起一次会话后可见）"
    return _finalize_vendor_reading(reading, now_dt)


# ============================================================================
# 3. Antigravity CLI Official Quota Reader (`agy -p "/usage" --output-format json`)
# ============================================================================


def _is_safe_agy_cli_binary(bin_path: str) -> bool:
    """Avoid launching a GUI wrapper script that opens the desktop IDE instead of CLI."""
    p = Path(bin_path)
    try:
        if p.stat().st_size < 64 * 1024 and p.suffix.lower() in ("", ".cmd", ".bat", ".sh"):
            head = p.read_bytes()[:4096].lower()
            if b"electron" in head and b"antigravity-cli" not in head and b"agy-cli" not in head:
                return False
    except OSError:
        return False
    return True


def parse_antigravity_usage_json(
    body: dict[str, Any],
    *,
    observed_at: str,
    stale: bool = False,
) -> tuple[list[QuotaWindow], str]:
    """Parse `agy -p "/usage" --output-format json` payload."""
    if body.get("status") == "ERROR":
        reason = str(body.get("error") or "").strip()
        return [], f"Antigravity 配额读取失败：{reason or '未知错误'}"
    cmd = body.get("command")
    if body.get("status") != "SUCCESS" or not isinstance(cmd, dict) or cmd.get("name") != "usage":
        return [], "Antigravity CLI 返回了未识别的 /usage 格式"
    groups = (cmd.get("data") or {}).get("groups")
    if not isinstance(groups, list):
        return [], "Antigravity CLI 未返回配额分组"

    windows: list[QuotaWindow] = []
    seen_ids: set[str] = set()
    multi_group = len(groups) > 1

    for group in groups:
        if not isinstance(group, dict):
            continue
        gname = str(group.get("name") or "").strip()
        buckets = group.get("buckets")
        if not isinstance(buckets, list):
            continue
        short_group = (
            "Gemini"
            if "gemini" in gname.lower()
            else (
                "Claude/GPT"
                if ("claude" in gname.lower() or "gpt" in gname.lower())
                else gname[:10]
            )
        )
        for bucket in buckets:
            if not isinstance(bucket, dict):
                continue
            bid = str(bucket.get("id") or "").strip()
            if not bid or bid in seen_ids:
                continue
            seen_ids.add(bid)
            frac = bucket.get("remaining_fraction")
            if not isinstance(frac, (int, float)) or isinstance(frac, bool):
                continue
            frac_f = float(frac)
            if not (0.0 <= frac_f <= 1.0):
                continue
            used = round((1.0 - frac_f) * 100.0, 1)
            win_kind = str(bucket.get("window") or "").lower()
            if win_kind == "5h" or "5h" in bid:
                win_sec: int | None = 5 * 3600
                period_short = "5h"
            elif win_kind == "weekly" or "weekly" in bid:
                win_sec = 7 * 86_400
                period_short = "7d"
            else:
                win_sec = None
                period_short = win_kind or bid

            raw_rst = str(bucket.get("reset_time") or "").strip()
            rst_dt = parse_iso_utc(raw_rst)
            # `agy` reports 1970-01-01T00:00:00Z for an unused bucket
            rst_iso = iso_utc(rst_dt) if (rst_dt and rst_dt.year > 1971) else None

            bname = str(bucket.get("name") or bid).strip()
            full_name = f"{gname} · {bname}" if gname else bname
            short_lbl = f"{short_group} {period_short}".strip() if multi_group else period_short

            windows.append(
                QuotaWindow(
                    window_id=f"antigravity:{bid}",
                    vendor="antigravity",
                    seat_id="cli_antigravity",
                    name=full_name,
                    short_label=short_lbl,
                    used_pct=used,
                    remaining_pct=round(100.0 - used, 1),
                    reset_at=rst_iso,
                    window_seconds=win_sec,
                    status=risk_status_for_used(used, stale=stale),
                    stale=stale,
                    source="agy_usage",
                    observed_at=observed_at,
                )
            )

    notice = "" if windows else "agy 未返回可用的百分比配额"
    return windows, notice


def read_antigravity_quota(
    *,
    cache_path: Path,
    binary_override: str = "",
    explicit_refresh: bool = False,
    now: datetime | None = None,
    probe_fn: SubprocessProbeFn | None = None,
) -> VendorQuotaReading:
    """Read Antigravity quota from local cache, running `agy -p /usage` only on explicit refresh."""
    now_dt = (now or utc_now()).astimezone(UTC)
    now_iso = iso_utc(now_dt)
    bin_path = resolve_cli_binary("cli_antigravity", binary_override)
    safe_cli = bool(bin_path and _is_safe_agy_cli_binary(bin_path))

    reading = VendorQuotaReading(
        vendor="antigravity",
        seat_id="cli_antigravity",
        title="Antigravity CLI",
        brand="gemini",
        installed=safe_cli,
        account_label="Antigravity CLI",
        checked_at=now_iso,
    )

    memo: dict[str, Any] = {}
    if _safe_is_file(cache_path):
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                memo = loaded
        except (OSError, json.JSONDecodeError):
            memo = {}

    probe_err = ""
    if explicit_refresh and safe_cli and bin_path is not None:
        runner = probe_fn or _default_subprocess_probe
        rc, stdout, stderr = runner(
            [bin_path, "-p", "/usage", "--output-format", "json"],
            None,
            {"AGY_CLI_DISABLE_AUTO_UPDATE": "true"},
            25.0,
        )
        parsed_json: dict[str, Any] | None = None
        for candidate in (stdout.strip(), *[ln.strip() for ln in reversed(stdout.splitlines())]):
            if not candidate.startswith("{"):
                continue
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    parsed_json = obj
                    break
            except json.JSONDecodeError:
                continue

        if parsed_json is not None:
            wins, err_note = parse_antigravity_usage_json(
                parsed_json, observed_at=now_iso, stale=False
            )
            if wins:
                memo = {
                    "at": now_iso,
                    "raw_body": parsed_json,
                    "failed": "",
                }
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps(memo, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                except OSError:
                    pass
                reading.windows = wins
                reading.source = "agy_usage"
                return _finalize_vendor_reading(reading, now_dt)
            probe_err = err_note
        else:
            probe_err = scrub_secrets((stderr or stdout).strip()[:160] or f"agy exit {rc}")
        memo["failed"] = probe_err
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(memo, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass

    # Restore cached `/usage` observation if within 30 days
    cached_at_dt = parse_iso_utc(memo.get("at"))
    raw_body = memo.get("raw_body")
    if cached_at_dt is not None and isinstance(raw_body, dict):
        age_sec = (now_dt - cached_at_dt).total_seconds()
        if 0 <= age_sec < AGY_KEEP_SEC:
            is_stale = age_sec > AGY_STALE_SEC
            wins, _ = parse_antigravity_usage_json(
                raw_body, observed_at=iso_utc(cached_at_dt), stale=is_stale
            )
            if wins:
                reading.windows = wins
                reading.source = "agy_usage_cache" if is_stale else "agy_usage"
                age_txt = format_age_short(age_sec)
                reading.notice = f"上次手动刷新于 {age_txt}前"
                if probe_err:
                    reading.notice += f" · 本次刷新失败：{probe_err}"
                return _finalize_vendor_reading(reading, now_dt)

    if not safe_cli:
        reading.notice = "未检测到可用的 agy 命令行工具"
    elif probe_err:
        reading.notice = probe_err
    else:
        reading.notice = "按需查询（点击「刷新配额」执行 agy /usage，避免后台自动唤醒抢占会话）"
    return _finalize_vendor_reading(reading, now_dt)


# ============================================================================
# 4. Live API & Relay Balance Probers (DeepSeek / OpenRouter / SiliconFlow / NewAPI)
# ============================================================================


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if abs(f) < 1e15 else None
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned:
            return None
        try:
            f = float(cleaned)
            return f if abs(f) < 1e15 else None
        except ValueError:
            return None
    return None


def _probe_deepseek_balance(
    account_id: str,
    api_key: str,
    now_iso: str,
    http_get: HttpGetJsonFn,
) -> LiveBalanceReading | None:
    code, body = http_get(
        "https://api.deepseek.com/user/balance",
        {"Authorization": f"Bearer {api_key}"},
        10.0,
    )
    if code != 200 or not isinstance(body, dict):
        return None
    available = bool(body.get("is_available", True))
    infos = body.get("balance_infos")
    if not isinstance(infos, list) or not infos:
        return None
    # Prefer USD if non-zero, otherwise CNY or first valid currency
    picked: tuple[Literal["USD", "CNY"], float] | None = None
    for row in infos:
        if not isinstance(row, dict):
            continue
        cur = str(row.get("currency") or "").upper()
        amt = _safe_float(row.get("total_balance"))
        if cur in ("USD", "CNY") and amt is not None:
            cur_lit: Literal["USD", "CNY"] = "USD" if cur == "USD" else "CNY"
            if picked is None or (amt > 0 and picked[1] <= 0):
                picked = (cur_lit, round(amt, 4))
    if picked is None:
        return None
    return LiveBalanceReading(
        account_id=account_id,
        vendor="deepseek",
        label="DeepSeek API",
        amount=picked[1],
        currency=picked[0],
        available=available,
        source_kind="official_api",
        checked_at=now_iso,
        notice="" if available else "DeepSeek 报告该账户余额当前不可用于调用",
    )


def _probe_openrouter_balance(
    account_id: str,
    origin: str,
    api_key: str,
    now_iso: str,
    http_get: HttpGetJsonFn,
) -> LiveBalanceReading | None:
    auth = {"Authorization": f"Bearer {api_key}"}
    code, body = http_get(f"{origin}/api/v1/credits", auth, 10.0)
    if code == 200 and isinstance(body, dict) and isinstance(body.get("data"), dict):
        data = body["data"]
        tot = _safe_float(data.get("total_credits"))
        used = _safe_float(data.get("total_usage"))
        if tot is not None and used is not None:
            return LiveBalanceReading(
                account_id=account_id,
                vendor="openrouter",
                label="OpenRouter",
                amount=round(tot - used, 4),
                currency="USD",
                available=(tot - used) > 0,
                source_kind="official_api",
                checked_at=now_iso,
            )
    code2, body2 = http_get(f"{origin}/api/v1/key", auth, 10.0)
    if code2 == 200 and isinstance(body2, dict) and isinstance(body2.get("data"), dict):
        rem = _safe_float(body2["data"].get("limit_remaining"))
        if rem is not None:
            return LiveBalanceReading(
                account_id=account_id,
                vendor="openrouter",
                label="OpenRouter Key",
                amount=round(rem, 4),
                currency="USD",
                available=rem > 0,
                source_kind="official_api",
                checked_at=now_iso,
            )
    return None


def _probe_siliconflow_balance(
    account_id: str,
    origin: str,
    api_key: str,
    now_iso: str,
    http_get: HttpGetJsonFn,
) -> LiveBalanceReading | None:
    code, body = http_get(
        f"{origin}/v1/user/info",
        {"Authorization": f"Bearer {api_key}"},
        10.0,
    )
    if code != 200 or not isinstance(body, dict):
        return None
    data = body.get("data")
    if not isinstance(data, dict):
        return None
    amt = _safe_float(data.get("totalBalance"))
    if amt is None:
        amt = _safe_float(data.get("balance"))
    if amt is None:
        return None
    return LiveBalanceReading(
        account_id=account_id,
        vendor="siliconflow",
        label="SiliconFlow",
        amount=round(amt, 4),
        currency="CNY",
        available=amt > 0,
        source_kind="official_api",
        checked_at=now_iso,
    )


def _probe_relay_balance(
    account_id: str,
    origin: str,
    host: str,
    api_key: str,
    now_iso: str,
    http_get: HttpGetJsonFn,
) -> LiveBalanceReading | None:
    """Try NewAPI/OneAPI (`/api/status` + `/api/usage/token/`) then Sub2API (`/v1/usage`)."""
    auth = {"Authorization": f"Bearer {api_key}"}
    code_st, status_body = http_get(f"{origin}/api/status", {}, 8.0)
    if (
        code_st == 200
        and isinstance(status_body, dict)
        and isinstance(status_body.get("data"), dict)
    ):
        st_data = status_body["data"]
        per_unit = _safe_float(st_data.get("quota_per_unit")) or 500_000.0
        if per_unit > 0:
            code_u, u_body = http_get(f"{origin}/api/usage/token/", auth, 8.0)
            if code_u == 200 and isinstance(u_body, dict) and isinstance(u_body.get("data"), dict):
                udata = u_body["data"]
                u_quota_obj = udata.get("user_quota")
                raw_q = (
                    _safe_float(u_quota_obj.get("total_available"))
                    if isinstance(u_quota_obj, dict)
                    else None
                )
                if raw_q is None and udata.get("unlimited_quota") is not True:
                    raw_q = _safe_float(udata.get("total_available"))
                if raw_q is not None:
                    disp = str(st_data.get("quota_display_type") or "USD").upper()
                    if disp == "CNY":
                        exch = _safe_float(st_data.get("usd_exchange_rate")) or 1.0
                        amt = (raw_q / per_unit) * exch
                        cur: Literal["USD", "CNY"] = "CNY"
                    else:
                        amt = raw_q / per_unit
                        cur = "USD"
                    sys_name = str(st_data.get("system_name") or "").strip()[:32] or host
                    return LiveBalanceReading(
                        account_id=account_id,
                        vendor="relay",
                        label=sys_name,
                        amount=round(amt, 4),
                        currency=cur,
                        available=amt > 0,
                        source_kind="newapi_relay",
                        checked_at=now_iso,
                    )

    # Fallback: Sub2API `/v1/usage`
    code_sub, sub_body = http_get(f"{origin}/v1/usage", auth, 8.0)
    if code_sub == 200 and isinstance(sub_body, dict):
        q_obj = sub_body.get("quota")
        rem = (
            _safe_float(sub_body.get("remaining"))
            or (_safe_float(q_obj.get("remaining")) if isinstance(q_obj, dict) else None)
            or _safe_float(sub_body.get("balance"))
        )
        if rem is not None:
            unit_raw = str(
                sub_body.get("unit")
                or (q_obj.get("unit") if isinstance(q_obj, dict) else None)
                or "USD"
            ).upper()
            cur_sub: Literal["USD", "CNY"] = "CNY" if unit_raw in ("CNY", "RMB", "¥") else "USD"
            return LiveBalanceReading(
                account_id=account_id,
                vendor="relay",
                label=host,
                amount=round(rem, 4),
                currency=cur_sub,
                available=rem > 0,
                source_kind="sub2api_relay",
                checked_at=now_iso,
            )
    return None


_NON_RELAY_OFFICIAL_HOSTS = frozenset(
    {
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "localhost",
        "127.0.0.1",
        "::1",
    }
)


def probe_live_balances(
    registry: ModelsRegistry,
    *,
    now: datetime | None = None,
    http_get_fn: HttpGetJsonFn | None = None,
) -> dict[str, LiveBalanceReading]:
    """Probe live API balances for all supported configured accounts & environment keys."""
    now_iso = iso_utc((now or utc_now()).astimezone(UTC))
    http_get = http_get_fn or _default_http_get_json
    results: dict[str, LiveBalanceReading] = {}

    # Group configured models by account_id
    by_account: dict[str, list[ModelConfig]] = {}
    for cfg in registry.models.values():
        if cfg.is_local_free():
            continue
        by_account.setdefault(cfg.resolve_account_id(), []).append(cfg)

    for acc_id, cfgs in by_account.items():
        api_key = next((c.resolve_api_key() for c in cfgs if c.resolve_api_key()), None)
        if not api_key or any(ch in api_key for ch in ("\r", "\n", "\x00")):
            continue
        base_url = next((c.resolve_base_url() for c in cfgs if c.resolve_base_url()), None)
        parsed = urlparse(base_url) if base_url else None
        host = (parsed.hostname or "").lower() if parsed else ""
        origin = (
            f"{parsed.scheme}://{parsed.netloc}" if (parsed and parsed.scheme == "https") else ""
        )

        try:
            if acc_id == "deepseek" or host == "api.deepseek.com":
                hit = _probe_deepseek_balance(acc_id, api_key, now_iso, http_get)
                if hit is not None:
                    results[acc_id] = hit
            elif acc_id == "openrouter" or host == "openrouter.ai":
                eff_origin = origin or "https://openrouter.ai"
                hit = _probe_openrouter_balance(acc_id, eff_origin, api_key, now_iso, http_get)
                if hit is not None:
                    results[acc_id] = hit
            elif acc_id == "siliconflow" or "siliconflow" in host:
                eff_origin = origin or "https://api.siliconflow.cn"
                hit = _probe_siliconflow_balance(acc_id, eff_origin, api_key, now_iso, http_get)
                if hit is not None:
                    results[acc_id] = hit
            elif origin and host and host not in _NON_RELAY_OFFICIAL_HOSTS:
                hit = _probe_relay_balance(acc_id, origin, host, api_key, now_iso, http_get)
                if hit is not None:
                    results[acc_id] = hit
        except (httpx.HTTPError, ValueError, OSError) as exc:
            logger.debug("Live balance probe skipped for %s: %s", acc_id, scrub_secrets(str(exc)))

    # Also auto-discover standalone env keys (DEEPSEEK_API_KEY / OPENROUTER_API_KEY / SILICONFLOW_API_KEY)
    # even when not yet added to models.yaml, matching Agent HUD's zero-config discovery.
    standalone_specs: tuple[tuple[str, str], ...] = (
        ("deepseek", "DEEPSEEK_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("siliconflow", "SILICONFLOW_API_KEY"),
    )
    for acc_id, env_name in standalone_specs:
        if acc_id in results:
            continue
        key_val = os.environ.get(env_name, "").strip()
        if not key_val or any(ch in key_val for ch in ("\r", "\n", "\x00")):
            continue
        try:
            if acc_id == "deepseek":
                hit = _probe_deepseek_balance(acc_id, key_val, now_iso, http_get)
            elif acc_id == "openrouter":
                hit = _probe_openrouter_balance(
                    acc_id, "https://openrouter.ai", key_val, now_iso, http_get
                )
            else:
                hit = _probe_siliconflow_balance(
                    acc_id, "https://api.siliconflow.cn", key_val, now_iso, http_get
                )
            if hit is not None:
                results[acc_id] = hit
        except (httpx.HTTPError, ValueError, OSError):
            continue

    return results
