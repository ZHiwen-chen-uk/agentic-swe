"""HUD remaining-quota accuracy regressions (found on a real machine, 2026-12-05).

The HUD showed Codex 5h 17% used / 7d 7% used while the official numbers were 0% / 50%:
1. the app-server probe wrote every request and closed stdin at once; `codex app-server`
   exits on EOF, so it never answered and the HUD fell back to an old session log;
2. that fallback only looked at the 10 newest day directories, but a resumed session keeps
   appending to the file of the day it started;
3. a window whose reset time had passed still showed its old percentage;
4. a Claude Pro subscriber was told "probably API-key mode".
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agentic_swe.core import hud_accounts as h

# A JSON-RPC stdio server that, like `codex app-server`, quits the moment stdin hits EOF
# (pending requests unanswered) and answers each request only after a short delay.
_EOF_QUITTING_SERVER = r"""
import json, queue, sys, threading, time
q = queue.Queue()
def reader():
    for line in sys.stdin:
        q.put(line)
    q.put(None)
threading.Thread(target=reader, daemon=True).start()
while True:
    item = q.get()
    if item is None:
        sys.exit(0)
    msg = json.loads(item)
    if "id" in msg:
        time.sleep(0.3)
        if not q.empty() and q.queue[-1] is None:
            sys.exit(0)  # stdin already closed: give up like the real server
        print(json.dumps({"id": msg["id"], "result": {"echo": msg.get("method")}}), flush=True)
"""

_REQUESTS = (
    "\n".join(
        json.dumps(x)
        for x in (
            {"id": 1, "method": "initialize"},
            {"method": "initialized"},
            {"id": 2, "method": "account/rateLimits/read"},
        )
    )
    + "\n"
)


def _answered_ids(stdout: str) -> set[int]:
    ids = set()
    for line in stdout.splitlines():
        if line.strip().startswith("{"):
            ids.add(json.loads(line).get("id"))
    return ids


def test_session_probe_gets_answers_from_an_eof_quitting_server() -> None:
    argv = [sys.executable, "-c", _EOF_QUITTING_SERVER]
    _rc, out_old, _ = h._default_subprocess_probe(argv, _REQUESTS, {}, 15.0)
    assert 2 not in _answered_ids(out_old)  # the old one-shot probe: nothing useful back
    rc, out_new, _err = h._jsonrpc_session_probe(argv, _REQUESTS, {}, 15.0)
    assert _answered_ids(out_new) >= {1, 2} and rc == 0


def test_codex_reader_uses_the_session_probe_by_default() -> None:
    import inspect

    src = inspect.getsource(h.read_codex_quota)
    assert "probe_fn or _jsonrpc_session_probe" in src


def _token_count(ts: datetime, used5: float, used7: float, reset5: datetime) -> str:
    return (
        json.dumps(
            {
                "timestamp": ts.isoformat().replace("+00:00", "Z"),
                "payload": {
                    "type": "token_count",
                    "rate_limits": {
                        "limit_id": "codex",
                        "primary": {
                            "used_percent": used5,
                            "window_minutes": 300,
                            "resets_at": int(reset5.timestamp()),
                        },
                        "secondary": {
                            "used_percent": used7,
                            "window_minutes": 10080,
                            "resets_at": int((reset5 + timedelta(days=6)).timestamp()),
                        },
                    },
                },
            }
        )
        + "\n"
    )


def test_session_fallback_finds_the_newest_reading_in_an_old_day_directory(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    sessions = tmp_path / ".codex" / "sessions"
    # Twelve newer day directories with older readings...
    for day in range(1, 13):
        d = sessions / "2026" / "11" / f"{day:02d}"
        d.mkdir(parents=True)
        f = d / "rollout.jsonl"
        f.write_text(
            _token_count(now - timedelta(days=3, hours=day), 11, 3, now + timedelta(hours=1)),
            encoding="utf-8",
        )
        os.utime(f, (time.time() - 86_400 * 3, time.time() - 86_400 * 3))
    # ...and a resumed session started in October that holds the newest reading.
    old = sessions / "2026" / "10" / "06"
    old.mkdir(parents=True)
    resumed = old / "rollout-resumed.jsonl"
    resumed.write_text(
        _token_count(now - timedelta(minutes=2), 42, 61, now + timedelta(hours=3)), encoding="utf-8"
    )
    wins, _plan, observed = h.read_codex_session_limits(tmp_path / ".codex", now=now)
    assert observed == "2026-12-05T11:58:00Z"
    assert [(w.short_label, w.used_pct) for w in wins] == [("5h", 42.0), ("7d", 61.0)]


def _window(used: float, *, observed: datetime, reset: datetime | None) -> h.QuotaWindow:
    return h.QuotaWindow(
        window_id="codex:codex:primary",
        vendor="codex",
        seat_id="cli_codex",
        name="5h",
        short_label="5h",
        used_pct=used,
        remaining_pct=100 - used,
        reset_at=h.iso_utc(reset) if reset else None,
        window_seconds=18_000,
        stale=True,
        observed_at=h.iso_utc(observed),
    )


def test_elapsed_windows_are_shown_as_reset_not_with_their_old_usage() -> None:
    now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    reading = h.VendorQuotaReading(vendor="codex", seat_id="cli_codex", title="Codex", brand="gpt")
    reading.windows = [
        _window(17.0, observed=now - timedelta(hours=26), reset=now - timedelta(hours=21)),
        _window(7.0, observed=now - timedelta(hours=26), reset=now + timedelta(days=5)),
    ]
    out = h._finalize_vendor_reading(reading, now)
    elapsed, weekly = out.windows
    assert elapsed.reset_elapsed and elapsed.used_pct == 0.0 and elapsed.reset_at is None
    assert elapsed.stale  # never recorded as a sample, never marks a seat exhausted
    assert not weekly.reset_elapsed and weekly.used_pct == 7.0
    assert out.tightest_used_pct == 7.0  # not the void 17%


def test_claude_subscriber_is_not_told_it_uses_an_api_key() -> None:
    pro = {"billingType": "stripe_subscription", "organizationType": "claude_pro"}
    msg = h._claude_unavailable_notice(pro, "pro")
    assert "Pro" in msg and "API Key" not in msg and "/usage" in msg
    assert "API Key" in h._claude_unavailable_notice({}, None)
