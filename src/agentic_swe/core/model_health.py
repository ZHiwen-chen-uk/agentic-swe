"""Which models the router may call: automatic suspension plus the user's manual override.

A provider that answers "payment required" / "credits depleted" will keep failing until the
account is topped up, so retrying it on every call only adds latency and log noise. Such a
model is suspended for a while. The user can override per model in the cockpit:

* ``auto``     follow automatic suspension (default)
* ``enabled``  always try it, even while suspended (e.g. right after topping up)
* ``disabled`` never use it until switched back
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

ManualMode = Literal["auto", "enabled", "disabled"]

_BILLING_RE = re.compile(
    r"HTTP 402|payment required|credits? (?:are |is )?depleted|insufficient[_ ]quota|"
    r"credit balance|billing|prepayment|exceeded your current quota|out of credits",
    re.IGNORECASE,
)
DEFAULT_SUSPEND_SEC = 1800.0


def is_billing_error(status_code: int | None, message: str) -> bool:
    """Errors that persist until the account is funded (not transient rate limits)."""
    return status_code == 402 or bool(_BILLING_RE.search(message or ""))


def _now() -> datetime:
    return datetime.now(UTC)


class ModelHealthRegistry:
    def __init__(self, storage_path: str | Path | None = None, *,
                 now_fn: Any = _now) -> None:
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self._now = now_fn
        self._lock = threading.Lock()
        self._models: dict[str, dict[str, Any]] = {}
        if self.storage_path is not None and self.storage_path.is_file():
            try:
                raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._models = {k: v for k, v in raw.items() if isinstance(v, dict)}
            except (OSError, ValueError):
                self._models = {}

    def _save(self) -> None:
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".model_health_", dir=str(self.storage_path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self._models, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, self.storage_path)

    def _suspended_until(self, entry: dict[str, Any]) -> datetime | None:
        until = entry.get("suspended_until")
        if not until:
            return None
        try:
            parsed = datetime.fromisoformat(until)
        except ValueError:
            return None
        return parsed if parsed > self._now() else None

    def is_usable(self, alias: str) -> bool:
        with self._lock:
            entry = self._models.get(alias, {})
            mode = entry.get("manual", "auto")
            if mode == "disabled":
                return False
            if mode == "enabled":
                return True
            return self._suspended_until(entry) is None

    def is_manually_disabled(self, alias: str) -> bool:
        with self._lock:
            return self._models.get(alias, {}).get("manual") == "disabled"

    def suspend(self, alias: str, reason: str, *, seconds: float = DEFAULT_SUSPEND_SEC) -> None:
        with self._lock:
            entry = self._models.setdefault(alias, {})
            entry["suspended_until"] = (self._now() + timedelta(seconds=seconds)).isoformat()
            entry["reason"] = reason[:400]
            entry["suspended_at"] = self._now().isoformat()
            self._save()

    def set_manual(self, alias: str, mode: ManualMode, *, clear_suspension: bool = False) -> None:
        if mode not in ("auto", "enabled", "disabled"):
            raise ValueError("mode must be 'auto', 'enabled' or 'disabled'.")
        with self._lock:
            entry = self._models.setdefault(alias, {})
            entry["manual"] = mode
            if clear_suspension:
                entry.pop("suspended_until", None)
                entry.pop("reason", None)
            self._save()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Per model: manual mode, whether usable, and any active automatic suspension."""
        with self._lock:
            out: dict[str, dict[str, Any]] = {}
            for alias, entry in self._models.items():
                until = self._suspended_until(entry)
                mode = entry.get("manual", "auto")
                if until is None and mode == "auto":
                    continue  # healthy and not overridden: nothing to show
                out[alias] = {
                    "manual": mode,
                    "suspended": until is not None,
                    "suspended_until": until.isoformat() if until else None,
                    "reason": entry.get("reason", "") if until else "",
                    "usable": mode == "enabled" or (mode == "auto" and until is None),
                }
            return out
