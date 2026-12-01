"""Time spent waiting for a human must not count against agent time limits.

Phase and node timeouts exist to stop agents that spin; a run parked on a budget prompt, a
plan/amendment/dependency approval, or an operator pause is not spinning. Every human wait
is recorded here, and orchestration measures time with :func:`active_clock`, which is the
monotonic clock minus all recorded waiting.

Process-wide by design (the cockpit runs one pipeline at a time). If two parallel workers
wait at once, both waits are subtracted, which only ever makes limits more lenient.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

_lock = threading.Lock()
_waited_sec = 0.0


@contextmanager
def human_wait() -> Iterator[None]:
    """Wrap any block that is blocked on a human decision."""
    started = time.monotonic()
    try:
        yield
    finally:
        global _waited_sec
        with _lock:
            _waited_sec += time.monotonic() - started


def total_waited_sec() -> float:
    with _lock:
        return _waited_sec


def active_clock() -> float:
    """Monotonic seconds excluding every recorded human wait (use for agent time limits)."""
    return time.monotonic() - total_waited_sec()
