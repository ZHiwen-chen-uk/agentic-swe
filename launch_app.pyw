"""Double-click Windows desktop launcher (runs via pythonw.exe without a console window)."""

from __future__ import annotations

import contextlib
import ctypes
import datetime
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

LOG_FILE = ROOT / ".agent_workspace" / "logs" / "desktop_launch.log"


def _report_fatal_error(exc: BaseException) -> None:
    tb = traceback.format_exc()
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(f"\n[{datetime.datetime.now().isoformat()}] Startup failure:\n{tb}\n")
    except OSError:
        pass
    if os.name == "nt":
        with contextlib.suppress(OSError, AttributeError):
            ctypes.windll.user32.MessageBoxW(
                0,
                f"Agentic SWE Cockpit 启动失败：\n\n{exc}\n\n详细日志已保存至：\n{LOG_FILE}",
                "Agentic SWE Cockpit 启动错误",
                0x10,
            )


if __name__ == "__main__":
    try:
        from agentic_swe.desktop import main

        main(["--project-root", str(ROOT)])
    except Exception as exc:
        _report_fatal_error(exc)
        raise
