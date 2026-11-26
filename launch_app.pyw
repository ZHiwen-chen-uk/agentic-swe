"""Double-click Windows desktop launcher (runs via pythonw.exe without a console window)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_swe.desktop import main  # noqa: E402

if __name__ == "__main__":
    main(["--project-root", str(ROOT)])
