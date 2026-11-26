"""Native Windows desktop window launcher for Agentic SWE Cockpit.

Launches the full Agentic SWE Cockpit inside a standalone native Windows application
window (zero browser chrome, dedicated taskbar window) using a 3-tier strategy:
1. `pywebview` (Windows WebView2 native window) if installed (`pip install .[desktop]`)
2. Built-in Windows Microsoft Edge (`msedge.exe --app=...`) or Chrome (`--app=...`)
   with an isolated user-data-dir so closing the window cleanly stops the backend server
3. Fallback to system default browser.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import webbrowser
from pathlib import Path

from agentic_swe.dashboard.server import DashboardServer, create_dashboard_server


def find_windows_app_browser() -> Path | None:
    """Locate Microsoft Edge or Google Chrome on Windows for frameless --app mode."""
    candidates: list[Path] = []
    if os.name == "nt":
        for env_key in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
            base = os.environ.get(env_key)
            if not base:
                continue
            b = Path(base)
            candidates.extend(
                [
                    b / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                    b / "Google" / "Chrome" / "Application" / "chrome.exe",
                ]
            )
    for binary in ("msedge", "microsoft-edge", "chrome", "google-chrome", "chromium"):
        found = shutil.which(binary)
        if found:
            candidates.append(Path(found))

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def launch_desktop_window(
    server: DashboardServer,
    *,
    title: str = "Agentic SWE Cockpit",
    width: int = 1440,
    height: int = 920,
    profile_dir: Path | None = None,
    prefer_pywebview: bool = True,
) -> str:
    """Start `server` and open it in a native desktop window; returns backend mode used."""
    server.start()
    url = server.url

    try:
        # Tier 1: Native WebView2 window via optional pywebview
        if prefer_pywebview:
            try:
                webview = importlib.import_module("webview")
                webview.create_window(title, url=url, width=width, height=height, min_size=(960, 640))
                webview.start()
                return "pywebview"
            except ImportError:
                pass

        # Tier 2: Zero-dependency native Windows Edge/Chrome --app window
        browser_exe = find_windows_app_browser()
        if browser_exe is not None:
            prof = (
                profile_dir
                if profile_dir is not None
                else (
                    server.runtime.app_config.paths.workspace_root / "desktop_profile"
                    if server.runtime is not None
                    else Path.home() / ".agentic_swe_desktop"
                )
            )
            prof.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(browser_exe),
                f"--app={url}",
                f"--window-size={width},{height}",
                f"--user-data-dir={prof}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
            ]
            proc = subprocess.Popen(cmd)
            proc.wait()
            return f"app_window:{browser_exe.name}"

        # Tier 3: Standard browser fallback
        webbrowser.open(url)
        print(f"{title} running at {url} (press Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return "webbrowser"
    finally:
        server.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="agentic-swe-app",
        description="Launch Agentic SWE Cockpit inside a standalone native Windows window.",
    )
    parser.add_argument("--port", type=int, default=0, help="Local port (0 = auto free port)")
    parser.add_argument("--width", type=int, default=1440, help="Window width (default: 1440)")
    parser.add_argument("--height", type=int, default=920, help="Window height (default: 920)")
    parser.add_argument("--project-root", default=None, help="Path to Agentic SWE project root")
    parser.add_argument("--models-yaml", default=None, help="Path to custom models.yaml")
    parser.add_argument(
        "--scan-dir",
        action="append",
        default=[],
        help="Additional directory containing events.jsonl files (repeatable)",
    )
    parser.add_argument(
        "--no-pywebview",
        action="store_true",
        help="Skip pywebview and use Edge/Chrome native --app window directly",
    )
    args = parser.parse_args(argv)

    extra_roots = [Path(p).resolve() for p in args.scan_dir]
    srv = create_dashboard_server(
        project_root=args.project_root,
        models_yaml=args.models_yaml,
        extra_scan_roots=extra_roots or None,
        host="127.0.0.1",
        port=args.port,
    )
    launch_desktop_window(
        srv,
        width=args.width,
        height=args.height,
        prefer_pywebview=not args.no_pywebview,
    )


if __name__ == "__main__":
    main()
