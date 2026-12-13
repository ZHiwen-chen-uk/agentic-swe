"""Native Windows desktop window launcher for Agentic SWE Cockpit.

Launches the full Agentic SWE Cockpit inside a standalone native Windows application
window (zero browser chrome, dedicated taskbar window) using a 3-tier strategy:
1. `pywebview` (Windows WebView2 native window) if installed (`pip install .[desktop]`)
2. Built-in Windows Microsoft Edge (`msedge.exe --app=...`) or Chrome (`--app=...`)
   with anti-background-mode flags, active profile-lock detection (auto-allocating a
   clean session profile if a lingering background Edge process holds `lockfile`),
   and a fast-exit SSE keep-alive guard so the local server is never killed prematurely
   when Edge delegates a window to an existing browser process.
3. Fallback to system default browser.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import time
import webbrowser
from pathlib import Path

from agentic_swe.dashboard.server import DashboardServer, create_dashboard_server


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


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
        try:
            found = shutil.which(binary)
        except OSError:
            found = None
        if found:
            candidates.append(Path(found))

    for cand in candidates:
        if _safe_is_file(cand):
            return cand
    return None


def _is_profile_dir_locked(profile_dir: Path) -> bool:
    """Detect whether an active Edge/Chrome process currently holds this profile lockfile."""
    if not profile_dir.exists():
        return False
    for lock_name in ("lockfile", "SingletonLock"):
        lf = profile_dir / lock_name
        if not lf.exists() and not lf.is_symlink():
            continue
        try:
            # Removing a stale unlocked lockfile succeeds cleanly; an active Windows Edge
            # process holds an exclusive handle and raises PermissionError (WinError 32).
            lf.unlink()
        except OSError:
            return True
    return False


def _cleanup_stale_session_profiles(base_profile_dir: Path) -> None:
    """Remove unlocked temporary per-session profile folders left over from previous runs."""
    parent = base_profile_dir.parent
    prefix = f"{base_profile_dir.name}_s"
    if not parent.is_dir():
        return
    try:
        entries = list(parent.iterdir())
    except OSError:
        return
    for child in entries:
        if not child.is_dir() or not child.name.startswith(prefix):
            continue
        if not _is_profile_dir_locked(child):
            shutil.rmtree(child, ignore_errors=True)


def _select_unlocked_profile_dir(base_profile_dir: Path) -> tuple[Path, bool]:
    """Return `(profile_dir, is_ephemeral)` guaranteed not to be locked by a lingering browser."""
    _cleanup_stale_session_profiles(base_profile_dir)
    if not _is_profile_dir_locked(base_profile_dir):
        base_profile_dir.mkdir(parents=True, exist_ok=True)
        return base_profile_dir, False

    session_dir = (
        base_profile_dir.parent / f"{base_profile_dir.name}_s{os.getpid()}_{int(time.time())}"
    )
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir, True


def _wait_while_browser_connected(
    server: DashboardServer,
    *,
    initial_grace_sec: float = 15.0,
    idle_shutdown_sec: float = 10.0,
    poll_interval_sec: float = 0.25,
) -> None:
    """Keep server alive after a fast browser handoff until the UI tab closes."""
    start_ts = time.monotonic()
    saw_client = False
    try:
        while True:
            sse_cnt, total_reqs, last_ts = server.activity_snapshot()
            now = time.monotonic()
            if total_reqs > 0 or sse_cnt > 0:
                saw_client = True
            if not saw_client:
                if (now - start_ts) >= initial_grace_sec:
                    return
            else:
                if sse_cnt == 0 and last_ts > 0.0 and (now - last_ts) >= idle_shutdown_sec:
                    return
            time.sleep(poll_interval_sec)
    except KeyboardInterrupt:
        return


def launch_desktop_window(
    server: DashboardServer,
    *,
    title: str = "Agentic SWE Cockpit",
    width: int = 1440,
    height: int = 920,
    profile_dir: Path | None = None,
    prefer_pywebview: bool = True,
    fast_exit_grace_sec: float = 15.0,
    idle_shutdown_sec: float = 10.0,
) -> str:
    """Start `server` and open it in a native desktop window; returns backend mode used."""
    server.start()
    url = server.url
    ephemeral_profile: Path | None = None

    try:
        # Tier 1: Native WebView2 window via optional pywebview
        if prefer_pywebview:
            try:
                webview = importlib.import_module("webview")
                webview.create_window(
                    title, url=url, width=width, height=height, min_size=(960, 640)
                )
                webview.start()
                return "pywebview"
            except ImportError:
                pass

        # Tier 2: Zero-dependency native Windows Edge/Chrome --app window
        browser_exe = find_windows_app_browser()
        if browser_exe is not None:
            base_prof = (
                profile_dir
                if profile_dir is not None
                else (
                    server.runtime.app_config.paths.workspace_root / "desktop_profile"
                    if server.runtime is not None
                    else Path.home() / ".agentic_swe_desktop"
                )
            )
            prof, is_ephemeral = _select_unlocked_profile_dir(base_prof)
            if is_ephemeral:
                ephemeral_profile = prof

            cmd = [
                str(browser_exe),
                f"--app={url}",
                f"--window-size={width},{height}",
                f"--user-data-dir={prof}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-mode",
                "--no-service-autorun",
            ]
            t0 = time.monotonic()
            proc = subprocess.Popen(cmd)
            proc.wait()
            elapsed = time.monotonic() - t0

            # Fast-exit guard: if Edge/Chrome delegated the window to an existing browser
            # process and exited immediately (<3s), keep the local server alive until the
            # user actually closes the Cockpit window (SSE stream disconnects).
            if (
                elapsed < 3.0
                and fast_exit_grace_sec > 0.0
                and getattr(proc, "pid", None) is not None
            ):
                _wait_while_browser_connected(
                    server,
                    initial_grace_sec=fast_exit_grace_sec,
                    idle_shutdown_sec=idle_shutdown_sec,
                )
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
        if ephemeral_profile is not None and not _is_profile_dir_locked(ephemeral_profile):
            shutil.rmtree(ephemeral_profile, ignore_errors=True)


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
