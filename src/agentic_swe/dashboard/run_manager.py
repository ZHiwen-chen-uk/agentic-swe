"""CockpitRuntime: live bridge between Codex-style Cockpit UI, Pipelines, Roster, Steering & Wiki."""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from agentic_swe.config import (
    AppConfig,
    MCPAllowedRole,
    MCPTransport,
    ModelBillingConfig,
    ModelConfig,
    ModelPricing,
    ProviderType,
    RoleRouteConfig,
)
from agentic_swe.core.billing import BillingService
from agentic_swe.core.cli_workers import CLISubscriptionManager
from agentic_swe.core.cost_tracker import BudgetWarningContext, CostTracker
from agentic_swe.core.event_bus import EventBus, PipelineEvent
from agentic_swe.core.global_settings import GlobalSettingsStore
from agentic_swe.core.hud_ledger import AgentHudService, HudSnapshot
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.model_health import ModelHealthRegistry
from agentic_swe.core.state import ApprovalDecision, ProjectState, TopologyMode
from agentic_swe.core.steering import BudgetDecision, SteeringController
from agentic_swe.knowledge.context_packer import ContextPacker, JsonlRAGStore
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.knowledge.wiki_manager import WikiManager, compute_dependencies_hash
from agentic_swe.knowledge.workspace_memory import (
    WorkspaceConfirmationRequiredError,
    WorkspaceMemoryStore,
    inspect_workspace_directory,
)
from agentic_swe.mcp.bridge import MCPToolBridge
from agentic_swe.mcp.manager import ExternalClientId, MCPIntegrationManager
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.lifecycle import Crashed, advance
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import PipelineResult
from agentic_swe.tools.scrubber import resolve_console_python, win_subprocess_kwargs

logger = logging.getLogger(__name__)

RouterFactory = Callable[[AppConfig, CostTracker], LLMRouter]


def infer_ai_brand(model_alias: str, provider: str, model_id: str) -> str:
    """Infer recognizable icon brand for the animated AI workstation stage."""
    blob = f"{model_alias} {provider} {model_id}".lower()
    if "claude" in blob or provider == "anthropic":
        return "claude"
    if "gemini" in blob or provider == "gemini":
        return "gemini"
    if "gpt" in blob or "o1" in blob or "o3" in blob or "codex" in blob or provider == "openai":
        return "gpt"
    if "deepseek" in blob:
        return "deepseek"
    if "qwen" in blob or "ollama" in blob or "local" in blob:
        return "local"
    return "custom"


def pick_native_folder(initial_dir: str | None = None) -> str | None:
    """Open a native OS directory picker dialog (Windows PowerShell/Tkinter) and return chosen path."""
    start = initial_dir if (initial_dir and Path(initial_dir).is_dir()) else str(Path.home())

    # Try Tkinter filedialog first (fast, cross-platform, works cleanly on Windows desktop)
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        tk = None  # type: ignore[assignment]
        filedialog = None  # type: ignore[assignment]

    if tk is not None and filedialog is not None:
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(
                parent=root,
                title="选择项目文件夹 (Select Project Workspace)",
                initialdir=start,
                mustexist=True,
            )
            root.destroy()
            return str(Path(selected).resolve()) if selected else None
        except (tk.TclError, OSError, RuntimeError):
            logger.debug("Tkinter folder picker unavailable; falling back if on Windows.")

    if os.name == "nt":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$dlg.Description = 'Select Project Workspace Folder'; "
            f"$dlg.SelectedPath = '{start.replace(chr(39), chr(39) * 2)}'; "
            "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
            "Write-Output $dlg.SelectedPath }"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
                **win_subprocess_kwargs(),
            )
            chosen = proc.stdout.strip()
            if proc.returncode == 0 and chosen and Path(chosen).is_dir():
                return str(Path(chosen).resolve())
        except (OSError, subprocess.SubprocessError):
            pass

    return None


def prompt_native_budget_dialog(
    request_info: dict[str, Any],
    *,
    should_close_fn: Callable[[], bool] | None = None,
) -> tuple[bool, float] | None:
    """Display a topmost Windows prompt when task spend nears the budget cap.

    Launches the Tkinter UI inside an isolated short-lived subprocess (zero console flash
    via CREATE_NO_WINDOW, zero cross-thread Tcl GC crashes in the Cockpit backend).
    Falls back to native Win32 MessageBoxW if the GUI subprocess is unavailable.
    Returns `(approved, add_usd)` or `None` if resolved externally (e.g. via Cockpit UI).
    """
    if os.name != "nt":
        return None
    if should_close_fn is not None and should_close_fn():
        return None

    spent = float(request_info.get("spent_usd") or 0.0)
    budget = float(request_info.get("budget_usd") or 2.0)
    pct = float(request_info.get("pct_used") or 0.0)
    stage_text = str(request_info.get("stage_summary") or "任务执行中")
    suggested_add = float(request_info.get("suggested_add_usd") or max(1.0, round(budget, 2)))
    by_role = request_info.get("by_role_usd") or {}
    role_lines = " | ".join(
        f"{k}: ${float(v):.3f}" for k, v in sorted(by_role.items(), key=lambda kv: -float(kv[1]))
    )

    # 1. Preferred: isolated Tkinter subprocess (CREATE_NO_WINDOW without SW_HIDE so GUI renders topmost
    #    with zero cmd flash and Tcl/Tk never touches the main Cockpit process!)
    py_exe = resolve_console_python(sys.executable)
    create_no_window = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    try:
        proc = subprocess.Popen(
            [py_exe, "-m", "agentic_swe.dashboard.budget_dialog"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=create_no_window,
        )
        if proc.stdin is not None:
            proc.stdin.write(json.dumps(request_info, ensure_ascii=False))
            proc.stdin.close()

        externally_closed = False
        while proc.poll() is None:
            if should_close_fn is not None and should_close_fn():
                externally_closed = True
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            time.sleep(0.15)

        if externally_closed:
            return None

        stdout_text = proc.stdout.read() if proc.stdout is not None else ""
        if proc.returncode == 0:
            lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
            if lines:
                parsed = json.loads(lines[-1])
                approved = bool(parsed.get("approved"))
                add_usd = round(float(parsed.get("add_usd") or 0.0), 4) if approved else 0.0
                return (approved, add_usd)
            return None
        logger.debug(
            "Budget dialog subprocess exited with rc=%s; falling back to Win32.", proc.returncode
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        logger.debug("Budget dialog subprocess unavailable; falling back to Win32 MessageBoxW.")

    # 2. Fallback: native Win32 topmost MessageBoxW (pure user32 C call, thread-safe)
    try:
        import ctypes

        body = (
            f"当前已花费：${spent:.4f} / 预算上限：${budget:.2f}（{pct:.1f}%）\n\n"
            f"当前任务阶段：\n{stage_text}\n"
            + (f"\n角色花费：{role_lines}\n" if role_lines else "")
            + f"\n是否允许追加 ${suggested_add:.2f} 预算并继续运行？\n"
            "选择「是」追加预算继续，选择「否」立即停止并安全回滚。"
        )
        # MB_YESNO (0x4) | MB_ICONWARNING (0x30) | MB_TOPMOST (0x40000) | MB_SETFOREGROUND (0x10000)
        rc = ctypes.windll.user32.MessageBoxW(0, body, "Agentic SWE — 即将达到花费上限", 0x00050034)
        if rc == 6:  # IDYES
            return (True, round(suggested_add, 4))
        return (False, 0.0)
    except (OSError, AttributeError):
        return None


class CockpitRuntime:
    """Thread-safe runtime orchestrating live runs, SSE fanout, roster, folder picker & billing."""

    def __init__(
        self,
        *,
        app_config: AppConfig,
        billing_service: BillingService,
        wiki_manager: WikiManager | None = None,
        router_factory: RouterFactory | None = None,
        folder_picker_fn: Callable[[str | None], str | None] | None = None,
        budget_dialog_fn: Callable[..., tuple[bool, float] | None] | None = None,
        cli_workers: CLISubscriptionManager | None = None,
        global_settings: GlobalSettingsStore | None = None,
        hud_service: AgentHudService | None = None,
        mcp_manager: MCPIntegrationManager | None = None,
        mcp_home_dir: Path | None = None,
        enable_hud_background_probes: bool = False,
        allowed_workspace_roots: list[str | Path] | None = None,
    ) -> None:
        self.app_config = app_config
        self.billing_service = billing_service
        self._explicit_wiki_manager = wiki_manager
        self.workspace_memory = WorkspaceMemoryStore(
            app_config.paths.workspace_root / "projects",
            global_wiki_dir=app_config.paths.global_wiki_dir,
        )
        self._router_factory = router_factory or (
            lambda cfg, tracker: LLMRouter(registry=cfg.registry, cost_tracker=tracker)
        )
        self._folder_picker = folder_picker_fn or pick_native_folder
        self._budget_dialog_fn = budget_dialog_fn
        self._budget_warn_ratio = 0.85

        self.steering = SteeringController(block_on_pause=True)
        self.model_health = ModelHealthRegistry(
            app_config.paths.workspace_root / "model_health.json"
        )
        self._lock = threading.Lock()
        self._running = False
        self._active_run_id: str | None = None
        self._active_session_id: str | None = None
        self._active_workspace: str = str(app_config.paths.project_root)
        self._active_state_path: Path | None = None
        self._active_events_path: Path | None = None
        self._active_cost_tracker: CostTracker | None = None
        self._active_event_bus: EventBus | None = None
        self._last_result: PipelineResult | None = None
        self._last_error: str | None = None
        self._run_thread: threading.Thread | None = None

        self._recent_events: list[PipelineEvent] = []
        self._agent_traces: dict[str, dict[str, Any]] = {}
        self._sse_queues: list[queue.Queue[PipelineEvent]] = []
        self._custom_stations: list[dict[str, Any]] = []
        self._extra_role_seats: list[dict[str, Any]] = []
        self._recent_workspaces_file = app_config.paths.workspace_root / "recent_workspaces.json"
        self.cli_workers = cli_workers or CLISubscriptionManager(
            storage_path=app_config.paths.workspace_root / "cli_subscription_usage.json"
        )
        self.global_settings = global_settings or GlobalSettingsStore(
            storage_path=app_config.paths.workspace_root / "global_settings.json"
        )
        isolated_home = (
            None
            if enable_hud_background_probes
            else (app_config.paths.workspace_root / "_isolated_hud_home")
        )
        self.hud_service = hud_service or AgentHudService(
            workspace_root=app_config.paths.workspace_root,
            registry=app_config.registry,
            swe_scan_roots=self.billing_service.scan_roots,
            home_dir=isolated_home,
            enable_background_probes=enable_hud_background_probes,
        )
        self.mcp_manager = mcp_manager or MCPIntegrationManager(
            app_config,
            home_dir=mcp_home_dir if mcp_home_dir is not None else isolated_home,
        )
        self._allowed_workspace_roots: list[Path] | None = (
            [Path(p).expanduser().resolve() for p in allowed_workspace_roots]
            if allowed_workspace_roots is not None
            else None
        )
        self._control_audit_path = app_config.paths.workspace_root / "control_audit.jsonl"
        self._restore_initial_workspace()

    @property
    def wiki_manager(self) -> WikiManager:
        if self._explicit_wiki_manager is not None:
            return self._explicit_wiki_manager
        return self.workspace_memory.for_workspace(self._active_workspace).wiki_manager

    def wiki_manager_for(self, workspace_root: str | Path) -> WikiManager:
        if self._explicit_wiki_manager is not None:
            return self._explicit_wiki_manager
        return self.workspace_memory.for_workspace(workspace_root).wiki_manager

    def _restore_initial_workspace(self) -> None:
        """Restore the most recent valid workspace and its retained session on Cockpit startup."""
        if self._recent_workspaces_file.is_file():
            try:
                raw = json.loads(self._recent_workspaces_file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        if not isinstance(item, str) or not item.strip():
                            continue
                        cand = Path(item).expanduser().resolve()
                        if not cand.is_dir():
                            continue
                        try:
                            self._validate_workspace_allowed(cand)
                        except PermissionError:
                            continue
                        insp = inspect_workspace_directory(cand)
                        if insp.kind == "parent_of_projects" and insp.recommended_path:
                            rec_cand = Path(insp.recommended_path).resolve()
                            if rec_cand.is_dir():
                                try:
                                    self._validate_workspace_allowed(rec_cand)
                                    self._active_workspace = str(rec_cand)
                                    break
                                except PermissionError:
                                    pass
                            continue
                        self._active_workspace = str(cand)
                        break
            except (OSError, json.JSONDecodeError):
                pass
        with self._lock:
            self._restore_workspace_session_locked(Path(self._active_workspace).resolve())

    def _restore_workspace_session_locked(
        self,
        ws_path: Path,
        *,
        session_id: str | None = None,
    ) -> None:
        """Load persisted session pointers, agent traces, and events for `ws_path` (caller holds _lock)."""
        sess = self.workspace_memory.load_session(ws_path)
        target = sess.resolve_session(session_id)
        if session_id and sess.active_session_id != target.session_id:
            sess.active_session_id = target.session_id
            self.workspace_memory.save_session(sess)
        self._active_workspace = str(ws_path)
        self._active_session_id = target.session_id
        self._active_run_id = target.last_run_id
        st_path = Path(target.last_state_path) if target.last_state_path else None
        ev_path = Path(target.last_events_path) if target.last_events_path else None
        self._active_state_path = st_path if (st_path and st_path.is_file()) else None
        self._active_events_path = ev_path if (ev_path and ev_path.is_file()) else None
        self._last_result = None
        self._last_error = target.last_error
        self._agent_traces = {k: dict(v) for k, v in target.agent_traces.items()}
        if self._active_events_path is not None:
            self._recent_events = EventBus.read_events(self._active_events_path)[-300:]
            run_folder = self._active_events_path.parent
            if run_folder not in self.billing_service.scan_roots:
                self.billing_service.scan_roots.append(run_folder)
        else:
            self._recent_events = []

    def _record_control_audit(self, action: str, detail: dict[str, Any]) -> None:
        """Append a scrubbed JSONL audit entry for sensitive Cockpit control-plane mutations."""
        try:
            from datetime import UTC, datetime

            from agentic_swe.tools.scrubber import scrub_secrets

            self._control_audit_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "action": action,
                "detail": detail,
            }
            line = scrub_secrets(json.dumps(row, ensure_ascii=False))
            with self._control_audit_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            logger.debug("Failed to write control audit log.", exc_info=True)

    def _validate_workspace_allowed(self, ws_path: Path) -> None:
        if self._allowed_workspace_roots is None:
            return
        if not any(ws_path.is_relative_to(root) for root in self._allowed_workspace_roots):
            raise PermissionError(f"Workspace '{ws_path}' is outside allowed_workspace_roots.")

    # === Workspace Folder Picker & Browser ===

    def _load_recent_workspaces(self) -> list[str]:
        items: list[str] = []
        if self._recent_workspaces_file.is_file():
            try:
                raw = json.loads(self._recent_workspaces_file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    items = [str(p) for p in raw if isinstance(p, str)]
            except (OSError, json.JSONDecodeError):
                items = []
        if self._active_workspace not in items:
            items.insert(0, self._active_workspace)
        return items[:10]

    def _remember_workspace(self, path_str: str) -> list[str]:
        items = self._load_recent_workspaces()
        norm = str(Path(path_str).expanduser().resolve())
        items = [norm, *[p for p in items if p != norm]][:10]
        try:
            self._recent_workspaces_file.parent.mkdir(parents=True, exist_ok=True)
            self._recent_workspaces_file.write_text(
                json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            pass
        with self._lock:
            self._active_workspace = norm
        return items

    def _remove_recent_workspace(self, path_str: str) -> list[str]:
        norm_remove = str(Path(path_str).expanduser().resolve())
        items = [
            p
            for p in self._load_recent_workspaces()
            if str(Path(p).expanduser().resolve()) != norm_remove
        ]
        try:
            self._recent_workspaces_file.parent.mkdir(parents=True, exist_ok=True)
            self._recent_workspaces_file.write_text(
                json.dumps(items[:10], indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            pass
        return items[:10]

    def inspect_workspace(self, workspace_root: str | None = None) -> dict[str, Any]:
        ws_path = Path(workspace_root or self._active_workspace).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"项目文件夹不存在：'{ws_path}'")
        self._validate_workspace_allowed(ws_path)
        return inspect_workspace_directory(ws_path).model_dump()

    def select_workspace(
        self,
        workspace_root: str,
        *,
        remove_previous: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Switch the active project directory (and optionally session) and restore its retained memory."""
        ws_path = Path(workspace_root).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"项目文件夹不存在：'{ws_path}'")
        self._validate_workspace_allowed(ws_path)
        inspection = inspect_workspace_directory(ws_path)

        with self._lock:
            current_ws = Path(self._active_workspace).expanduser().resolve()
            if self._running and (
                current_ws != ws_path
                or (session_id is not None and session_id != self._active_session_id)
            ):
                raise RuntimeError(
                    "当前会话有任务正在运行，请等待完成或先点击「强制中止」后再切换项目或会话。"
                )
            if not self._running and self._active_run_id is not None and current_ws.is_dir():
                self.workspace_memory.update_live_pointers(
                    current_ws,
                    run_id=self._active_run_id,
                    state_path=self._active_state_path,
                    events_path=self._active_events_path,
                    last_error=self._last_error,
                    agent_traces=self._agent_traces,
                    session_id=self._active_session_id,
                )

        if remove_previous:
            self._remove_recent_workspace(remove_previous)

        if inspection.kind == "parent_of_projects":
            # Do not pollute recent_workspaces.json with an unconfirmed wrapper parent folder
            with self._lock:
                self._active_workspace = str(ws_path)
                if not self._running:
                    self._restore_workspace_session_locked(ws_path, session_id=session_id)
                    self.steering.reset()
            recent = self._load_recent_workspaces()
        else:
            recent = self._remember_workspace(str(ws_path))
            with self._lock:
                if not self._running:
                    self._restore_workspace_session_locked(ws_path, session_id=session_id)
                    self.steering.reset()

        self._record_control_audit(
            "select_workspace",
            {
                "workspace_root": str(ws_path),
                "session_id": self._active_session_id,
                "inspection_kind": inspection.kind,
            },
        )
        return {
            "ok": True,
            "workspace_root": str(ws_path),
            "session_id": self._active_session_id,
            "recent": recent,
            "sessions": self.workspace_memory.list_sessions(ws_path),
            "workspace_inspection": inspection.model_dump(),
            "status": self.cockpit_status(),
            "events": self.recent_events(limit=80),
        }

    # === Multi-Session Management per Project ===

    def list_workspace_sessions(self, workspace_root: str | None = None) -> dict[str, Any]:
        ws_path = Path(workspace_root or self._active_workspace).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"项目文件夹不存在：'{ws_path}'")
        self._validate_workspace_allowed(ws_path)
        sessions = self.workspace_memory.list_sessions(ws_path)
        active = next((s["session_id"] for s in sessions if s.get("is_active")), None)
        return {
            "ok": True,
            "workspace_root": str(ws_path),
            "active_session_id": active,
            "sessions": sessions,
        }

    def create_session(
        self,
        workspace_root: str | None = None,
        *,
        title: str = "新会话",
    ) -> dict[str, Any]:
        """Create a brand-new conversation session under `workspace_root` and activate it."""
        ws_path = Path(workspace_root or self._active_workspace).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"项目文件夹不存在：'{ws_path}'")
        self._validate_workspace_allowed(ws_path)

        with self._lock:
            if self._running:
                raise RuntimeError(
                    "当前会话有任务正在运行，请等待完成或先点击「强制中止」后再新建会话。"
                )
            current_ws = Path(self._active_workspace).expanduser().resolve()
            if self._active_run_id is not None and current_ws.is_dir():
                self.workspace_memory.update_live_pointers(
                    current_ws,
                    run_id=self._active_run_id,
                    state_path=self._active_state_path,
                    events_path=self._active_events_path,
                    last_error=self._last_error,
                    agent_traces=self._agent_traces,
                    session_id=self._active_session_id,
                )

        inspection = inspect_workspace_directory(ws_path)
        if inspection.kind != "parent_of_projects":
            recent = self._remember_workspace(str(ws_path))
        else:
            recent = self._load_recent_workspaces()

        created = self.workspace_memory.create_session(ws_path, title=title, activate=True)
        with self._lock:
            self._restore_workspace_session_locked(ws_path, session_id=created.session_id)
            self._active_cost_tracker = None
            self._active_event_bus = None
            self.steering.reset()

        self._record_control_audit(
            "create_session",
            {
                "workspace_root": str(ws_path),
                "session_id": created.session_id,
                "title": created.title,
            },
        )
        return {
            "ok": True,
            "workspace_root": str(ws_path),
            "session_id": created.session_id,
            "session": created.model_dump(),
            "recent": recent,
            "sessions": self.workspace_memory.list_sessions(ws_path),
            "status": self.cockpit_status(),
            "events": [],
        }

    def select_session(self, workspace_root: str, session_id: str) -> dict[str, Any]:
        """Switch to a specific session under `workspace_root` (also switching project if needed)."""
        ws_path = Path(workspace_root).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"项目文件夹不存在：'{ws_path}'")
        self._validate_workspace_allowed(ws_path)
        # Validate session exists before mutating runtime pointers
        self.workspace_memory.get_chat_session(ws_path, session_id)
        return self.select_workspace(str(ws_path), session_id=session_id)

    def rename_session(self, workspace_root: str, session_id: str, title: str) -> dict[str, Any]:
        ws_path = Path(workspace_root).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"项目文件夹不存在：'{ws_path}'")
        self._validate_workspace_allowed(ws_path)
        updated = self.workspace_memory.rename_session(ws_path, session_id, title)
        self._record_control_audit(
            "rename_session",
            {"workspace_root": str(ws_path), "session_id": session_id, "title": updated.title},
        )
        return {
            "ok": True,
            "workspace_root": str(ws_path),
            "session_id": updated.session_id,
            "title": updated.title,
            "sessions": self.workspace_memory.list_sessions(ws_path),
            "status": self.cockpit_status(),
        }

    def delete_session(self, workspace_root: str, session_id: str) -> dict[str, Any]:
        ws_path = Path(workspace_root).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"项目文件夹不存在：'{ws_path}'")
        self._validate_workspace_allowed(ws_path)

        with self._lock:
            current_ws = Path(self._active_workspace).expanduser().resolve()
            is_active_target = current_ws == ws_path and self._active_session_id == session_id
            if self._running and is_active_target:
                raise RuntimeError("该会话有任务正在运行，请先中止后再删除。")

        active_after, sessions_list = self.workspace_memory.delete_session(ws_path, session_id)
        with self._lock:
            current_ws = Path(self._active_workspace).expanduser().resolve()
            if current_ws == ws_path and (
                self._active_session_id == session_id
                or self._active_session_id != active_after.session_id
            ):
                self._restore_workspace_session_locked(ws_path, session_id=active_after.session_id)
                self._active_cost_tracker = None
                self._active_event_bus = None
                self.steering.reset()

        self._record_control_audit(
            "delete_session",
            {
                "workspace_root": str(ws_path),
                "deleted_session_id": session_id,
                "active_session_id": active_after.session_id,
            },
        )
        return {
            "ok": True,
            "workspace_root": str(ws_path),
            "deleted_session_id": session_id,
            "active_session_id": active_after.session_id,
            "sessions": sessions_list,
            "status": self.cockpit_status(),
            "events": self.recent_events(limit=80),
        }

    def pick_workspace_folder(self, initial_dir: str | None = None) -> dict[str, Any]:
        chosen = self._folder_picker(initial_dir or self._active_workspace)
        if not chosen:
            return {"ok": False, "cancelled": True, "workspace_root": self._active_workspace}
        chosen_path = Path(chosen).expanduser().resolve()
        if chosen_path.is_dir() and not self._running:
            switched = self.select_workspace(str(chosen_path))
            return {"cancelled": False, **switched}
        recent = self._remember_workspace(chosen)
        return {"ok": True, "cancelled": False, "workspace_root": chosen, "recent": recent}

    def browse_directories(self, raw_path: str | None = None) -> dict[str, Any]:
        """List immediate subdirectories for fallback in-app folder selection."""
        target = Path(raw_path or self._active_workspace).expanduser().resolve()
        if not target.is_dir():
            target = Path(self._active_workspace).resolve()
        dirs: list[dict[str, str]] = []
        try:
            for child in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if child.is_dir() and not child.name.startswith("."):
                    dirs.append({"name": child.name, "path": str(child)})
        except OSError:
            pass
        parent = str(target.parent) if target.parent != target else None
        return {
            "current": str(target),
            "parent": parent,
            "directories": dirs[:80],
            "recent": self._load_recent_workspaces(),
        }

    # === AI Workstation Roster & Extensible Plug-In Model Slots ===

    def get_roster(self) -> dict[str, Any]:
        """Return tiered AI workstation assignments & extensible model slot metadata."""
        reg = self.app_config.registry

        def _station_for_role(
            role_key: str,
            *,
            tier: str,
            title: str,
            subtitle: str,
            visibility: str = "core",
            preferred_brand_hint: str | None = None,
        ) -> dict[str, Any]:
            route = reg.roles.get(role_key)
            primary_alias = route.primary if route else ""
            fallbacks = list(route.fallbacks) if route else []
            m_cfg = reg.models.get(primary_alias) if primary_alias else None
            brand = (
                infer_ai_brand(m_cfg.alias, m_cfg.provider, m_cfg.model_id)
                if m_cfg is not None
                else (preferred_brand_hint or "custom")
            )
            return {
                "station_id": f"station_{role_key}",
                "role": role_key,
                "seat_index": 1,
                "removable": False,
                "tier": tier,
                "visibility": visibility,
                "title": title,
                "subtitle": subtitle,
                "model_alias": primary_alias or "unassigned",
                "model_id": m_cfg.model_id if m_cfg else "",
                "provider": m_cfg.provider if m_cfg else "custom",
                "brand": brand,
                "fallbacks": fallbacks,
                "temperature": route.temperature if route else 0.1,
                "api_key_configured": (
                    (m_cfg.is_local_free() or m_cfg.resolve_api_key() is not None)
                    if m_cfg is not None
                    else False
                ),
                "extensible": False,
            }

        # Core 4 Seats (Always visible in Main Studio) + On-Demand Pop-up Cubicles (Hidden until active)
        stations: list[dict[str, Any]] = [
            _station_for_role(
                "critic",
                tier="executive",
                visibility="core",
                title="红队反方 · 异议官",
                subtitle="给决策层提反对意见 · 只读源码查证 / Blocker 否决 / 申诉仲裁",
                preferred_brand_hint="claude",
            ),
            _station_for_role(
                "architect",
                tier="executive",
                visibility="core",
                title="方案决策官",
                subtitle="全局架构决策 · DAG 任务拆解 · 接口契约制定",
                preferred_brand_hint="gemini",
            ),
            _station_for_role(
                "coder",
                tier="engineering",
                visibility="core",
                title="核心开发",
                subtitle="src/ 编码实现 · 缺陷自愈",
                preferred_brand_hint="claude",
            ),
            _station_for_role(
                "tester",
                tier="engineering",
                visibility="core",
                title="质量测试",
                subtitle="tests/ 锁测 · 确定性门禁",
                preferred_brand_hint="gpt",
            ),
            # Auxiliary Pop-up Cubicle: hidden when idle, opens a mini Stardew cubicle when activated
            _station_for_role(
                "librarian",
                tier="support",
                visibility="cubicle",
                title="记忆蒸馏",
                subtitle="热 Wiki · 向量 RAG（用时弹出独立隔间）",
                preferred_brand_hint="gemini",
            ),
        ]

        # Include standby cross-model verification cubicle if a secondary GPT model isn't primary
        primaries = {s["model_alias"] for s in stations}
        standby_gpt_alias = next(
            (a for a in ("gpt-5.4", "gpt-4o") if a in reg.models and a not in primaries),
            None,
        )
        if standby_gpt_alias is not None:
            gpt_cfg = reg.models[standby_gpt_alias]
            stations.append(
                {
                    "station_id": "station_gpt_reviewer",
                    "role": "reviewer_fallback",
                    "tier": "support",
                    "visibility": "cubicle",
                    "title": "GPT 异构护航",
                    "subtitle": "跨模型异构复核与降级护航（用时弹出隔间）",
                    "model_alias": gpt_cfg.alias,
                    "model_id": gpt_cfg.model_id,
                    "provider": gpt_cfg.provider,
                    "brand": "gpt",
                    "fallbacks": [],
                    "temperature": 0.1,
                    "api_key_configured": gpt_cfg.resolve_api_key() is not None,
                    "extensible": False,
                }
            )

        role_tier_vis = {
            "architect": ("executive", "core", "方案决策官", "全局架构决策 · 并行方案池"),
            "critic": ("executive", "core", "红队反方", "给决策层提反对意见 · 并行红队池"),
            "coder": (
                "engineering",
                "core",
                "核心开发",
                "并行 Worktree 编码池 · 自动按 DAG 无冲突波次领单",
            ),
            "tester": ("engineering", "core", "质量测试", "并行契约测试池 · 确定性门禁校验"),
            "librarian": ("support", "cubicle", "记忆蒸馏", "异步热 Wiki 与向量 RAG 池"),
        }
        with self._lock:
            for extra in self._extra_role_seats:
                rk = extra["role"]
                alias = extra["model_alias"]
                m_cfg = reg.models.get(alias)
                tier, vis, base_title, base_sub = role_tier_vis.get(
                    rk, ("support", "cubicle", rk, "扩展并行工位")
                )
                seat_idx = int(extra.get("seat_index", 2))
                stations.append(
                    {
                        "station_id": extra["station_id"],
                        "role": rk,
                        "seat_index": seat_idx,
                        "removable": True,
                        "tier": tier,
                        "visibility": vis,
                        "title": extra.get("title") or f"{base_title} #{seat_idx}",
                        "subtitle": base_sub,
                        "model_alias": alias,
                        "model_id": m_cfg.model_id if m_cfg else "",
                        "provider": m_cfg.provider if m_cfg else "custom",
                        "brand": (
                            infer_ai_brand(m_cfg.alias, m_cfg.provider, m_cfg.model_id)
                            if m_cfg is not None
                            else "custom"
                        ),
                        "fallbacks": [],
                        "temperature": 0.1,
                        "api_key_configured": (
                            (m_cfg.is_local_free() or m_cfg.resolve_api_key() is not None)
                            if m_cfg is not None
                            else False
                        ),
                        "extensible": False,
                    }
                )
            for cs in self._custom_stations:
                entry = dict(cs)
                entry.setdefault("visibility", "cubicle")
                entry.setdefault("seat_index", 1)
                entry.setdefault("removable", True)
                stations.append(entry)

        worker_pools: dict[str, list[dict[str, str]]] = {}
        for st in stations:
            rk = st["role"]
            if rk in reg.roles:
                worker_pools.setdefault(rk, []).append(
                    {
                        "station_id": st["station_id"],
                        "model_alias": st["model_alias"],
                    }
                )

        models_info = [
            {
                "alias": alias,
                "provider": cfg.provider,
                "model_id": cfg.model_id,
                "brand": infer_ai_brand(alias, cfg.provider, cfg.model_id),
                "api_key_env": cfg.api_key_env,
                "api_key_configured": cfg.is_local_free() or cfg.resolve_api_key() is not None,
                "is_local_free": cfg.is_local_free(),
                "input_price": cfg.pricing_per_1m.input,
                "output_price": cfg.pricing_per_1m.output,
            }
            for alias, cfg in reg.models.items()
        ]

        role_meta = {
            "architect": (
                "方案决策官 (architect)",
                "规划系统架构、拆解 DAG 节点与接口契约",
                "core",
            ),
            "critic": (
                "红队反方 · 提反对意见 (critic)",
                "只读查证源码、提 Blocker 反对意见、仲裁测试申诉",
                "core",
            ),
            "coder": ("核心开发 (coder)", "编写 src/ 业务代码、在熔断约束下定点修复缺陷", "core"),
            "tester": ("质量测试 (tester)", "编写 tests/ 契约测试并执行确定性集成门禁", "core"),
            "librarian": (
                "记忆蒸馏 (librarian)",
                "异步更新项目热 Wiki 与冷经验向量 RAG（按需隔间）",
                "cubicle",
            ),
        }
        roles_table = []
        ordered_roles = ["architect", "critic", "coder", "tester", "librarian"] + [
            r for r in sorted(reg.roles.keys()) if r not in role_meta
        ]
        for rk in ordered_roles:
            if rk not in reg.roles:
                continue
            route = reg.roles[rk]
            title, desc, vis = role_meta.get(rk, (rk, "自定义 Agent 职能", "cubicle"))
            roles_table.append(
                {
                    "role": rk,
                    "title": title,
                    "description": desc,
                    "visibility": vis,
                    "primary": route.primary,
                    "fallbacks": list(route.fallbacks),
                    "temperature": route.temperature,
                }
            )

        model_presets = [
            {
                "label": "Gemini 4 Neon",
                "alias": "gemini-4-neon",
                "provider": "gemini",
                "model_id": "gemini-4-neon",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 1.25,
                "output_price": 10.0,
            },
            {
                "label": "Gemini 4 Carbon",
                "alias": "gemini-4-carbon",
                "provider": "gemini",
                "model_id": "gemini-4-carbon",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 1.25,
                "output_price": 10.0,
            },
            {
                "label": "Gemini 4 Argon",
                "alias": "gemini-4-argon",
                "provider": "gemini",
                "model_id": "gemini-4-argon",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 1.0,
                "output_price": 6.0,
            },
            {
                "label": "Gemini 4 Hydrogen",
                "alias": "gemini-4-hydrogen",
                "provider": "gemini",
                "model_id": "gemini-4-hydrogen",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 0.5,
                "output_price": 3.0,
            },
            {
                "label": "Gemini 3.8 Flash",
                "alias": "gemini-3.8-flash",
                "provider": "gemini",
                "model_id": "gemini-3.8-flash",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 0.15,
                "output_price": 0.60,
            },
            {
                "label": "Gemini 3.1 Pro",
                "alias": "gemini-3.1-pro",
                "provider": "gemini",
                "model_id": "gemini-3.1-pro-preview",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 1.25,
                "output_price": 10.0,
            },
            {
                "label": "Gemini 3 Flash",
                "alias": "gemini-3-flash",
                "provider": "gemini",
                "model_id": "gemini-3-flash-preview",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 0.15,
                "output_price": 0.60,
            },
            {
                "label": "Gemini 3.1 Flash-Lite",
                "alias": "gemini-3.1-flash-lite",
                "provider": "gemini",
                "model_id": "gemini-3.1-flash-lite",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 0.075,
                "output_price": 0.30,
            },
            {
                "label": "OpenAI GPT-5.5",
                "alias": "gpt-5.5",
                "provider": "openai",
                "model_id": "gpt-5.5",
                "api_key_env": "OPENAI_API_KEY",
                "base_url": "",
                "billing_url": "https://platform.openai.com/settings/organization/billing/overview",
                "input_price": 2.5,
                "output_price": 10.0,
            },
            {
                "label": "OpenAI GPT-5.4-mini",
                "alias": "gpt-5.4-mini",
                "provider": "openai",
                "model_id": "gpt-5.4-mini",
                "api_key_env": "OPENAI_API_KEY",
                "base_url": "",
                "billing_url": "https://platform.openai.com/settings/organization/billing/overview",
                "input_price": 0.4,
                "output_price": 1.6,
            },
            {
                "label": "OpenAI o3",
                "alias": "openai-o3",
                "provider": "openai",
                "model_id": "o3",
                "api_key_env": "OPENAI_API_KEY",
                "base_url": "",
                "billing_url": "https://platform.openai.com/settings/organization/billing/overview",
                "input_price": 2.0,
                "output_price": 8.0,
            },
            {
                "label": "Claude Sonnet 4",
                "alias": "claude-sonnet",
                "provider": "anthropic",
                "model_id": "claude-sonnet-4-20250514",
                "api_key_env": "ANTHROPIC_API_KEY",
                "base_url": "",
                "billing_url": "https://console.anthropic.com/settings/billing",
                "input_price": 3.0,
                "output_price": 15.0,
            },
            {
                "label": "DeepSeek R1",
                "alias": "deepseek-r1",
                "provider": "openai_compatible",
                "model_id": "deepseek-reasoner",
                "api_key_env": "DEEPSEEK_API_KEY",
                "base_url": "https://api.deepseek.com/v1",
                "billing_url": "https://platform.deepseek.com/usage",
                "input_price": 0.55,
                "output_price": 2.19,
            },
            {
                "label": "DeepSeek V3",
                "alias": "deepseek-v3",
                "provider": "openai_compatible",
                "model_id": "deepseek-chat",
                "api_key_env": "DEEPSEEK_API_KEY",
                "base_url": "https://api.deepseek.com/v1",
                "billing_url": "https://platform.deepseek.com/usage",
                "input_price": 0.27,
                "output_price": 1.10,
            },
            {
                "label": "Ollama Qwen3 Coder",
                "alias": "local-qwen3-coder",
                "provider": "openai_compatible",
                "model_id": "qwen3-coder:30b",
                "api_key_env": "LOCAL_LLM_API_KEY",
                "base_url": "http://127.0.0.1:11434/v1",
                "billing_url": "",
                "input_price": 0.0,
                "output_price": 0.0,
            },
        ]

        return {
            "stations": stations,
            "worker_pools": worker_pools,
            "cli_workers": self.cli_workers.build_status_snapshot(),
            "models": models_info,
            "roles": roles_table,
            "available_roles": sorted(reg.roles.keys()),
            "models_yaml_path": str(self.app_config.models_yaml_path or ""),
            "model_presets": model_presets,
            "extensible_providers": [
                {
                    "provider": "openai_compatible",
                    "label": "OpenAI 兼容 (DeepSeek / OpenRouter / Ollama / vLLM / Kimi / GLM)",
                },
                {"provider": "anthropic", "label": "Anthropic (Claude)"},
                {"provider": "openai", "label": "OpenAI (GPT / o-series)"},
                {"provider": "gemini", "label": "Google Gemini"},
            ],
        }

    def _persist_registry_if_requested(self, persist: bool) -> str | None:
        if not persist or self.app_config.models_yaml_path is None:
            return None
        saved = self.app_config.registry.save_yaml(self.app_config.models_yaml_path)
        return str(saved)

    def register_model_slot(
        self,
        *,
        alias: str,
        provider: ProviderType,
        model_id: str,
        api_key_env: str = "",
        base_url: str | None = None,
        billing_url: str | None = None,
        assign_role: str | None = None,
        station_title: str = "",
        station_subtitle: str = "",
        input_price: float = 0.0,
        output_price: float = 0.0,
        persist: bool = False,
        append_seat: bool = False,
    ) -> dict[str, Any]:
        """Dynamically register a new AI model endpoint into the registry & optional workstation slot."""
        cleaned_alias = alias.strip()
        if not cleaned_alias:
            raise ValueError("Model alias cannot be empty.")

        new_cfg = ModelConfig(
            alias=cleaned_alias,
            provider=provider,
            model_id=model_id.strip(),
            api_key_env=api_key_env.strip(),
            base_url=base_url.strip() if base_url else None,
            pricing_per_1m=ModelPricing(input=max(0.0, input_price), output=max(0.0, output_price)),
            billing=ModelBillingConfig(billing_url=billing_url.strip() if billing_url else None),
        )
        # Auto-inherit vendor standard env var (e.g. OPENAI_API_KEY) when left blank
        if not new_cfg.api_key_env:
            new_cfg.api_key_env = new_cfg.resolve_api_key_env()
        reg = self.app_config.registry
        reg.models[cleaned_alias] = new_cfg

        if assign_role:
            role_key = assign_role.strip()
            if append_seat and role_key in reg.roles:
                self._append_extra_seat_locked(
                    role=role_key, model_alias=cleaned_alias, title=station_title.strip()
                )
            elif role_key in reg.roles:
                old_primary = reg.roles[role_key].primary
                fbs = [fb for fb in reg.roles[role_key].fallbacks if fb != cleaned_alias]
                if old_primary and old_primary != cleaned_alias and old_primary not in fbs:
                    fbs.insert(0, old_primary)
                reg.roles[role_key] = RoleRouteConfig(
                    primary=cleaned_alias,
                    fallbacks=fbs,
                    temperature=reg.roles[role_key].temperature,
                    max_tokens=reg.roles[role_key].max_tokens,
                )
            else:
                reg.roles[role_key] = RoleRouteConfig(primary=cleaned_alias)
                with self._lock:
                    self._custom_stations.append(
                        {
                            "station_id": f"station_{role_key}",
                            "role": role_key,
                            "tier": "support",
                            "visibility": "cubicle",
                            "title": station_title.strip() or f"扩展工位 · {role_key}",
                            "subtitle": station_subtitle.strip() or f"自定义 AI 节点 ({provider})",
                            "model_alias": cleaned_alias,
                            "model_id": new_cfg.model_id,
                            "provider": new_cfg.provider,
                            "brand": infer_ai_brand(
                                cleaned_alias, new_cfg.provider, new_cfg.model_id
                            ),
                            "fallbacks": [],
                            "api_key_configured": (
                                new_cfg.is_local_free() or new_cfg.resolve_api_key() is not None
                            ),
                            "extensible": True,
                        }
                    )
        else:
            with self._lock:
                self._custom_stations = [
                    s for s in self._custom_stations if s["model_alias"] != cleaned_alias
                ]
                self._custom_stations.append(
                    {
                        "station_id": f"station_ext_{cleaned_alias}",
                        "role": f"ext_{cleaned_alias}",
                        "tier": "support",
                        "visibility": "cubicle",
                        "title": station_title.strip() or cleaned_alias,
                        "subtitle": station_subtitle.strip() or f"已接入扩展 AI · {provider}",
                        "model_alias": cleaned_alias,
                        "model_id": new_cfg.model_id,
                        "provider": new_cfg.provider,
                        "brand": infer_ai_brand(cleaned_alias, new_cfg.provider, new_cfg.model_id),
                        "fallbacks": [],
                        "api_key_configured": (
                            new_cfg.is_local_free() or new_cfg.resolve_api_key() is not None
                        ),
                        "extensible": True,
                    }
                )

        saved_path = self._persist_registry_if_requested(persist)
        return {"ok": True, "saved_to": saved_path, "roster": self.get_roster()}

    def _append_extra_seat_locked(
        self, *, role: str, model_alias: str, title: str = ""
    ) -> dict[str, Any]:
        with self._lock:
            existing_indices = [
                int(s.get("seat_index", 2)) for s in self._extra_role_seats if s["role"] == role
            ]
            next_idx = max(existing_indices, default=1) + 1
            station_id = f"station_{role}_{next_idx}"
            entry = {
                "station_id": station_id,
                "role": role,
                "seat_index": next_idx,
                "model_alias": model_alias,
                "title": title,
            }
            self._extra_role_seats.append(entry)
            return entry

    def add_role_seat(self, *, role: str, model_alias: str, title: str = "") -> dict[str, Any]:
        """Add a plural parallel worker seat to an existing role pool (e.g. Coder #2, Coder #3)."""
        reg = self.app_config.registry
        if role not in reg.roles:
            raise ValueError(f"Unknown role '{role}'.")
        if model_alias not in reg.models:
            raise ValueError(f"Unknown model alias '{model_alias}'.")
        seat = self._append_extra_seat_locked(
            role=role, model_alias=model_alias, title=title.strip()
        )
        return {"ok": True, "seat": seat, "roster": self.get_roster()}

    def remove_role_seat(self, *, station_id: str) -> dict[str, Any]:
        """Remove an extra plural seat or custom cubicle station."""
        cleaned = station_id.strip()
        with self._lock:
            before_extra = len(self._extra_role_seats)
            self._extra_role_seats = [
                s for s in self._extra_role_seats if s["station_id"] != cleaned
            ]
            before_custom = len(self._custom_stations)
            self._custom_stations = [s for s in self._custom_stations if s["station_id"] != cleaned]
            removed = (len(self._extra_role_seats) < before_extra) or (
                len(self._custom_stations) < before_custom
            )
        if not removed:
            raise ValueError(f"Station '{cleaned}' is not a removable extra seat.")
        return {"ok": True, "removed_station_id": cleaned, "roster": self.get_roster()}

    def assign_role_model(
        self,
        *,
        role: str,
        model_alias: str,
        fallbacks: list[str] | None = None,
        persist: bool = False,
        station_id: str | None = None,
    ) -> dict[str, Any]:
        """Reassign an existing agent role (or a specific plural extra seat) to another model."""
        reg = self.app_config.registry
        if model_alias not in reg.models:
            raise ValueError(f"Unknown model alias '{model_alias}'.")

        # If targeting a specific plural extra seat (e.g. station_coder_2), update only that seat
        if station_id:
            updated_extra = False
            with self._lock:
                for extra in self._extra_role_seats:
                    if extra["station_id"] == station_id:
                        extra["model_alias"] = model_alias
                        updated_extra = True
                        break
            if updated_extra:
                return {"ok": True, "saved_to": None, "roster": self.get_roster()}

        if role not in reg.roles:
            raise ValueError(f"Unknown role '{role}'.")
        route = reg.roles[role]
        if fallbacks is not None:
            cleaned_fbs: list[str] = []
            for fb in fallbacks:
                if fb and fb != model_alias:
                    if fb not in reg.models:
                        raise ValueError(f"Unknown fallback model alias '{fb}'.")
                    if fb not in cleaned_fbs:
                        cleaned_fbs.append(fb)
            fbs = cleaned_fbs
        else:
            old = route.primary
            fbs = [fb for fb in route.fallbacks if fb != model_alias]
            if old and old != model_alias and old not in fbs:
                fbs.insert(0, old)
        reg.roles[role] = RoleRouteConfig(
            primary=model_alias,
            fallbacks=fbs,
            temperature=route.temperature,
            max_tokens=route.max_tokens,
        )
        saved_path = self._persist_registry_if_requested(persist)
        return {"ok": True, "saved_to": saved_path, "roster": self.get_roster()}

    def assign_roles_batch(
        self,
        *,
        assignments: dict[str, dict[str, Any]],
        persist: bool = False,
    ) -> dict[str, Any]:
        """Atomically update multiple role routes (primary + optional fallbacks) and optionally persist."""
        reg = self.app_config.registry
        staged: dict[str, RoleRouteConfig] = {}
        for role, spec in assignments.items():
            if role not in reg.roles:
                raise ValueError(f"Unknown role '{role}'.")
            primary = str(spec.get("primary") or "").strip()
            if primary not in reg.models:
                raise ValueError(f"Role '{role}' references unknown model '{primary}'.")
            raw_fbs = spec.get("fallbacks")
            route = reg.roles[role]
            if isinstance(raw_fbs, list):
                fbs: list[str] = []
                for fb in raw_fbs:
                    fb_s = str(fb).strip()
                    if not fb_s or fb_s == primary:
                        continue
                    if fb_s not in reg.models:
                        raise ValueError(f"Role '{role}' references unknown fallback '{fb_s}'.")
                    if fb_s not in fbs:
                        fbs.append(fb_s)
            else:
                fbs = [fb for fb in route.fallbacks if fb != primary]
            temp = route.temperature
            if spec.get("temperature") is not None:
                temp = float(spec["temperature"])
            staged[role] = RoleRouteConfig(
                primary=primary,
                fallbacks=fbs,
                temperature=temp,
                max_tokens=route.max_tokens,
            )

        for role, new_route in staged.items():
            reg.roles[role] = new_route

        saved_path = self._persist_registry_if_requested(persist)
        return {"ok": True, "saved_to": saved_path, "roster": self.get_roster()}

    def swap_role_models(
        self,
        *,
        role_a: str = "architect",
        role_b: str = "critic",
        persist: bool = True,
    ) -> dict[str, Any]:
        """Atomically swap primary and fallback model chains between two roles (default: architect <-> critic)."""
        reg = self.app_config.registry
        ra = role_a.strip()
        rb = role_b.strip()
        if ra == rb:
            raise ValueError("Cannot swap a role with itself.")
        if ra not in reg.roles:
            raise ValueError(f"Unknown role '{ra}'.")
        if rb not in reg.roles:
            raise ValueError(f"Unknown role '{rb}'.")

        route_a = reg.roles[ra]
        route_b = reg.roles[rb]

        new_a_primary = route_b.primary
        new_b_primary = route_a.primary
        new_a_fbs = [fb for fb in route_b.fallbacks if fb != new_a_primary]
        new_b_fbs = [fb for fb in route_a.fallbacks if fb != new_b_primary]

        reg.roles[ra] = RoleRouteConfig(
            primary=new_a_primary,
            fallbacks=new_a_fbs,
            temperature=route_a.temperature,
            max_tokens=route_a.max_tokens,
        )
        reg.roles[rb] = RoleRouteConfig(
            primary=new_b_primary,
            fallbacks=new_b_fbs,
            temperature=route_b.temperature,
            max_tokens=route_b.max_tokens,
        )
        saved_path = self._persist_registry_if_requested(persist)
        return {
            "ok": True,
            "swapped": {ra: new_a_primary, rb: new_b_primary},
            "saved_to": saved_path,
            "roster": self.get_roster(),
        }

    # === SSE Fanout ===

    def subscribe_sse(self) -> tuple[queue.Queue[PipelineEvent], Callable[[], None]]:
        q: queue.Queue[PipelineEvent] = queue.Queue(maxsize=256)
        with self._lock:
            self._sse_queues.append(q)

        def _unsub() -> None:
            with self._lock:
                if q in self._sse_queues:
                    self._sse_queues.remove(q)

        return q, _unsub

    def _record_agent_trace_locked(self, ev: PipelineEvent) -> None:
        et = ev.event_type
        data = ev.data or {}
        role = ev.role or ""
        wid = str(data.get("worker_id") or (f"station_{role}" if role else ""))
        keys = [k for k in (wid, role) if k]
        if not keys:
            return

        def _ensure(key: str) -> dict[str, Any]:
            cur = self._agent_traces.get(key)
            if cur is None:
                cur = {
                    "key": key,
                    "role": role or key,
                    "model_alias": "",
                    "status": "idle",
                    "step": 0,
                    "max_steps": 0,
                    "node_id": None,
                    "action_summary": "",
                    "reasoning": "",
                    "allocation_text": "",
                    "allocation": [],
                    "output_summary": "",
                    "recent_steps": [],
                    "tool_traces": [],
                    "updated_at": ev.timestamp,
                }
                self._agent_traces[key] = cur
            return cur

        for key in keys:
            entry = _ensure(key)
            entry["updated_at"] = ev.timestamp
            if ev.node_id:
                entry["node_id"] = ev.node_id
            if data.get("model_alias"):
                entry["model_alias"] = str(data["model_alias"])

            if et == "AGENT_STEP":
                entry["status"] = "working"
                entry["step"] = int(data.get("step") or entry["step"])
                entry["max_steps"] = int(data.get("max_steps") or entry["max_steps"])
                action = str(data.get("action_summary") or ev.summary or "")
                entry["action_summary"] = action
                if data.get("reasoning_snippet"):
                    entry["reasoning"] = str(data["reasoning_snippet"])
                if data.get("content_preview"):
                    preview_txt = str(data["content_preview"]).strip()
                    if (
                        preview_txt
                        and not preview_txt.startswith("{")
                        and not preview_txt.startswith("```json")
                    ):
                        entry["output_summary"] = preview_txt
                hist = entry["recent_steps"]
                hist.append(
                    {
                        "time": ev.timestamp,
                        "step": entry["step"],
                        "action": action[:180],
                    }
                )
                if len(hist) > 15:
                    entry["recent_steps"] = hist[-15:]
            elif et in (
                "ARCHITECT_STARTED",
                "CRITIC_REVIEW_STARTED",
                "DELIVERY_REVIEW_STARTED",
                "CODER_STARTED",
                "TESTER_STARTED",
            ):
                entry["status"] = "working"
                entry["action_summary"] = ev.summary
            elif et in ("ARCHITECT_PLAN_CREATED", "PLAN_REVISION_APPLIED"):
                entry["status"] = "done"
                entry["action_summary"] = (
                    "节点增量修订完成" if et == "PLAN_REVISION_APPLIED" else "方案规划完成"
                )
                if data.get("summary"):
                    entry["output_summary"] = str(data["summary"])
                if data.get("allocation_text"):
                    entry["allocation_text"] = str(data["allocation_text"])
                if isinstance(data.get("allocation"), list):
                    entry["allocation"] = list(data["allocation"])
                if data.get("reasoning_preview"):
                    entry["reasoning"] = str(data["reasoning_preview"])
                if isinstance(data.get("tool_traces"), list):
                    entry["tool_traces"] = list(data["tool_traces"])
            elif et == "DEBATE_ARBITER_RULED":
                sustained = int(data.get("sustained_critic_count") or 0)
                entry["status"] = "done" if sustained == 0 else "alert"
                entry["action_summary"] = ev.summary
                if data.get("summary"):
                    entry["output_summary"] = str(data["summary"])
            elif et == "CRITIC_REVIEW_FINISHED":
                approved = data.get("approved") is not False
                entry["status"] = "done" if approved else "alert"
                entry["action_summary"] = ev.summary
                if data.get("summary"):
                    entry["output_summary"] = str(data["summary"])
                if data.get("allocation_text"):
                    entry["allocation_text"] = str(data["allocation_text"])
                elif data.get("blocker_details"):
                    entry["allocation_text"] = "发现 Blocker 反对意见：\n" + "\n".join(
                        f"- {b}" for b in data["blocker_details"]
                    )
                elif approved:
                    entry["allocation_text"] = "红队查证完成：未发现 Blocker 级别漏洞，批准放行。"
                if data.get("reasoning_preview"):
                    entry["reasoning"] = str(data["reasoning_preview"])
                if isinstance(data.get("tool_traces"), list):
                    entry["tool_traces"] = list(data["tool_traces"])
            elif et == "DELIVERY_REVIEW_FINISHED":
                passed_rev = data.get("passed") is True
                entry["status"] = "done" if passed_rev else "alert"
                entry["action_summary"] = ev.summary
                if data.get("summary"):
                    entry["output_summary"] = str(data["summary"])
                if data.get("reasoning_preview"):
                    entry["reasoning"] = str(data["reasoning_preview"])
                if isinstance(data.get("tool_traces"), list):
                    entry["tool_traces"] = list(data["tool_traces"])
            elif et == "CODER_FINISHED":
                entry["status"] = "done" if data.get("status") == "completed" else "alert"
                entry["action_summary"] = ev.summary
                if data.get("output_summary"):
                    entry["output_summary"] = str(data["output_summary"])
                if data.get("modified_files"):
                    entry["allocation_text"] = "本次修改文件：" + ", ".join(
                        str(f) for f in data["modified_files"]
                    )
                if data.get("reasoning_preview"):
                    entry["reasoning"] = str(data["reasoning_preview"])
                if isinstance(data.get("tool_traces"), list):
                    entry["tool_traces"] = list(data["tool_traces"])
            elif et == "TESTER_FINISHED":
                passed = (
                    bool(data["verified_passed"])
                    if "verified_passed" in data
                    else bool(data.get("reported_passed"))
                )
                entry["status"] = "done" if passed else "alert"
                entry["action_summary"] = ev.summary
                out_sum = str(data.get("output_summary") or "")
                fail_out = str(data.get("failure_output") or "")
                entry["output_summary"] = (
                    f"{out_sum}\n\n{fail_out}".strip() if fail_out else out_sum
                )
                if data.get("reasoning_preview"):
                    entry["reasoning"] = str(data["reasoning_preview"])
                if isinstance(data.get("tool_traces"), list):
                    entry["tool_traces"] = list(data["tool_traces"])
            elif et == "CLI_WORKER_COOLDOWN":
                entry["status"] = "cooldown"
                entry["action_summary"] = ev.summary
                entry["output_summary"] = str(data.get("reason") or ev.summary)
            elif et in ("PIPELINE_ESCALATED", "PIPELINE_ABORTED", "PIPELINE_PAUSED"):
                entry["status"] = "alert"
                entry["action_summary"] = ev.summary

    def _describe_current_stage(self, state_path: Path | None) -> str:
        """Build a concise Chinese status summary of the current pipeline stage for budget prompts."""
        st: ProjectState | None = None
        if state_path is not None and state_path.is_file():
            try:
                st = ProjectState.load(state_path)
            except (OSError, ValueError):
                st = None

        with self._lock:
            traces = {k: dict(v) for k, v in self._agent_traces.items()}

        latest_trace = None
        for tr in traces.values():
            if latest_trace is None or str(tr.get("updated_at") or "") > str(
                latest_trace.get("updated_at") or ""
            ):
                latest_trace = tr

        role_names = {
            "architect": "方案决策官 (Architect)",
            "critic": "红队反方 (Critic)",
            "coder": "核心开发 (Coder)",
            "tester": "质量测试 (Tester)",
            "librarian": "记忆蒸馏 (Librarian)",
        }
        active_desc = ""
        if latest_trace is not None:
            r_label = role_names.get(
                str(latest_trace.get("role") or ""), str(latest_trace.get("role") or "")
            )
            step_txt = (
                f"Step {latest_trace['step']}/{latest_trace['max_steps']}"
                if latest_trace.get("step")
                else ""
            )
            act = str(latest_trace.get("action_summary") or "").strip()
            active_desc = " · ".join(p for p in (r_label, step_txt, act[:70]) if p)

        if st is None:
            return f"正在初始化任务{f'（{active_desc}）' if active_desc else ''}"

        status_map = {
            "planning": "方案规划阶段（Architect 查阅源码并拆解 DAG）",
            "running": "工程执行与验证阶段（Coder ⇄ Tester）",
            "replanning": f"重新规划阶段（Replan #{st.replan_count}/{st.max_replans}）",
            "waiting_for_approval": "等待人工审批阶段",
            "paused": "任务流已暂停",
        }
        stage_head = status_map.get(st.status, f"当前状态：{st.status}")
        total_nodes = len(st.execution_order)
        done_nodes = len(st.completed_node_ids())
        parts = [stage_head]
        if total_nodes > 0:
            in_prog = [n for n in st.nodes.values() if n.status == "in_progress"]
            node_bits = ", ".join(f"{n.id}(第{n.fix_rounds}轮)" for n in in_prog[:2])
            parts.append(
                f"DAG 进度：{done_nodes}/{total_nodes} 已完成"
                + (f"；进行中：{node_bits}" if node_bits else "")
            )
        if active_desc:
            parts.append(f"最近活跃：{active_desc}")
        return "\n".join(parts)

    def _on_event(self, ev: PipelineEvent) -> None:
        with self._lock:
            self._recent_events.append(ev)
            if len(self._recent_events) > 400:
                self._recent_events = self._recent_events[-300:]
            self._record_agent_trace_locked(ev)
            active_ws = self._active_workspace
            active_sid = self._active_session_id
            subscribers = list(self._sse_queues)

        self._persist_chat_from_event(active_ws, ev, session_id=active_sid)

        for q in subscribers:
            try:
                q.put_nowait(ev)
            except queue.Full:
                continue

    def _persist_chat_from_event(
        self,
        workspace_root: str,
        ev: PipelineEvent,
        *,
        session_id: str | None = None,
    ) -> None:
        """Persist key milestone chat bubbles per workspace session so switching retains history."""
        et = ev.event_type
        data = ev.data or {}
        ev_key = ev.event_id or f"{et}:{ev.timestamp}:{(ev.summary or '')[:40]}"
        if et == "ARCHITECT_PLAN_CREATED":
            plan_txt = str(data.get("summary") or ev.summary or "").strip()
            if plan_txt:
                self.workspace_memory.append_chat_bubble(
                    workspace_root,
                    role_label="方案决策官 (Architect)",
                    text=plan_txt,
                    cls="plan",
                    event_key=ev_key,
                    session_id=session_id,
                )
        elif et == "CRITIC_REVIEW_FINISHED" and data.get("read_only_audit"):
            critic_txt = str(data.get("summary") or ev.summary or "").strip()
            if critic_txt:
                self.workspace_memory.append_chat_bubble(
                    workspace_root,
                    role_label="⚔ 红队反方 (Critic) 修改与优化意见",
                    text=critic_txt,
                    cls="plan",
                    event_key=ev_key,
                    session_id=session_id,
                )
        elif et in ("PIPELINE_ESCALATED", "PIPELINE_ABORTED", "PIPELINE_PAUSED"):
            title = (
                "⏹ 任务已中止 (已原子回滚)"
                if et == "PIPELINE_ABORTED"
                else (
                    "⏸ 任务已暂停"
                    if et == "PIPELINE_PAUSED"
                    else "⚠ 流水线异常中断 · 已触发保护回滚"
                )
            )
            self.workspace_memory.append_chat_bubble(
                workspace_root,
                role_label=title,
                text=ev.summary or "请查看右侧事件流，或点击顶部「🔄 重置工作台」重新开始。",
                cls="error",
                event_key=ev_key,
                session_id=session_id,
            )
        elif et == "PIPELINE_COMPLETED":
            self.workspace_memory.append_chat_bubble(
                workspace_root,
                role_label="✅ 协作任务完成",
                text=ev.summary or "全部 DAG 节点已通过确定性门禁并落盘检查点。",
                cls="plan",
                event_key=ev_key,
                session_id=session_id,
            )

    # === Live Pipeline Execution ===

    def start_run(
        self,
        *,
        goal: str,
        workspace_root: str,
        session_id: str | None = None,
        topology_mode: TopologyMode = "auto",
        enable_parallel: bool = True,
        enable_critic: bool = True,
        require_approval: bool = False,
        enable_librarian: bool = False,
        read_only_audit: bool = False,
        budget_usd: float | None = None,
        force_workspace: bool = False,
        _resume_state_path: Path | None = None,
        _retry_node_id: str | None = None,
        _retry_mode: Literal["repair", "verify"] = "repair",
    ) -> dict[str, Any]:
        ws_path = Path(workspace_root).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"Workspace directory does not exist: '{ws_path}'")
        self._validate_workspace_allowed(ws_path)
        cleaned_goal = goal.strip()
        if not cleaned_goal:
            raise ValueError("Goal cannot be empty.")

        inspection = inspect_workspace_directory(ws_path)
        if inspection.needs_confirmation and not force_workspace and _resume_state_path is None:
            self._record_control_audit(
                "start_run_blocked_suspect_workspace",
                {
                    "workspace_root": str(ws_path),
                    "kind": inspection.kind,
                    "recommended_path": inspection.recommended_path,
                },
            )
            raise WorkspaceConfirmationRequiredError(inspection)

        self._record_control_audit(
            "start_run",
            {
                "workspace_root": str(ws_path),
                "session_id": session_id,
                "read_only_audit": read_only_audit,
                "budget_usd": budget_usd,
            },
        )
        self._remember_workspace(str(ws_path))

        # Bind target session (explicit session_id if provided, else active session of ws_path)
        ws_sess_data = self.workspace_memory.load_session(ws_path)
        if session_id:
            target_chat_sess = self.workspace_memory.select_session(ws_path, session_id)
        else:
            target_chat_sess = ws_sess_data.ensure_normalized()
        target_session_id = target_chat_sess.session_id

        with self._lock:
            if self._running:
                raise RuntimeError(
                    f"Pipeline run '{self._active_run_id}' is already in progress. "
                    "Abort or wait for it to finish before starting a new run."
                )
            if _resume_state_path is not None:
                resume_state = ProjectState.load(_resume_state_path)
                run_id = resume_state.run_id
                run_dir = _resume_state_path.parent
            else:
                run_id = f"run_{uuid.uuid4().hex[:10]}"
                run_dir = (self.app_config.paths.workspace_root / "runs" / run_id).resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            self._running = True
            self._active_run_id = run_id
            self._active_session_id = target_session_id
            self._active_workspace = str(ws_path)
            self._active_state_path = run_dir / "state.json"
            self._active_events_path = run_dir / "events.jsonl"
            self._last_result = None
            self._last_error = None
            self._recent_events.clear()
            self._agent_traces.clear()
            self.steering.reset()

        self.workspace_memory.update_live_pointers(
            ws_path,
            run_id=run_id,
            state_path=run_dir / "state.json",
            events_path=run_dir / "events.jsonl",
            last_error=None,
            agent_traces={},
            session_id=target_session_id,
            last_status="running",
        )
        if _resume_state_path is None:
            self.workspace_memory.append_chat_bubble(
                ws_path,
                role_label="你 (研发目标)",
                text=cleaned_goal,
                cls="user",
                event_key=f"{run_id}:goal",
                session_id=target_session_id,
            )

        if run_dir not in self.billing_service.scan_roots:
            self.billing_service.scan_roots.append(run_dir)

        effective_budget = (
            float(budget_usd)
            if budget_usd is not None
            else float(self.app_config.safety.default_budget_usd)
        )
        if budget_usd is not None and budget_usd > 0:
            self.app_config.safety.default_budget_usd = round(float(budget_usd), 4)
        events_path = run_dir / "events.jsonl"
        event_bus = EventBus(run_id=run_id, events_path=events_path)
        event_bus.subscribe(self._on_event)

        def _handle_budget_warning(ctx: BudgetWarningContext) -> float | None:
            stage_summary = self._describe_current_stage(run_dir / "state.json")
            suggested_add = round(max(1.0, min(5.0, ctx.budget_usd)), 2)
            req_info = {
                "run_id": ctx.run_id,
                "spent_usd": round(ctx.spent_usd, 6),
                "budget_usd": round(ctx.budget_usd, 4),
                "pct_used": ctx.pct_used,
                "exceeded": ctx.exceeded,
                "calls": ctx.calls,
                "by_role_usd": ctx.by_role_usd,
                "stage_summary": stage_summary,
                "suggested_add_usd": suggested_add,
            }
            event_bus.emit(
                "BUDGET_WARNING",
                summary=(
                    f"即将达到任务花费上限 (${ctx.spent_usd:.4f} / ${ctx.budget_usd:.2f}, "
                    f"{ctx.pct_used:.1f}%)，已暂停等待确认是否追加预算。"
                ),
                data=req_info,
            )

            # Determine native Windows popup handler (auto-suppressed under pytest unless explicitly injected)
            dialog_fn = self._budget_dialog_fn
            if dialog_fn is None and os.name == "nt" and not os.environ.get("PYTEST_CURRENT_TEST"):
                dialog_fn = prompt_native_budget_dialog

            def _launch_native_dialog() -> None:
                if dialog_fn is None:
                    return

                def _native_prompt_worker() -> None:
                    try:
                        ans = dialog_fn(
                            req_info,
                            should_close_fn=lambda: not self.steering.has_pending_budget_request(),
                        )
                    except TypeError:
                        try:
                            ans = dialog_fn(req_info)
                        except (RuntimeError, ValueError, TypeError, OSError):
                            logger.debug("Native budget dialog failed.", exc_info=True)
                            ans = None
                    except (RuntimeError, ValueError, OSError):
                        logger.debug("Native budget dialog failed.", exc_info=True)
                        ans = None
                    if ans is not None:
                        approved_flag, add_amt = ans
                        self.steering.submit_budget_decision(
                            BudgetDecision(
                                approved=bool(approved_flag),
                                add_usd=max(0.0, float(add_amt or 0.0)),
                                note="Decided via Windows popup dialog",
                                decided_by="windows_dialog",
                            )
                        )

                threading.Thread(
                    target=_native_prompt_worker,
                    daemon=True,
                    name=f"budget-dialog-{run_id}",
                ).start()

            decision = self.steering.wait_for_budget_decision(
                req_info, timeout_sec=3600, on_ready=_launch_native_dialog
            )
            if decision.approved and decision.add_usd > 0:
                new_limit = round(ctx.budget_usd + decision.add_usd, 4)
                self.app_config.safety.default_budget_usd = new_limit
                event_bus.emit(
                    "BUDGET_INCREASED",
                    summary=(
                        f"已批准追加预算 +${decision.add_usd:.2f}（新上限 ${new_limit:.2f}），"
                        "任务流恢复执行。"
                    ),
                    data={
                        "old_budget_usd": ctx.budget_usd,
                        "add_usd": decision.add_usd,
                        "new_budget_usd": new_limit,
                        "decided_by": decision.decided_by,
                    },
                )
                return decision.add_usd
            return None

        tracker = CostTracker(
            run_id=run_id,
            budget_usd=effective_budget,
            budget_warn_ratio=self._budget_warn_ratio,
            budget_approval_callback=_handle_budget_warning,
        )
        with self._lock:
            self._active_cost_tracker = tracker
            self._active_event_bus = event_bus
        router = self._router_factory(self.app_config, tracker)
        router.model_health = self.model_health  # shared across runs; set by the cockpit

        proj_mem = self.workspace_memory.for_workspace(ws_path)
        active_wm = self.wiki_manager_for(ws_path)
        rag_path = proj_mem.rag_jsonl_path
        wiki_dirs = [
            ws_path / "wiki",
            ws_path / "docs",
            active_wm.project_wiki_dir,
            active_wm.global_wiki_dir,
        ]
        default_wiki_sections = (
            {"coder": ["workspace_history.md"], "tester": ["workspace_history.md"]}
            if (active_wm.project_wiki_dir / "workspace_history.md").is_file()
            else {}
        )
        mcp_bridge = (
            MCPToolBridge(
                self.app_config.mcp_registry,
                log_dir=run_dir / "tool_logs",
            )
            if any(s.enabled for s in self.app_config.mcp_registry.servers.values())
            else None
        )
        packer = ContextPacker(
            ws_path,
            wiki_dirs=wiki_dirs,
            rag_store=JsonlRAGStore(rag_path),
            role_default_wiki_sections=default_wiki_sections,
            mcp_bridge=mcp_bridge,
        )
        roster_snap = self.get_roster()
        worker_pools = roster_snap.get("worker_pools") or {}
        coder_pool_len = len(worker_pools.get("coder") or [])
        gate_timeout = max(180.0, self.app_config.safety.shell_timeout_sec * 3.0)
        detected_venv = ws_path / ".venv"
        venv_path = detected_venv if detected_venv.is_dir() else None
        gs = self.global_settings.get()
        project_memory_brief = self.workspace_memory.build_memory_brief(ws_path)
        cfg = ParallelPipelineConfig(
            max_fix_rounds=self.app_config.orchestrator.max_fix_rounds,
            max_replans=self.app_config.orchestrator.max_replans,
            max_node_duration_sec=self.app_config.orchestrator.max_node_duration_sec,
            max_coder_phase_sec=self.app_config.orchestrator.max_coder_phase_sec,
            max_tester_phase_sec=self.app_config.orchestrator.max_tester_phase_sec,
            max_critic_phase_sec=self.app_config.orchestrator.max_critic_phase_sec,
            max_arbitration_phase_sec=self.app_config.orchestrator.max_arbitration_phase_sec,
            require_plan_approval=require_approval,
            topology_mode=topology_mode,
            enable_critic_review=enable_critic,
            enable_critic_arbitration=enable_critic,
            enable_parallel_worktrees=enable_parallel,
            max_parallel_workers=min(8, max(2, coder_pool_len)),
            enable_librarian=enable_librarian,
            read_only_audit=read_only_audit,
            global_rules_prompt=gs.build_prompt_addendum(),
            project_memory_prompt=project_memory_brief,
            enforce_chinese_output=gs.enforce_chinese_ui_descriptions,
            shell_timeout_sec=self.app_config.safety.shell_timeout_sec,
            shell_allowlist_mode=self.app_config.safety.shell_allowlist_mode,
            executor_backend=self.app_config.safety.executor_backend,
            docker_image=self.app_config.safety.docker_image,
            gate=IntegrationGateConfig(timeout_sec=gate_timeout),
            role_worker_pools=worker_pools,
        )

        pipeline = ParallelDAGPipeline(
            workspace_root=ws_path,
            router=router,
            config=cfg,
            context_packer=packer,
            wiki_manager=active_wm,
            rag_jsonl_path=rag_path,
            run_dir=run_dir,
            venv_path=venv_path,
            event_bus=event_bus,
            approval_callback=lambda st: self.steering.wait_for_plan_approval(st, timeout_sec=3600),
            amendment_callback=lambda req, st: self.steering.wait_for_amendment_approval(
                req, st, timeout_sec=3600
            ),
            dependency_callback=lambda req, st: self.steering.wait_for_dependency_approval(
                req, st, timeout_sec=3600
            ),
            steering_callback=self.steering.as_callback(event_bus=event_bus),
            cli_worker_manager=self.cli_workers,
            mcp_bridge=mcp_bridge,
        )

        if _resume_state_path is not None:
            try:
                pipeline._prepare_node_retry(
                    resume_state.model_copy(deep=True), _retry_node_id or "", _retry_mode
                )
            except (ValueError, OSError):
                if mcp_bridge is not None:
                    mcp_bridge.close()
                self.hud_service.notify_turn_finished()
                with self._lock:
                    self._running = False
                raise

        def _worker() -> None:
            final_state: ProjectState | None = None
            try:
                result = (
                    pipeline.resume(
                        _resume_state_path, retry_node_id=_retry_node_id, retry_mode=_retry_mode
                    )
                    if _resume_state_path is not None
                    else pipeline.run(cleaned_goal, run_id=run_id)
                )
                final_state = result.state
                with self._lock:
                    self._last_result = result
            except Exception as exc:
                logger.exception("Background pipeline run '%s' failed.", run_id)
                err_msg = str(exc)
                with self._lock:
                    self._last_error = err_msg
                st_path = run_dir / "state.json"
                if st_path.is_file():
                    try:
                        st = ProjectState.load(st_path)
                        if st.status in ("planning", "running", "replanning"):
                            st.status = "escalated"
                            st.escalation_summary = f"流水线运行发生未捕获异常：{err_msg}"
                            for node in st.nodes.values():
                                if node.status == "in_progress":
                                    advance(node, Crashed())
                            st.save(st_path)
                        final_state = st
                    except (OSError, ValueError):
                        logger.debug("Failed to persist escalated fallback state to %s", st_path)
                event_bus.emit("PIPELINE_ESCALATED", summary=f"流水线异常中断：{err_msg}")
            finally:
                with self._lock:
                    self._running = False
                    traces_snap = {k: dict(v) for k, v in self._agent_traces.items()}
                    err_snap = self._last_error
                if final_state is None and (run_dir / "state.json").is_file():
                    try:
                        final_state = ProjectState.load(run_dir / "state.json")
                    except (OSError, ValueError):
                        final_state = None
                mod_files: list[str] = []
                if final_state is not None:
                    for nid in final_state.completed_node_ids():
                        n_obj = final_state.nodes.get(nid)
                        if n_obj is not None:
                            mod_files.extend(n_obj.target_files)
                            mod_files.extend(n_obj.test_files)
                self.workspace_memory.record_run_outcome(
                    ws_path,
                    run_id=run_id,
                    goal=cleaned_goal,
                    status=final_state.status if final_state is not None else "escalated",
                    plan_summary=(final_state.plan_summary or "")
                    if final_state is not None
                    else "",
                    completed_nodes=final_state.completed_node_ids()
                    if final_state is not None
                    else [],
                    modified_files=mod_files,
                    commit_sha=(
                        final_state.last_good_commit_sha if final_state is not None else None
                    ),
                    cost_usd=tracker.total_cost_usd,
                    read_only_audit=read_only_audit,
                    state_path=run_dir / "state.json",
                    events_path=events_path,
                    last_error=err_snap,
                    agent_traces=traces_snap,
                    session_id=target_session_id,
                )
                if mcp_bridge is not None:
                    mcp_bridge.close()
                self.hud_service.notify_turn_finished()

        t = threading.Thread(target=_worker, daemon=True, name=f"pipeline-{run_id}")
        with self._lock:
            self._run_thread = t
        t.start()

        return {
            "ok": True,
            "run_id": run_id,
            "session_id": target_session_id,
            "workspace_root": str(ws_path),
            "run_dir": str(run_dir),
        }

    def retry_node(self, *, run_id: str, node_id: str, mode: str) -> dict[str, Any]:
        """Continue the selected workspace's interrupted run with its saved plan."""
        with self._lock:
            if self._running:
                raise RuntimeError("当前已有任务正在运行。")
            path = self._active_state_path
            workspace = self._active_workspace
            active_id = self._active_run_id
        if path is None or run_id != active_id:
            raise ValueError("所选运行不是当前工作区的运行记录。")
        path = Path(path).resolve()
        runs_root = (self.app_config.paths.workspace_root / "runs").resolve()
        if not path.is_relative_to(runs_root) or path.name != "state.json" or not path.is_file():
            raise ValueError("运行记录路径无效。")
        state = ProjectState.load(path)
        if (
            state.run_id != run_id
            or Path(state.workspace_root).resolve() != Path(workspace).resolve()
        ):
            raise ValueError("运行记录与所选工作区不一致。")
        if mode not in {"repair", "verify"}:
            raise ValueError("无效的继续执行方式。")
        retry_mode: Literal["repair", "verify"] = "verify" if mode == "verify" else "repair"
        # Continue sequentially so uncommitted manual fixes are present in the
        # selected node's workspace, rather than lost in a fresh parallel worktree.
        return self.start_run(
            goal=state.goal,
            workspace_root=workspace,
            topology_mode=state.topology_mode,
            enable_parallel=False,
            _resume_state_path=path,
            _retry_node_id=node_id,
            _retry_mode=retry_mode,
        )

    # === Status, Events & Knowledge Snapshots ===

    def cockpit_status(self) -> dict[str, Any]:
        with self._lock:
            running = self._running
            run_id = self._active_run_id
            active_sid = self._active_session_id
            ws = self._active_workspace
            state_path = self._active_state_path
            last_err = self._last_error
            last_res = self._last_result
            traces_copy = {k: dict(v) for k, v in self._agent_traces.items()}
            tracker = self._active_cost_tracker

        state_dict: dict[str, Any] | None = None
        if state_path is not None and state_path.is_file():
            try:
                state_dict = ProjectState.load(state_path).model_dump()
            except (OSError, ValueError):
                logger.debug("Transient read error loading %s", state_path)
                state_dict = last_res.state.model_dump() if last_res is not None else None
        elif last_res is not None:
            state_dict = last_res.state.model_dump()

        default_budget = float(self.app_config.safety.default_budget_usd)
        spent_usd = round(tracker.total_cost_usd, 6) if tracker is not None else 0.0
        planning_spent_usd = (
            round(tracker.planning_cost_usd, 6)
            if tracker is not None
            else float((state_dict or {}).get("cost_summary", {}).get("planning_cost_usd") or 0.0)
        )
        planning_share_pct = (
            round((planning_spent_usd / spent_usd) * 100.0, 1)
            if spent_usd > 0
            else float((state_dict or {}).get("cost_summary", {}).get("planning_share_pct") or 0.0)
        )
        active_limit = (
            float(tracker.budget_usd)
            if (tracker is not None and tracker.budget_usd is not None)
            else default_budget
        )
        pct_used = round((spent_usd / active_limit) * 100.0, 1) if active_limit > 0 else 0.0

        sess = self.workspace_memory.load_session(ws)
        try:
            active_chat_sess = sess.resolve_session(active_sid)
        except KeyError:
            active_chat_sess = sess.ensure_normalized()
        recent_ws = self._load_recent_workspaces()
        sessions_list = self.workspace_memory.list_sessions(ws)
        if running:
            for item in sessions_list:
                if item["session_id"] == active_chat_sess.session_id:
                    item["last_status"] = "running"

        project_sessions: dict[str, list[dict[str, Any]]] = {}
        for proj_path in recent_ws:
            if proj_path == ws:
                project_sessions[proj_path] = sessions_list
            else:
                try:
                    project_sessions[proj_path] = self.workspace_memory.list_sessions(proj_path)
                except OSError:
                    project_sessions[proj_path] = []

        ws_inspection = inspect_workspace_directory(ws).model_dump() if Path(ws).is_dir() else None
        ext_servers = self.app_config.mcp_registry.servers
        enabled_ext_mcp = sum(1 for cfg in ext_servers.values() if cfg.enabled)
        connected_ide_mcp = sum(
            1 for c in self.mcp_manager.inspect_external_clients() if c.get("connected")
        )
        return {
            "running": running,
            "active_run_id": run_id,
            "active_session_id": active_chat_sess.session_id,
            "active_session_title": active_chat_sess.title,
            "workspace_root": ws,
            "recent_workspaces": recent_ws,
            "sessions": sessions_list,
            "project_sessions": project_sessions,
            "workspace_inspection": ws_inspection,
            "last_error": last_err,
            "steering": self.steering.status_snapshot(),
            "model_health": self.model_health.snapshot(),
            "state": state_dict,
            "agent_traces": traces_copy,
            "chat_messages": [b.model_dump() for b in active_chat_sess.chat_messages],
            "workspace_memory": self.workspace_memory.summary_snapshot(ws),
            "global_settings": self.get_global_settings(),
            "mcp_summary": {
                "enabled_external_count": enabled_ext_mcp,
                "total_external_count": len(ext_servers),
                "connected_clients_count": connected_ide_mcp,
            },
            "live_budget": {
                "default_budget_usd": default_budget,
                "active": tracker is not None,
                "spent_usd": spent_usd,
                "planning_cost_usd": planning_spent_usd,
                "planning_share_pct": planning_share_pct,
                "budget_usd": active_limit,
                "remaining_usd": max(0.0, round(active_limit - spent_usd, 6)),
                "pct_used": pct_used,
                "warn_ratio": self._budget_warn_ratio,
            },
        }

    def recent_events(self, *, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            evs = list(self._recent_events[-limit:])
            ev_path = self._active_events_path
        if not evs and ev_path is not None and ev_path.is_file():
            evs = EventBus.read_events(ev_path)[-limit:]
        return [e.model_dump() for e in evs]

    def knowledge_snapshot(self, *, workspace_root: str | None = None) -> dict[str, Any]:
        target_ws = Path(workspace_root or self._active_workspace).expanduser().resolve()
        repo_map = (
            RepoMapBuilder(target_ws).build_for_role("architect") if target_ws.is_dir() else None
        )
        deps_hash = compute_dependencies_hash(target_ws) if target_ws.is_dir() else ""

        current_sha: str | None = None
        if str(target_ws) == str(Path(self._active_workspace).expanduser().resolve()):
            status = self.cockpit_status()
            if status.get("state"):
                current_sha = status["state"].get("last_good_commit_sha")
        if current_sha is None:
            ws_sess = self.workspace_memory.load_session(target_ws)
            if ws_sess.run_records:
                current_sha = ws_sess.run_records[-1].commit_sha

        wm = self.wiki_manager_for(target_ws)
        wiki_snap = wm.snapshot(
            current_commit_sha=current_sha,
            current_deps_hash=deps_hash,
        )
        return {
            "workspace_root": str(target_ws),
            "repo_map": repo_map.model_dump() if repo_map is not None else None,
            "wiki": wiki_snap.model_dump(),
            "workspace_memory": self.workspace_memory.summary_snapshot(target_ws),
        }

    def apply_steering(self, action: str, hint: str = "") -> dict[str, Any]:
        act = action.strip().lower()
        if act == "pause":
            self.steering.pause()
        elif act == "resume":
            self.steering.resume()
        elif act == "inject_hint":
            if not hint.strip():
                raise ValueError("Hint text cannot be empty for inject_hint.")
            self.steering.inject_hint(hint)
            self.workspace_memory.append_chat_bubble(
                self._active_workspace,
                role_label="你 (热干预 Hint)",
                text=hint.strip(),
                cls="hint",
                session_id=self._active_session_id,
            )
        elif act == "abort":
            self.steering.abort(hint or "Aborted from Cockpit UI.")
        else:
            raise ValueError(f"Unsupported steering action: '{action}'")
        return {"ok": True, "steering": self.steering.status_snapshot()}

    def reset_workspace_state(self, *, reason: str = "Reset from Cockpit UI.") -> dict[str, Any]:
        """Abort any active run and reset Cockpit UI run/error state cleanly back to idle."""
        with self._lock:
            thread = self._run_thread
            is_alive = thread is not None and thread.is_alive()

        if is_alive:
            self.steering.abort(reason)
            if thread is not None:
                thread.join(timeout=0.5)
            with self._lock:
                still_alive = self._run_thread is not None and self._run_thread.is_alive()
            if still_alive:
                return {
                    "ok": True,
                    "aborting": True,
                    "running": True,
                    "message": "已发出强制中止信号，等待当前网络调用返回后将自动原子回滚并复位。",
                    "status": self.cockpit_status(),
                }

        with self._lock:
            active_ws = self._active_workspace
            active_sid = self._active_session_id
            self._running = False
            self._active_run_id = None
            self._active_state_path = None
            self._active_events_path = None
            self._active_cost_tracker = None
            self._active_event_bus = None
            self._last_result = None
            self._last_error = None
            self._recent_events.clear()
            self._agent_traces.clear()
            self.steering.reset()

        self.workspace_memory.clear_active_workbench(active_ws, session_id=active_sid)

        return {
            "ok": True,
            "aborting": False,
            "running": False,
            "message": "工作台已重置为空闲状态。",
            "status": self.cockpit_status(),
        }

    def update_budget(
        self,
        *,
        budget_usd: float | None = None,
        add_usd: float | None = None,
    ) -> dict[str, Any]:
        """Update default max task cost and optionally raise an in-flight run's budget."""
        if budget_usd is None and add_usd is None:
            raise ValueError("Provide either budget_usd or add_usd.")
        with self._lock:
            tracker = self._active_cost_tracker
            bus = self._active_event_bus
            running = self._running

        if add_usd is not None:
            if add_usd <= 0:
                raise ValueError("add_usd must be positive.")
            if self.steering.has_pending_budget_request():
                return self.submit_budget_approval(
                    approved=True, add_usd=add_usd, note="Increased from Cockpit budget control"
                )
            if tracker is not None and running:
                old_b = float(tracker.budget_usd or 0.0)
                new_b = tracker.increase_budget(add_usd)
                self.app_config.safety.default_budget_usd = new_b
                if bus is not None:
                    bus.emit(
                        "BUDGET_INCREASED",
                        summary=f"手动追加预算 +${add_usd:.2f}（新上限 ${new_b:.2f}）",
                        data={"old_budget_usd": old_b, "add_usd": add_usd, "new_budget_usd": new_b},
                    )
            else:
                new_b = round(float(self.app_config.safety.default_budget_usd) + float(add_usd), 4)
                self.app_config.safety.default_budget_usd = new_b
            return {"ok": True, "budget_usd": new_b, "status": self.cockpit_status()}

        if budget_usd is None or budget_usd <= 0:
            raise ValueError("budget_usd must be positive.")
        new_b = round(float(budget_usd), 4)
        self.app_config.safety.default_budget_usd = new_b
        if tracker is not None and running:
            old_b = float(tracker.budget_usd or 0.0)
            if self.steering.has_pending_budget_request() and new_b > old_b:
                return self.submit_budget_approval(
                    approved=True,
                    add_usd=round(new_b - old_b, 4),
                    note="Raised max budget in Cockpit",
                )
            tracker.set_budget(new_b)
            if bus is not None and new_b > old_b:
                bus.emit(
                    "BUDGET_INCREASED",
                    summary=f"任务预算上限调整为 ${new_b:.2f}（原 ${old_b:.2f}）",
                    data={
                        "old_budget_usd": old_b,
                        "add_usd": round(new_b - old_b, 4),
                        "new_budget_usd": new_b,
                    },
                )
        return {"ok": True, "budget_usd": new_b, "status": self.cockpit_status()}

    def submit_budget_approval(
        self,
        *,
        approved: bool,
        add_usd: float = 0.0,
        note: str = "",
    ) -> dict[str, Any]:
        if approved and add_usd <= 0:
            raise ValueError("add_usd must be positive when approving budget increase.")
        resolved = self.steering.submit_budget_decision(
            BudgetDecision(
                approved=approved,
                add_usd=round(float(add_usd), 4) if approved else 0.0,
                note=note or ("Approved in Cockpit UI" if approved else "Declined in Cockpit UI"),
                decided_by="human",
            )
        )
        return {
            "ok": True,
            "resolved": resolved,
            "steering": self.steering.status_snapshot(),
            "status": self.cockpit_status(),
        }

    def submit_plan_approval(self, decision: str, note: str = "") -> dict[str, Any]:
        dec_norm = decision.strip().lower()
        if dec_norm not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'.")
        self.steering.submit_plan_approval(
            ApprovalDecision(decision=dec_norm, note=note, decided_by="human")  # type: ignore[arg-type]
        )
        return {"ok": True, "steering": self.steering.status_snapshot()}

    def submit_amendment_approval(
        self, request_id: str, decision: str, note: str = ""
    ) -> dict[str, Any]:
        dec_norm = decision.strip().lower()
        if dec_norm not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'.")
        resolved = self.steering.submit_amendment_approval(
            request_id,
            ApprovalDecision(decision=dec_norm, note=note, decided_by="human"),  # type: ignore[arg-type]
        )
        return {"ok": True, "resolved": resolved, "steering": self.steering.status_snapshot()}

    def submit_dependency_approval(
        self, request_id: str, decision: str, note: str = ""
    ) -> dict[str, Any]:
        """The user's answer to an install request (the SWE equivalent of a permission prompt)."""
        dec_norm = decision.strip().lower()
        if dec_norm not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'.")
        pending = {
            r["request_id"]: r
            for r in self.steering.status_snapshot().get("pending_dependencies", [])
        }
        resolved = self.steering.submit_dependency_approval(
            request_id,
            ApprovalDecision(decision=dec_norm, note=note, decided_by="human"),  # type: ignore[arg-type]
        )
        req = pending.get(request_id, {})
        self._record_control_audit(
            "dependency_decision",
            {
                "request_id": request_id,
                "decision": dec_norm,
                "note": note,
                "package": req.get("package"),
                "purpose": req.get("purpose"),
                "requested_by": req.get("requested_by"),
                "node_id": req.get("node_id"),
                "resolved": resolved,
            },
        )
        return {"ok": True, "resolved": resolved, "steering": self.steering.status_snapshot()}

    def set_model_usage(
        self, alias: str, mode: str, *, clear_suspension: bool = False
    ) -> dict[str, Any]:
        """Manual per-model switch from the cockpit (auto / always use / never use)."""
        if alias not in self.app_config.registry.models:
            raise ValueError(f"Unknown model alias '{alias}'.")
        if mode not in ("auto", "enabled", "disabled"):
            raise ValueError("mode must be 'auto', 'enabled' or 'disabled'.")
        self.model_health.set_manual(alias, mode, clear_suspension=clear_suspension)  # type: ignore[arg-type]
        self._record_control_audit(
            "model_usage", {"alias": alias, "mode": mode, "clear_suspension": clear_suspension}
        )
        return {"ok": True, "model_health": self.model_health.snapshot()}

    def _sync_hud_to_cli_workers(self, hud_snap: HudSnapshot) -> None:
        self.cli_workers.update_official_quotas(
            {v.seat_id: v.model_dump() for v in hud_snap.vendors}
        )

    def get_hud_snapshot(self, *, trigger_background: bool = True) -> HudSnapshot:
        self.hud_service.registry = self.app_config.registry
        self.hud_service.swe_scan_roots = list(self.billing_service.scan_roots)
        self.hud_service.set_binary_overrides(self.cli_workers.get_binary_overrides())
        snap = self.hud_service.get_snapshot(trigger_background=trigger_background)
        self._sync_hud_to_cli_workers(snap)
        return snap

    def refresh_hud(self, *, include_agy: bool = False) -> HudSnapshot:
        self.hud_service.registry = self.app_config.registry
        self.hud_service.swe_scan_roots = list(self.billing_service.scan_roots)
        self.hud_service.set_binary_overrides(self.cli_workers.get_binary_overrides())
        snap = self.hud_service.refresh_now(
            allow_engine_probe=True,
            explicit_agy=include_agy,
            probe_balances=True,
        )
        self._sync_hud_to_cli_workers(snap)
        return snap

    def get_cli_workers_status(self) -> dict[str, Any]:
        self.get_hud_snapshot()
        return self.cli_workers.build_status_snapshot()

    def get_global_settings(self) -> dict[str, Any]:
        return self.global_settings.snapshot()

    def update_global_settings(
        self,
        *,
        ui_language: str | None = None,
        enforce_chinese_ui_descriptions: bool | None = None,
        allow_english_llm_reasoning: bool | None = None,
        allow_english_error_messages: bool | None = None,
        custom_global_instructions: str | None = None,
    ) -> dict[str, Any]:
        self.global_settings.update(
            ui_language=ui_language,
            enforce_chinese_ui_descriptions=enforce_chinese_ui_descriptions,
            allow_english_llm_reasoning=allow_english_llm_reasoning,
            allow_english_error_messages=allow_english_error_messages,
            custom_global_instructions=custom_global_instructions,
        )
        snap = self.global_settings.snapshot()
        self._record_control_audit("update_global_settings", {"ui_language": snap["ui_language"]})
        return {"ok": True, "settings": snap}

    def reset_global_settings(self) -> dict[str, Any]:
        self.global_settings.reset()
        self._record_control_audit("reset_global_settings", {})
        return {"ok": True, "settings": self.global_settings.snapshot()}

    def set_cli_routing_mode(self, routing_mode: str) -> dict[str, Any]:
        snap = self.cli_workers.set_routing_mode(routing_mode)
        return {
            "ok": True,
            "routing_mode": snap["routing_mode"],
            "cli_workers": snap,
            "roster": self.get_roster(),
        }

    def configure_cli_worker(
        self,
        *,
        seat_id: str,
        enabled: bool | None = None,
        window_limit: int | None = None,
        window_hours: float | None = None,
        binary_override: str | None = None,
        clear_cooldown: bool = False,
        reset_usage: bool = False,
        trigger_cooldown_sec: int | None = None,
        cooldown_reason: str = "",
    ) -> dict[str, Any]:
        snap = self.cli_workers.configure_seat(
            seat_id=seat_id,
            enabled=enabled,
            window_limit=window_limit,
            window_hours=window_hours,
            binary_override=binary_override,
            clear_cooldown=clear_cooldown,
            reset_usage=reset_usage,
            trigger_cooldown_sec=trigger_cooldown_sec,
            cooldown_reason=cooldown_reason,
        )
        return {"ok": True, "cli_workers": snap, "roster": self.get_roster()}

    def resolve_preference(
        self, proposal_id: str, *, approved: bool, decided_by: str = "human"
    ) -> dict[str, Any]:
        prop = self.wiki_manager.resolve_preference_proposal(
            proposal_id, approved=approved, decided_by=decided_by
        )
        return {
            "ok": True,
            "proposal": prop.model_dump(),
            "wiki": self.wiki_manager.snapshot().model_dump(),
        }

    # === Bidirectional MCP Integration Control Plane ===

    def mcp_status(self, *, bind_workspace_preview: bool = False) -> dict[str, Any]:
        with self._lock:
            ws = self._active_workspace
        return self.mcp_manager.build_status_snapshot(
            active_workspace=ws,
            bind_workspace_preview=bind_workspace_preview,
        )

    def upsert_mcp_server(
        self,
        *,
        alias: str,
        transport: MCPTransport = "stdio",
        enabled: bool = True,
        command: str = "",
        args: list[str] | None = None,
        cwd: str | None = None,
        url: str | None = None,
        env_updates: dict[str, str] | None = None,
        remove_env_keys: list[str] | None = None,
        replace_env: bool = False,
        env_allowlist: list[str] | None = None,
        headers_env: dict[str, str] | None = None,
        allowed_roles: list[MCPAllowedRole] | None = None,
        tool_allowlist: list[str] | None = None,
        tool_denylist: list[str] | None = None,
        timeout_sec: float = 30.0,
        previous_alias: str | None = None,
    ) -> dict[str, Any]:
        res = self.mcp_manager.upsert_external_server(
            alias=alias,
            transport=transport,
            enabled=enabled,
            command=command,
            args=args,
            cwd=cwd,
            url=url,
            env_updates=env_updates,
            remove_env_keys=remove_env_keys,
            replace_env=replace_env,
            env_allowlist=env_allowlist,
            headers_env=headers_env,
            allowed_roles=allowed_roles,
            tool_allowlist=tool_allowlist,
            tool_denylist=tool_denylist,
            timeout_sec=timeout_sec,
            previous_alias=previous_alias,
        )
        self._record_control_audit(
            "mcp_server_upsert",
            {
                "alias": res["alias"],
                "transport": transport,
                "enabled": enabled,
                "allowed_roles": allowed_roles,
            },
        )
        return {**res, "snapshot": self.mcp_status()}

    def toggle_mcp_server(self, alias: str, enabled: bool) -> dict[str, Any]:
        res = self.mcp_manager.toggle_external_server(alias, enabled)
        self._record_control_audit("mcp_server_toggle", {"alias": alias, "enabled": enabled})
        return {**res, "snapshot": self.mcp_status()}

    def delete_mcp_server(self, alias: str) -> dict[str, Any]:
        res = self.mcp_manager.delete_external_server(alias)
        self._record_control_audit("mcp_server_delete", {"alias": alias})
        return {**res, "snapshot": self.mcp_status()}

    def import_mcp_servers_json(
        self,
        raw_json: str,
        *,
        default_roles: list[MCPAllowedRole] | None = None,
        fallback_alias: str = "imported-mcp",
        overwrite: bool = True,
    ) -> dict[str, Any]:
        res = self.mcp_manager.import_mcp_json(
            raw_json,
            default_roles=default_roles,
            fallback_alias=fallback_alias,
            overwrite=overwrite,
        )
        self._record_control_audit(
            "mcp_server_import_json",
            {"imported": res["imported"], "overwrite": overwrite},
        )
        return {**res, "snapshot": self.mcp_status()}

    def probe_mcp_server(
        self,
        *,
        alias: str | None = None,
        draft: dict[str, Any] | None = None,
        timeout_sec: float = 12.0,
    ) -> dict[str, Any]:
        return self.mcp_manager.probe_external_server(
            alias=alias,
            draft=draft,
            timeout_sec=timeout_sec,
        )

    def configure_external_mcp_client(
        self,
        client_id: ExternalClientId,
        *,
        action: Literal["install", "remove"] = "install",
        bind_workspace: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            ws = self._active_workspace
        if action == "remove":
            res = self.mcp_manager.remove_from_external_client(client_id)
        else:
            res = self.mcp_manager.install_to_external_client(
                client_id,
                workspace_root=ws,
                bind_workspace=bind_workspace,
            )
        self._record_control_audit(
            "mcp_client_configure",
            {
                "client_id": client_id,
                "action": action,
                "bind_workspace": bind_workspace,
                "workspace_root": ws if bind_workspace else None,
            },
        )
        return {**res, "snapshot": self.mcp_status(bind_workspace_preview=bind_workspace)}

    def self_test_mcp_server(self) -> dict[str, Any]:
        with self._lock:
            ws = self._active_workspace
        return self.mcp_manager.self_test_inbound_server(workspace_root=ws)
