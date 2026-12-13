"""Cockpit project workspaces: folder selection, recent projects and per-project chat sessions."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentic_swe.core.billing import BillingService
from agentic_swe.core.cost_tracker import CostTracker
from agentic_swe.core.event_bus import EventBus, PipelineEvent
from agentic_swe.core.steering import SteeringController
from agentic_swe.knowledge.workspace_memory import (
    WorkspaceMemoryStore,
    inspect_workspace_directory,
)
from agentic_swe.orchestrator.pipeline import PipelineResult


class WorkspaceSessionsMixin:
    """Mixin for CockpitRuntime; state is initialised by CockpitRuntime.__init__."""

    billing_service: BillingService
    steering: SteeringController
    workspace_memory: WorkspaceMemoryStore
    _lock: threading.Lock
    _running: bool
    _active_run_id: str | None
    _active_session_id: str | None
    _active_workspace: str
    _active_state_path: Path | None
    _active_events_path: Path | None
    _active_cost_tracker: CostTracker | None
    _active_event_bus: EventBus | None
    _last_result: PipelineResult | None
    _last_error: str | None
    _recent_events: list[PipelineEvent]
    _agent_traces: dict[str, dict[str, Any]]
    _recent_workspaces_file: Path
    _allowed_workspace_roots: list[Path] | None
    _folder_picker: Callable[[str | None], str | None]

    if TYPE_CHECKING:
        # Provided by CockpitRuntime.
        def _record_control_audit(self, action: str, detail: dict[str, Any]) -> None: ...
        def cockpit_status(self) -> dict[str, Any]: ...
        def recent_events(self, *, limit: int = 80) -> list[dict[str, Any]]: ...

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

    def _validate_workspace_allowed(self, ws_path: Path) -> None:
        if self._allowed_workspace_roots is None:
            return
        if not any(ws_path.is_relative_to(root) for root in self._allowed_workspace_roots):
            raise PermissionError(f"Workspace '{ws_path}' is outside allowed_workspace_roots.")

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
