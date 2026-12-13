"""Per-project persistent workspace memory (Wiki, RAG pitfalls, run ledger & UI session).

Isolates and retains memory separately for every target project folder (`workspace_root`)
under `<cockpit_state_root>/projects/<workspace_key>/`:
- `project_wiki/`      : Project-scoped Hot Wiki (`architecture.md`, `workspace_history.md`, ...)
- `rag/pitfalls.jsonl` : Project-scoped cold RAG failure/fix experience store
- `session.json`       : Restorable workbench session (last run state, agent traces, chat thread,
                         and historical run ledger) preserved across project switches & restarts
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agentic_swe.knowledge.context_packer import JsonlRAGStore
from agentic_swe.knowledge.wiki_manager import (
    WikiManager,
    WikiSectionUpdate,
    compute_dependencies_hash,
)
from agentic_swe.tools.schemas import DEFAULT_SKIP_DIRS

_PROJECT_MANIFEST_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
    "Pipfile",
    "poetry.lock",
    "uv.lock",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "Makefile",
    "CMakeLists.txt",
)

_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java", ".c", ".cpp", ".cs", ".rb"}
)

_NON_PROJECT_SCAN_SKIP: frozenset[str] = DEFAULT_SKIP_DIRS | frozenset(
    {"runs", "projects", "global_wiki", "System Volume Information", "$RECYCLE.BIN"}
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".wsmem_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(serialized.encode("utf-8"))
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def workspace_storage_key(workspace_root: str | Path) -> str:
    """Compute a deterministic, filesystem-safe key per canonical project directory."""
    resolved = Path(workspace_root).expanduser().resolve()
    canonical = resolved.as_posix().rstrip("/") or "/"
    if os.name == "nt":
        canonical = canonical.lower()
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10]
    raw_name = resolved.name or "root"
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("._-")[:32] or "workspace"
    return f"{slug}_{digest}"


class ProjectCandidate(BaseModel):
    """Detected real project directory nested inside a suspect parent folder."""

    name: str
    path: str
    relative_path: str
    markers: list[str] = Field(default_factory=list)


class WorkspaceInspection(BaseModel):
    """Structural pre-flight check classifying whether a selected folder is a real project root."""

    workspace_root: str
    kind: Literal["valid_project", "parent_of_projects", "uninitialized_non_project"] = (
        "valid_project"
    )
    needs_confirmation: bool = False
    title: str = ""
    message: str = ""
    markers: list[str] = Field(default_factory=list)
    candidates: list[ProjectCandidate] = Field(default_factory=list)
    recommended_path: str | None = None


class WorkspaceConfirmationRequiredError(ValueError):
    """Raised before pipeline startup when the selected folder appears to be a misselected parent."""

    def __init__(self, inspection: WorkspaceInspection) -> None:
        super().__init__(inspection.message)
        self.inspection = inspection


def _collect_code_and_manifest_markers(directory: Path) -> list[str]:
    """Return non-git project markers present directly inside `directory`."""
    markers: list[str] = []
    for manifest in _PROJECT_MANIFEST_FILES:
        if (directory / manifest).is_file():
            markers.append(manifest)
    if (directory / "src").is_dir():
        markers.append("src/")
    if (directory / "tests").is_dir():
        markers.append("tests/")

    try:
        entries = list(directory.iterdir())
    except OSError:
        return markers

    has_top_pkg = False
    has_top_src_file = False
    for entry in entries[:80]:
        if entry.name.startswith(".") or entry.name in _NON_PROJECT_SCAN_SKIP:
            continue
        if (
            entry.is_dir()
            and entry.name not in ("src", "tests", "docs", "wiki")
            and (entry / "__init__.py").is_file()
        ):
            has_top_pkg = True
        elif entry.is_file() and entry.suffix.lower() in _SOURCE_EXTENSIONS:
            has_top_src_file = True

    if has_top_pkg:
        markers.append("python_package/")
    if has_top_src_file:
        markers.append("source_files")
    return markers


def inspect_workspace_directory(workspace_root: str | Path) -> WorkspaceInspection:
    """Detect whether `workspace_root` is a real project root or a misselected parent folder."""
    ws_path = Path(workspace_root).expanduser().resolve()
    root_code_markers = _collect_code_and_manifest_markers(ws_path)
    root_has_git = (ws_path / ".git").exists()
    root_all_markers = ([".git"] if root_has_git else []) + root_code_markers

    if root_code_markers:
        return WorkspaceInspection(
            workspace_root=str(ws_path),
            kind="valid_project",
            needs_confirmation=False,
            markers=root_all_markers,
        )

    try:
        top_entries = sorted(ws_path.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return WorkspaceInspection(workspace_root=str(ws_path), kind="valid_project")

    visible_entries = [
        e
        for e in top_entries
        if not e.name.startswith(".")
        and e.name not in _NON_PROJECT_SCAN_SKIP
        and not e.name.startswith("desktop_profile")
    ]

    # Scan depth 1 (and depth 2 if depth 1 is a grouping folder) for real project roots
    scored_candidates: list[tuple[int, int, str, ProjectCandidate]] = []
    for child in visible_entries[:50]:
        if not child.is_dir():
            continue
        c_markers = _collect_code_and_manifest_markers(child)
        c_git = (child / ".git").exists()
        if c_markers:
            full_markers = ([".git"] if c_git else []) + c_markers
            scored_candidates.append(
                (
                    1,
                    -len(full_markers),
                    child.name.lower(),
                    ProjectCandidate(
                        name=child.name,
                        path=str(child.resolve()),
                        relative_path=child.name,
                        markers=full_markers,
                    ),
                )
            )
            continue

        # Depth-2 check for nested workspace grouping folders (e.g. D:\bench\python\repo)
        if not c_git:
            try:
                sub_entries = sorted(child.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for grandchild in sub_entries[:25]:
                if (
                    not grandchild.is_dir()
                    or grandchild.name.startswith(".")
                    or grandchild.name in _NON_PROJECT_SCAN_SKIP
                ):
                    continue
                gc_markers = _collect_code_and_manifest_markers(grandchild)
                if gc_markers:
                    gc_git = (grandchild / ".git").exists()
                    full_gc = ([".git"] if gc_git else []) + gc_markers
                    rel = f"{child.name}/{grandchild.name}"
                    scored_candidates.append(
                        (
                            2,
                            -len(full_gc),
                            rel.lower(),
                            ProjectCandidate(
                                name=grandchild.name,
                                path=str(grandchild.resolve()),
                                relative_path=rel,
                                markers=full_gc,
                            ),
                        )
                    )

    scored_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    candidates = [item[3] for item in scored_candidates[:8]]

    if candidates:
        primary = candidates[0]
        if len(candidates) == 1:
            msg = (
                f"检测到当前选中的「{ws_path}」是外层父目录（本身不含项目配置或源码目录），"
                f"但在其下识别到真实项目目录「{primary.name}」（{primary.path}）。"
                "为防止误操作与空耗 Token，已暂停执行，请确认是否切换到该子项目目录。"
            )
        else:
            names = "、".join(f"「{c.name}」" for c in candidates[:4])
            msg = (
                f"检测到当前选中的「{ws_path}」是包含多个子项目的外层父目录"
                f"（发现 {names} 等 {len(candidates)} 个项目）。"
                "请先选择要操作的具体子项目目录，或确认强制在当前外层目录继续。"
            )
        return WorkspaceInspection(
            workspace_root=str(ws_path),
            kind="parent_of_projects",
            needs_confirmation=True,
            title="检测到疑似误选外层父目录",
            message=msg,
            markers=root_all_markers,
            candidates=candidates,
            recommended_path=primary.path,
        )

    if root_has_git or not visible_entries:
        return WorkspaceInspection(
            workspace_root=str(ws_path),
            kind="valid_project",
            needs_confirmation=False,
            markers=root_all_markers,
        )

    return WorkspaceInspection(
        workspace_root=str(ws_path),
        kind="uninitialized_non_project",
        needs_confirmation=True,
        title="当前目录未检测到标准项目结构",
        message=(
            f"当前目录「{ws_path}」未检测到 Git 仓库、项目配置文件（如 pyproject.toml / package.json）"
            "或源码目录（src/、tests/），但包含其他非空文件。请确认是否确实要在此目录初始化并执行任务。"
        ),
        markers=root_all_markers,
        candidates=[],
        recommended_path=None,
    )


_DEFAULT_SESSION_TITLES: frozenset[str] = frozenset({"", "新会话", "默认会话"})


def _new_session_id() -> str:
    return f"sess_{uuid.uuid4().hex[:10]}"


def _derive_session_title(text: str, default: str = "新会话") -> str:
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not first_line:
        return default
    cleaned = re.sub(r"\s+", " ", first_line).strip()
    if len(cleaned) <= 28:
        return cleaned
    return cleaned[:27].rstrip() + "…"


class WorkspaceChatBubble(BaseModel):
    """Single persisted chat message in a project's workbench thread."""

    role_label: str
    text: str
    cls: str = ""
    event_key: str = ""
    timestamp: str = Field(default_factory=_utc_now)


class WorkspaceChatSession(BaseModel):
    """Single conversation / execution thread belonging to a project workspace."""

    session_id: str = Field(default_factory=_new_session_id)
    title: str = "新会话"
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)
    last_run_id: str | None = None
    last_state_path: str | None = None
    last_events_path: str | None = None
    last_error: str | None = None
    last_status: str = "idle"
    agent_traces: dict[str, dict[str, Any]] = Field(default_factory=dict)
    chat_messages: list[WorkspaceChatBubble] = Field(default_factory=list)


class WorkspaceRunRecord(BaseModel):
    """Compact durable summary of a completed or halted run on a specific project."""

    run_id: str
    goal: str
    status: str
    plan_summary: str = ""
    completed_nodes: list[str] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    commit_sha: str | None = None
    cost_usd: float = 0.0
    read_only_audit: bool = False
    session_id: str | None = None
    updated_at: str = Field(default_factory=_utc_now)


class WorkspaceSessionData(BaseModel):
    """Persisted per-project workbench sessions & historical task ledger."""

    workspace_root: str
    workspace_key: str
    updated_at: str = Field(default_factory=_utc_now)
    active_session_id: str | None = None
    sessions: list[WorkspaceChatSession] = Field(default_factory=list)
    last_run_id: str | None = None
    last_state_path: str | None = None
    last_events_path: str | None = None
    last_error: str | None = None
    agent_traces: dict[str, dict[str, Any]] = Field(default_factory=dict)
    chat_messages: list[WorkspaceChatBubble] = Field(default_factory=list)
    run_records: list[WorkspaceRunRecord] = Field(default_factory=list)

    def ensure_normalized(self) -> WorkspaceChatSession:
        """Ensure at least one session exists (migrating legacy flat fields) and sync active pointers."""
        if not self.sessions:
            first_user = next(
                (b.text for b in self.chat_messages if b.cls == "user" and b.text.strip()),
                "",
            )
            has_legacy_data = bool(
                self.last_run_id
                or self.last_state_path
                or self.chat_messages
                or self.agent_traces
                or self.last_error
            )
            inferred_status = "idle"
            if self.last_run_id:
                matched = next(
                    (r for r in reversed(self.run_records) if r.run_id == self.last_run_id),
                    None,
                )
                inferred_status = (
                    matched.status
                    if matched is not None
                    else ("escalated" if self.last_error else "completed")
                )
            initial_title = (
                _derive_session_title(first_user, "默认会话") if has_legacy_data else "新会话"
            )
            migrated = WorkspaceChatSession(
                session_id=self.active_session_id or "sess_default",
                title=initial_title,
                created_at=self.updated_at,
                updated_at=self.updated_at,
                last_run_id=self.last_run_id,
                last_state_path=self.last_state_path,
                last_events_path=self.last_events_path,
                last_error=self.last_error,
                last_status=inferred_status,
                agent_traces={k: dict(v) for k, v in self.agent_traces.items()},
                chat_messages=list(self.chat_messages),
            )
            self.sessions = [migrated]
            self.active_session_id = migrated.session_id

        active = next(
            (s for s in self.sessions if s.session_id == self.active_session_id),
            None,
        )
        if active is None:
            active = self.sessions[0]
            self.active_session_id = active.session_id
        self.sync_active_fields(active)
        return active

    def sync_active_fields(self, active: WorkspaceChatSession | None = None) -> None:
        """Mirror active session fields onto top-level legacy attributes for backward compatibility."""
        target = active or next(
            (s for s in self.sessions if s.session_id == self.active_session_id),
            self.sessions[0] if self.sessions else None,
        )
        if target is None:
            return
        self.active_session_id = target.session_id
        self.last_run_id = target.last_run_id
        self.last_state_path = target.last_state_path
        self.last_events_path = target.last_events_path
        self.last_error = target.last_error
        self.agent_traces = {k: dict(v) for k, v in target.agent_traces.items()}
        self.chat_messages = list(target.chat_messages)

    def resolve_session(
        self,
        session_id: str | None = None,
        *,
        fallback_active: bool = False,
    ) -> WorkspaceChatSession:
        active = self.ensure_normalized()
        if not session_id:
            return active
        found = next((s for s in self.sessions if s.session_id == session_id), None)
        if found is None:
            if fallback_active:
                return active
            raise KeyError(
                f"Session '{session_id}' not found in workspace '{self.workspace_root}'."
            )
        return found


@dataclass(frozen=True)
class ProjectMemoryHandle:
    """Resolved filesystem paths and WikiManager bound to one target project directory."""

    workspace_root: Path
    workspace_key: str
    memory_dir: Path
    project_wiki_dir: Path
    rag_jsonl_path: Path
    session_path: Path
    wiki_manager: WikiManager


class WorkspaceMemoryStore:
    """Thread-safe registry managing isolated persistent memory per project workspace."""

    def __init__(
        self,
        projects_root: str | Path,
        *,
        global_wiki_dir: str | Path,
    ) -> None:
        self.projects_root = Path(projects_root).resolve()
        self.global_wiki_dir = Path(global_wiki_dir).resolve()
        self._lock = threading.RLock()
        self._wiki_managers: dict[str, WikiManager] = {}

    def for_workspace(self, workspace_root: str | Path) -> ProjectMemoryHandle:
        ws_path = Path(workspace_root).expanduser().resolve()
        key = workspace_storage_key(ws_path)
        mem_dir = self.projects_root / key
        wiki_dir = mem_dir / "project_wiki"
        rag_path = mem_dir / "rag" / "pitfalls.jsonl"
        session_path = mem_dir / "session.json"
        with self._lock:
            wm = self._wiki_managers.get(key)
            if wm is None:
                wm = WikiManager(
                    project_wiki_dir=wiki_dir,
                    global_wiki_dir=self.global_wiki_dir,
                )
                self._wiki_managers[key] = wm
        return ProjectMemoryHandle(
            workspace_root=ws_path,
            workspace_key=key,
            memory_dir=mem_dir,
            project_wiki_dir=wiki_dir,
            rag_jsonl_path=rag_path,
            session_path=session_path,
            wiki_manager=wm,
        )

    def load_session(self, workspace_root: str | Path) -> WorkspaceSessionData:
        handle = self.for_workspace(workspace_root)
        with self._lock:
            if handle.session_path.is_file():
                try:
                    raw = json.loads(handle.session_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        data = WorkspaceSessionData.model_validate(raw)
                        data.ensure_normalized()
                        return data
                except (OSError, json.JSONDecodeError, ValidationError):
                    pass
            fresh = WorkspaceSessionData(
                workspace_root=str(handle.workspace_root),
                workspace_key=handle.workspace_key,
            )
            fresh.ensure_normalized()
            return fresh

    def save_session(self, session: WorkspaceSessionData) -> None:
        handle = self.for_workspace(session.workspace_root)
        session.workspace_root = str(handle.workspace_root)
        session.workspace_key = handle.workspace_key
        session.updated_at = _utc_now()
        active = session.ensure_normalized()
        for item in session.sessions:
            item.chat_messages = item.chat_messages[-80:]
        if len(session.sessions) > 40:
            # Keep active session plus the 39 most recently updated sessions
            others = sorted(
                (s for s in session.sessions if s.session_id != active.session_id),
                key=lambda s: s.updated_at,
                reverse=True,
            )[:39]
            session.sessions = [active, *others]
        session.sync_active_fields(active)
        session.chat_messages = session.chat_messages[-80:]
        session.run_records = session.run_records[-40:]
        with self._lock:
            _atomic_write_json(handle.session_path, session.model_dump())

    @staticmethod
    def _summarize_chat_session(
        item: WorkspaceChatSession,
        *,
        active_session_id: str | None,
    ) -> dict[str, Any]:
        last_msg = item.chat_messages[-1].text if item.chat_messages else ""
        preview = re.sub(r"\s+", " ", last_msg).strip()[:64]
        return {
            "session_id": item.session_id,
            "title": item.title or "新会话",
            "created_at": item.created_at,
            "updated_at": item.updated_at,
            "last_run_id": item.last_run_id,
            "last_status": item.last_status,
            "message_count": len(item.chat_messages),
            "preview": preview,
            "is_active": item.session_id == active_session_id,
        }

    def list_sessions(self, workspace_root: str | Path) -> list[dict[str, Any]]:
        """Return lightweight summaries for all sessions belonging to `workspace_root`."""
        with self._lock:
            sess = self.load_session(workspace_root)
            ordered = sorted(
                sess.sessions,
                key=lambda s: (s.updated_at, s.created_at),
                reverse=True,
            )
            return [
                self._summarize_chat_session(item, active_session_id=sess.active_session_id)
                for item in ordered
            ]

    def get_chat_session(
        self,
        workspace_root: str | Path,
        session_id: str | None = None,
    ) -> WorkspaceChatSession:
        with self._lock:
            sess = self.load_session(workspace_root)
            return sess.resolve_session(session_id)

    def create_session(
        self,
        workspace_root: str | Path,
        *,
        title: str = "新会话",
        activate: bool = True,
    ) -> WorkspaceChatSession:
        """Create a brand-new clean conversation thread under `workspace_root`."""
        cleaned_title = re.sub(r"\s+", " ", (title or "").strip())[:60] or "新会话"
        with self._lock:
            sess = self.load_session(workspace_root)
            now_iso = _utc_now()
            created = WorkspaceChatSession(
                session_id=_new_session_id(),
                title=cleaned_title,
                created_at=now_iso,
                updated_at=now_iso,
                last_status="idle",
            )
            sess.sessions.insert(0, created)
            if activate:
                sess.active_session_id = created.session_id
            self.save_session(sess)
            return created

    def select_session(
        self,
        workspace_root: str | Path,
        session_id: str,
    ) -> WorkspaceChatSession:
        """Switch the project's active session to `session_id`."""
        with self._lock:
            sess = self.load_session(workspace_root)
            target = sess.resolve_session(session_id)
            sess.active_session_id = target.session_id
            self.save_session(sess)
            return target

    def rename_session(
        self,
        workspace_root: str | Path,
        session_id: str,
        title: str,
    ) -> WorkspaceChatSession:
        cleaned = re.sub(r"\s+", " ", (title or "").strip())[:60]
        if not cleaned:
            raise ValueError("会话名称不能为空。")
        with self._lock:
            sess = self.load_session(workspace_root)
            target = sess.resolve_session(session_id)
            target.title = cleaned
            target.updated_at = _utc_now()
            self.save_session(sess)
            return target

    def delete_session(
        self,
        workspace_root: str | Path,
        session_id: str,
    ) -> tuple[WorkspaceChatSession, list[dict[str, Any]]]:
        """Delete one session from a project; auto-creates a fresh blank session if it was the last one."""
        with self._lock:
            sess = self.load_session(workspace_root)
            _ = sess.resolve_session(session_id)  # Validate exists
            remaining = [s for s in sess.sessions if s.session_id != session_id]
            if not remaining:
                now_iso = _utc_now()
                fresh = WorkspaceChatSession(
                    session_id=_new_session_id(),
                    title="新会话",
                    created_at=now_iso,
                    updated_at=now_iso,
                    last_status="idle",
                )
                remaining = [fresh]
            sess.sessions = remaining
            if sess.active_session_id == session_id or not any(
                s.session_id == sess.active_session_id for s in remaining
            ):
                newest = max(remaining, key=lambda s: (s.updated_at, s.created_at))
                sess.active_session_id = newest.session_id
            self.save_session(sess)
            active = sess.resolve_session(sess.active_session_id)
            return active, self.list_sessions(workspace_root)

    def append_chat_bubble(
        self,
        workspace_root: str | Path,
        *,
        role_label: str,
        text: str,
        cls: str = "",
        event_key: str = "",
        session_id: str | None = None,
    ) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        with self._lock:
            sess = self.load_session(workspace_root)
            target = sess.resolve_session(session_id, fallback_active=True)
            if event_key and any(b.event_key == event_key for b in target.chat_messages):
                return
            target.chat_messages.append(
                WorkspaceChatBubble(
                    role_label=role_label,
                    text=cleaned[:8000],
                    cls=cls,
                    event_key=event_key,
                )
            )
            if cls == "user" and target.title in _DEFAULT_SESSION_TITLES:
                target.title = _derive_session_title(cleaned)
            target.updated_at = _utc_now()
            self.save_session(sess)

    def update_live_pointers(
        self,
        workspace_root: str | Path,
        *,
        run_id: str | None,
        state_path: Path | None,
        events_path: Path | None,
        last_error: str | None = None,
        agent_traces: dict[str, dict[str, Any]] | None = None,
        session_id: str | None = None,
        last_status: str | None = None,
    ) -> None:
        with self._lock:
            sess = self.load_session(workspace_root)
            target = sess.resolve_session(session_id, fallback_active=True)
            target.last_run_id = run_id
            target.last_state_path = str(state_path) if state_path is not None else None
            target.last_events_path = str(events_path) if events_path is not None else None
            target.last_error = last_error
            if last_status is not None:
                target.last_status = last_status
            if agent_traces is not None:
                target.agent_traces = {k: dict(v) for k, v in agent_traces.items()}
            target.updated_at = _utc_now()
            self.save_session(sess)

    def clear_active_workbench(
        self,
        workspace_root: str | Path,
        *,
        session_id: str | None = None,
    ) -> WorkspaceSessionData:
        """Reset active session pointers/chat on screen while keeping other sessions, Wiki, RAG, and run_records."""
        with self._lock:
            sess = self.load_session(workspace_root)
            target = sess.resolve_session(session_id, fallback_active=True)
            target.last_run_id = None
            target.last_state_path = None
            target.last_events_path = None
            target.last_error = None
            target.last_status = "idle"
            target.agent_traces = {}
            target.chat_messages = []
            target.updated_at = _utc_now()
            self.save_session(sess)
            return sess

    def record_run_outcome(
        self,
        workspace_root: str | Path,
        *,
        run_id: str,
        goal: str,
        status: str,
        plan_summary: str = "",
        completed_nodes: list[str] | None = None,
        modified_files: list[str] | None = None,
        commit_sha: str | None = None,
        cost_usd: float = 0.0,
        read_only_audit: bool = False,
        state_path: Path | None = None,
        events_path: Path | None = None,
        last_error: str | None = None,
        agent_traces: dict[str, dict[str, Any]] | None = None,
        session_id: str | None = None,
    ) -> WorkspaceSessionData:
        """Persist run outcome into session.json and auto-update `workspace_history.md` on completion."""
        handle = self.for_workspace(workspace_root)
        with self._lock:
            sess = self.load_session(handle.workspace_root)
            target = sess.resolve_session(session_id, fallback_active=True)
            rec = WorkspaceRunRecord(
                run_id=run_id,
                goal=goal.strip()[:500],
                status=status,
                plan_summary=plan_summary.strip()[:1200],
                completed_nodes=list(completed_nodes or []),
                modified_files=sorted(set(modified_files or []))[:40],
                commit_sha=commit_sha,
                cost_usd=round(float(cost_usd or 0.0), 6),
                read_only_audit=read_only_audit,
                session_id=target.session_id,
            )
            target.last_run_id = run_id
            target.last_status = status
            if target.title in _DEFAULT_SESSION_TITLES and goal.strip():
                target.title = _derive_session_title(goal)
            if state_path is not None:
                target.last_state_path = str(state_path)
            if events_path is not None:
                target.last_events_path = str(events_path)
            target.last_error = last_error
            if agent_traces is not None:
                target.agent_traces = {k: dict(v) for k, v in agent_traces.items()}
            target.updated_at = _utc_now()
            sess.run_records = [r for r in sess.run_records if r.run_id != run_id] + [rec]
            self.save_session(sess)

            # Automatically distill a lightweight verified history note into project_wiki/workspace_history.md
            # so subsequent runs in this project always retain continuity even if Librarian was unchecked.
            if status == "completed":
                completed_runs = [r for r in sess.run_records if r.status == "completed"][-8:]
                lines: list[str] = []
                for r in reversed(completed_runs):
                    mode_tag = "只读自检" if r.read_only_audit else "代码交付"
                    sha_part = f" · commit `{r.commit_sha[:10]}`" if r.commit_sha else ""
                    files_part = (
                        f"\n  - 涉及文件：`{', '.join(r.modified_files[:12])}`"
                        if r.modified_files
                        else ""
                    )
                    summary_one_line = (
                        r.plan_summary.splitlines()[0][:240] if r.plan_summary else ""
                    )
                    lines.append(
                        f"- **[{r.updated_at[:10]} · {mode_tag}]** 目标：{r.goal[:180]}{sha_part}"
                        + (f"\n  - 结论摘要：{summary_one_line}" if summary_one_line else "")
                        + files_part
                    )
                if lines:
                    deps_hash = (
                        compute_dependencies_hash(handle.workspace_root)
                        if handle.workspace_root.is_dir()
                        else ""
                    )
                    handle.wiki_manager.apply_updates(
                        [
                            WikiSectionUpdate(
                                file_name="workspace_history.md",
                                heading="最近完成演进记录",
                                content="\n".join(lines),
                                mode="upsert",
                            )
                        ],
                        commit_sha=commit_sha,
                        source_nodes=list(completed_nodes or []),
                        dependencies_hash=deps_hash,
                    )
            return sess

    def build_memory_brief(self, workspace_root: str | Path, *, max_chars: int = 2400) -> str:
        """Render a compact project memory brief for Architect/Audit context injection."""
        handle = self.for_workspace(workspace_root)
        sess = self.load_session(handle.workspace_root)
        chunks: list[str] = []

        completed = [r for r in sess.run_records if r.status == "completed"][-5:]
        if completed:
            lines = ["### 该项目近期已完成任务记忆"]
            for r in reversed(completed):
                sha = f" (commit `{r.commit_sha[:8]}`)" if r.commit_sha else ""
                files = (
                    f" · 修改文件: {', '.join(r.modified_files[:8])}" if r.modified_files else ""
                )
                sum_line = r.plan_summary.splitlines()[0][:180] if r.plan_summary else ""
                lines.append(
                    f"- [{r.updated_at[:10]}] 目标：{r.goal[:140]}{sha}{files}"
                    + (f"\n  摘要：{sum_line}" if sum_line else "")
                )
            chunks.append("\n".join(lines))

        if handle.rag_jsonl_path.is_file():
            rag = JsonlRAGStore(handle.rag_jsonl_path)
            entries = rag.all_entries()[-5:]
            if entries:
                p_lines = ["### 该项目历史踩坑经验 (RAG)"]
                for e in reversed(entries):
                    p_lines.append(f"- `{e.id}` **{e.title}**：{e.content[:180]}")
                chunks.append("\n".join(p_lines))

        combined = "\n\n".join(chunks).strip()
        return combined[:max_chars]

    def summary_snapshot(self, workspace_root: str | Path) -> dict[str, Any]:
        """Return lightweight counts & history metadata for UI badges and Knowledge Center."""
        handle = self.for_workspace(workspace_root)
        sess = self.load_session(handle.workspace_root)
        wiki_files = (
            sorted(p.name for p in handle.project_wiki_dir.glob("*.md"))
            if handle.project_wiki_dir.is_dir()
            else []
        )
        rag_entries = (
            JsonlRAGStore(handle.rag_jsonl_path).all_entries()
            if handle.rag_jsonl_path.is_file()
            else []
        )
        return {
            "workspace_root": str(handle.workspace_root),
            "workspace_key": handle.workspace_key,
            "memory_dir": str(handle.memory_dir),
            "project_wiki_dir": str(handle.project_wiki_dir),
            "rag_jsonl_path": str(handle.rag_jsonl_path),
            "wiki_file_count": len(wiki_files),
            "wiki_files": wiki_files,
            "rag_count": len(rag_entries),
            "rag_recent": [e.model_dump() for e in rag_entries[-10:]],
            "run_count": len(sess.run_records),
            "run_records": [r.model_dump() for r in reversed(sess.run_records[-15:])],
            "session_count": len(sess.sessions),
            "active_session_id": sess.active_session_id,
            "updated_at": sess.updated_at,
        }
