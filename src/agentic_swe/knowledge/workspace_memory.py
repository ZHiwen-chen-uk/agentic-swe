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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from agentic_swe.knowledge.context_packer import JsonlRAGStore
from agentic_swe.knowledge.wiki_manager import (
    WikiManager,
    WikiSectionUpdate,
    compute_dependencies_hash,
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


class WorkspaceChatBubble(BaseModel):
    """Single persisted chat message in a project's workbench thread."""

    role_label: str
    text: str
    cls: str = ""
    event_key: str = ""
    timestamp: str = Field(default_factory=_utc_now)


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
    updated_at: str = Field(default_factory=_utc_now)


class WorkspaceSessionData(BaseModel):
    """Persisted per-project workbench session & historical task ledger."""

    workspace_root: str
    workspace_key: str
    updated_at: str = Field(default_factory=_utc_now)
    last_run_id: str | None = None
    last_state_path: str | None = None
    last_events_path: str | None = None
    last_error: str | None = None
    agent_traces: dict[str, dict[str, Any]] = Field(default_factory=dict)
    chat_messages: list[WorkspaceChatBubble] = Field(default_factory=list)
    run_records: list[WorkspaceRunRecord] = Field(default_factory=list)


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
                        return WorkspaceSessionData.model_validate(raw)
                except (OSError, json.JSONDecodeError, ValidationError):
                    pass
            return WorkspaceSessionData(
                workspace_root=str(handle.workspace_root),
                workspace_key=handle.workspace_key,
            )

    def save_session(self, session: WorkspaceSessionData) -> None:
        handle = self.for_workspace(session.workspace_root)
        session.workspace_root = str(handle.workspace_root)
        session.workspace_key = handle.workspace_key
        session.updated_at = _utc_now()
        session.chat_messages = session.chat_messages[-60:]
        session.run_records = session.run_records[-30:]
        with self._lock:
            _atomic_write_json(handle.session_path, session.model_dump())

    def append_chat_bubble(
        self,
        workspace_root: str | Path,
        *,
        role_label: str,
        text: str,
        cls: str = "",
        event_key: str = "",
    ) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        with self._lock:
            sess = self.load_session(workspace_root)
            if event_key and any(b.event_key == event_key for b in sess.chat_messages):
                return
            sess.chat_messages.append(
                WorkspaceChatBubble(
                    role_label=role_label,
                    text=cleaned[:8000],
                    cls=cls,
                    event_key=event_key,
                )
            )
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
    ) -> None:
        with self._lock:
            sess = self.load_session(workspace_root)
            sess.last_run_id = run_id
            sess.last_state_path = str(state_path) if state_path is not None else None
            sess.last_events_path = str(events_path) if events_path is not None else None
            sess.last_error = last_error
            if agent_traces is not None:
                sess.agent_traces = {k: dict(v) for k, v in agent_traces.items()}
            self.save_session(sess)

    def clear_active_workbench(self, workspace_root: str | Path) -> WorkspaceSessionData:
        """Reset active UI session pointers/chat on screen while keeping Wiki, RAG, and run_records."""
        with self._lock:
            sess = self.load_session(workspace_root)
            sess.last_run_id = None
            sess.last_state_path = None
            sess.last_events_path = None
            sess.last_error = None
            sess.agent_traces = {}
            sess.chat_messages = []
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
    ) -> WorkspaceSessionData:
        """Persist run outcome into session.json and auto-update `workspace_history.md` on completion."""
        handle = self.for_workspace(workspace_root)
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
        )
        with self._lock:
            sess = self.load_session(handle.workspace_root)
            sess.last_run_id = run_id
            if state_path is not None:
                sess.last_state_path = str(state_path)
            if events_path is not None:
                sess.last_events_path = str(events_path)
            sess.last_error = last_error
            if agent_traces is not None:
                sess.agent_traces = {k: dict(v) for k, v in agent_traces.items()}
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
                    summary_one_line = r.plan_summary.splitlines()[0][:240] if r.plan_summary else ""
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
                files = f" · 修改文件: {', '.join(r.modified_files[:8])}" if r.modified_files else ""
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
            "updated_at": sess.updated_at,
        }
