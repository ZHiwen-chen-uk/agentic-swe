"""MCPWorkbenchService: standalone disk reader + optional live Cockpit bridge for Direction B.

Enables external AI IDEs (Antigravity, Codex CLI, Claude Code, Cursor) to:
1. Read `ProjectState`, failed/retained nodes, contracts, Wiki, Pitfall RAG, and AST Repo Map
   directly from `.agent_workspace` without requiring the Cockpit browser UI to be open.
2. Run deterministic `IntegrationGate` checks after external code edits and mark nodes verified.
3. Automatically synchronize with a live local Cockpit server (`127.0.0.1:8765`) when online.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx

from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingService
from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.knowledge.context_packer import ContextPacker, JsonlRAGStore, WikiRepository
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.knowledge.workspace_memory import WorkspaceMemoryStore
from agentic_swe.mcp.verification import clean_head, verification_target
from agentic_swe.orchestrator.gates import (
    GateCheckResult,
    IntegrationGate,
    IntegrationGateConfig,
    IntegrationGateReport,
)
from agentic_swe.orchestrator.lifecycle import ExternallyVerified, advance
from agentic_swe.orchestrator.verification import approved_verification_files, required_tests
from agentic_swe.tools.scrubber import scrub_secrets

if TYPE_CHECKING:
    from agentic_swe.dashboard.run_manager import CockpitRuntime

logger = logging.getLogger(__name__)

_DEFAULT_COCKPIT_URL = "http://127.0.0.1:8765"


class MCPWorkbenchService:
    """Unified service backing both standalone `agentic-swe-mcp` and Cockpit `POST /mcp`."""

    def __init__(
        self,
        app_config: AppConfig,
        *,
        default_workspace: str | Path | None = None,
        live_runtime: CockpitRuntime | None = None,
        cockpit_url: str | None = None,
        cockpit_token: str | None = None,
        probe_cockpit: bool = True,
        probe_timeout_sec: float = 0.3,
    ) -> None:
        self.app_config = app_config
        self.default_workspace = (
            Path(default_workspace).expanduser().resolve()
            if default_workspace is not None
            else None
        )
        self.live_runtime = live_runtime
        raw_url = (
            cockpit_url
            if cockpit_url is not None
            else os.environ.get("AGENT_COCKPIT_URL", _DEFAULT_COCKPIT_URL)
        )
        self.cockpit_url = raw_url.rstrip("/") if raw_url else ""
        self.cockpit_token = (
            cockpit_token
            if cockpit_token is not None
            else os.environ.get("AGENT_COCKPIT_TOKEN", "").strip() or None
        )
        self.probe_cockpit = probe_cockpit
        self.probe_timeout_sec = probe_timeout_sec

        self.workspace_memory: WorkspaceMemoryStore = (
            live_runtime.workspace_memory
            if live_runtime is not None
            else WorkspaceMemoryStore(
                app_config.paths.workspace_root / "projects",
                global_wiki_dir=app_config.paths.global_wiki_dir,
            )
        )
        self._standalone_runtime: CockpitRuntime | None = None
        self._delegated_run: tuple[Path, str] | None = None

    def resolve_workspace(self, workspace_root: str | Path | None = None) -> Path:
        """Resolve explicit workspace_root, default_workspace, live Cockpit workspace, or project_root."""
        if workspace_root is not None and str(workspace_root).strip():
            return Path(str(workspace_root).strip()).expanduser().resolve()
        if self.default_workspace is not None:
            return self.default_workspace
        if self.live_runtime is not None:
            status = self.live_runtime.cockpit_status()
            ws = str(status.get("workspace_root") or "").strip()
            if ws:
                return Path(ws).expanduser().resolve()
        return self.app_config.paths.project_root

    def _probe_remote_cockpit_status(self, *, strict: bool = False) -> dict[str, Any] | None:
        """Probe local HTTP Cockpit `GET /api/cockpit/status` when running standalone."""
        if self.live_runtime is not None:
            return self.live_runtime.cockpit_status()
        if not self.probe_cockpit or not self.cockpit_url:
            return None
        try:
            resp = httpx.get(
                f"{self.cockpit_url}/api/cockpit/status",
                timeout=self.probe_timeout_sec,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return data
        except httpx.ConnectError:
            return None
        except (httpx.HTTPError, ValueError) as exc:
            if strict:
                raise RuntimeError(
                    "Could not confirm Cockpit status. Check the run first."
                ) from exc
        if strict:
            raise RuntimeError("Cockpit returned an invalid status response. Check the run first.")
        return None

    def _post_remote_cockpit(self, route: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Only fall back offline before any POST, never replay a rejected or ambiguous command."""
        if not self.probe_cockpit or not self.cockpit_url:
            return None
        if not self.cockpit_token:
            if self._probe_remote_cockpit_status(strict=True) is None:
                return None
            raise RuntimeError("Cockpit is online. Set AGENT_COCKPIT_TOKEN to control it.")
        headers = {"X-Cockpit-Token": self.cockpit_token}
        try:
            resp = httpx.post(
                f"{self.cockpit_url}{route}",
                json=payload,
                headers=headers,
                timeout=10.0,
            )
        except httpx.HTTPError as exc:
            raise RuntimeError("Cockpit request failed. Check the run before retrying.") from exc
        try:
            data = resp.json()
        except ValueError:
            data = None
        if resp.status_code != 200 or not isinstance(data, dict) or data.get("ok") is not True:
            detail = str(data.get("error") or "") if isinstance(data, dict) else ""
            raise RuntimeError(
                f"Cockpit request failed (HTTP {resp.status_code}). {scrub_secrets(detail[:500])}"
            )
        return data

    def _ensure_local_runtime(self) -> CockpitRuntime:
        if self.live_runtime is not None:
            return self.live_runtime
        if self._standalone_runtime is None:
            from agentic_swe.dashboard.run_manager import CockpitRuntime

            billing = BillingService.from_app_config(self.app_config)
            self._standalone_runtime = CockpitRuntime(
                app_config=self.app_config,
                billing_service=billing,
            )
        return self._standalone_runtime

    def _remember_delegation(self, ws: Path, response: dict[str, Any]) -> dict[str, Any]:
        """A successful remote start supersedes the inactive offline instance."""
        self._standalone_runtime = None
        self._delegated_run = (ws, str(response["run_id"])) if response.get("run_id") else None
        return {"delegated_to_cockpit": True, **response}

    def load_latest_state(
        self, workspace_root: str | Path | None = None
    ) -> tuple[Path, ProjectState | None, Path | None]:
        """Locate and load the most recent `ProjectState` (`state.json`) for `workspace_root`."""
        ws = self.resolve_workspace(workspace_root)
        handle = self.workspace_memory.for_workspace(ws)
        sess = self.workspace_memory.load_session(ws)

        # 1. Check session.last_state_path first
        if sess.last_state_path:
            st_path = Path(sess.last_state_path)
            if st_path.is_file():
                try:
                    st = ProjectState.load(st_path)
                    if Path(st.workspace_root).resolve() == ws and (
                        not sess.last_run_id or sess.last_run_id == st.run_id
                    ):
                        return ws, st, st_path
                    return ws, None, None
                except (OSError, ValueError):
                    logger.debug("Failed loading ProjectState from %s", st_path)

        # 2. Scan `.agent_workspace/runs/*/state.json` for matching workspace_root
        runs_dir = self.app_config.paths.workspace_root / "runs"
        if runs_dir.is_dir():
            candidates: list[tuple[float, Path]] = []
            for child in runs_dir.iterdir():
                st_file = child / "state.json"
                if st_file.is_file():
                    try:
                        candidates.append((st_file.stat().st_mtime, st_file))
                    except OSError:
                        continue
            candidates.sort(key=lambda item: -item[0])
            for _, st_file in candidates[:30]:
                try:
                    st = ProjectState.load(st_file)
                    if Path(st.workspace_root).resolve() == ws:
                        return ws, st, st_file
                except (OSError, ValueError) as exc:
                    logger.debug("Skipping unreadable state candidate %s: %s", st_file, exc)

        # 3. Check if live_runtime holds in-memory state for this workspace
        if self.live_runtime is not None:
            live = self.live_runtime.cockpit_status()
            raw_state = live.get("state")
            if isinstance(raw_state, dict):
                try:
                    st = ProjectState.model_validate(raw_state)
                    if Path(st.workspace_root).resolve() == ws:
                        return ws, st, None
                except (OSError, ValueError) as exc:
                    logger.debug("Skipping invalid live state snapshot: %s", exc)

        _ = handle
        return ws, None, None

    def list_managed_projects(self) -> dict[str, Any]:
        """List all workspaces persisted under `.agent_workspace/projects/`."""
        projects_root = self.workspace_memory.projects_root
        items: list[dict[str, Any]] = []
        if projects_root.is_dir():
            for child in sorted(projects_root.iterdir(), key=lambda p: p.name.lower()):
                sess_file = child / "session.json"
                if not sess_file.is_file():
                    continue
                try:
                    raw = json.loads(sess_file.read_text(encoding="utf-8"))
                    ws_root = str(raw.get("workspace_root") or "")
                    if ws_root:
                        snap = self.workspace_memory.summary_snapshot(ws_root)
                        items.append(
                            {
                                "workspace_root": snap["workspace_root"],
                                "workspace_key": snap["workspace_key"],
                                "wiki_file_count": snap["wiki_file_count"],
                                "rag_count": snap["rag_count"],
                                "run_count": snap["run_count"],
                                "last_run_id": raw.get("last_run_id"),
                                "updated_at": snap["updated_at"],
                            }
                        )
                except (OSError, ValueError):
                    continue
        return {
            "projects_root": str(projects_root),
            "count": len(items),
            "projects": items,
        }

    @staticmethod
    def _select_focus_node(state: ProjectState, node_id: str | None) -> TaskNode | None:
        if node_id is not None:
            if node_id not in state.nodes:
                raise ValueError("Unknown handoff node.")
            return state.nodes[node_id]
        if state.current_node_id and state.current_node_id in state.nodes:
            return state.nodes[state.current_node_id]
        order = state.execution_order or list(state.nodes.keys())
        for target_status in ("failed", "blocked", "in_progress", "pending"):
            for nid in order:
                node = state.nodes.get(nid)
                if node is not None and node.status == target_status:
                    return node
        for nid in reversed(order):
            if nid in state.nodes:
                return state.nodes[nid]
        return None

    def _build_wiki_dirs(self, ws: Path) -> list[Path]:
        handle = self.workspace_memory.for_workspace(ws)
        return [
            handle.project_wiki_dir,
            self.app_config.paths.global_wiki_dir,
            ws / "wiki",
            ws / "docs",
        ]

    def get_handoff_context(
        self,
        workspace_root: str | Path | None = None,
        *,
        node_id: str | None = None,
    ) -> dict[str, Any]:
        """Assemble a complete, secret-scrubbed handoff bundle for external AI IDE continuation."""
        ws, state, state_path = self.load_latest_state(workspace_root)
        handle = self.workspace_memory.for_workspace(ws)
        sess = self.workspace_memory.load_session(ws)
        cockpit_live = self._probe_remote_cockpit_status()

        wiki_repo = WikiRepository(self._build_wiki_dirs(ws))
        rag_store = (
            JsonlRAGStore(handle.rag_jsonl_path) if handle.rag_jsonl_path.is_file() else None
        )

        result: dict[str, Any] = {
            "workspace_root": str(ws),
            "workspace_key": handle.workspace_key,
            "cockpit_online": cockpit_live is not None,
            "cockpit_running": bool(cockpit_live.get("running")) if cockpit_live else False,
            "state_path": str(state_path) if state_path else None,
            "memory_brief": scrub_secrets(
                self.workspace_memory.build_memory_brief(ws), scrub_generic_kv=False
            ),
            "wiki_index": wiki_repo.list_index(max_entries=40),
            "recent_runs": [r.model_dump() for r in sess.run_records[-5:]],
        }

        if state is None:
            result["has_state"] = False
            result["message"] = (
                "No persisted ProjectState found for this workspace yet. "
                "You can still query Wiki/RAG/RepoMap or run deterministic verification gates."
            )
            return result

        order = state.execution_order or list(state.nodes.keys())
        completed_ids = [
            nid for nid in order if nid in state.nodes and state.nodes[nid].status == "completed"
        ]
        pending_ids = [
            nid for nid in order if nid in state.nodes and state.nodes[nid].status == "pending"
        ]
        actionable_ids = [
            nid
            for nid in order
            if nid in state.nodes
            and state.nodes[nid].status in ("failed", "blocked", "in_progress")
        ]

        modified_files: list[str] = []
        for nid in completed_ids:
            n = state.nodes[nid]
            modified_files.extend(n.target_files)
            modified_files.extend(n.test_files)

        result["has_state"] = True
        result["state_summary"] = {
            "run_id": state.run_id,
            "goal": scrub_secrets(state.goal, scrub_generic_kv=False),
            "status": state.status,
            "plan_summary": scrub_secrets(state.plan_summary, scrub_generic_kv=False),
            "baseline_commit_sha": state.baseline_commit_sha,
            "last_good_commit_sha": state.last_good_commit_sha,
            "completed_nodes": completed_ids,
            "actionable_nodes": actionable_ids,
            "pending_nodes": pending_ids,
            "completed_modified_files": sorted(set(modified_files)),
            "escalation_summary": state.escalation_summary,
            "pending_amendments": [a.model_dump() for a in state.pending_amendments()],
            "pending_dependencies": [d.model_dump() for d in state.pending_dependency_requests()],
        }

        focus = self._select_focus_node(state, node_id)
        if focus is not None:
            packer = ContextPacker(
                ws,
                wiki_dirs=self._build_wiki_dirs(ws),
                rag_store=rag_store,
            )
            err_q = focus.last_failure.summary if focus.last_failure is not None else None
            packet = packer.pack_for_node(
                role="coder",
                node=focus,
                error_query=err_q,
                include_repo_map=True,
                budget_chars=12_000,
            )
            failure_info: dict[str, Any] | None = None
            if focus.last_failure is not None:
                failure_info = {
                    "round_num": focus.last_failure.round_num,
                    "source": focus.last_failure.source,
                    "category": focus.last_failure.category,
                    "fingerprint_id": focus.last_failure.fingerprint_id,
                    "summary": scrub_secrets(focus.last_failure.summary),
                    "raw_excerpt": scrub_secrets(focus.last_failure.raw_excerpt[:4000]),
                    "log_path": focus.last_failure.log_path,
                }
            result["focus_node"] = {
                "id": focus.id,
                "title": focus.title,
                "status": focus.status,
                "description": scrub_secrets(focus.description, scrub_generic_kv=False),
                "depends_on": focus.depends_on,
                "target_files": focus.target_files,
                "test_files": focus.test_files,
                "must_reuse": focus.must_reuse,
                "interface_contracts": [c.model_dump() for c in focus.interface_contracts],
                "acceptance_criteria": focus.acceptance_criteria,
                "execution_notes": focus.execution_notes,
                "retained_worktree": focus.verification_evidence.get("retained_worktree"),
                "verified_passed": bool(focus.verification_evidence.get("verified_passed")),
                "last_coder_summary": scrub_secrets(
                    focus.last_coder_summary, scrub_generic_kv=False
                ),
                "last_tester_summary": scrub_secrets(
                    focus.last_tester_summary, scrub_generic_kv=False
                ),
                "last_failure": failure_info,
                "context_slices": [s.model_dump() for s in packet.slices],
            }

        return result

    def query_knowledge(
        self,
        workspace_root: str | Path | None = None,
        *,
        query: str = "",
        wiki_ref: str | None = None,
        include_repo_map: bool = False,
        seed_files: list[str] | None = None,
        role: str = "coder",
        top_k: int = 5,
        repo_map_budget_chars: int = 8_000,
    ) -> dict[str, Any]:
        """Query Wiki sections, Pitfall RAG lessons, and AST Repo Map for a target workspace."""
        ws = self.resolve_workspace(workspace_root)
        handle = self.workspace_memory.for_workspace(ws)
        wiki_repo = WikiRepository(self._build_wiki_dirs(ws))

        out: dict[str, Any] = {
            "workspace_root": str(ws),
            "wiki_index": wiki_repo.list_index(max_entries=60),
        }

        if wiki_ref and wiki_ref.strip():
            sec = wiki_repo.resolve(wiki_ref.strip())
            if sec is not None:
                out["wiki_section"] = {
                    "file_name": sec.file_name,
                    "heading": sec.heading,
                    "slug": sec.slug,
                    "content": scrub_secrets(sec.content, scrub_generic_kv=False),
                }
            else:
                out["wiki_section"] = None
                out["wiki_error"] = f"Wiki reference '{wiki_ref}' not found."

        rag_hits: list[dict[str, Any]] = []
        if handle.rag_jsonl_path.is_file():
            store = JsonlRAGStore(handle.rag_jsonl_path)
            entries = (
                store.search(query.strip(), top_k=max(1, min(20, top_k)))
                if query.strip()
                else store.all_entries()[-max(1, min(20, top_k)) :]
            )
            for e in entries:
                rag_hits.append(
                    {
                        "id": e.id,
                        "title": scrub_secrets(e.title, scrub_generic_kv=False),
                        "content": scrub_secrets(e.content, scrub_generic_kv=False),
                        "tags": e.tags,
                        "source": e.source,
                    }
                )
        out["pitfalls"] = rag_hits

        if include_repo_map and ws.is_dir():
            rmap = RepoMapBuilder(ws).build_for_role(
                role if role in ("architect", "critic", "coder", "tester") else "coder",
                seed_files=seed_files,
                max_hops=2,
                budget_chars=max(500, min(32_000, repo_map_budget_chars)),
            )
            out["repo_map"] = {
                "backend": rmap.backend,
                "role": rmap.role,
                "included_files": rmap.included_files,
                "content": scrub_secrets(rmap.content, scrub_generic_kv=False),
            }

        return out

    def _check_stopped_run(self, ws: Path, state: ProjectState, path: Path) -> str:
        """Recheck session identity as well as the file, which can outlive an active run."""
        if self.live_runtime is None:
            try:
                remote = self._probe_remote_cockpit_status(strict=True)
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc
            if (
                remote
                and remote.get("running")
                and (
                    not remote.get("workspace_root")
                    or Path(remote["workspace_root"]).resolve() == ws
                )
            ):
                raise ValueError("Wait for the active Cockpit run to stop before verification.")
        root = (self.app_config.paths.workspace_root / "runs").resolve()
        resolved = path.resolve()
        session = self.workspace_memory.load_session(ws).ensure_normalized()
        if (
            resolved.parent.parent != root
            or resolved.parent.name != state.run_id
            or resolved.name != "state.json"
            or session.last_run_id != state.run_id
            or not session.last_state_path
            or Path(session.last_state_path).resolve() != resolved
            or session.last_status == "running"
            or not resolved.is_file()
            or ProjectState.load(path) != state
        ):
            raise ValueError("The selected run changed or is still active. Refresh the handoff.")
        return session.session_id

    def _certify_node(
        self,
        ws: Path,
        state: ProjectState,
        path: Path,
        node_id: str | None,
        gate: IntegrationGate,
    ) -> IntegrationGateReport:
        node = verification_target(state, node_id, ws)
        runtime = self.live_runtime or self._standalone_runtime
        with runtime.guard_external_verification(ws) if runtime is not None else nullcontext():
            session_id = self._check_stopped_run(ws, state, path)
        head = clean_head(ws, state, node)
        gate.baseline_sha = state.last_good_commit_sha or state.baseline_commit_sha
        gate.approved_test_files = approved_verification_files(state, node, ws)
        gate.config.required_test_files = required_tests(node)
        report = gate.verify()
        if not report.passed:
            return report
        if (
            not report.passed_test_count
            or report.failed_test_count
            or not report.input_digest
            or report.input_digest != report.output_digest
            or head != report.git_commit_sha
            or clean_head(ws, state, node, digest=report.output_digest) != head
        ):
            raise ValueError("Verification requires passing tests on one unchanged Git commit.")

        # Keep test execution and subprocess calls outside the runtime lock.
        with runtime.guard_external_verification(ws) if runtime is not None else nullcontext():
            if self._check_stopped_run(ws, state, path) != session_id:
                raise ValueError("The selected session changed during verification.")
            advance(node, ExternallyVerified())
            node.last_failure = None
            node.commit_sha = head
            node.external_test_digests = {}
            node.verification_evidence = report.model_dump()
            node.verification_evidence.update(
                verified_passed=True,
                verified_via="mcp_external_handoff",
                verified_commit_sha=head,
            )
            state.record_checkpoint(git_commit_sha=head, label=f"node:{node.id}", node_id=node.id)
            state.current_node_id = None
            if all(n.status == "completed" for n in state.nodes.values()):
                state.status = "completed"
                state.escalation_summary = None
            state.save(path)
            completed = state.completed_node_ids()
            events = path.with_name("events.jsonl")
            self.workspace_memory.record_run_outcome(
                ws,
                run_id=state.run_id,
                goal=state.goal,
                status=state.status,
                plan_summary=state.plan_summary,
                completed_nodes=completed,
                modified_files=[
                    p
                    for nid in completed
                    for p in [*state.nodes[nid].target_files, *state.nodes[nid].test_files]
                ],
                commit_sha=head,
                cost_usd=float(state.cost_summary.get("total_cost_usd") or 0.0),
                state_path=path,
                events_path=events if events.is_file() else None,
                session_id=session_id,
            )
        return report

    def run_verification_gate(
        self,
        workspace_root: str | Path | None = None,
        *,
        run_id: str | None = None,
        node_id: str | None = None,
        mark_verified: bool = False,
        scoped_test_files: list[str] | None = None,
        require_tests: bool = True,
    ) -> dict[str, Any]:
        """Execute deterministic IntegrationGate on `workspace_root` and optionally record pass."""
        ws, state, state_path = self.load_latest_state(workspace_root)
        if not ws.is_dir():
            raise ValueError(f"Workspace directory does not exist: {ws}")
        if self.live_runtime is not None:
            self.live_runtime.inspect_workspace(str(ws))

        venv_candidate = ws / ".venv"
        gate = IntegrationGate(
            ws,
            config=IntegrationGateConfig(require_tests=mark_verified or require_tests),
            log_dir=self.app_config.paths.log_dir,
            venv_path=venv_candidate if venv_candidate.is_dir() else None,
            baseline_sha=state.baseline_commit_sha if state else None,
        )
        if state is not None and not mark_verified:
            for n in state.nodes.values():
                gate.approved_test_files.update(required_tests(n))

        try:
            if run_id is not None and (not state or state.run_id != run_id):
                raise ValueError("The verification request refers to a different run.")
            if mark_verified:
                if not state or not state_path:
                    raise ValueError("Select an interrupted run before marking a node verified.")
                report = self._certify_node(ws, state, state_path, node_id, gate)
            else:
                if node_id:
                    node = state.nodes.get(node_id) if state else None
                    if node is None:
                        raise ValueError("Unknown verification node.")
                    if node.verification_evidence.get("retained_worktree"):
                        raise ValueError(
                            "Run diagnostics in the retained worktree, not the main checkout."
                        )
                    scoped_test_files = scoped_test_files or node.test_files
                report = gate.verify(scoped_test_files=scoped_test_files)
        except ValueError as exc:
            report = IntegrationGateReport(
                passed=False,
                combined_failure_output=str(exc),
                checks=[GateCheckResult(name="verification_target", passed=False, error=str(exc))],
            )

        return {
            "workspace_root": str(ws),
            "passed": report.passed,
            "evidence_id": report.evidence_id,
            "failure_origin": report.failure_origin,
            "passed_test_count": report.passed_test_count,
            "failed_test_count": report.failed_test_count,
            "git_commit_sha": report.git_commit_sha,
            "state_updated": mark_verified and report.passed,
            "combined_failure_output": scrub_secrets(report.combined_failure_output[:6000]),
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "exit_code": c.exit_code,
                    "command": c.command,
                    "error": scrub_secrets(c.error) if c.error else None,
                    "output": scrub_secrets(c.output[:3000]),
                    "log_path": c.log_path,
                }
                for c in report.checks
            ],
        }

    def control_pipeline(
        self,
        action: Literal["status", "start", "retry_node", "pause", "resume", "inject_hint", "abort"],
        *,
        workspace_root: str | Path | None = None,
        run_id: str | None = None,
        goal: str = "",
        node_id: str = "",
        retry_mode: Literal["repair", "verify"] = "verify",
        hint: str = "",
        force_workspace: bool = False,
    ) -> dict[str, Any]:
        """Inspect or steer a pipeline run, syncing with live Cockpit when reachable."""
        ws, disk_state, state_path = self.load_latest_state(workspace_root)
        local = self._standalone_runtime
        local_status = local.cockpit_status() if local else None
        local_active = bool(local_status and local_status.get("running"))
        runtime = self.live_runtime or (local if local_active else None)

        if action == "status":
            live = (
                local_status
                if local_active
                else self._probe_remote_cockpit_status() or local_status
            )
            return {
                "workspace_root": str(ws),
                "cockpit_online": live is not None,
                "live_cockpit": live,
                "disk_state": (
                    {
                        "run_id": disk_state.run_id,
                        "status": disk_state.status,
                        "goal": disk_state.goal,
                        "current_node_id": disk_state.current_node_id,
                        "completed_nodes": disk_state.completed_node_ids(),
                        "state_path": str(state_path) if state_path else None,
                    }
                    if disk_state is not None
                    else None
                ),
            }

        if action in ("pause", "resume", "inject_hint", "abort"):
            target = run_id
            if not target and self._delegated_run and self._delegated_run[0] == ws:
                target = self._delegated_run[1]
            target = target or self.workspace_memory.load_session(ws).last_run_id
            if not target:
                status = (
                    runtime.cockpit_status() if runtime else self._probe_remote_cockpit_status()
                )
                if (
                    not status
                    or not status.get("running")
                    or not status.get("active_run_id")
                    or not status.get("workspace_root")
                    or Path(status["workspace_root"]).resolve() != ws
                ):
                    raise ValueError("No active run in the selected workspace to steer.")
                target = str(status["active_run_id"])
            if runtime is not None:
                return runtime.apply_steering(action, hint, workspace_root=str(ws), run_id=target)
            remote = self._post_remote_cockpit(
                "/api/steering",
                {"action": action, "hint": hint, "workspace_root": str(ws), "run_id": target},
            )
            if remote is not None:
                return {"delegated_to_cockpit": True, **remote}
            return {
                "ok": False,
                "error": (
                    "No active in-process run or authenticated Cockpit session to steer. "
                    "Set AGENT_COCKPIT_TOKEN if steering an external Cockpit server."
                ),
            }

        if local_active:
            raise RuntimeError(
                "Local pipeline already in progress. Stop it before starting or retrying."
            )

        if action == "start":
            if not goal.strip():
                raise ValueError("`goal` is required when action='start'.")
            if self.live_runtime is not None:
                return self.live_runtime.start_run(
                    goal=goal.strip(),
                    workspace_root=str(ws),
                    force_workspace=force_workspace,
                )
            remote = self._post_remote_cockpit(
                "/api/runs/start",
                {
                    "goal": goal.strip(),
                    "workspace_root": str(ws),
                    "force_workspace": force_workspace,
                },
            )
            if remote is not None:
                return self._remember_delegation(ws, remote)
            self._delegated_run = None
            rt = self._ensure_local_runtime()
            return rt.start_run(
                goal=goal.strip(),
                workspace_root=str(ws),
                force_workspace=force_workspace,
            )

        if action == "retry_node":
            if not node_id.strip():
                raise ValueError("`node_id` is required when action='retry_node'.")
            if disk_state is None:
                raise ValueError(f"No persisted run found for workspace '{ws}'.")
            if run_id is not None and run_id != disk_state.run_id:
                raise ValueError("Retry target does not match the selected run.")
            if node_id.strip() not in disk_state.nodes:
                raise ValueError("Unknown retry node.")
            run_id = disk_state.run_id
            if self.live_runtime is not None:
                return self.live_runtime.retry_node(
                    run_id=run_id, node_id=node_id.strip(), mode=retry_mode
                )
            remote = self._post_remote_cockpit(
                "/api/runs/retry-node",
                {"run_id": run_id, "node_id": node_id.strip(), "mode": retry_mode},
            )
            if remote is not None:
                return self._remember_delegation(ws, remote)
            self._delegated_run = None
            if retry_mode == "verify":
                return self.run_verification_gate(
                    ws, run_id=run_id, node_id=node_id.strip(), mark_verified=True
                )
            rt = self._ensure_local_runtime()
            return rt.retry_node(run_id=run_id, node_id=node_id.strip(), mode=retry_mode)

        raise ValueError(f"Unsupported pipeline action: '{action}'.")
