"""CockpitRuntime: live bridge between Dashboard UI, ParallelDAGPipeline, Steering, and Wiki."""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingService
from agentic_swe.core.cost_tracker import CostTracker
from agentic_swe.core.event_bus import EventBus, PipelineEvent
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import ApprovalDecision, ProjectState
from agentic_swe.core.steering import SteeringController
from agentic_swe.knowledge.context_packer import ContextPacker, JsonlRAGStore
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.knowledge.wiki_manager import WikiManager, compute_dependencies_hash
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import PipelineResult

logger = logging.getLogger(__name__)

RouterFactory = Callable[[AppConfig, CostTracker], LLMRouter]


class CockpitRuntime:
    """Thread-safe runtime orchestrating live runs, SSE fanout, steering, billing, and Wiki."""

    def __init__(
        self,
        *,
        app_config: AppConfig,
        billing_service: BillingService,
        wiki_manager: WikiManager | None = None,
        router_factory: RouterFactory | None = None,
    ) -> None:
        self.app_config = app_config
        self.billing_service = billing_service
        self.wiki_manager = wiki_manager or WikiManager(
            project_wiki_dir=app_config.paths.workspace_root / "project_wiki",
            global_wiki_dir=app_config.paths.global_wiki_dir,
        )
        self._router_factory = router_factory or (
            lambda cfg, tracker: LLMRouter(registry=cfg.registry, cost_tracker=tracker)
        )

        self.steering = SteeringController(block_on_pause=True)
        self._lock = threading.Lock()
        self._running = False
        self._active_run_id: str | None = None
        self._active_workspace: str = str(app_config.paths.project_root)
        self._active_state_path: Path | None = None
        self._active_events_path: Path | None = None
        self._last_result: PipelineResult | None = None
        self._last_error: str | None = None
        self._run_thread: threading.Thread | None = None

        self._recent_events: list[PipelineEvent] = []
        self._sse_queues: list[queue.Queue[PipelineEvent]] = []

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

    def _on_event(self, ev: PipelineEvent) -> None:
        with self._lock:
            self._recent_events.append(ev)
            if len(self._recent_events) > 400:
                self._recent_events = self._recent_events[-300:]
            subscribers = list(self._sse_queues)

        for q in subscribers:
            try:
                q.put_nowait(ev)
            except queue.Full:
                continue

    # === Live Pipeline Execution ===

    def start_run(
        self,
        *,
        goal: str,
        workspace_root: str,
        enable_parallel: bool = True,
        enable_critic: bool = True,
        require_approval: bool = False,
        enable_librarian: bool = False,
        budget_usd: float | None = None,
    ) -> dict[str, Any]:
        ws_path = Path(workspace_root).expanduser().resolve()
        if not ws_path.is_dir():
            raise ValueError(f"Workspace directory does not exist: '{ws_path}'")
        cleaned_goal = goal.strip()
        if not cleaned_goal:
            raise ValueError("Goal cannot be empty.")

        with self._lock:
            if self._running:
                raise RuntimeError(
                    f"Pipeline run '{self._active_run_id}' is already in progress. "
                    "Abort or wait for it to finish before starting a new run."
                )
            run_id = f"run_{uuid.uuid4().hex[:10]}"
            run_dir = (self.app_config.paths.workspace_root / "runs" / run_id).resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            self._running = True
            self._active_run_id = run_id
            self._active_workspace = str(ws_path)
            self._active_state_path = run_dir / "state.json"
            self._active_events_path = run_dir / "events.jsonl"
            self._last_result = None
            self._last_error = None
            self._recent_events.clear()
            self.steering.reset()

        if run_dir not in self.billing_service.scan_roots:
            self.billing_service.scan_roots.append(run_dir)

        effective_budget = (
            budget_usd if budget_usd is not None else self.app_config.safety.default_budget_usd
        )
        events_path = run_dir / "events.jsonl"
        event_bus = EventBus(run_id=run_id, events_path=events_path)
        event_bus.subscribe(self._on_event)

        tracker = CostTracker(run_id=run_id, budget_usd=effective_budget)
        router = self._router_factory(self.app_config, tracker)

        rag_path = self.app_config.paths.rag_dir / "pitfalls.jsonl"
        wiki_dirs = [
            ws_path / "wiki",
            ws_path / "docs",
            self.wiki_manager.project_wiki_dir,
            self.wiki_manager.global_wiki_dir,
        ]
        packer = ContextPacker(
            ws_path,
            wiki_dirs=wiki_dirs,
            rag_store=JsonlRAGStore(rag_path),
        )
        cfg = ParallelPipelineConfig(
            max_fix_rounds=self.app_config.orchestrator.max_fix_rounds,
            max_replans=self.app_config.orchestrator.max_replans,
            require_plan_approval=require_approval,
            enable_critic_review=enable_critic,
            enable_critic_arbitration=enable_critic,
            enable_parallel_worktrees=enable_parallel,
            enable_librarian=enable_librarian,
            shell_timeout_sec=self.app_config.safety.shell_timeout_sec,
        )

        pipeline = ParallelDAGPipeline(
            workspace_root=ws_path,
            router=router,
            config=cfg,
            context_packer=packer,
            wiki_manager=self.wiki_manager,
            rag_jsonl_path=rag_path,
            run_dir=run_dir,
            event_bus=event_bus,
            approval_callback=lambda st: self.steering.wait_for_plan_approval(st, timeout_sec=3600),
            amendment_callback=lambda req, st: self.steering.wait_for_amendment_approval(
                req, st, timeout_sec=3600
            ),
            steering_callback=self.steering.as_callback(event_bus=event_bus),
        )

        def _worker() -> None:
            try:
                result = pipeline.run(cleaned_goal, run_id=run_id)
                with self._lock:
                    self._last_result = result
            except Exception as exc:
                logger.exception("Background pipeline run '%s' failed.", run_id)
                with self._lock:
                    self._last_error = str(exc)
                event_bus.emit("PIPELINE_ESCALATED", summary=f"Unhandled error: {exc}")
            finally:
                with self._lock:
                    self._running = False

        t = threading.Thread(target=_worker, daemon=True, name=f"pipeline-{run_id}")
        with self._lock:
            self._run_thread = t
        t.start()

        return {
            "ok": True,
            "run_id": run_id,
            "workspace_root": str(ws_path),
            "run_dir": str(run_dir),
        }

    # === Status, Events & Knowledge Snapshots ===

    def cockpit_status(self) -> dict[str, Any]:
        with self._lock:
            running = self._running
            run_id = self._active_run_id
            ws = self._active_workspace
            state_path = self._active_state_path
            last_err = self._last_error
            last_res = self._last_result

        state_dict: dict[str, Any] | None = None
        if state_path is not None and state_path.is_file():
            try:
                state_dict = ProjectState.load(state_path).model_dump()
            except (OSError, ValueError):
                logger.debug("Transient read error loading %s", state_path)
                state_dict = last_res.state.model_dump() if last_res is not None else None
        elif last_res is not None:
            state_dict = last_res.state.model_dump()

        return {
            "running": running,
            "active_run_id": run_id,
            "workspace_root": ws,
            "last_error": last_err,
            "steering": self.steering.status_snapshot(),
            "state": state_dict,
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
            RepoMapBuilder(target_ws).build_for_role("architect")
            if target_ws.is_dir()
            else None
        )
        deps_hash = compute_dependencies_hash(target_ws) if target_ws.is_dir() else ""

        current_sha: str | None = None
        status = self.cockpit_status()
        if status.get("state"):
            current_sha = status["state"].get("last_good_commit_sha")

        wiki_snap = self.wiki_manager.snapshot(
            current_commit_sha=current_sha,
            current_deps_hash=deps_hash,
        )
        return {
            "workspace_root": str(target_ws),
            "repo_map": repo_map.model_dump() if repo_map is not None else None,
            "wiki": wiki_snap.model_dump(),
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
        elif act == "abort":
            self.steering.abort(hint or "Aborted from Cockpit UI.")
        else:
            raise ValueError(f"Unsupported steering action: '{action}'")
        return {"ok": True, "steering": self.steering.status_snapshot()}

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
