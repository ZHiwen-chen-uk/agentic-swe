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
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Literal

from agentic_swe.config import (
    AppConfig,
)
from agentic_swe.core.billing import BillingService
from agentic_swe.core.cli_workers import CLISubscriptionManager
from agentic_swe.core.cost_tracker import BudgetWarningContext, CostRecord, CostTracker
from agentic_swe.core.event_bus import EventBus, PipelineEvent
from agentic_swe.core.global_settings import GlobalSettingsStore
from agentic_swe.core.hud_ledger import AgentHudService, HudSnapshot
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.model_health import ModelHealthRegistry
from agentic_swe.core.state import ApprovalDecision, ProjectState, TopologyMode
from agentic_swe.core.steering import BudgetDecision, SteeringController
from agentic_swe.dashboard.mcp_mixin import MCPControlMixin
from agentic_swe.dashboard.roster_mixin import RosterMixin
from agentic_swe.dashboard.workspace_mixin import WorkspaceSessionsMixin
from agentic_swe.knowledge.context_packer import ContextPacker, JsonlRAGStore
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.knowledge.wiki_manager import WikiManager, compute_dependencies_hash
from agentic_swe.knowledge.workspace_memory import (
    WorkspaceConfirmationRequiredError,
    WorkspaceMemoryStore,
    inspect_workspace_directory,
)
from agentic_swe.mcp.bridge import MCPToolBridge
from agentic_swe.mcp.manager import MCPIntegrationManager
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.lifecycle import Crashed, advance
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import PipelineResult
from agentic_swe.tools.scrubber import resolve_console_python, win_subprocess_kwargs

logger = logging.getLogger(__name__)

RouterFactory = Callable[[AppConfig, CostTracker], LLMRouter]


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
    if sys.platform != "win32":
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


class CockpitRuntime(RosterMixin, WorkspaceSessionsMixin, MCPControlMixin):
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

    # === Workspace Folder Picker & Browser ===

    # === Multi-Session Management per Project ===

    # === AI Workstation Roster & Extensible Plug-In Model Slots ===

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

        with ExitStack() as rollback:
            result = self._launch_run(
                rollback=rollback,
                cleaned_goal=cleaned_goal,
                ws_path=ws_path,
                session_id=session_id,
                topology_mode=topology_mode,
                enable_parallel=enable_parallel,
                enable_critic=enable_critic,
                require_approval=require_approval,
                enable_librarian=enable_librarian,
                read_only_audit=read_only_audit,
                budget_usd=budget_usd,
                _resume_state_path=_resume_state_path,
                _retry_node_id=_retry_node_id,
                _retry_mode=_retry_mode,
            )
            rollback.pop_all()
            return result

    def _launch_run(
        self,
        *,
        rollback: ExitStack,
        cleaned_goal: str,
        ws_path: Path,
        session_id: str | None,
        topology_mode: TopologyMode,
        enable_parallel: bool,
        enable_critic: bool,
        require_approval: bool,
        enable_librarian: bool,
        read_only_audit: bool,
        budget_usd: float | None,
        _resume_state_path: Path | None,
        _retry_node_id: str | None,
        _retry_mode: Literal["repair", "verify"],
    ) -> dict[str, Any]:
        """Reserve the runtime before touching session state. Roll back until Thread.start."""
        prior_records: list[CostRecord] = []
        prior_summary: dict[str, Any] = {}
        effective_budget = (
            float(budget_usd)
            if budget_usd is not None
            else float(self.app_config.safety.default_budget_usd)
        )
        with self._lock:
            if self._running:
                raise RuntimeError(
                    f"Pipeline run '{self._active_run_id}' is already in progress. "
                    "Abort or wait for it to finish before starting a new run."
                )
            ws_sess_data = self.workspace_memory.load_session(ws_path)
            try:
                target_session_id = ws_sess_data.resolve_session(session_id).session_id
            except KeyError as exc:
                raise ValueError("Unknown workspace session.") from exc
            if _resume_state_path is not None:
                resume_state = ProjectState.load(_resume_state_path)
                run_id = resume_state.run_id
                run_dir = _resume_state_path.parent
                # Recover before publishing a running state. A retry never inherits a
                # different task's limit, and never re-emits already billed calls.
                prior_records, last_limit = EventBus.read_cost_history(
                    run_dir / "events.jsonl", run_id
                )
                prior_summary = resume_state.cost_summary
                if last_limit is not None:
                    effective_budget = last_limit
                elif prior_summary.get("budget_usd") is not None:
                    effective_budget = float(prior_summary["budget_usd"])
            else:
                run_id = f"run_{uuid.uuid4().hex[:10]}"
                run_dir = (self.app_config.paths.workspace_root / "runs" / run_id).resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            previous = (
                self._active_run_id,
                self._active_session_id,
                self._active_workspace,
                self._active_state_path,
                self._active_events_path,
                self._active_cost_tracker,
                self._active_event_bus,
                self._last_result,
                self._last_error,
                self._recent_events,
                self._agent_traces,
                self.steering,
                self._run_thread,
                self.app_config.safety.default_budget_usd,
            )

            def restore_runtime() -> None:
                with self._lock:
                    (
                        self._active_run_id,
                        self._active_session_id,
                        self._active_workspace,
                        self._active_state_path,
                        self._active_events_path,
                        self._active_cost_tracker,
                        self._active_event_bus,
                        self._last_result,
                        self._last_error,
                        self._recent_events,
                        self._agent_traces,
                        self.steering,
                        self._run_thread,
                        self.app_config.safety.default_budget_usd,
                    ) = previous
                    self._running = False

            rollback.callback(restore_runtime)
            self._running = True
            self._run_thread = None
            self._active_run_id = run_id
            self._active_session_id = target_session_id
            self._active_workspace = str(ws_path)
            self._active_state_path = run_dir / "state.json"
            self._active_events_path = run_dir / "events.jsonl"
            self._active_cost_tracker = None
            self._active_event_bus = None
            self._last_result = None
            self._last_error = None
            self._recent_events = []
            self._agent_traces = {}
            # A delayed hint, abort or native dialog from a previous run must never
            # reach the next one. Capture this controller in all worker callbacks.
            steering = SteeringController(block_on_pause=True)
            self.steering = steering

        events_path = run_dir / "events.jsonl"
        event_bus = EventBus(run_id=run_id, events_path=events_path)
        event_bus.subscribe(self._on_event)
        if _resume_state_path is None:
            event_bus.emit(
                "BUDGET_SET",
                summary=f"任务预算上限为 ${effective_budget:.2f}。",
                data={"new_budget_usd": effective_budget},
            )

        approval_meta: dict[str, str] = {}

        def _budget_changed(old: float, new: float, approved: bool) -> None:
            # The limit may have changed since the dialog opened. Persist exactly
            # what the tracker applied, in the same order as manual adjustments.
            with self._lock:
                if self._active_cost_tracker is tracker:
                    self.app_config.safety.default_budget_usd = new
            event_bus.emit(
                "BUDGET_INCREASED" if new > old else "BUDGET_SET",
                summary=f"任务预算上限调整为 ${new:.2f}（原 ${old:.2f}）。",
                data={
                    "old_budget_usd": old,
                    "add_usd": max(0.0, round(new - old, 6)),
                    "new_budget_usd": new,
                    **(approval_meta if approved else {}),
                },
            )

        def _handle_budget_warning(ctx: BudgetWarningContext) -> float | None:
            stage_summary = self._describe_current_stage(run_dir / "state.json")
            suggested_add = round(max(1.0, min(5.0, ctx.budget_usd)), 2)
            request_id = f"budget_{uuid.uuid4().hex}"
            req_info = {
                "workspace_root": str(ws_path),
                "run_id": ctx.run_id,
                "request_id": request_id,
                "spent_usd": round(ctx.spent_usd, 6),
                "budget_usd": round(ctx.budget_usd, 4),
                "pct_used": ctx.pct_used,
                "exceeded": ctx.exceeded,
                "calls": ctx.calls,
                "by_role_usd": ctx.by_role_usd,
                "stage_summary": stage_summary,
                "suggested_add_usd": suggested_add,
            }

            # Determine native Windows popup handler (auto-suppressed under pytest unless explicitly injected)
            dialog_fn = self._budget_dialog_fn
            if dialog_fn is None and os.name == "nt" and not os.environ.get("PYTEST_CURRENT_TEST"):
                dialog_fn = prompt_native_budget_dialog

            def _launch_native_dialog() -> None:
                event_bus.emit(
                    "BUDGET_WARNING",
                    summary=(
                        f"即将达到任务花费上限 (${ctx.spent_usd:.4f} / ${ctx.budget_usd:.2f}, "
                        f"{ctx.pct_used:.1f}%)，已暂停等待确认是否追加预算。"
                    ),
                    data=req_info,
                )
                if dialog_fn is None:
                    return

                def _native_prompt_worker() -> None:
                    try:
                        ans = dialog_fn(
                            req_info,
                            should_close_fn=lambda: (
                                not steering.has_pending_budget_request(request_id)
                            ),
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
                        steering.submit_budget_decision(
                            BudgetDecision(
                                approved=bool(approved_flag),
                                add_usd=max(0.0, float(add_amt or 0.0)),
                                note="Decided via Windows popup dialog",
                                decided_by="windows_dialog",
                            ),
                            request_id=request_id,
                        )

                threading.Thread(
                    target=_native_prompt_worker,
                    daemon=True,
                    name=f"budget-dialog-{run_id}",
                ).start()

            decision = steering.wait_for_budget_decision(
                req_info, timeout_sec=3600, on_ready=_launch_native_dialog
            )
            if decision.approved and decision.add_usd > 0:
                approval_meta.update(request_id=request_id, decided_by=decision.decided_by)
                return decision.add_usd
            return None

        tracker = CostTracker(
            run_id=run_id,
            budget_usd=effective_budget,
            budget_warn_ratio=self._budget_warn_ratio,
            budget_approval_callback=_handle_budget_warning,
            prior_records=prior_records,
            prior_summary=prior_summary,
            on_budget_change=_budget_changed,
        )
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
        if mcp_bridge is not None:
            rollback.callback(mcp_bridge.close)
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
            approval_callback=lambda st: steering.wait_for_plan_approval(st, timeout_sec=3600),
            amendment_callback=lambda req, st: steering.wait_for_amendment_approval(
                req, st, timeout_sec=3600
            ),
            dependency_callback=lambda req, st: steering.wait_for_dependency_approval(
                req, st, timeout_sec=3600
            ),
            steering_callback=steering.as_callback(event_bus=event_bus),
            cli_worker_manager=self.cli_workers,
            mcp_bridge=mcp_bridge,
        )

        if _resume_state_path is not None:
            pipeline._prepare_node_retry(
                resume_state.model_copy(deep=True), _retry_node_id or "", _retry_mode
            )

        # A rejected retry must leave the interrupted session available for handoff.
        self.workspace_memory.update_live_pointers(
            ws_path,
            run_id=run_id,
            state_path=run_dir / "state.json",
            events_path=events_path,
            last_error=None,
            agent_traces={},
            session_id=target_session_id,
            last_status="running",
        )
        rollback.callback(self.workspace_memory.save_session, ws_sess_data)
        if session_id and session_id != ws_sess_data.active_session_id:
            self.workspace_memory.select_session(ws_path, session_id)
        if _resume_state_path is None:
            self.workspace_memory.append_chat_bubble(
                ws_path,
                role_label="你 (研发目标)",
                text=cleaned_goal,
                cls="user",
                event_key=f"{run_id}:goal",
                session_id=target_session_id,
            )
        self._record_control_audit(
            "start_run",
            {
                "workspace_root": str(ws_path),
                "session_id": target_session_id,
                "read_only_audit": read_only_audit,
                "budget_usd": budget_usd,
            },
        )
        if run_dir not in self.billing_service.scan_roots:
            self.billing_service.scan_roots.append(run_dir)
            rollback.callback(self.billing_service.scan_roots.remove, run_dir)
        if budget_usd is not None and budget_usd > 0:
            self.app_config.safety.default_budget_usd = effective_budget

        def _run_and_record() -> None:
            final_state: ProjectState | None = None
            try:
                # Only a successfully started worker may change the workspace restored on restart.
                self._remember_workspace(str(ws_path))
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

        def _worker() -> None:
            # Do not let a new run replace the session while its predecessor is saving it.
            try:
                _run_and_record()
            finally:
                try:
                    if mcp_bridge is not None:
                        mcp_bridge.close()
                    self.hud_service.notify_turn_finished()
                finally:
                    with self._lock:
                        self._running = False

        t = threading.Thread(target=_worker, daemon=True, name=f"pipeline-{run_id}")
        with self._lock:
            self._active_cost_tracker = tracker
            self._active_event_bus = event_bus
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
            steering = self.steering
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
        if tracker is not None and tracker.run_id != run_id:
            tracker = None
        saved_cost = (state_dict or {}).get("cost_summary", {})
        spent_usd = (
            round(tracker.total_cost_usd, 6)
            if tracker is not None
            else float(saved_cost.get("total_cost_usd") or 0.0)
        )
        planning_spent_usd = (
            round(tracker.planning_cost_usd, 6)
            if tracker is not None
            else float(saved_cost.get("planning_cost_usd") or 0.0)
        )
        planning_share_pct = (
            round((planning_spent_usd / spent_usd) * 100.0, 1)
            if spent_usd > 0
            else float(saved_cost.get("planning_share_pct") or 0.0)
        )
        active_limit = (
            float(tracker.budget_usd)
            if (tracker is not None and tracker.budget_usd is not None)
            else float(saved_cost.get("budget_usd") or default_budget)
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
            "steering": steering.status_snapshot(),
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

    @contextmanager
    def guard_external_verification(self, workspace: Path) -> Iterator[None]:
        """Serialize the final MCP state update with run startup, never the test run itself."""
        with self._lock:
            if self._running and Path(self._active_workspace) == workspace:
                raise ValueError("Wait for the active workspace run to stop before verification.")
            yield

    def apply_steering(
        self,
        action: str,
        hint: str = "",
        *,
        workspace_root: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Bind an intervention to the exact controller and chat selected under the lock."""
        with self._lock:
            if not self._running or not self._active_run_id:
                raise ValueError("No active run to steer.")
            workspace, session_id = self._active_workspace, self._active_session_id
            if workspace_root is not None and Path(workspace_root).resolve() != Path(workspace):
                raise ValueError("Steering target does not match the active workspace.")
            if run_id is not None and run_id != self._active_run_id:
                raise ValueError("Steering target does not match the active run.")
            steering = self.steering

        # poll() can emit events back into the runtime while holding its own lock.
        act = action.strip().lower()
        if act == "pause":
            steering.pause()
        elif act == "resume":
            steering.resume()
        elif act == "inject_hint":
            if not hint.strip():
                raise ValueError("Hint text cannot be empty for inject_hint.")
            steering.inject_hint(hint)
            self.workspace_memory.append_chat_bubble(
                workspace,
                role_label="你 (热干预 Hint)",
                text=hint.strip(),
                cls="hint",
                session_id=session_id,
            )
        elif act == "abort":
            steering.abort(hint or "Aborted from Cockpit UI.")
        else:
            raise ValueError(f"Unsupported steering action: '{action}'")
        return {"ok": True, "steering": steering.status_snapshot()}

    def reset_workspace_state(self, *, reason: str = "Reset from Cockpit UI.") -> dict[str, Any]:
        """Abort any active run and reset Cockpit UI run/error state cleanly back to idle."""
        with self._lock:
            thread = self._run_thread
            if self._running and thread is None:
                raise RuntimeError("任务正在初始化，请稍后再重置工作台。")
            steering = self.steering
            active_ws = self._active_workspace
            active_sid = self._active_session_id

        if thread is not None and thread.is_alive():
            steering.abort(reason)
            thread.join(timeout=0.5)
            if thread.is_alive():
                return {
                    "ok": True,
                    "aborting": True,
                    "running": True,
                    "message": "已发出强制中止信号，等待当前网络调用返回后将自动原子回滚并复位。",
                    "status": self.cockpit_status(),
                }

        with self._lock:
            if (
                steering is not self.steering
                or active_ws != self._active_workspace
                or active_sid != self._active_session_id
            ):
                raise RuntimeError("工作台已切换，请核对当前项目与任务。")
            self.workspace_memory.clear_active_workbench(active_ws, session_id=active_sid)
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

        return {
            "ok": True,
            "aborting": False,
            "running": False,
            "message": "工作台已重置为空闲状态。",
            "status": self.cockpit_status(),
        }

    def _validate_budget_target_locked(
        self, workspace_root: str | None, run_id: str | None
    ) -> None:
        if (
            not self._running
            or not run_id
            or run_id != self._active_run_id
            or not workspace_root
            or Path(workspace_root).resolve() != Path(self._active_workspace)
        ):
            raise ValueError("Budget request does not match the current workspace and run.")

    def update_budget(
        self,
        *,
        budget_usd: float | None = None,
        add_usd: float | None = None,
        workspace_root: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Set an idle default, or target a specific live run and its pending approval."""
        if (budget_usd is None) == (add_usd is None):
            raise ValueError("Provide exactly one of budget_usd or add_usd.")
        amount = round(float(budget_usd if budget_usd is not None else add_usd or 0), 6)
        if not 0 < amount <= 5000:
            raise ValueError("Invalid budget amount.")
        with self._lock:
            tracker = self._active_cost_tracker if self._running else None
            if self._running and tracker is None:
                raise ValueError("任务正在初始化，请稍后再调整预算。")
            if tracker is None:
                if workspace_root is not None or run_id is not None or request_id is not None:
                    raise ValueError("The selected run is no longer active.")
                old = self.app_config.safety.default_budget_usd
                new = round(old + amount, 6) if add_usd is not None else amount
                self.app_config.safety.default_budget_usd = new
            else:
                self._validate_budget_target_locked(workspace_root, run_id)
                steering = self.steering

        if tracker is not None:
            if request_id is not None or steering.has_pending_budget_request():
                if not request_id or not steering.has_pending_budget_request(request_id):
                    raise ValueError("Budget approval is missing or expired.")
                delta = (
                    amount if add_usd is not None else round(amount - (tracker.budget_usd or 0), 6)
                )
                if delta > 0:
                    return self.submit_budget_approval(
                        approved=True,
                        add_usd=delta,
                        note="Increased from Cockpit budget control",
                        workspace_root=workspace_root or "",
                        run_id=run_id or "",
                        request_id=request_id,
                    )
            new = (
                tracker.increase_budget(amount)
                if add_usd is not None
                else tracker.set_budget(amount)
            )
        return {"ok": True, "budget_usd": new, "status": self.cockpit_status()}

    def submit_budget_approval(
        self,
        *,
        workspace_root: str,
        run_id: str,
        request_id: str,
        approved: bool,
        add_usd: float = 0.0,
        note: str = "",
    ) -> dict[str, Any]:
        if approved and not 0 < round(add_usd, 6) <= 5000:
            raise ValueError("Invalid budget increase.")
        with self._lock:
            self._validate_budget_target_locked(workspace_root, run_id)
            steering = self.steering
        resolved = steering.submit_budget_decision(
            BudgetDecision(
                approved=approved,
                add_usd=round(float(add_usd), 6) if approved else 0.0,
                note=note or ("Approved in Cockpit UI" if approved else "Declined in Cockpit UI"),
                decided_by="human",
            ),
            request_id=request_id,
        )
        if not resolved:
            raise ValueError("Budget approval is expired or already resolved.")
        return {
            "ok": True,
            "resolved": True,
            "steering": steering.status_snapshot(),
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
