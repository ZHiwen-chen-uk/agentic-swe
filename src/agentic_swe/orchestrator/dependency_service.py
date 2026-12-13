"""Dependency policy: the project's declarations are pre-approved, everything else asks the user.

Same shape as a coding agent's permission layer: a worker *proposes* a package, policy
*decides* — packages the target project already declares install automatically (like an
allow rule), anything else becomes a ``DependencyRequest`` that waits for the user (like a
permission prompt). Model output never chooses what gets installed without a human.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.state import ApprovalDecision, DependencyRequest, ProjectState, TaskNode
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateConfig
from agentic_swe.tools.bootstrapper import EnvironmentBootstrapper
from agentic_swe.tools.dev_dependencies import (
    GATE_TOOLS,
    add_runtime_dependency,
    declared_dev_requirements,
    declared_runtime_requirements,
    is_safe_package_name,
    missing_distributions,
    normalize_name,
    package_for,
    tools_mentioned,
)

DependencyApprovalCallback = Callable[[DependencyRequest, ProjectState], ApprovalDecision]


class DependencyService:
    def __init__(
        self,
        workspace_root: Path,
        *,
        gate_config: IntegrationGateConfig,
        venv_path: Path | None,
        auto_install_declared: bool,
        approval_callback: DependencyApprovalCallback | None,
    ) -> None:
        self.workspace_root = workspace_root
        self._gate = IntegrationGate(workspace_root, config=gate_config, venv_path=venv_path)
        self.auto_install_declared = auto_install_declared
        self.approval_callback = approval_callback

    # --- environment -------------------------------------------------------------------

    def _venv(self) -> Path | None:
        return self._gate._effective_venv_path()

    def _install(
        self, specs: list[str], *, event_bus: EventBus, node_id: str | None, why: str
    ) -> tuple[bool, str]:
        venv = self._venv()
        if venv is None:
            msg = "目标项目没有虚拟环境（.venv/venv），SWE 不会在系统 Python 中安装依赖。"
            event_bus.emit(
                "ENVIRONMENT_REPAIR_FAILED",
                node_id=node_id,
                summary=msg,
                data={"specs": specs, "reason": why},
            )
            return False, msg
        result = EnvironmentBootstrapper(self.workspace_root, venv_dir=venv).install_packages(specs)
        if result.ok:
            event_bus.emit(
                "ENVIRONMENT_REPAIRED",
                node_id=node_id,
                summary=f"已安装 {', '.join(specs)}（{why}）。",
                data={"specs": specs, "reason": why, "venv": str(venv)},
            )
            return True, result.output
        event_bus.emit(
            "ENVIRONMENT_REPAIR_FAILED",
            node_id=node_id,
            summary=f"安装 {', '.join(specs)} 失败：{(result.error or '')[:200]}",
            data={"specs": specs, "reason": why, "error": result.error},
        )
        return False, result.error or result.output

    def install_declared_tools(
        self, texts: Iterable[str], *, event_bus: EventBus, node_id: str | None = None
    ) -> list[str]:
        """Install missing tools the project declares that the gate or the criteria rely on."""
        if not self.auto_install_declared:
            return []
        venv = self._venv()
        declared = declared_dev_requirements(self.workspace_root)
        if venv is None or not declared:
            return []
        wanted = {name for name in GATE_TOOLS if name in declared}
        wanted |= tools_mentioned(texts, declared)
        missing = missing_distributions(
            self._gate._resolve_target_python(), wanted, cwd=self.workspace_root
        )
        if not missing:
            return []
        specs = [declared[name] for name in missing]
        ok, _ = self._install(
            specs, event_bus=event_bus, node_id=node_id, why="项目已声明的开发依赖，验收或门禁需要"
        )
        return missing if ok else []

    # --- requests ----------------------------------------------------------------------

    def declared_requirement(self, package: str) -> str | None:
        name = normalize_name(package)
        return declared_runtime_requirements(self.workspace_root).get(
            name
        ) or declared_dev_requirements(self.workspace_root).get(name)

    def request(
        self,
        state: ProjectState,
        node: TaskNode,
        *,
        package: str,
        reason: str,
        purpose: Literal["tool", "runtime"],
        requested_by: Literal["coder", "tester"],
        event_bus: EventBus,
    ) -> DependencyRequest:
        """Resolve one package need; the returned request is pending only if a human must act."""
        package = package_for(package.strip())
        req = DependencyRequest(
            node_id=node.id,
            requested_by=requested_by,
            package=package,
            reason=reason[:1500],
            purpose=purpose,
        )
        state.dependency_requests.append(req)
        if not is_safe_package_name(package):
            req.status, req.decided_by = "rejected", "scope_guard"
            req.decision_note = "Only a bare PyPI project name can be installed."
            return req
        declared = self.declared_requirement(package)
        if declared is not None and self.auto_install_declared:
            req.declared_in_project, req.decided_by = True, "project_declaration"
            ok, log = self._install(
                [declared], event_bus=event_bus, node_id=node.id, why="项目已声明，自动安装"
            )
            req.status, req.install_log = ("installed" if ok else "failed"), log[-2000:]
            return req
        event_bus.emit(
            "DEPENDENCY_REQUESTED",
            node_id=node.id,
            role=requested_by,
            summary=f"申请安装未声明的依赖「{package}」：{reason[:160]}",
            data=req.model_dump(),
        )
        decision = (
            self.approval_callback(req, state)
            if self.approval_callback
            else ApprovalDecision(decision="pending", note="Awaiting user approval.")
        )
        if decision.decision != "pending":
            self.apply_decision(req, decision, event_bus=event_bus)
        return req

    def apply_decision(
        self, req: DependencyRequest, decision: ApprovalDecision, *, event_bus: EventBus
    ) -> None:
        req.decision_note, req.decided_by = decision.note, decision.decided_by
        if decision.decision != "approved":
            req.status = "rejected"
        else:
            req.status = "approved"
            ok, log = self._install(
                [req.package], event_bus=event_bus, node_id=req.node_id, why="用户已批准"
            )
            req.install_log = log[-2000:]
            req.status = "installed" if ok else "failed"
            if ok and req.purpose == "runtime":
                added = add_runtime_dependency(self.workspace_root, req.package)
                req.declared_in_project = added
                if not added:
                    req.decision_note = (
                        req.decision_note + " · 已安装，但未能自动写入 "
                        "pyproject.toml 的 [project].dependencies，请手动添加。"
                    ).strip(" ·")
        event_bus.emit(
            "DEPENDENCY_RESOLVED",
            node_id=req.node_id,
            role=req.requested_by,
            summary=f"依赖「{req.package}」：{req.status}。{req.decision_note}",
            data=req.model_dump(),
        )


def dependency_notes(state: ProjectState, node_id: str) -> str:
    """Prompt lines telling workers what happened to their dependency requests."""
    lines: list[str] = []
    for req in state.dependency_requests:
        if req.node_id != node_id or req.status == "pending":
            continue
        if req.status == "installed":
            lines.append(
                f"- Dependency `{req.package}` is installed"
                + (" and declared in pyproject" if req.declared_in_project else "")
                + "; you may use it."
            )
        elif req.status == "rejected":
            lines.append(
                f"- Dependency `{req.package}` was REJECTED ({req.decision_note}); "
                "implement without it."
            )
        elif req.status == "failed":
            lines.append(f"- Installing `{req.package}` failed; do not rely on it.")
    return "\n".join(lines) + ("\n" if lines else "")
