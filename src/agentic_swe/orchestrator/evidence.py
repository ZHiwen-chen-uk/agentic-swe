"""Plan-time check: every acceptance criterion must be provable by the deterministic gate.

A criterion that names a verification tool the gate will not run in this workspace (e.g.
"pyright must pass" when pyright is not installed or not configured) can never be met:
workers cannot produce the evidence, the final review rejects forever, and the run burns
budget. Catching it while the plan is still a draft costs nothing.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from agentic_swe.orchestrator.gates import KNOWN_VERIFICATION_TOOLS, mentions_tool


class _HasCriteria(Protocol):
    id: str
    acceptance_criteria: list[str]


def criteria_tools(criteria: Iterable[str]) -> set[str]:
    """Verification tools named anywhere in the given criteria."""
    return {t for c in criteria for t in KNOWN_VERIFICATION_TOOLS if mentions_tool(c, t)}


def unverifiable_criteria(nodes: Iterable[_HasCriteria], available_tools: set[str]) -> list[str]:
    """One actionable error per criterion that requires a tool the gate will not run."""
    available = ", ".join(sorted(available_tools)) or "（无）"
    errors: list[str] = []
    for node in nodes:
        for criterion in node.acceptance_criteria:
            missing = sorted(t for t in criteria_tools([criterion]) if t not in available_tools)
            if not missing:
                continue
            errors.append(
                f"节点「{node.id}」的验收条件要求运行 {', '.join(f'`{t}`' for t in missing)}，"
                f"但本项目的确定性门禁不会运行它，任何角色都无法提供该证据：「{criterion}」。"
                f"门禁可提供证据的工具：{available}。请把该条件改写为测试可以断言的行为，"
                "或只引用上述工具。"
            )
    return errors
