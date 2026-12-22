"""Eligibility checks for recording an externally verified, recoverable Git checkpoint."""

from __future__ import annotations

import subprocess
from pathlib import Path

from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.orchestrator.verification import (
    manifest_digest,
    required_tests,
    workspace_manifest,
)
from agentic_swe.tools.schemas import DEFAULT_SKIP_DIRS
from agentic_swe.tools.scrubber import build_safe_shell_env, win_subprocess_kwargs


def verification_target(state: ProjectState, node_id: str | None, workspace: Path) -> TaskNode:
    """Only a stopped, dependency-ready node can be certified outside the pipeline."""
    target = node_id if node_id is not None else state.current_node_id
    node = state.nodes.get(target) if target else None
    if not node or node.id != target or target not in state.execution_order:
        raise ValueError("Select a node from the interrupted run.")
    if node.verification_evidence.get("retained_worktree"):
        raise ValueError(
            "Repair the retained worktree and use Cockpit retry_node with retry_mode='verify' "
            "to verify and integrate it. The main workspace cannot certify this node."
        )
    if state.status not in {"failed", "escalated", "paused", "aborted"}:
        raise ValueError("Only interrupted runs support external verification.")
    if state.current_node_id and state.current_node_id != target:
        raise ValueError("The requested node is not the interrupted node.")
    if node.status not in {"failed", "blocked"}:
        raise ValueError("Only failed or blocked nodes can be verified externally.")
    if state.pending_amendments() or state.pending_dependency_requests():
        raise ValueError("Resolve pending approvals before marking a node verified.")
    if any(
        dep not in state.nodes or state.nodes[dep].status != "completed" for dep in node.depends_on
    ):
        raise ValueError("Complete the node's dependencies before verification.")
    for rel in required_tests(node):
        path = (workspace / rel).resolve()
        if not path.is_relative_to(workspace) or not path.is_file():
            raise ValueError(f"Missing or invalid required node test file: {rel}")
    return node


def clean_head(
    workspace: Path, state: ProjectState, node: TaskNode, *, digest: str | None = None
) -> str:
    """Require unchanged tracked files and no uncommitted inputs, including ignored tests."""

    def git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=workspace,
                env=build_safe_shell_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=30,
                **win_subprocess_kwargs(),
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(
                "Could not verify this checkout against the saved Git checkpoint."
            ) from exc

    anchor = state.last_good_commit_sha or state.baseline_commit_sha
    if not anchor or Path(git("rev-parse", "--show-toplevel").strip()).resolve() != workspace:
        raise ValueError("External verification requires the original Git repository root.")
    head = git("rev-parse", "--verify", "HEAD").strip()
    if anchor != head:
        git("merge-base", "--is-ancestor", anchor, head)
    for entry in git("status", "--porcelain", "-z", "-uall").split("\0"):
        if not entry:
            continue
        if entry.startswith("?? ") and DEFAULT_SKIP_DIRS.intersection(Path(entry[3:]).parts[:-1]):
            continue
        raise ValueError(
            "Commit the repair first or use Cockpit retry_node with retry_mode='verify'. "
            "Use mark_verified=False for diagnostics on uncommitted files."
        )
    if digest is not None:
        inputs = workspace_manifest(workspace)
        tracked = set(git("ls-files", "-z").split("\0"))
        missing = inputs.keys() - tracked
        # The layout may omit standalone files outside src/ and tests/.
        for rel in [*node.target_files, *required_tests(node)]:
            path = Path(rel.replace("\\", "/"))
            if (workspace / path).is_file() and path.as_posix() not in tracked:
                missing.add(rel)
        if missing or manifest_digest(inputs) != digest:
            raise ValueError("Verification inputs changed or include files outside the commit.")
    return head
