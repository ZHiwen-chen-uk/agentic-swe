"""Isolated git worktree manager for conflict-free parallel DAG execution (Phase 3)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from agentic_swe.tools.scrubber import build_safe_shell_env, win_subprocess_kwargs


def _safe_slug(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")[:48] or "node"


class WorktreeHandle(BaseModel):
    """Metadata describing an active isolated git worktree."""

    node_id: str
    branch_name: str
    worktree_path: str
    base_sha: str


class MergeResult(BaseModel):
    """Outcome of merging a worktree branch back into the main repository."""

    ok: bool
    branch_name: str
    merged_sha: str | None = None
    conflict: bool = False
    conflict_files: list[str] = Field(default_factory=list)
    error: str | None = None


class WorktreeManager:
    """Manages creation, merging, conflict rollback, and Windows-safe cleanup of git worktrees."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        worktrees_root: str | Path,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.worktrees_root = Path(worktrees_root).resolve()

    def _run_git(
        self, args: list[str], *, cwd: Path | None = None, timeout_sec: float = 45.0
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            env=build_safe_shell_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
            **win_subprocess_kwargs(),
        )

    def create_worktree(
        self,
        *,
        run_id: str,
        node_id: str,
        base_sha: str,
    ) -> WorktreeHandle:
        """Create an isolated branch + git worktree checked out at `base_sha`."""
        safe_run = _safe_slug(run_id)
        safe_node = _safe_slug(node_id)
        branch = f"agentic-swe/{safe_run}/{safe_node}"
        wt_path = (self.worktrees_root / f"{safe_run}_{safe_node}").resolve()

        self.worktrees_root.mkdir(parents=True, exist_ok=True)
        if wt_path.exists() or wt_path.parent != self.worktrees_root:
            raise RuntimeError(f"Worktree path unavailable: {wt_path}")

        proc = self._run_git(["worktree", "add", "-b", branch, str(wt_path), base_sha])
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to create git worktree for '{node_id}': {proc.stderr.strip()}"
            )

        return WorktreeHandle(
            node_id=node_id,
            branch_name=branch,
            worktree_path=str(wt_path),
            base_sha=base_sha,
        )

    def _git_identity_args(self) -> list[str]:
        """Inherit the user's configured Git identity; fall back to AgenticSWE only when unset."""
        args: list[str] = []
        name_proc = self._run_git(["config", "--get", "user.name"])
        if name_proc.returncode != 0 or not name_proc.stdout.strip():
            args.extend(["-c", "user.name=AgenticSWE"])
        email_proc = self._run_git(["config", "--get", "user.email"])
        if email_proc.returncode != 0 or not email_proc.stdout.strip():
            args.extend(["-c", "user.email=agent@local"])
        return args

    def clean_at(self, expected_sha: str | None, *, cwd: Path | None = None) -> bool:
        """Check the tracked tree and index as well as HEAD before changing a merge."""
        if not expected_sha:
            return False
        diff = self._run_git(["status", "--porcelain", "--untracked-files=no"], cwd=cwd)
        if diff.returncode or diff.stdout.strip():
            return False
        head = self._run_git(["rev-parse", "--verify", "HEAD"], cwd=cwd)
        return head.returncode == 0 and head.stdout.strip() == expected_sha

    def undo_unverified_merge(self, merge: MergeResult, base_sha: str) -> bool:
        """Undo only this exact two-parent merge, keeping its worker branch and local files."""
        if merge.merged_sha == base_sha:  # Already up to date.
            return self.clean_at(base_sha)
        if not merge.merged_sha:
            return False
        parents = self._run_git(["show", "-s", "--format=%P", merge.merged_sha])
        worker = self._run_git(["rev-parse", "--verify", merge.branch_name])
        if (
            parents.returncode
            or worker.returncode
            or parents.stdout.split() != [base_sha, worker.stdout.strip()]
            or not self.clean_at(merge.merged_sha)
        ):
            return False
        # Never clean untracked files or discard edits made during regression checks.
        result = self._run_git(["reset", "--keep", base_sha])
        return result.returncode == 0 and self.clean_at(base_sha)

    def merge_branch(
        self,
        branch_name: str,
        *,
        message: str,
    ) -> MergeResult:
        """Merge a verified node branch into the main repository; abort cleanly on conflict."""
        proc = self._run_git(
            [
                *self._git_identity_args(),
                "merge",
                "--no-ff",
                "-m",
                message,
                branch_name,
            ]
        )
        if proc.returncode != 0:
            unmerged = self._run_git(["diff", "--name-only", "--diff-filter=U"])
            conflict_files = [ln.strip() for ln in unmerged.stdout.splitlines() if ln.strip()]
            # Always abort a dirty merge so main workspace stays completely clean
            self._run_git(["merge", "--abort"])
            return MergeResult(
                ok=False,
                branch_name=branch_name,
                conflict=bool(conflict_files) or "CONFLICT" in (proc.stdout + proc.stderr),
                conflict_files=conflict_files,
                error=(proc.stderr.strip() or proc.stdout.strip() or "git merge failed"),
            )

        head_proc = self._run_git(["rev-parse", "HEAD"])
        sha = head_proc.stdout.strip() if head_proc.returncode == 0 else None
        return MergeResult(
            ok=True,
            branch_name=branch_name,
            merged_sha=sha,
        )

    def remove_worktree(self, handle: WorktreeHandle, *, delete_branch: bool = True) -> None:
        """Let Git refuse cleanup of a dirty worktree, including new untracked files."""
        wt_path = Path(handle.worktree_path).resolve()
        if wt_path.parent != self.worktrees_root:
            raise ValueError(f"Unexpected worktree location: {wt_path}")
        removed = self._run_git(["worktree", "remove", str(wt_path)])
        if removed.returncode == 0 and delete_branch:
            self._run_git(["branch", "-D", handle.branch_name])
