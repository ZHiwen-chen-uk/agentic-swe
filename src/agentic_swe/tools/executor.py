"""BaseExecutor abstraction and hardened Windows-ready LocalExecutor.

Key engineering safeguards:
- Path.resolve() + symlink boundary checks against workspace root
- Role-scoped write allowlist + per-node target_files lock + read denylist
- Unique search_and_replace preserving original CRLF/LF EOL + helpful failure context
- Controlled overwrite escape hatch (small files or after repeated replace failures)
- Windows process-tree hard kill on timeout (CREATE_NEW_PROCESS_GROUP + taskkill /F /T)
- Minimal allowlisted shell env (never inherits host LLM API keys) + Secret Scrubber
- Head/tail truncation with full scrubbed log persisted to disk
- Post-turn deterministic Git file audit & forced revert of unauthorized modifications
- Git checkpoint snapshot & rollback primitives
"""

from __future__ import annotations

import contextlib
import ctypes
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError

from agentic_swe.tools.layout import ProjectLayout
from agentic_swe.tools.schemas import (
    ALL_TOOL_ARG_MODELS,
    DEFAULT_SKIP_DIRS,
    NETWORK_BLOCK_MARKER,
    NETWORK_OFF_ENV,
    CreateFileArgs,
    ExecutorPolicy,
    ListDirArgs,
    OverwriteFileArgs,
    ReadFileArgs,
    RipgrepSearchArgs,
    RunShellArgs,
    SearchReplaceArgs,
    ToolDefinition,
    ToolResult,
    get_tool_definitions_for_policy,
    is_excluded_dir_name,
    is_path_read_denied,
    is_test_infrastructure,
    validate_shell_command_policy,
)
from agentic_swe.tools.scrubber import (
    build_safe_shell_env,
    scrub_secrets,
    win_subprocess_kwargs,
)

_SKIP_DIRS = DEFAULT_SKIP_DIRS


class BaseExecutor(ABC):
    """Abstract tool execution backend (LocalExecutor in Phase 1 -> DockerExecutor in Phase 4)."""

    def __init__(
        self,
        policy: ExecutorPolicy | None = None,
        *,
        mcp_bridge: Any = None,
    ) -> None:
        self.policy = policy or ExecutorPolicy()
        self.mcp_bridge = mcp_bridge

    def get_tool_definitions(self) -> list[ToolDefinition]:
        base_defs = get_tool_definitions_for_policy(self.policy)
        if self.mcp_bridge is not None:
            mcp_defs: list[ToolDefinition] = self.mcp_bridge.get_tool_definitions(self.policy)
            if mcp_defs:
                return [*base_defs, *mcp_defs]
        return base_defs

    @abstractmethod
    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def list_dir(self, path: str = ".", max_depth: int = 2) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def ripgrep_search(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        max_results: int = 50,
    ) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def search_and_replace(self, path: str, old_text: str, new_text: str) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def create_file(self, path: str, content: str) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def overwrite_file(self, path: str, content: str, reason: str = "") -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def run_shell(
        self,
        command: str,
        timeout_sec: float | None = None,
        cwd: str | None = None,
    ) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def git_audit_changed_files(self, *, enforce_restore_forbidden: bool = True) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def git_snapshot(self, message: str = "agentic-swe checkpoint") -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def git_rollback(self, commit_sha: str) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def git_diff(
        self,
        base_ref: str | None = None,
        paths: list[str] | None = None,
        *,
        include_untracked: bool = True,
    ) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def git_squash_checkpoint(
        self,
        base_sha: str,
        message: str = "agentic-swe node checkpoint",
    ) -> ToolResult:
        raise NotImplementedError

    def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Validate arguments against Pydantic schema and invoke the target tool."""
        if tool_name.startswith("mcp__"):
            if self.mcp_bridge is None:
                return ToolResult(
                    ok=False,
                    tool=tool_name,
                    error=f"External MCP tool '{tool_name}' unavailable (no MCP bridge configured).",
                )
            res: ToolResult = self.mcp_bridge.dispatch_tool(
                tool_name, arguments, policy=self.policy
            )
            return res

        arg_model = ALL_TOOL_ARG_MODELS.get(tool_name)
        if arg_model is None:
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=f"Unknown tool '{tool_name}'.",
            )

        allowed_names = {t.name for t in self.get_tool_definitions()}
        if tool_name not in allowed_names:
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=f"Tool '{tool_name}' is not permitted for role '{self.policy.role}'.",
            )

        try:
            parsed = arg_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=f"Invalid tool arguments: {exc}",
            )

        if isinstance(parsed, ReadFileArgs):
            return self.read_file(parsed.path, parsed.start_line, parsed.end_line)
        if isinstance(parsed, ListDirArgs):
            return self.list_dir(parsed.path, parsed.max_depth)
        if isinstance(parsed, RipgrepSearchArgs):
            return self.ripgrep_search(parsed.pattern, parsed.path, parsed.glob, parsed.max_results)
        if isinstance(parsed, SearchReplaceArgs):
            return self.search_and_replace(parsed.path, parsed.old_text, parsed.new_text)
        if isinstance(parsed, CreateFileArgs):
            return self.create_file(parsed.path, parsed.content)
        if isinstance(parsed, OverwriteFileArgs):
            return self.overwrite_file(parsed.path, parsed.content, parsed.reason)
        if isinstance(parsed, RunShellArgs):
            return self.run_shell(parsed.command, parsed.timeout_sec, parsed.cwd)

        return ToolResult(ok=False, tool=tool_name, error="Unhandled tool dispatch.")


def _normalize_rel_posix(rel: Path | str) -> str:
    p = PurePosixPath(str(rel).replace("\\", "/")).as_posix()
    if p == ".":
        return ""
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def _detect_eol(raw_text: str) -> str:
    if "\r\n" in raw_text:
        return "\r\n"
    return "\n"


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content.encode("utf-8"))
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class _WindowsJobObject:
    """Win32 Job Object with KILL_ON_JOB_CLOSE for kernel-guaranteed process-tree cleanup."""

    def __init__(self) -> None:
        self.handle: int | None = None
        if sys.platform != "win32":
            return

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.TerminateJobObject.restype = ctypes.c_int
        kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.CloseHandle.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _BasicLimitInfo(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _ExtendedLimitInfo(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInfo),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _ExtendedLimitInfo()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.handle = int(job)
        else:
            kernel32.CloseHandle(job)

    def assign(self, proc: subprocess.Popen[Any]) -> bool:
        if sys.platform != "win32" or self.handle is None:
            return False
        proc_handle = getattr(proc, "_handle", None)
        if not proc_handle:
            return False
        return bool(
            ctypes.windll.kernel32.AssignProcessToJobObject(
                ctypes.c_void_p(self.handle), ctypes.c_void_p(int(proc_handle))
            )
        )

    def terminate_and_close(self) -> None:
        if sys.platform != "win32" or self.handle is None:
            return
        handle = self.handle
        self.handle = None
        kernel32 = ctypes.windll.kernel32
        kernel32.TerminateJobObject(ctypes.c_void_p(handle), 1)
        kernel32.CloseHandle(ctypes.c_void_p(handle))

    def close(self) -> None:
        if sys.platform != "win32" or self.handle is None:
            return
        handle = self.handle
        self.handle = None
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))


def _kill_process_tree(proc: subprocess.Popen[Any], job: _WindowsJobObject | None = None) -> None:
    """Force-terminate process and all descendants (prevents Windows orphan leaks)."""
    if job is not None:
        job.terminate_and_close()

    if proc.poll() is not None:
        return

    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=creationflags,
                check=False,
            )
        with contextlib.suppress(OSError):
            proc.kill()
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            with contextlib.suppress(OSError):
                proc.kill()


class LocalExecutor(BaseExecutor):
    """Hardened local workspace executor designed for Windows & POSIX."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        policy: ExecutorPolicy | None = None,
        log_dir: str | Path | None = None,
        venv_path: str | Path | None = None,
        extra_secrets: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        mcp_bridge: Any = None,
    ) -> None:
        super().__init__(policy=policy, mcp_bridge=mcp_bridge)
        self.workspace_root = Path(workspace_root).resolve()
        if not self.workspace_root.exists():
            raise FileNotFoundError(f"Workspace root does not exist: {self.workspace_root}")
        self.log_dir = (
            Path(log_dir).resolve()
            if log_dir is not None
            else (self.workspace_root / ".agent_logs").resolve()
        )
        self.venv_path = Path(venv_path).resolve() if venv_path is not None else None
        self.extra_secrets = list(extra_secrets or [])
        self.extra_env = dict(extra_env or {})
        self._failed_replace_counts: dict[str, int] = {}
        self.layout = ProjectLayout.detect(self.workspace_root)
        self._apply_layout_roots()

    def _apply_layout_roots(self) -> None:
        """Map the role's default `src`/`tests` write roots onto this repository's layout."""
        if self.layout.is_default:
            return
        role, allow = self.policy.role, self.policy.write_allowlist
        if role == "coder" and allow == ["src"]:
            new_allow = list(self.layout.source_roots)
        elif role == "tester" and allow == ["tests"]:
            new_allow = [
                *self.layout.test_roots,
                *(self.layout.source_roots if self.layout.inline_tests else []),
            ]
        else:
            return
        self.policy = self.policy.model_copy(update={"write_allowlist": new_allow})

    # === Security & Boundary Helpers ===

    def _resolve_workspace_path(self, rel_path: str) -> tuple[Path, str]:
        """Resolve a user/agent-supplied path strictly within workspace_root."""
        if not rel_path or "\x00" in rel_path:
            raise PermissionError("Invalid or empty path.")

        candidate = Path(rel_path)
        if candidate.is_absolute():
            resolved = candidate.resolve(strict=False)
        else:
            resolved = (self.workspace_root / candidate).resolve(strict=False)

        if not resolved.is_relative_to(self.workspace_root):
            raise PermissionError(f"Path escapes workspace boundary: '{rel_path}' -> '{resolved}'")

        # Also inspect intermediate path segments for symlinks escaping workspace
        rel_obj = resolved.relative_to(self.workspace_root)
        rel_posix = _normalize_rel_posix(rel_obj)
        return resolved, rel_posix

    def _is_read_denied(self, rel_posix: str) -> bool:
        return is_path_read_denied(rel_posix, self.policy.read_denylist)

    def _is_write_allowed(self, rel_posix: str) -> tuple[bool, str]:
        if not self.policy.write_allowlist:
            return False, f"Role '{self.policy.role}' has read-only permissions."
        if self.policy.role == "tester" and is_test_infrastructure(rel_posix):
            return (
                False,
                f"Protected test infrastructure '{rel_posix}' requires independent maintenance.",
            )

        if self._is_read_denied(rel_posix):
            return False, f"Path '{rel_posix}' matches protected denylist."

        if rel_posix == ".git" or rel_posix.startswith(".git/"):
            return False, "Direct writes into '.git/' are forbidden."

        for pattern in self.policy.write_denylist:
            pat = _normalize_rel_posix(pattern).rstrip("/")
            if not pat:
                continue
            if (
                rel_posix == pat
                or rel_posix.startswith(pat + "/")
                or fnmatch.fnmatch(rel_posix, pat)
            ):
                return (
                    False,
                    f"Write denied for '{rel_posix}': locked by write_denylist ('{pat}').",
                )

        in_allowlist = False
        for prefix in self.policy.write_allowlist:
            norm_prefix = _normalize_rel_posix(prefix).rstrip("/")
            if norm_prefix in ("", "."):
                in_allowlist = True
                break
            if rel_posix == norm_prefix or rel_posix.startswith(norm_prefix + "/"):
                in_allowlist = True
                break

        if not in_allowlist:
            return (
                False,
                f"Write denied for '{rel_posix}': outside write_allowlist {self.policy.write_allowlist}.",
            )
        # Inline test suites share roots with product code: separate them by path convention.
        if self.policy.role == "coder" and self.layout.is_test(rel_posix):
            return False, f"Write denied for '{rel_posix}': test files belong to the Tester."
        if self.policy.role == "tester" and not self.layout.is_test(rel_posix):
            return False, f"Write denied for '{rel_posix}': Tester may only write test files."

        if self.policy.target_files is not None:
            allowed_targets = {_normalize_rel_posix(p) for p in self.policy.target_files}
            if rel_posix not in allowed_targets:
                return (
                    False,
                    f"Write denied for '{rel_posix}': outside node target_files {sorted(allowed_targets)}.",
                )

        return True, ""

    def _persist_log(self, prefix: str, content: str) -> str:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        fname = f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}.log"
        log_file = self.log_dir / fname
        log_file.write_text(content, encoding="utf-8", errors="replace")
        return str(log_file)

    def _scrub_and_truncate(
        self,
        tool_name: str,
        raw_text: str,
        *,
        always_persist_log: bool = False,
        scrub_generic_kv: bool = True,
    ) -> tuple[str, bool, str | None]:
        scrubbed = scrub_secrets(
            raw_text,
            extra_secrets=self.extra_secrets,
            scrub_generic_kv=scrub_generic_kv,
        )
        log_path: str | None = None
        truncated = False

        if len(scrubbed) > self.policy.max_output_chars:
            truncated = True
            log_path = self._persist_log(tool_name, scrubbed)
            head = scrubbed[: self.policy.head_chars]
            tail = scrubbed[-self.policy.tail_chars :]
            omitted = len(scrubbed) - len(head) - len(tail)
            out = (
                f"{head}\n\n"
                f"... [TRUNCATED {omitted} chars; full scrubbed log saved to: {log_path}] ...\n\n"
                f"{tail}"
            )
            return out, truncated, log_path

        if always_persist_log:
            log_path = self._persist_log(tool_name, scrubbed)

        return scrubbed, truncated, log_path

    # === Read & Search Tools ===

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolResult:
        try:
            resolved, rel_posix = self._resolve_workspace_path(path)
        except PermissionError as exc:
            return ToolResult(ok=False, tool="read_file", error=str(exc))

        if self._is_read_denied(rel_posix):
            return ToolResult(
                ok=False,
                tool="read_file",
                error=f"Read access denied for protected path '{rel_posix}'.",
            )
        if not resolved.is_file():
            return ToolResult(ok=False, tool="read_file", error=f"File not found: '{rel_posix}'.")

        if end_line < start_line:
            return ToolResult(ok=False, tool="read_file", error="end_line must be >= start_line.")

        max_span = 400
        clamped_end = min(end_line, start_line + max_span - 1)

        try:
            raw_bytes = resolved.read_bytes()
            if b"\x00" in raw_bytes[:8192]:
                return ToolResult(
                    ok=False,
                    tool="read_file",
                    error=f"Binary file cannot be read as text: '{rel_posix}'.",
                )
            text = raw_bytes.decode("utf-8", errors="replace")
        except OSError as exc:
            return ToolResult(
                ok=False, tool="read_file", error=f"Failed to read '{rel_posix}': {exc}"
            )

        lines = text.splitlines()
        total_lines = len(lines)
        start_idx = max(0, start_line - 1)
        end_idx = min(total_lines, clamped_end)
        numbered = [f"{i + 1:>5} | {lines[i]}" for i in range(start_idx, end_idx)]
        header = f"File: {rel_posix} (showing lines {start_line}-{end_idx} of {total_lines})"
        if end_line > clamped_end:
            header += f" [clamped to {max_span} lines/call]"
        body = header + "\n" + "\n".join(numbered)
        out, truncated, log_path = self._scrub_and_truncate(
            "read_file", body, scrub_generic_kv=False
        )
        return ToolResult(
            ok=True,
            tool="read_file",
            output=out,
            truncated=truncated,
            log_path=log_path,
            metadata={"total_lines": total_lines, "path": rel_posix},
        )

    def list_dir(self, path: str = ".", max_depth: int = 2) -> ToolResult:
        try:
            resolved, rel_posix = self._resolve_workspace_path(path)
        except PermissionError as exc:
            return ToolResult(ok=False, tool="list_dir", error=str(exc))

        if self._is_read_denied(rel_posix):
            return ToolResult(ok=False, tool="list_dir", error=f"Access denied for '{rel_posix}'.")
        if not resolved.is_dir():
            return ToolResult(ok=False, tool="list_dir", error=f"Directory not found: '{path}'.")

        entries: list[str] = []
        max_entries = 300

        def _walk(curr: Path, depth: int) -> None:
            if depth > max_depth or len(entries) >= max_entries:
                return
            try:
                children = sorted(curr.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return
            for child in children:
                if len(entries) >= max_entries:
                    break
                if is_excluded_dir_name(child.name):
                    continue
                try:
                    c_res = child.resolve(strict=False)
                    if not c_res.is_relative_to(self.workspace_root):
                        continue
                    c_rel = _normalize_rel_posix(c_res.relative_to(self.workspace_root))
                except OSError:
                    continue
                if self._is_read_denied(c_rel):
                    continue
                indent = "  " * (depth - 1)
                if child.is_dir():
                    entries.append(f"{indent}{child.name}/")
                    _walk(child, depth + 1)
                else:
                    size = child.stat().st_size if child.exists() else 0
                    entries.append(f"{indent}{child.name} ({size} B)")

        _walk(resolved, 1)
        if len(entries) >= max_entries:
            entries.append(f"... [capped at {max_entries} entries]")
        return ToolResult(
            ok=True,
            tool="list_dir",
            output="\n".join(entries) if entries else "(empty directory)",
            metadata={"count": len(entries)},
        )

    def ripgrep_search(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        max_results: int = 50,
    ) -> ToolResult:
        try:
            resolved, rel_posix = self._resolve_workspace_path(path)
        except PermissionError as exc:
            return ToolResult(ok=False, tool="ripgrep_search", error=str(exc))

        if self._is_read_denied(rel_posix):
            return ToolResult(
                ok=False, tool="ripgrep_search", error=f"Access denied for '{rel_posix}'."
            )
        if not resolved.exists():
            return ToolResult(ok=False, tool="ripgrep_search", error=f"Path not found: '{path}'.")

        rg_bin = shutil.which("rg")
        matches: list[str] = []

        if rg_bin:
            cmd = [
                rg_bin,
                "--json",
                "--no-ignore-parent",
                "-n",
                "--no-heading",
                "--color",
                "never",
                "--max-filesize",
                "1M",
                "--glob",
                "!**/.agent_workspace/**",
                "--glob",
                "!**/.agent_logs/**",
                "--glob",
                "!**/.agent_swe/**",
                "--glob",
                "!**/desktop_profile*/**",
            ]
            if glob:
                cmd.extend(["-g", glob])
            cmd.extend(["--", pattern, rel_posix or "."])
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(self.workspace_root),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                    check=False,
                    **win_subprocess_kwargs(),
                )
                if proc.returncode not in (0, 1):
                    return ToolResult(
                        ok=False,
                        tool="ripgrep_search",
                        error=f"rg failed (code {proc.returncode}): {proc.stderr.strip()}",
                    )
                for line in proc.stdout.splitlines():
                    # Structured output keeps Windows drive letters and content colons intact.
                    record = json.loads(line)
                    if record.get("type") != "match":
                        continue
                    data = record["data"]
                    match_path = data["path"].get("text")
                    content = data["lines"].get("text")
                    if match_path is None or content is None:
                        continue
                    try:
                        m_res = (self.workspace_root / match_path).resolve(strict=False)
                        if not m_res.is_relative_to(self.workspace_root):
                            continue
                        m_rel = _normalize_rel_posix(m_res.relative_to(self.workspace_root))
                    except OSError:
                        continue
                    if self._is_read_denied(m_rel):
                        continue
                    matches.append(f"{m_rel}:{data['line_number']}:{content.rstrip()[:240]}")
                    if len(matches) >= max_results:
                        break
            except subprocess.TimeoutExpired:
                return ToolResult(ok=False, tool="ripgrep_search", error="Search timed out.")
        else:
            # Seamless pure-Python fallback when rg is not installed on PATH
            try:
                regex = re.compile(pattern)
            except re.error as exc:
                return ToolResult(
                    ok=False, tool="ripgrep_search", error=f"Invalid regex '{pattern}': {exc}"
                )

            files_to_scan: list[Path] = []
            if resolved.is_file():
                files_to_scan.append(resolved)
            else:
                for root_dir, dirs, filenames in os.walk(resolved):
                    dirs[:] = [d for d in dirs if not is_excluded_dir_name(d)]
                    for fname in filenames:
                        if glob and not fnmatch.fnmatch(fname, glob):
                            continue
                        files_to_scan.append(Path(root_dir) / fname)

            for fpath in files_to_scan:
                if len(matches) >= max_results:
                    break
                try:
                    f_res = fpath.resolve(strict=False)
                    if not f_res.is_relative_to(self.workspace_root):
                        continue
                    f_rel = _normalize_rel_posix(f_res.relative_to(self.workspace_root))
                    if self._is_read_denied(f_rel):
                        continue
                    if f_res.stat().st_size > 1_048_576:
                        continue
                    raw = f_res.read_bytes()
                    if b"\x00" in raw[:4096]:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                except OSError:
                    continue

                for idx, line in enumerate(text.splitlines(), start=1):
                    if regex.search(line):
                        matches.append(f"{f_rel}:{idx}:{line[:240]}")
                        if len(matches) >= max_results:
                            break

        raw_out = "\n".join(matches) if matches else "No matches found."
        out, truncated, log_path = self._scrub_and_truncate(
            "ripgrep_search", raw_out, scrub_generic_kv=False
        )
        return ToolResult(
            ok=True,
            tool="ripgrep_search",
            output=out,
            truncated=truncated,
            log_path=log_path,
            metadata={"matches": len(matches), "backend": "rg" if rg_bin else "python"},
        )

    # === Safe Write Tools ===

    def search_and_replace(self, path: str, old_text: str, new_text: str) -> ToolResult:
        try:
            resolved, rel_posix = self._resolve_workspace_path(path)
        except PermissionError as exc:
            return ToolResult(ok=False, tool="search_and_replace", error=str(exc))

        allowed, reason = self._is_write_allowed(rel_posix)
        if not allowed:
            return ToolResult(ok=False, tool="search_and_replace", error=reason)
        if not resolved.is_file():
            return ToolResult(
                ok=False,
                tool="search_and_replace",
                error=f"Target file does not exist: '{rel_posix}'. Use create_file for new files.",
            )

        raw = resolved.read_bytes().decode("utf-8")
        eol = _detect_eol(raw)
        norm_content = raw.replace("\r\n", "\n")
        norm_old = old_text.replace("\r\n", "\n")
        norm_new = new_text.replace("\r\n", "\n")

        count = norm_content.count(norm_old)
        match_mode = "exact"
        updated_norm: str | None = None

        if count == 1:
            updated_norm = norm_content.replace(norm_old, norm_new, 1)
        elif count > 1:
            self._failed_replace_counts[rel_posix] = (
                self._failed_replace_counts.get(rel_posix, 0) + 1
            )
            hit_lines = self._find_match_line_numbers(norm_content, norm_old)
            return ToolResult(
                ok=False,
                tool="search_and_replace",
                error=(
                    f"old_text matched {count} times in '{rel_posix}' (at lines {hit_lines}). "
                    "Provide more surrounding context so the match is unique."
                ),
            )
        else:
            # Fallback 1 & 2: unique trailing-whitespace or indentation-tolerant block match
            tol_updated, tol_mode, tol_lines = self._try_tolerant_replace(
                norm_content, norm_old, norm_new
            )
            if tol_updated is not None:
                updated_norm = tol_updated
                match_mode = tol_mode
            elif len(tol_lines) > 1:
                self._failed_replace_counts[rel_posix] = (
                    self._failed_replace_counts.get(rel_posix, 0) + 1
                )
                return ToolResult(
                    ok=False,
                    tool="search_and_replace",
                    error=(
                        f"old_text matched {len(tol_lines)} times (whitespace-tolerant) "
                        f"in '{rel_posix}' (at lines {tol_lines}). "
                        "Provide more surrounding context so the match is unique."
                    ),
                )
            else:
                self._failed_replace_counts[rel_posix] = (
                    self._failed_replace_counts.get(rel_posix, 0) + 1
                )
                hint = self._build_nearby_context_hint(norm_content, norm_old)
                return ToolResult(
                    ok=False,
                    tool="search_and_replace",
                    error=(
                        f"old_text not found in '{rel_posix}' "
                        f"(consecutive failures: {self._failed_replace_counts[rel_posix]})."
                    ),
                    output=hint,
                )

        assert updated_norm is not None
        final_text = updated_norm.replace("\n", eol) if eol == "\r\n" else updated_norm
        _atomic_write_text(resolved, final_text)
        self._failed_replace_counts[rel_posix] = 0

        return ToolResult(
            ok=True,
            tool="search_and_replace",
            output=(
                f"Replaced 1 occurrence in '{rel_posix}' "
                f"(mode={match_mode}, preserved EOL={eol!r})."
            ),
            metadata={"path": rel_posix, "eol": eol, "match_mode": match_mode},
        )

    @staticmethod
    def _reindent_replacement(new_block: str, target_indent: str) -> list[str]:
        """Dedent replacement lines and apply the matched block's base leading indentation."""
        dedented = textwrap.dedent(new_block)
        out: list[str] = []
        for ln in dedented.split("\n"):
            out.append(f"{target_indent}{ln}" if ln.strip() else "")
        return out

    @classmethod
    def _try_tolerant_replace(
        cls,
        norm_content: str,
        norm_old: str,
        norm_new: str,
    ) -> tuple[str | None, str, list[int]]:
        """Attempt unique trailing-whitespace or indentation-tolerant line-block replacement.

        Returns `(updated_content_or_None, match_mode, matched_1based_start_lines)`.
        Only replaces when strictly ONE unique block matches, preventing ambiguous edits.
        """
        old_lines = norm_old.split("\n")
        if old_lines and old_lines[-1] == "" and len(old_lines) > 1:
            # Handle trailing newline in old_text cleanly
            old_lines = old_lines[:-1]
            new_trimmed = norm_new.removesuffix("\n")
        else:
            new_trimmed = norm_new

        if not old_lines or not any(ln.strip() for ln in old_lines):
            return None, "none", []

        has_trailing_nl = norm_content.endswith("\n")
        file_lines = norm_content[:-1].split("\n") if has_trailing_nl else norm_content.split("\n")
        n_old = len(old_lines)
        if n_old > len(file_lines):
            return None, "none", []

        # Pass 1: trailing-whitespace-only normalization
        old_rstripped = [ln.rstrip() for ln in old_lines]
        ws_hits: list[int] = [
            i
            for i in range(len(file_lines) - n_old + 1)
            if [ln.rstrip() for ln in file_lines[i : i + n_old]] == old_rstripped
        ]
        if len(ws_hits) == 1:
            idx = ws_hits[0]
            rep_lines = new_trimmed.split("\n")
            merged = file_lines[:idx] + rep_lines + file_lines[idx + n_old :]
            result = "\n".join(merged) + ("\n" if has_trailing_nl else "")
            return result, "trailing_ws", [idx + 1]
        if len(ws_hits) > 1:
            return None, "trailing_ws", [i + 1 for i in ws_hits]

        # Pass 2: indentation-tolerant block match (dedented relative indentation must still match)
        old_dedented_lines = [
            ln.rstrip() for ln in textwrap.dedent("\n".join(old_lines)).split("\n")
        ]
        indent_hits: list[int] = []
        for i in range(len(file_lines) - n_old + 1):
            window = file_lines[i : i + n_old]
            win_dedented = [ln.rstrip() for ln in textwrap.dedent("\n".join(window)).split("\n")]
            if win_dedented == old_dedented_lines:
                indent_hits.append(i)

        if len(indent_hits) == 1:
            idx = indent_hits[0]
            window = file_lines[idx : idx + n_old]
            non_blank_indents = [len(ln) - len(ln.lstrip(" \t")) for ln in window if ln.strip()]
            min_indent_len = min(non_blank_indents) if non_blank_indents else 0
            first_non_blank = next((ln for ln in window if ln.strip()), "")
            target_indent = first_non_blank[:min_indent_len]
            rep_lines = cls._reindent_replacement(new_trimmed, target_indent)
            merged = file_lines[:idx] + rep_lines + file_lines[idx + n_old :]
            result = "\n".join(merged) + ("\n" if has_trailing_nl else "")
            return result, "indent_tolerant", [idx + 1]

        return None, "indent_tolerant", [i + 1 for i in indent_hits]

    @staticmethod
    def _find_match_line_numbers(content: str, needle: str) -> list[int]:
        lines: list[int] = []
        start = 0
        while True:
            idx = content.find(needle, start)
            if idx == -1:
                break
            lines.append(content.count("\n", 0, idx) + 1)
            start = idx + 1
        return lines

    @staticmethod
    def _build_nearby_context_hint(content: str, old_text: str) -> str:
        """Locate the first non-empty anchor line from old_text to guide the agent's retry."""
        anchor = next((ln.strip() for ln in old_text.splitlines() if ln.strip()), "")
        if not anchor:
            return ""
        lines = content.splitlines()
        for idx, line in enumerate(lines):
            if anchor in line:
                lo = max(0, idx - 3)
                hi = min(len(lines), idx + 8)
                snippet = "\n".join(f"{i + 1:>5} | {lines[i]}" for i in range(lo, hi))
                return f"Nearest anchor match around line {idx + 1}:\n{snippet}"
        return "Hint: use read_file to inspect exact indentation and content before retrying."

    def create_file(self, path: str, content: str) -> ToolResult:
        try:
            resolved, rel_posix = self._resolve_workspace_path(path)
        except PermissionError as exc:
            return ToolResult(ok=False, tool="create_file", error=str(exc))

        allowed, reason = self._is_write_allowed(rel_posix)
        if not allowed:
            return ToolResult(ok=False, tool="create_file", error=reason)
        if resolved.exists():
            return ToolResult(
                ok=False,
                tool="create_file",
                error=f"File already exists: '{rel_posix}'. Use search_and_replace instead.",
            )

        _atomic_write_text(resolved, content)
        return ToolResult(
            ok=True,
            tool="create_file",
            output=f"Created '{rel_posix}' ({len(content.splitlines())} lines).",
            metadata={"path": rel_posix},
        )

    def overwrite_file(self, path: str, content: str, reason: str = "") -> ToolResult:
        try:
            resolved, rel_posix = self._resolve_workspace_path(path)
        except PermissionError as exc:
            return ToolResult(ok=False, tool="overwrite_file", error=str(exc))

        allowed, err = self._is_write_allowed(rel_posix)
        if not allowed:
            return ToolResult(ok=False, tool="overwrite_file", error=err)

        if not resolved.is_file():
            return ToolResult(
                ok=False,
                tool="overwrite_file",
                error=f"File does not exist: '{rel_posix}'. Use create_file instead.",
            )

        raw = resolved.read_bytes().decode("utf-8")
        eol = _detect_eol(raw)
        line_count = len(raw.splitlines())
        fail_count = self._failed_replace_counts.get(rel_posix, 0)

        small_enough = line_count <= self.policy.small_file_overwrite_max_lines
        unlocked_by_failures = fail_count >= self.policy.failed_replace_unlock_threshold

        if not (small_enough or unlocked_by_failures):
            return ToolResult(
                ok=False,
                tool="overwrite_file",
                error=(
                    f"Full overwrite blocked for '{rel_posix}' ({line_count} lines > "
                    f"{self.policy.small_file_overwrite_max_lines} limit, "
                    f"failed search_and_replace count={fail_count} < "
                    f"{self.policy.failed_replace_unlock_threshold}). "
                    "Use search_and_replace for targeted edits."
                ),
            )

        norm_new = content.replace("\r\n", "\n")
        final_text = norm_new.replace("\n", eol) if eol == "\r\n" else norm_new
        _atomic_write_text(resolved, final_text)
        self._failed_replace_counts[rel_posix] = 0

        return ToolResult(
            ok=True,
            tool="overwrite_file",
            output=(
                f"Overwrote '{rel_posix}' ({len(norm_new.splitlines())} lines, "
                f"preserved EOL={eol!r})."
            ),
            metadata={"path": rel_posix, "reason": reason},
        )

    def _record_network_block(self, command: str) -> None:
        """Append a blocked network attempt to the run's audit file (benchmark evidence)."""
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            entry = {
                "role": self.policy.role,
                "command": scrub_secrets(command)[:500],
                "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            with (self.log_dir / "network_audit.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass  # Auditing must never break the agent's turn.

    # === Hardened Shell Execution ===

    def run_shell(
        self,
        command: str,
        timeout_sec: float | None = None,
        cwd: str | None = None,
    ) -> ToolResult:
        policy_err = validate_shell_command_policy(command, self.policy)
        if policy_err is not None:
            if policy_err.startswith(NETWORK_BLOCK_MARKER):
                self._record_network_block(command)
            return ToolResult(ok=False, tool="run_shell", error=policy_err)

        run_cwd = self.workspace_root
        if cwd is not None:
            try:
                resolved_cwd, _ = self._resolve_workspace_path(cwd)
                if not resolved_cwd.is_dir():
                    return ToolResult(
                        ok=False, tool="run_shell", error=f"Working directory not found: '{cwd}'."
                    )
                run_cwd = resolved_cwd
            except PermissionError as exc:
                return ToolResult(ok=False, tool="run_shell", error=str(exc))

        effective_timeout = (
            timeout_sec if timeout_sec is not None else self.policy.shell_timeout_sec
        )
        safe_env = build_safe_shell_env(venv_path=self.venv_path, extra_env=self.extra_env or None)
        if self.policy.deny_network:
            safe_env.update(NETWORK_OFF_ENV)

        popen_kwargs: dict[str, Any] = {
            "cwd": str(run_cwd),
            "env": safe_env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "shell": True,
        }
        if sys.platform == "win32":
            popen_kwargs.update(win_subprocess_kwargs(subprocess.CREATE_NEW_PROCESS_GROUP))
        else:
            popen_kwargs["start_new_session"] = True

        job = _WindowsJobObject() if os.name == "nt" else None
        proc = subprocess.Popen(command, **popen_kwargs)
        if job is not None:
            job.assign(proc)

        timed_out = False
        raw_output = ""
        try:
            raw_output, _ = proc.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_tree(proc, job=job)
            try:
                raw_output, _ = proc.communicate(timeout=5)
            except (OSError, subprocess.SubprocessError):
                raw_output = ""
        finally:
            if job is not None:
                job.close()

        exit_code = proc.returncode if proc.returncode is not None else -1
        out, truncated, log_path = self._scrub_and_truncate(
            "run_shell", raw_output or "", always_persist_log=True
        )

        if timed_out:
            return ToolResult(
                ok=False,
                tool="run_shell",
                output=out,
                error=f"Command timed out after {effective_timeout}s and process tree was killed.",
                exit_code=exit_code,
                truncated=truncated,
                log_path=log_path,
                metadata={"timed_out": True},
            )

        return ToolResult(
            ok=(exit_code == 0),
            tool="run_shell",
            output=out,
            error=None if exit_code == 0 else f"Command exited with code {exit_code}.",
            exit_code=exit_code,
            truncated=truncated,
            log_path=log_path,
            metadata={"timed_out": False},
        )

    # === Git Security Audit & Checkpoint Primitives ===

    def _run_git(
        self, args: list[str], timeout_sec: float = 30.0
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.workspace_root),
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

    def git_audit_changed_files(self, *, enforce_restore_forbidden: bool = True) -> ToolResult:
        """Deterministically detect & revert any changes outside write_allowlist / target_files."""
        proc = self._run_git(["status", "--porcelain", "-uall"])
        if proc.returncode != 0:
            return ToolResult(
                ok=False,
                tool="git_audit_changed_files",
                error=f"git status failed: {proc.stderr.strip()}",
            )

        changed_files: list[tuple[str, str]] = []
        for raw_line in proc.stdout.splitlines():
            if len(raw_line) < 4:
                continue
            status_code = raw_line[:2]
            raw_path = raw_line[3:].strip()
            if " -> " in raw_path:
                raw_path = raw_path.split(" -> ", 1)[1].strip()
            rel_posix = _normalize_rel_posix(raw_path.strip('"'))
            # Ignore executor's own internal log/state directories if inside workspace
            if rel_posix.startswith((".agent_logs/", ".agent_swe/")):
                continue
            changed_files.append((status_code, rel_posix))

        violations: list[dict[str, str]] = []
        restored: list[str] = []

        for status_code, rel_posix in changed_files:
            allowed, reason = self._is_write_allowed(rel_posix)
            if not allowed:
                violations.append({"path": rel_posix, "status": status_code, "reason": reason})
                if enforce_restore_forbidden:
                    abs_target = (self.workspace_root / rel_posix).resolve(strict=False)
                    if status_code == "??":
                        # Untracked file created in forbidden area (e.g. via run_shell)
                        if abs_target.is_relative_to(self.workspace_root):
                            if abs_target.is_file() or abs_target.is_symlink():
                                abs_target.unlink(missing_ok=True)
                                restored.append(rel_posix)
                            elif abs_target.is_dir():
                                shutil.rmtree(abs_target, ignore_errors=True)
                                restored.append(rel_posix)
                    else:
                        self._run_git(["checkout", "HEAD", "--", rel_posix])
                        restored.append(rel_posix)

        if violations:
            return ToolResult(
                ok=False,
                tool="git_audit_changed_files",
                error=(
                    f"Unauthorized file modifications detected ({len(violations)}): "
                    + ", ".join(v["path"] for v in violations)
                ),
                output=(
                    f"Restored forbidden files: {restored}"
                    if enforce_restore_forbidden
                    else "Audit-only mode (no files reverted)."
                ),
                metadata={"violations": violations, "restored": restored},
            )

        return ToolResult(
            ok=True,
            tool="git_audit_changed_files",
            output=f"Audit passed ({len(changed_files)} permitted changed files).",
            metadata={"changed": [p for _, p in changed_files]},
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

    def git_snapshot(self, message: str = "agentic-swe checkpoint") -> ToolResult:
        """Create a Git checkpoint commit (or return clean HEAD SHA) for state.json binding."""
        head_before = self._run_git(["rev-parse", "HEAD"])
        status = self._run_git(["status", "--porcelain", "-uall"])
        if status.returncode != 0:
            return ToolResult(
                ok=False,
                tool="git_snapshot",
                error=f"Not a valid git repository: {status.stderr.strip()}",
            )

        meaningful_lines = [
            ln
            for ln in status.stdout.splitlines()
            if len(ln) >= 4
            and not _normalize_rel_posix(ln[3:].strip().strip('"')).startswith(
                (".agent_logs/", ".agent_swe/")
            )
        ]

        if meaningful_lines:
            add_proc = self._run_git(
                ["add", "-A", "--", ".", ":(exclude).agent_logs", ":(exclude).agent_swe"]
            )
            if add_proc.returncode != 0:
                return ToolResult(
                    ok=False,
                    tool="git_snapshot",
                    error=f"git add failed: {add_proc.stderr.strip()}",
                )
            diff_cached = self._run_git(["diff", "--cached", "--quiet"])
            if diff_cached.returncode != 0:
                commit_proc = self._run_git(
                    [
                        *self._git_identity_args(),
                        "commit",
                        "-m",
                        message,
                    ]
                )
                if commit_proc.returncode != 0:
                    return ToolResult(
                        ok=False,
                        tool="git_snapshot",
                        error=f"git commit failed: {commit_proc.stderr.strip()}",
                    )

        head_after = self._run_git(["rev-parse", "HEAD"])
        if head_after.returncode != 0:
            return ToolResult(
                ok=False,
                tool="git_snapshot",
                error=f"Failed to resolve HEAD SHA: {head_after.stderr.strip()}",
            )
        sha = head_after.stdout.strip()
        created_new = head_before.returncode != 0 or sha != head_before.stdout.strip()
        return ToolResult(
            ok=True,
            tool="git_snapshot",
            output=f"Checkpoint SHA: {sha}",
            metadata={"commit_sha": sha, "created_new_commit": created_new},
        )

    def git_squash_checkpoint(
        self,
        base_sha: str,
        message: str = "agentic-swe node checkpoint",
        *,
        verified_head: str | None = None,
    ) -> ToolResult:
        """Squash WIPs with a compare-and-swap, without resetting the index or moving files."""

        def failure(error: str) -> ToolResult:
            return ToolResult(ok=False, tool="git_squash_checkpoint", error=error)

        verify = self._run_git(["rev-parse", "--verify", f"{base_sha}^{{commit}}"])
        if verify.returncode:
            return failure(f"Invalid base_sha '{base_sha}': {verify.stderr.strip()}")
        base = verify.stdout.strip()
        head = self._run_git(["rev-parse", "--verify", "HEAD"])
        if head.returncode:
            return failure(f"Failed to resolve HEAD: {head.stderr.strip()}")
        expected = head.stdout.strip()
        if self._run_git(["merge-base", "--is-ancestor", base, expected]).returncode:
            return failure("Checkpoint base is not an ancestor of HEAD.")

        if verified_head is not None:
            # Agent edits and deterministic repairs were already committed before testing.
            # Use the immutable tree that passed, never a fresh git add of the live checkout.
            if (
                expected != verified_head
                or self._run_git(["diff", "--quiet", expected, "--"]).returncode
                or self._run_git(["diff", "--cached", "--quiet", expected, "--"]).returncode
            ):
                return failure("Verification inputs or HEAD changed; run verification again.")
            tree = self._run_git(["rev-parse", f"{verified_head}^{{tree}}"])
        else:
            # Direct callers can request a snapshot of the working tree without a gate.
            staged = self._run_git(
                ["add", "-A", "--", ".", ":(exclude).agent_logs", ":(exclude).agent_swe"]
            )
            if staged.returncode:
                return failure(f"git add failed: {staged.stderr.strip()}")
            tree = self._run_git(["write-tree"])
        parent_tree = self._run_git(["rev-parse", f"{base}^{{tree}}"])
        if tree.returncode or parent_tree.returncode:
            return failure("Could not resolve the checkpoint tree.")
        changed = tree.stdout.strip() != parent_tree.stdout.strip()
        sha = base
        if changed:
            commit = self._run_git(
                [
                    *self._git_identity_args(),
                    "commit-tree",
                    tree.stdout.strip(),
                    "-p",
                    base,
                    "-m",
                    message,
                ]
            )
            if commit.returncode:
                return failure(f"git commit-tree failed: {commit.stderr.strip()}")
            sha = commit.stdout.strip()
        update = self._run_git(["update-ref", "-m", message, "HEAD", sha, expected])
        if update.returncode:
            return failure(f"Cannot advance checkpoint: {update.stderr.strip()}")
        return ToolResult(
            ok=True,
            tool="git_squash_checkpoint",
            output=f"Squashed checkpoint SHA: {sha}",
            metadata={"commit_sha": sha, "created_new_commit": changed, "base_sha": base},
        )

    def git_diff(
        self,
        base_ref: str | None = None,
        paths: list[str] | None = None,
        *,
        include_untracked: bool = True,
    ) -> ToolResult:
        """Compute scrubbed unified diff (plus optional untracked file previews) for blackboard projection."""
        args = ["diff", "--no-color"]
        if base_ref:
            args.append(base_ref)
        else:
            head_ok = self._run_git(["rev-parse", "--verify", "HEAD"]).returncode == 0
            if head_ok:
                args.append("HEAD")
        if paths:
            norm_paths = [_normalize_rel_posix(p) for p in paths if p]
            if norm_paths:
                args.append("--")
                args.extend(norm_paths)

        proc = self._run_git(args)
        if proc.returncode != 0:
            return ToolResult(
                ok=False,
                tool="git_diff",
                error=f"git diff failed: {proc.stderr.strip()}",
            )

        chunks: list[str] = []
        if proc.stdout.strip():
            chunks.append(proc.stdout.rstrip())

        untracked_files: list[str] = []
        if include_untracked:
            ls_args = ["ls-files", "--others", "--exclude-standard"]
            if paths:
                norm_paths = [_normalize_rel_posix(p) for p in paths if p]
                if norm_paths:
                    ls_args.append("--")
                    ls_args.extend(norm_paths)
            ls_proc = self._run_git(ls_args)
            if ls_proc.returncode == 0:
                for raw_p in ls_proc.stdout.splitlines():
                    rel_p = _normalize_rel_posix(raw_p.strip())
                    if not rel_p or rel_p.startswith((".agent_logs/", ".agent_swe/")):
                        continue
                    if self._is_read_denied(rel_p):
                        continue
                    untracked_files.append(rel_p)
                    abs_f = (self.workspace_root / rel_p).resolve(strict=False)
                    if abs_f.is_file() and abs_f.is_relative_to(self.workspace_root):
                        try:
                            raw_bytes = abs_f.read_bytes()
                            if b"\x00" not in raw_bytes[:4096]:
                                preview_lines = raw_bytes.decode(
                                    "utf-8", errors="replace"
                                ).splitlines()
                                added = "\n".join(f"+{ln}" for ln in preview_lines[:200])
                                chunks.append(f"diff --new-file a/{rel_p} b/{rel_p}\n{added}")
                        except OSError:
                            continue

        raw_diff = "\n\n".join(chunks)
        out, truncated, log_path = self._scrub_and_truncate(
            "git_diff", raw_diff, scrub_generic_kv=False
        )
        return ToolResult(
            ok=True,
            tool="git_diff",
            output=out,
            truncated=truncated,
            log_path=log_path,
            metadata={"untracked": untracked_files, "has_diff": bool(raw_diff.strip())},
        )

    def git_rollback(self, commit_sha: str) -> ToolResult:
        """Hard-reset workspace to a checkpoint commit SHA and clean untracked debris."""
        reset_proc = self._run_git(["reset", "--hard", commit_sha])
        if reset_proc.returncode != 0:
            return ToolResult(
                ok=False,
                tool="git_rollback",
                error=f"git reset failed: {reset_proc.stderr.strip()}",
            )
        clean_proc = self._run_git(["clean", "-fd", "-e", ".agent_logs/", "-e", ".agent_swe/"])
        if clean_proc.returncode != 0:
            return ToolResult(
                ok=False,
                tool="git_rollback",
                error=f"git clean failed: {clean_proc.stderr.strip()}",
            )
        return ToolResult(
            ok=True,
            tool="git_rollback",
            output=f"Rolled back workspace to {commit_sha}.",
            metadata={"commit_sha": commit_sha},
        )
