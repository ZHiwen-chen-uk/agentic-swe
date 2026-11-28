"""Container-hardened DockerExecutor implementing Defense Layer #3 (:ro bind mounts).

Key security invariants (ARCHITECTURE_v2.md §2.4):
- Shell commands run inside an ephemeral, auto-removed Docker container (`--rm --init`)
  with air-gapped networking (`--network none`), memory/CPU/PID limits, and minimal
  secret-free environment variables (never inherits host LLM API keys).
- Role-scoped kernel-enforced read-only (`:ro`) overlay bind mounts:
  - `coder`: mounts `tests/` (and any `write_denylist` entries) as `:ro` inside `/workspace`,
    making test tampering physically impossible at the OS kernel level.
  - `tester`: mounts `src/` and all locked contract test files (`write_denylist`) as `:ro`.
  - Read-only roles (`architect`, `critic`): shell disabled by policy; mount is `:ro`.
- Timeout triggers forced `docker rm -f <container_name>` cleanup (zero orphan containers).
"""

from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, Field

from agentic_swe.tools.executor import LocalExecutor, _normalize_rel_posix
from agentic_swe.tools.schemas import ExecutorPolicy, ToolResult
from agentic_swe.tools.scrubber import win_subprocess_kwargs


class DockerSandboxConfig(BaseModel):
    """Resource and isolation settings for DockerExecutor containers."""

    image: str = Field(default="python:3.12-slim", min_length=1)
    container_workdir: str = "/workspace"
    network_mode: str = "none"
    memory_limit: str = "2g"
    cpus: float = Field(default=2.0, gt=0.0)
    pids_limit: int = Field(default=256, gt=0)
    read_only_mounts: list[str] = Field(default_factory=list)
    extra_env: dict[str, str] = Field(default_factory=dict)
    docker_bin: str = "docker"
    shell_entrypoint: str = "sh"


def is_docker_available(docker_bin: str = "docker") -> bool:
    """Return True if the Docker CLI is on PATH and the daemon responds to `docker info`."""
    exe = shutil.which(docker_bin)
    if not exe:
        return False
    try:
        proc = subprocess.run(
            [exe, "info", "--format", "{{.ServerVersion}}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **win_subprocess_kwargs(),
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class DockerExecutor(LocalExecutor):
    """Hardened executor running shell commands in isolated Docker containers with :ro overlays."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        policy: ExecutorPolicy | None = None,
        sandbox_config: DockerSandboxConfig | None = None,
        log_dir: str | Path | None = None,
        venv_path: str | Path | None = None,
        extra_secrets: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            workspace_root,
            policy=policy,
            log_dir=log_dir,
            venv_path=venv_path,
            extra_secrets=extra_secrets,
            extra_env=extra_env,
        )
        self.sandbox_config = sandbox_config or DockerSandboxConfig()

    def _compute_ro_relative_paths(self) -> list[str]:
        """Determine relative paths that MUST be mounted read-only (:ro) for the active role."""
        ro_paths: list[str] = []
        seen: set[str] = set()

        def _add(rel: str) -> None:
            norm = _normalize_rel_posix(rel).rstrip("/")
            if not norm or norm == "." or norm in seen:
                return
            resolved = (self.workspace_root / norm).resolve(strict=False)
            if not resolved.is_relative_to(self.workspace_root):
                return
            if resolved.exists():
                seen.add(norm)
                ro_paths.append(norm)

        # Defense Layer #3: kernel-enforced :ro mounts by role
        if self.policy.role == "coder":
            _add("tests")
        elif self.policy.role == "tester":
            _add("src")

        for denied in self.policy.write_denylist:
            if not any(ch in denied for ch in ("*", "?", "[")):
                _add(denied)

        for extra_ro in self.sandbox_config.read_only_mounts:
            _add(extra_ro)

        return ro_paths

    def build_docker_command(
        self,
        command: str,
        *,
        container_name: str,
        cwd: str | None = None,
    ) -> tuple[list[str], list[str]]:
        """Construct the deterministic `docker run` CLI invocation and list of :ro mounts."""
        cfg = self.sandbox_config
        ws_posix = str(self.workspace_root)
        container_root = cfg.container_workdir.rstrip("/") or "/workspace"

        container_cwd = container_root
        if cwd is not None:
            resolved_cwd, rel_cwd = self._resolve_workspace_path(cwd)
            if not resolved_cwd.is_dir():
                raise FileNotFoundError(f"Working directory not found: '{cwd}'.")
            if rel_cwd and rel_cwd != ".":
                container_cwd = PurePosixPath(container_root, rel_cwd).as_posix()

        root_mode = "rw" if self.policy.write_allowlist else "ro"
        cmd: list[str] = [
            cfg.docker_bin,
            "run",
            "--rm",
            "--init",
            "--name",
            container_name,
            "--network",
            cfg.network_mode,
            "--memory",
            cfg.memory_limit,
            "--cpus",
            str(cfg.cpus),
            "--pids-limit",
            str(cfg.pids_limit),
            "--security-opt",
            "no-new-privileges:true",
            "-w",
            container_cwd,
            "-v",
            f"{ws_posix}:{container_root}:{root_mode}",
        ]

        ro_rels: list[str] = []
        if root_mode == "rw":
            ro_rels = self._compute_ro_relative_paths()
            for rel in ro_rels:
                host_target = str((self.workspace_root / rel).resolve())
                container_target = PurePosixPath(container_root, rel).as_posix()
                cmd.extend(["-v", f"{host_target}:{container_target}:ro"])

        # Minimal non-interactive, secret-free container env vars
        container_env: dict[str, str] = {
            "CI": "true",
            "NONINTERACTIVE": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INPUT": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": f"{container_root}/src:{container_root}",
        }
        sensitive_markers = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")
        for src_env in (self.extra_env, cfg.extra_env):
            for k, v in src_env.items():
                if any(m in k.upper() for m in sensitive_markers):
                    continue
                if k == "PYTHONPATH":
                    # Avoid leaking host Windows paths into Linux container PYTHONPATH
                    continue
                container_env[k] = v

        for k, v in sorted(container_env.items()):
            cmd.extend(["-e", f"{k}={v}"])

        cmd.extend([cfg.image, cfg.shell_entrypoint, "-lc", command])
        return cmd, ro_rels

    def _force_remove_container(self, container_name: str) -> None:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [self.sandbox_config.docker_bin, "rm", "-f", container_name],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
                **win_subprocess_kwargs(),
            )

    def run_shell(
        self,
        command: str,
        timeout_sec: float | None = None,
        cwd: str | None = None,
    ) -> ToolResult:
        """Execute a non-interactive shell command inside an ephemeral Docker sandbox."""
        if not self.policy.allow_shell:
            return ToolResult(
                ok=False,
                tool="run_shell",
                error=f"Shell execution is disabled for role '{self.policy.role}'.",
            )

        for pat in self.policy.forbidden_shell_patterns:
            if re.search(pat, command):
                return ToolResult(
                    ok=False,
                    tool="run_shell",
                    error=f"Command blocked by safety policy pattern: {pat}",
                )

        container_name = f"agentic-swe-{self.policy.role}-{uuid.uuid4().hex[:10]}"
        try:
            docker_cmd, ro_mounts = self.build_docker_command(
                command, container_name=container_name, cwd=cwd
            )
        except (PermissionError, FileNotFoundError) as exc:
            return ToolResult(ok=False, tool="run_shell", error=str(exc))

        effective_timeout = (
            timeout_sec if timeout_sec is not None else self.policy.shell_timeout_sec
        )

        try:
            proc: subprocess.Popen[Any] = subprocess.Popen(
                docker_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **win_subprocess_kwargs(),
            )
        except OSError as exc:
            return ToolResult(
                ok=False,
                tool="run_shell",
                error=f"Failed to launch Docker CLI '{self.sandbox_config.docker_bin}': {exc}",
            )

        timed_out = False
        raw_output = ""
        try:
            raw_output, _ = proc.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._force_remove_container(container_name)
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                raw_output, _ = proc.communicate(timeout=5)

        exit_code = proc.returncode if proc.returncode is not None else -1
        out, truncated, log_path = self._scrub_and_truncate(
            "run_shell", raw_output or "", always_persist_log=True
        )

        meta = {
            "timed_out": timed_out,
            "backend": "docker",
            "image": self.sandbox_config.image,
            "container_name": container_name,
            "read_only_mounts": ro_mounts,
        }

        if timed_out:
            return ToolResult(
                ok=False,
                tool="run_shell",
                output=out,
                error=(
                    f"Docker command timed out after {effective_timeout}s and container "
                    f"'{container_name}' was force-removed."
                ),
                exit_code=exit_code,
                truncated=truncated,
                log_path=log_path,
                metadata=meta,
            )

        return ToolResult(
            ok=(exit_code == 0),
            tool="run_shell",
            output=out,
            error=None if exit_code == 0 else f"Docker command exited with code {exit_code}.",
            exit_code=exit_code,
            truncated=truncated,
            log_path=log_path,
            metadata=meta,
        )
