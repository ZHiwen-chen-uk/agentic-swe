"""Shared RunContext dataclass and unified local/Docker executor factory."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.state import ProjectState
from agentic_swe.tools.docker_executor import (
    DockerExecutor,
    DockerSandboxConfig,
    is_docker_available,
)
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy

logger = logging.getLogger(__name__)

ExecutorBackend = Literal["local", "docker", "auto"]


@dataclass
class RunContext:
    """Aggregated runtime handles for a single pipeline execution."""

    run_id: str
    workspace_root: Path
    run_dir: Path
    state_path: Path
    events_path: Path
    tool_log_dir: Path
    state: ProjectState
    event_bus: EventBus
    admin_exec: LocalExecutor
    baseline_sha: str


def build_role_executor(
    workspace_root: Path,
    *,
    policy: ExecutorPolicy,
    backend: ExecutorBackend = "local",
    docker_image: str = "python:3.12-slim",
    log_dir: Path | None = None,
    venv_path: Path | None = None,
    extra_env: dict[str, str] | None = None,
    mcp_bridge: Any = None,
) -> LocalExecutor:
    """Instantiate a LocalExecutor or container-hardened DockerExecutor for a role turn.

    - `local`: always returns `LocalExecutor` (100% backward-compatible default).
    - `docker`: always returns `DockerExecutor` with kernel-enforced `:ro` overlays.
    - `auto`: uses `DockerExecutor` for shell-enabled roles when Docker daemon is reachable,
      falling back safely to `LocalExecutor` otherwise.
    """
    use_docker = False
    if backend == "docker":
        use_docker = True
    elif backend == "auto" and policy.allow_shell:
        use_docker = is_docker_available()
        if not use_docker:
            logger.debug("Docker daemon unavailable under backend='auto'; using LocalExecutor.")

    if use_docker:
        return DockerExecutor(
            workspace_root,
            policy=policy,
            sandbox_config=DockerSandboxConfig(image=docker_image),
            log_dir=log_dir,
            venv_path=venv_path,
            extra_env=extra_env,
            mcp_bridge=mcp_bridge,
        )

    return LocalExecutor(
        workspace_root,
        policy=policy,
        log_dir=log_dir,
        venv_path=venv_path,
        extra_env=extra_env,
        mcp_bridge=mcp_bridge,
    )
