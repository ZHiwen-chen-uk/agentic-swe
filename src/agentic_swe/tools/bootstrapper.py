"""Isolated virtual-environment EnvironmentBootstrapper for target workspaces."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from agentic_swe.tools.scrubber import (
    build_safe_shell_env,
    resolve_console_python,
    scrub_secrets,
    win_subprocess_kwargs,
)

_PIP_NETWORK_ENV_KEYS = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
        "PIP_TRUSTED_HOST",
        "PIP_CERT",
        "PIP_CONFIG_FILE",
        "REQUESTS_CA_BUNDLE",
        "SSL_CERT_FILE",
    }
)


class BootstrapResult(BaseModel):
    """Result of creating/verifying an isolated target-project virtual environment."""

    ok: bool
    venv_path: str
    python_exe: str
    pip_exe: str
    created: bool = False
    installed_specs: list[str] = Field(default_factory=list)
    output: str = ""
    error: str | None = None


class EnvironmentBootstrapper:
    """Bootstraps an isolated venv for a target repository using a secret-free environment."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        venv_dir: str | Path | None = None,
        base_python: str | Path | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.venv_dir = (
            Path(venv_dir).resolve()
            if venv_dir is not None
            else (self.workspace_root / ".venv").resolve()
        )
        self.base_python = str(base_python or resolve_console_python())

    def _bin_paths(self) -> tuple[Path, Path]:
        if os.name == "nt":
            scripts = self.venv_dir / "Scripts"
            return scripts / "python.exe", scripts / "pip.exe"
        bin_dir = self.venv_dir / "bin"
        return bin_dir / "python", bin_dir / "pip"

    def install_packages(self, specs: list[str], *, timeout_sec: float = 600.0) -> BootstrapResult:
        """Install requirement strings into the EXISTING target venv (never creates one).

        Network settings the user configured for pip (proxy, index mirror) are passed to this
        one process only; agent shells keep the minimal secret-free environment.
        """
        py_exe, pip_exe = self._bin_paths()
        base = BootstrapResult(
            ok=False, venv_path=str(self.venv_dir), python_exe=str(py_exe), pip_exe=str(pip_exe)
        )
        if not py_exe.is_file():
            return base.model_copy(update={"error": f"Target venv not found at {self.venv_dir}."})
        if not specs:
            return base.model_copy(update={"ok": True})
        network = {
            k: v for k, v in os.environ.items() if k.upper() in _PIP_NETWORK_ENV_KEYS and v.strip()
        }
        env = build_safe_shell_env(venv_path=self.venv_dir)
        env.update(network)  # Deliberately after the sensitive-name filter: needed for pip only.
        try:
            proc = subprocess.run(
                [str(py_exe), "-m", "pip", "install", *specs],
                cwd=str(self.workspace_root),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
                **win_subprocess_kwargs(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return base.model_copy(update={"error": f"pip could not run: {exc}"})
        combined = scrub_secrets((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if proc.returncode != 0:
            return base.model_copy(
                update={
                    "output": combined[-2000:],
                    "error": f"pip install failed: {combined[-600:]}",
                }
            )
        return base.model_copy(
            update={"ok": True, "installed_specs": list(specs), "output": combined[-2000:]}
        )

    def ensure_venv(
        self,
        *,
        install_requirements: bool = False,
        extra_packages: list[str] | None = None,
        timeout_sec: float = 180.0,
    ) -> BootstrapResult:
        """Create venv if missing, then optionally install project requirements safely."""
        py_exe, pip_exe = self._bin_paths()
        created = False
        logs: list[str] = []

        if not py_exe.is_file():
            self.venv_dir.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [self.base_python, "-m", "venv", str(self.venv_dir)],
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
            if proc.returncode != 0:
                return BootstrapResult(
                    ok=False,
                    venv_path=str(self.venv_dir),
                    python_exe=str(py_exe),
                    pip_exe=str(pip_exe),
                    created=False,
                    output=scrub_secrets(proc.stdout),
                    error=scrub_secrets(proc.stderr.strip() or f"venv exited {proc.returncode}"),
                )
            created = True
            logs.append(f"Created isolated venv at {self.venv_dir}")

        installed: list[str] = []
        safe_env = build_safe_shell_env(venv_path=self.venv_dir)

        if install_requirements:
            req_file = self.workspace_root / "requirements.txt"
            pyproject = self.workspace_root / "pyproject.toml"
            install_cmds: list[tuple[str, list[str]]] = []
            if req_file.is_file():
                install_cmds.append(
                    ("requirements.txt", [str(py_exe), "-m", "pip", "install", "-r", str(req_file)])
                )
            elif pyproject.is_file():
                install_cmds.append(
                    ("pyproject.toml", [str(py_exe), "-m", "pip", "install", "-e", "."])
                )
            for pkg in extra_packages or []:
                install_cmds.append((pkg, [str(py_exe), "-m", "pip", "install", pkg]))

            for label, cmd in install_cmds:
                proc = subprocess.run(
                    cmd,
                    cwd=str(self.workspace_root),
                    env=safe_env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_sec,
                    check=False,
                    **win_subprocess_kwargs(),
                )
                combined = scrub_secrets((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                if proc.returncode != 0:
                    return BootstrapResult(
                        ok=False,
                        venv_path=str(self.venv_dir),
                        python_exe=str(py_exe),
                        pip_exe=str(pip_exe),
                        created=created,
                        installed_specs=installed,
                        output="\n".join(logs),
                        error=f"Failed installing '{label}': {combined[:600]}",
                    )
                installed.append(label)
                logs.append(f"Installed {label}")

        return BootstrapResult(
            ok=True,
            venv_path=str(self.venv_dir),
            python_exe=str(py_exe),
            pip_exe=str(pip_exe),
            created=created,
            installed_specs=installed,
            output="\n".join(logs),
        )
