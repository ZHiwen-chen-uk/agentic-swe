"""Secret scrubbing and minimal allowlisted environment construction."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_PROVIDER_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Anthropic keys
    (re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED:ANTHROPIC_KEY]"),
    # OpenAI project / legacy keys
    (re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{20,}\b"), "[REDACTED:OPENAI_KEY]"),
    # Google / Gemini API keys
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"), "[REDACTED:GOOGLE_KEY]"),
    # AWS access key IDs
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED:AWS_KEY]"),
    # GitHub tokens
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED:GITHUB_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED:GITHUB_TOKEN]"),
    # Generic Bearer tokens
    (
        re.compile(r"(?i)(Authorization\s*[:=]\s*Bearer\s+)[A-Za-z0-9._\-]{12,}"),
        r"\1[REDACTED:BEARER_TOKEN]",
    ),
]

# Generic KEY=VALUE secret assignments in env dumps or shell logs (NOT Python code expressions)
_GENERIC_KV_SECRET_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_KEY|SECRET|TOKEN|PASSWORD|PASSWD)[A-Z0-9_]*)"
    r"\s*([=:])\s*(['\"]?)([^\s'\",)\]}]{6,})\3"
)

_BENIGN_TEST_SECRET_VALUES = frozenset(
    {
        "secret",
        "secret-key",
        "secret_key",
        "secretkey",
        "test-key",
        "test_key",
        "test-secret",
        "test_secret",
        "test-token",
        "dummy-key",
        "dummy_key",
        "changeme",
        "password",
        "example",
        "placeholder",
        "your-api-key",
        "your_api_key",
        "[redacted]",
    }
)


def _replace_generic_kv_secret(match: re.Match[str]) -> str:
    key_name, sep, quote, val = match.group(1), match.group(2), match.group(3), match.group(4)
    low_val = val.lower()
    if low_val in _BENIGN_TEST_SECRET_VALUES or low_val.startswith("[redacted"):
        return match.group(0)
    # Never redact Python variable/attribute/type expressions like `secret_key=secret_key` or `secret_key=self.key`
    if not quote:
        if sep == ":" and key_name.islower():
            return match.group(0)
        if (
            "." in val
            or "(" in val
            or val.lower() in ("none", "true", "false", "bytes", "str", "int")
        ):
            return match.group(0)
        if key_name.islower() and re.fullmatch(r"[a-z_][a-z0-9_]*", val):
            return match.group(0)
    return f"{key_name}{sep}{quote}[REDACTED]{quote}"


# Backward-compatible alias for any callers inspecting `_SECRET_PATTERNS`
_SECRET_PATTERNS = _PROVIDER_SECRET_PATTERNS

_SENSITIVE_ENV_SUBSTRINGS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "AUTH",
)

_SAFE_HOST_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOME",
    "LOCALAPPDATA",
    "APPDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "COMMONPROGRAMFILES",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "LANG",
    "LC_ALL",
)


def collect_host_secret_values() -> list[str]:
    """Gather non-empty sensitive host env values (>= 8 chars) for exact scrubbing."""
    secrets: list[str] = []
    for k, v in os.environ.items():
        upper = k.upper()
        if any(marker in upper for marker in _SENSITIVE_ENV_SUBSTRINGS):
            cleaned = v.strip()
            if len(cleaned) >= 8:
                secrets.append(cleaned)
    return secrets


def scrub_secrets(
    text: str,
    *,
    extra_secrets: Iterable[str] | None = None,
    include_host_env_secrets: bool = True,
    scrub_generic_kv: bool = True,
) -> str:
    """Redact credentials and API keys before writing logs or returning to an LLM.

    Set `scrub_generic_kv=False` when returning normal source/test files via `read_file`
    or `git_diff` so real provider keys and host env secrets are still redacted while
    legitimate Python expressions like `secret_key="secret-key"` remain verbatim.
    """
    if not text:
        return text

    result = text
    literals: list[str] = []
    if include_host_env_secrets:
        literals.extend(collect_host_secret_values())
    if extra_secrets:
        literals.extend(s for s in extra_secrets if s and len(s) >= 6)

    # Replace longest literals first to avoid partial matches
    for secret in sorted(set(literals), key=len, reverse=True):
        if secret in result:
            result = result.replace(secret, "[REDACTED:SECRET]")

    for pattern, replacement in _PROVIDER_SECRET_PATTERNS:
        result = pattern.sub(replacement, result)

    if scrub_generic_kv:
        result = _GENERIC_KV_SECRET_RE.sub(_replace_generic_kv_secret, result)

    return result


def build_safe_shell_env(
    *,
    venv_path: str | Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct a minimal, non-interactive, secret-free environment for run_shell."""
    env: dict[str, str] = {}
    for key in _SAFE_HOST_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    # Force non-interactive & deterministic UTF-8 behavior
    env.update(
        {
            "CI": "true",
            "NONINTERACTIVE": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INPUT": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )

    if venv_path is not None:
        vpath = Path(venv_path).resolve()
        bin_dir = vpath / ("Scripts" if os.name == "nt" else "bin")
        if bin_dir.is_dir():
            current_path = env.get("PATH", "")
            env["PATH"] = f"{bin_dir}{os.pathsep}{current_path}" if current_path else str(bin_dir)
            env["VIRTUAL_ENV"] = str(vpath)

    if extra_env:
        for k, v in extra_env.items():
            upper = k.upper()
            if any(marker in upper for marker in _SENSITIVE_ENV_SUBSTRINGS):
                continue
            env[k] = v

    return env


def resolve_console_python(executable: str | None = None) -> str:
    """Resolve `python.exe` when running under Windows GUI `pythonw.exe`.

    Spawning `pytest` or `venv` via `pythonw.exe` detaches from hidden headless consoles,
    causing child CUI tools (e.g. `git.exe`) to flash visible cmd windows and hit
    `WinError 6` / `WinError 50` on inherited invalid standard handles.
    """
    exe = executable or sys.executable
    if os.name == "nt":
        p = Path(exe)
        if p.name.lower() == "pythonw.exe":
            sibling = p.with_name("python.exe")
            if sibling.is_file():
                return str(sibling)
    return exe


def win_subprocess_kwargs(extra_flags: int = 0) -> dict[str, Any]:
    """Return Windows creationflags + SW_HIDE startupinfo to suppress console flashes."""
    if os.name != "nt":
        return {}
    no_window = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    kwargs: dict[str, Any] = {"creationflags": no_window | extra_flags}
    startupinfo_cls = getattr(subprocess, "STARTUPINFO", None)
    if startupinfo_cls is not None:
        si = startupinfo_cls()
        si.dwFlags |= int(getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001))
        si.wShowWindow = int(getattr(subprocess, "SW_HIDE", 0))
        kwargs["startupinfo"] = si
    return kwargs
