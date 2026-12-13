"""Typed tool arguments, ToolResult envelope, and role-scoped ExecutorPolicy."""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
from pathlib import PurePath
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_swe.core.llm_router import ToolDefinition

AgentRole = Literal["architect", "critic", "coder", "tester", "librarian"]

# These files control test discovery/imports and must not be authored by a test worker.
TEST_INFRASTRUCTURE_NAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pyproject.toml",
        "setup.cfg",
        "tox.ini",
        "sitecustomize.py",
        "usercustomize.py",
        "__init__.py",
    }
)


def is_test_infrastructure(path: str) -> bool:
    return path.replace("\\", "/").rsplit("/", 1)[-1].lower() in TEST_INFRASTRUCTURE_NAMES


# Shared exclusion policy enforced consistently across executor, RepoMap, and ContextPacker.
DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "dist",
        "build",
        ".agent_workspace",
        ".agent_logs",
        ".agent_swe",
        "worktrees",
    }
)

DEFAULT_READ_DENYLIST: list[str] = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_ed25519",
    "secrets",
    "secrets/**",
    ".git/config",
    ".agent_workspace",
    ".agent_workspace/**",
    ".agent_logs",
    ".agent_logs/**",
    ".agent_swe",
    ".agent_swe/**",
    "desktop_profile",
    "desktop_profile*",
    "desktop_profile*/**",
    "Local State",
    "Cookies",
    "Login Data",
    "History",
    "Web Data",
    "*.sqlite",
    "*.sqlite3",
    "*.db",
]

DEFAULT_FORBIDDEN_SHELL_PATTERNS: list[str] = [
    r"(?i)\brm\s+-[a-z]*r[a-z]*f\s+(/|[A-Za-z]:\\)",
    r"(?i)\bremove-item\b.*-recurse.*([A-Za-z]:\\|/)\s*$",
    r"(?i)\bformat\s+[A-Za-z]:",
    r"(?i)\bgit\s+push\s+.*--force",
    r"(?i)\bshutdown\b",
    r"(?i)\bcurl\b.*\|\s*(sh|bash|pwsh|powershell)",
    r"(?i)\biwr\b.*\|\s*iex\b",
]

DEFAULT_ALLOWED_SHELL_PREFIXES: list[str] = [
    "pytest",
    "python -m pytest",
    "python3 -m pytest",
    "ruff",
    "python -m ruff",
    "mypy",
    "python -m mypy",
    "python -m py_compile",
    "git status",
    "git diff",
    "git log",
    "git rev-parse",
]

_SHELL_CHAIN_METACHARS_RE = re.compile(r"(&&|\|\||[;|`<>]|\$\(|\r|\n)")


def is_excluded_dir_name(name: str) -> bool:
    """Return True if a directory name belongs to excluded runtime/build/profile trees."""
    return name in DEFAULT_SKIP_DIRS or name.startswith("desktop_profile")


def is_path_read_denied(rel_posix: str, denylist: list[str] | None = None) -> bool:
    """Canonical path read-denylist matcher shared by executor, RepoMap, and ContextPacker."""
    if not rel_posix or rel_posix == ".":
        return False
    norm = rel_posix.replace("\\", "/").removeprefix("./")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    filename = parts[-1]
    effective_list = DEFAULT_READ_DENYLIST if denylist is None else denylist
    for pattern in effective_list:
        pat = pattern.strip().replace("\\", "/").removeprefix("./")
        if not pat:
            continue
        base_pat = pat[:-3] if pat.endswith("/**") else pat.rstrip("/")
        if (
            fnmatch.fnmatch(norm, pat)
            or fnmatch.fnmatch(filename, pat)
            or norm == base_pat
            or (base_pat and norm.startswith(base_pat + "/"))
            or any(
                fnmatch.fnmatch(seg, pat) or (base_pat and fnmatch.fnmatch(seg, base_pat))
                for seg in parts
            )
        ):
            return True
    return False


def _normalize_shell_executable(token: str) -> str:
    """Normalize an executable path/token (e.g. '.venv/Scripts/python.exe' -> 'python')."""
    base = PurePath(token.replace("\\", "/")).name.lower()
    for suffix in (".exe", ".cmd", ".bat", ".ps1"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if re.fullmatch(r"python3(?:\.\d+)*", base):
        return "python"
    return base


# Benchmark mode: agents must not fetch anything (an upstream fix, a newer package). These are
# the common ways; NETWORK_OFF_ENV additionally points every proxy-aware client at a dead port.
NETWORK_BLOCK_MARKER = "[network-blocked]"
# A bare URL is not blocked: `requests.Request("GET", "http://x").prepare()` is a legitimate
# offline reproduction. Requests that really go out fail on NETWORK_OFF_ENV's dead proxy.
NETWORK_COMMAND_PATTERNS: tuple[str, ...] = (
    r"\b(?:curl|wget|aria2c|scp|rsync|ssh)\b",
    r"\b(?:Invoke-WebRequest|Invoke-RestMethod|iwr|irm|Start-BitsTransfer)\b",
    r"\bgit\b[^\n]*?\b(?:clone|fetch|pull|ls-remote|submodule\s+update)\b",
    r"\bpip3?\b[^\n]*?\b(?:install|download)\b",
    r"\buv\s+(?:add|sync|pip\s+install)\b",
    r"\b(?:conda|mamba|npm|pnpm|yarn)\s+(?:install|add)\b",
)
NETWORK_OFF_ENV: dict[str, str] = {
    "HTTP_PROXY": "http://127.0.0.1:9",
    "HTTPS_PROXY": "http://127.0.0.1:9",
    "ALL_PROXY": "http://127.0.0.1:9",
    "http_proxy": "http://127.0.0.1:9",
    "https_proxy": "http://127.0.0.1:9",
    "NO_PROXY": "",
    "no_proxy": "",
    "PIP_NO_INDEX": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
}


def validate_shell_command_policy(command: str, policy: ExecutorPolicy) -> str | None:
    """Validate a shell command against role allow_shell, denylist, and optional allowlist mode.

    Returns an error message if blocked, or `None` if permitted.
    """
    if not policy.allow_shell:
        return f"Shell execution is disabled for role '{policy.role}'."

    for pat in policy.forbidden_shell_patterns:
        if re.search(pat, command):
            return f"Command blocked by safety policy pattern: {pat}"

    if policy.deny_network:
        for pat in NETWORK_COMMAND_PATTERNS:
            if re.search(pat, command, re.IGNORECASE):
                return (
                    f"{NETWORK_BLOCK_MARKER} Network access is disabled here (matched "
                    f"{pat!r}). Work only with the checked-out repository and the installed "
                    "environment; do not download code, packages or upstream fixes."
                )

    if not policy.shell_allowlist_mode:
        return None

    stripped = command.strip()
    if not stripped:
        return "Empty command rejected under shell_allowlist_mode."

    if _SHELL_CHAIN_METACHARS_RE.search(stripped):
        return (
            "Shell command chaining/redirection metacharacters (&&, ||, ;, |, <, >, $(), backticks) "
            "are blocked when shell_allowlist_mode=True."
        )

    try:
        tokens = shlex.split(stripped, posix=(os.name != "nt"))
    except ValueError as exc:
        return f"Unparseable shell command blocked under shell_allowlist_mode: {exc}"

    if not tokens:
        return "Empty command rejected under shell_allowlist_mode."

    norm_tokens = [_normalize_shell_executable(tokens[0]), *[t.strip("\"'") for t in tokens[1:]]]
    for raw_prefix in policy.allowed_shell_prefixes:
        pref_tokens = shlex.split(raw_prefix.strip(), posix=True)
        if not pref_tokens:
            continue
        norm_pref = [_normalize_shell_executable(pref_tokens[0]), *pref_tokens[1:]]
        if len(norm_tokens) >= len(norm_pref) and [
            t.lower() for t in norm_tokens[: len(norm_pref)]
        ] == [p.lower() for p in norm_pref]:
            return None

    return (
        f"Command '{stripped[:120]}' is not in allowed_shell_prefixes (shell_allowlist_mode=True)."
    )


class ToolResult(BaseModel):
    """Unified result contract returned by every BaseExecutor tool."""

    ok: bool
    tool: str
    output: str = ""
    error: str | None = None
    exit_code: int | None = None
    truncated: bool = False
    log_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_llm_text(self) -> str:
        """Compact, structured string passed back into the agent tool message."""
        parts: list[str] = []
        status = "OK" if self.ok else "ERROR"
        header = f"[{self.tool}] {status}"
        if self.exit_code is not None:
            header += f" (exit_code={self.exit_code})"
        parts.append(header)
        if self.error:
            parts.append(f"Error: {self.error}")
        if self.output:
            parts.append(self.output)
        if self.log_path:
            parts.append(f"[full_log: {self.log_path}]")
        return "\n".join(parts)


class ExecutorPolicy(BaseModel):
    """Role-based filesystem & shell permission policy (v2.0 Matrix)."""

    role: str = "coder"
    write_allowlist: list[str] = Field(default_factory=lambda: ["src"])
    write_denylist: list[str] = Field(default_factory=list)
    target_files: list[str] | None = None
    read_denylist: list[str] = Field(default_factory=lambda: list(DEFAULT_READ_DENYLIST))
    allow_shell: bool = True
    shell_allowlist_mode: bool = False
    allowed_shell_prefixes: list[str] = Field(
        default_factory=lambda: list(DEFAULT_ALLOWED_SHELL_PREFIXES)
    )
    forbidden_shell_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_FORBIDDEN_SHELL_PATTERNS)
    )
    shell_timeout_sec: float = Field(default=60.0, gt=0.0)
    max_output_chars: int = Field(default=12_000, gt=200)
    head_chars: int = Field(default=4_000, gt=50)
    tail_chars: int = Field(default=6_000, gt=50)
    small_file_overwrite_max_lines: int = Field(default=150, gt=0)
    failed_replace_unlock_threshold: int = Field(default=2, gt=0)
    allowed_mcp_servers: list[str] | None = None
    # Benchmark mode: block network commands and route proxy-aware clients to a dead port.
    deny_network: bool = False

    @classmethod
    def for_role(
        cls,
        role: AgentRole,
        *,
        target_files: list[str] | None = None,
        write_denylist: list[str] | None = None,
        extra_read_denylist: list[str] | None = None,
        shell_timeout_sec: float = 60.0,
        shell_allowlist_mode: bool = False,
        allowed_shell_prefixes: list[str] | None = None,
        allowed_mcp_servers: list[str] | None = None,
    ) -> ExecutorPolicy:
        deny = list(DEFAULT_READ_DENYLIST)
        if extra_read_denylist:
            deny.extend(extra_read_denylist)
        w_deny = list(write_denylist or [])
        allow_prefixes = (
            list(allowed_shell_prefixes)
            if allowed_shell_prefixes is not None
            else list(DEFAULT_ALLOWED_SHELL_PREFIXES)
        )
        mcp_allow = list(allowed_mcp_servers) if allowed_mcp_servers is not None else None

        if role in ("architect", "critic"):
            return cls(
                role=role,
                write_allowlist=[],
                write_denylist=w_deny,
                target_files=None,
                read_denylist=deny,
                allow_shell=False,
                shell_allowlist_mode=shell_allowlist_mode,
                allowed_shell_prefixes=allow_prefixes,
                shell_timeout_sec=shell_timeout_sec,
                allowed_mcp_servers=mcp_allow,
            )
        if role == "coder":
            return cls(
                role="coder",
                write_allowlist=["src"],
                write_denylist=w_deny,
                target_files=target_files,
                read_denylist=deny,
                allow_shell=True,
                shell_allowlist_mode=shell_allowlist_mode,
                allowed_shell_prefixes=allow_prefixes,
                shell_timeout_sec=shell_timeout_sec,
                allowed_mcp_servers=mcp_allow,
            )
        if role == "tester":
            return cls(
                role="tester",
                write_allowlist=["tests"] if target_files is None or target_files else [],
                write_denylist=[
                    *w_deny,
                    *(f"tests/**/{n}" for n in TEST_INFRASTRUCTURE_NAMES),
                    *(f"tests/{n}" for n in TEST_INFRASTRUCTURE_NAMES),
                ],
                target_files=target_files,
                read_denylist=deny,
                allow_shell=True,
                shell_allowlist_mode=shell_allowlist_mode,
                allowed_shell_prefixes=allow_prefixes,
                shell_timeout_sec=shell_timeout_sec,
                allowed_mcp_servers=mcp_allow,
            )
        if role == "librarian":
            return cls(
                role="librarian",
                write_allowlist=["docs", "wiki"],
                write_denylist=w_deny,
                target_files=target_files,
                read_denylist=deny,
                allow_shell=False,
                shell_allowlist_mode=shell_allowlist_mode,
                allowed_shell_prefixes=allow_prefixes,
                shell_timeout_sec=shell_timeout_sec,
                allowed_mcp_servers=mcp_allow,
            )
        raise ValueError(f"Unsupported role: {role}")


# === Typed Tool Input Schemas ===


class ReadFileArgs(BaseModel):
    path: str = Field(..., description="Relative file path inside the workspace.")
    start_line: int = Field(default=1, ge=1, description="1-based inclusive start line.")
    end_line: int = Field(
        default=200, ge=1, description="1-based inclusive end line (max 400 lines per call)."
    )


class ListDirArgs(BaseModel):
    path: str = Field(default=".", description="Relative directory path inside workspace.")
    max_depth: int = Field(default=2, ge=1, le=5, description="Maximum recursion depth.")


class RipgrepSearchArgs(BaseModel):
    pattern: str = Field(..., min_length=1, description="Regex or literal search pattern.")
    path: str = Field(default=".", description="Relative file or directory to search.")
    glob: str | None = Field(
        default=None, description="Optional filename glob filter, e.g. '*.py'."
    )
    max_results: int = Field(
        default=50, ge=1, le=200, description="Maximum matching lines to return."
    )


class SearchReplaceArgs(BaseModel):
    path: str = Field(..., description="Relative path of existing file to modify.")
    old_text: str = Field(
        ..., min_length=1, description="Exact unique snippet to find and replace."
    )
    new_text: str = Field(..., description="Replacement snippet.")


class CreateFileArgs(BaseModel):
    path: str = Field(
        ..., description="Relative path of new file to create (must not already exist)."
    )
    content: str = Field(..., description="Full content of the new file.")


class OverwriteFileArgs(BaseModel):
    path: str = Field(
        ..., description="Relative path of file to overwrite (restricted escape hatch)."
    )
    content: str = Field(..., description="Full replacement content.")
    reason: str = Field(default="", description="Brief justification for full overwrite.")


class RunShellArgs(BaseModel):
    command: str = Field(..., min_length=1, description="Non-interactive shell command to execute.")
    timeout_sec: float | None = Field(
        default=None, gt=0.0, le=600.0, description="Optional command timeout."
    )
    cwd: str | None = Field(
        default=None, description="Optional relative working directory inside workspace."
    )


_READ_TOOLS: list[tuple[str, str, type[BaseModel]]] = [
    (
        "read_file",
        "Read a paginated line range of a text file with 1-based line numbers.",
        ReadFileArgs,
    ),
    (
        "list_dir",
        "List files and directories inside the workspace up to max_depth.",
        ListDirArgs,
    ),
    (
        "ripgrep_search",
        "Search source files using regex (ripgrep if available, with Python fallback).",
        RipgrepSearchArgs,
    ),
]

_WRITE_TOOLS: list[tuple[str, str, type[BaseModel]]] = [
    (
        "search_and_replace",
        "Safely replace one exact unique text block in an existing file while preserving EOL.",
        SearchReplaceArgs,
    ),
    (
        "create_file",
        "Create a brand-new file inside an allowed write directory.",
        CreateFileArgs,
    ),
    (
        "overwrite_file",
        "Controlled full-file overwrite (only unlocked for small files or after repeated search_and_replace failures).",
        OverwriteFileArgs,
    ),
]

_SHELL_TOOLS: list[tuple[str, str, type[BaseModel]]] = [
    (
        "run_shell",
        "Run a non-interactive shell command with timeout, process-tree cleanup, secret scrubbing, and output truncation.",
        RunShellArgs,
    ),
]

ALL_TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    name: model for name, _, model in (*_READ_TOOLS, *_WRITE_TOOLS, *_SHELL_TOOLS)
}


def get_tool_definitions_for_policy(policy: ExecutorPolicy) -> list[ToolDefinition]:
    """Expose only tools permitted by the agent's ExecutorPolicy."""
    specs = list(_READ_TOOLS)
    if policy.write_allowlist:
        specs.extend(_WRITE_TOOLS)
    if policy.allow_shell:
        specs.extend(_SHELL_TOOLS)

    return [
        ToolDefinition(
            name=name,
            description=desc,
            parameters=arg_model.model_json_schema(),
        )
        for name, desc, arg_model in specs
    ]
