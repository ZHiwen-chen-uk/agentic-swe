"""Typed tool arguments, ToolResult envelope, and role-scoped ExecutorPolicy."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_swe.core.llm_router import ToolDefinition

AgentRole = Literal["architect", "critic", "coder", "tester", "librarian"]

DEFAULT_READ_DENYLIST: list[str] = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "secrets",
    "secrets/**",
    ".git/config",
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
    forbidden_shell_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_FORBIDDEN_SHELL_PATTERNS)
    )
    shell_timeout_sec: float = Field(default=60.0, gt=0.0)
    max_output_chars: int = Field(default=12_000, gt=200)
    head_chars: int = Field(default=4_000, gt=50)
    tail_chars: int = Field(default=6_000, gt=50)
    small_file_overwrite_max_lines: int = Field(default=150, gt=0)
    failed_replace_unlock_threshold: int = Field(default=2, gt=0)

    @classmethod
    def for_role(
        cls,
        role: AgentRole,
        *,
        target_files: list[str] | None = None,
        write_denylist: list[str] | None = None,
        extra_read_denylist: list[str] | None = None,
        shell_timeout_sec: float = 60.0,
    ) -> ExecutorPolicy:
        deny = list(DEFAULT_READ_DENYLIST)
        if extra_read_denylist:
            deny.extend(extra_read_denylist)
        w_deny = list(write_denylist or [])

        if role in ("architect", "critic"):
            return cls(
                role=role,
                write_allowlist=[],
                write_denylist=w_deny,
                target_files=None,
                read_denylist=deny,
                allow_shell=False,
                shell_timeout_sec=shell_timeout_sec,
            )
        if role == "coder":
            return cls(
                role="coder",
                write_allowlist=["src"],
                write_denylist=w_deny,
                target_files=target_files,
                read_denylist=deny,
                allow_shell=True,
                shell_timeout_sec=shell_timeout_sec,
            )
        if role == "tester":
            return cls(
                role="tester",
                write_allowlist=["tests"],
                write_denylist=w_deny,
                target_files=target_files,
                read_denylist=deny,
                allow_shell=True,
                shell_timeout_sec=shell_timeout_sec,
            )
        if role == "librarian":
            return cls(
                role="librarian",
                write_allowlist=["docs", "wiki"],
                write_denylist=w_deny,
                target_files=target_files,
                read_denylist=deny,
                allow_shell=False,
                shell_timeout_sec=shell_timeout_sec,
            )
        raise ValueError(f"Unsupported role: {role}")


# === Typed Tool Input Schemas ===


class ReadFileArgs(BaseModel):
    path: str = Field(..., description="Relative file path inside the workspace.")
    start_line: int = Field(default=1, ge=1, description="1-based inclusive start line.")
    end_line: int = Field(default=200, ge=1, description="1-based inclusive end line (max 400 lines per call).")


class ListDirArgs(BaseModel):
    path: str = Field(default=".", description="Relative directory path inside workspace.")
    max_depth: int = Field(default=2, ge=1, le=5, description="Maximum recursion depth.")


class RipgrepSearchArgs(BaseModel):
    pattern: str = Field(..., min_length=1, description="Regex or literal search pattern.")
    path: str = Field(default=".", description="Relative file or directory to search.")
    glob: str | None = Field(default=None, description="Optional filename glob filter, e.g. '*.py'.")
    max_results: int = Field(default=50, ge=1, le=200, description="Maximum matching lines to return.")


class SearchReplaceArgs(BaseModel):
    path: str = Field(..., description="Relative path of existing file to modify.")
    old_text: str = Field(..., min_length=1, description="Exact unique snippet to find and replace.")
    new_text: str = Field(..., description="Replacement snippet.")


class CreateFileArgs(BaseModel):
    path: str = Field(..., description="Relative path of new file to create (must not already exist).")
    content: str = Field(..., description="Full content of the new file.")


class OverwriteFileArgs(BaseModel):
    path: str = Field(..., description="Relative path of file to overwrite (restricted escape hatch).")
    content: str = Field(..., description="Full replacement content.")
    reason: str = Field(default="", description="Brief justification for full overwrite.")


class RunShellArgs(BaseModel):
    command: str = Field(..., min_length=1, description="Non-interactive shell command to execute.")
    timeout_sec: float | None = Field(default=None, gt=0.0, le=600.0, description="Optional command timeout.")
    cwd: str | None = Field(default=None, description="Optional relative working directory inside workspace.")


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
