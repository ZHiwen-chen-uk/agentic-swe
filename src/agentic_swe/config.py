"""Path-decoupled configuration and model routing registry for Agentic SWE."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

ProviderType = Literal["openai", "anthropic", "gemini", "openai_compatible"]
MCPTransport = Literal["stdio", "http"]
MCPAllowedRole = Literal["architect", "critic", "coder", "tester", "librarian"]
_MCP_ALIAS_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")


_DEFAULT_BILLING_URLS: dict[str, str] = {
    "openai": "https://platform.openai.com/settings/organization/billing/overview",
    "anthropic": "https://console.anthropic.com/settings/billing",
    "gemini": "https://aistudio.google.com/spend",
}

_STANDARD_KEY_ENVS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


class ModelPricing(BaseModel):
    """Per-1M-token USD pricing for cost tracking and budget enforcement."""

    input: float = Field(default=0.0, ge=0.0)
    output: float = Field(default=0.0, ge=0.0)
    cache_read: float = Field(default=0.0, ge=0.0)
    cache_write: float = Field(default=0.0, ge=0.0)


class ModelBillingConfig(BaseModel):
    """Optional billing metadata for dashboard balance calibration and console links."""

    account_group: str | None = None
    billing_url: str | None = None
    currency: str = "USD"
    monthly_budget_usd: float | None = Field(default=None, ge=0.0)
    warn_threshold_usd: float | None = Field(default=None, ge=0.0)


class ModelConfig(BaseModel):
    """Configuration for a single model endpoint."""

    alias: str = ""
    provider: ProviderType
    model_id: str
    api_key_env: str = ""
    base_url: str | None = None
    base_url_env: str | None = None
    max_context_tokens: int = Field(default=128_000, gt=0)
    supports_tools: bool = True
    supports_reasoning: bool = False
    supports_prompt_cache: bool = False
    pricing_per_1m: ModelPricing = Field(default_factory=ModelPricing)
    billing: ModelBillingConfig = Field(default_factory=ModelBillingConfig)

    def resolve_api_key_env(self) -> str:
        """Return explicit api_key_env, or auto-inherit the vendor's standard env var."""
        if self.api_key_env.strip():
            return self.api_key_env.strip()
        if self.provider in _STANDARD_KEY_ENVS:
            return _STANDARD_KEY_ENVS[self.provider]
        base = (self.resolve_base_url() or "").lower()
        if "deepseek.com" in base:
            return "DEEPSEEK_API_KEY"
        if "openrouter.ai" in base:
            return "OPENROUTER_API_KEY"
        if "siliconflow" in base:
            return "SILICONFLOW_API_KEY"
        return ""

    def resolve_api_key(self) -> str | None:
        env_name = self.resolve_api_key_env()
        if not env_name:
            return None
        val = os.environ.get(env_name, "").strip()
        return val or None

    def resolve_base_url(self) -> str | None:
        if self.base_url_env:
            env_val = os.environ.get(self.base_url_env, "").strip()
            if env_val:
                return env_val.rstrip("/")
        return self.base_url.rstrip("/") if self.base_url else None

    def is_local_free(self) -> bool:
        p = self.pricing_per_1m
        zero_cost = p.input == 0.0 and p.output == 0.0 and p.cache_read == 0.0 and p.cache_write == 0.0
        if not zero_cost:
            return False
        base = (self.resolve_base_url() or "").lower()
        return self.provider == "openai_compatible" and (
            not base or "127.0.0.1" in base or "localhost" in base or "::1" in base
        )

    def resolve_account_id(self) -> str:
        """Group models sharing the same provider wallet/API key into one billing account."""
        if self.billing.account_group:
            return self.billing.account_group.strip()
        if self.provider in _STANDARD_KEY_ENVS:
            std_env = _STANDARD_KEY_ENVS[self.provider]
            if not self.api_key_env or self.api_key_env == std_env:
                return self.provider
            return f"{self.provider}:{self.api_key_env.lower()}"
        base = (self.resolve_base_url() or "").lower()
        if "openrouter.ai" in base:
            return "openrouter"
        if "deepseek.com" in base:
            return "deepseek"
        if "siliconflow" in base:
            return "siliconflow"
        if "127.0.0.1" in base or "localhost" in base or "::1" in base:
            return "local"
        return self.alias or self.model_id

    def resolve_billing_url(self) -> str | None:
        """Resolve the official provider billing console URL for one-click dashboard navigation."""
        if self.billing.billing_url:
            return self.billing.billing_url.strip()
        if self.provider in _DEFAULT_BILLING_URLS:
            return _DEFAULT_BILLING_URLS[self.provider]
        base = (self.resolve_base_url() or "").lower()
        if "openrouter.ai" in base:
            return "https://openrouter.ai/credits"
        if "deepseek.com" in base:
            return "https://platform.deepseek.com/usage"
        if "siliconflow" in base:
            return "https://cloud.siliconflow.cn/expensebill"
        return None


class RoleRouteConfig(BaseModel):
    """Routing policy for an agent role (primary model + ordered fallbacks)."""

    primary: str
    fallbacks: list[str] = Field(default_factory=list)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8192, gt=0)


class RouterDefaults(BaseModel):
    """Global defaults for LLM calls."""

    timeout_sec: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0)
    backoff_base_sec: float = Field(default=1.0, gt=0.0)
    backoff_max_sec: float = Field(default=20.0, gt=0.0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class ModelsRegistry(BaseModel):
    """Validated view of models.yaml."""

    defaults: RouterDefaults = Field(default_factory=RouterDefaults)
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    roles: dict[str, RoleRouteConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_references(self) -> ModelsRegistry:
        for alias, cfg in self.models.items():
            cfg.alias = alias
        for role_name, route in self.roles.items():
            if route.primary not in self.models:
                raise ValueError(
                    f"Role '{role_name}' references unknown primary model '{route.primary}'."
                )
            for fb in route.fallbacks:
                if fb not in self.models:
                    raise ValueError(
                        f"Role '{role_name}' references unknown fallback model '{fb}'."
                    )
        return self

    def get_model(self, alias: str) -> ModelConfig:
        if alias not in self.models:
            raise KeyError(f"Unknown model alias '{alias}'. Available: {sorted(self.models)}")
        return self.models[alias]

    def get_role_chain(self, role: str) -> list[ModelConfig]:
        """Return ordered [primary, *fallbacks] ModelConfig chain for a role."""
        if role not in self.roles:
            raise KeyError(f"Unknown agent role '{role}'. Available: {sorted(self.roles)}")
        route = self.roles[role]
        seen: set[str] = set()
        chain: list[ModelConfig] = []
        for alias in [route.primary, *route.fallbacks]:
            if alias not in seen:
                seen.add(alias)
                chain.append(self.models[alias])
        return chain

    def to_yaml_dict(self) -> dict[str, object]:
        """Serialize registry cleanly into the standard models.yaml dictionary format."""
        models_out: dict[str, object] = {}
        for alias, cfg in self.models.items():
            models_out[alias] = cfg.model_dump(exclude={"alias"}, exclude_none=True)
        roles_out: dict[str, object] = {}
        for role_name, route in self.roles.items():
            roles_out[role_name] = route.model_dump(exclude_none=True)
        return {
            "defaults": self.defaults.model_dump(),
            "models": models_out,
            "roles": roles_out,
        }

    def save_yaml(self, path: str | Path) -> Path:
        """Persist current models & role routes atomically to models.yaml."""
        target = Path(path).resolve()
        tmp = target.with_suffix(target.suffix + ".tmp")
        header = (
            "# Agentic SWE Model Routing & Pricing Configuration\n"
            "# Managed by Cockpit Role Assignment or manual edit.\n\n"
        )
        dumped = yaml.safe_dump(
            self.to_yaml_dict(),
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
        tmp.write_text(header + dumped, encoding="utf-8")
        tmp.replace(target)
        return target


class StoragePaths(BaseModel):
    """All runtime paths decoupled from source code."""

    project_root: Path
    workspace_root: Path
    log_dir: Path
    rag_dir: Path
    global_wiki_dir: Path

    def ensure_dirs(self) -> None:
        for d in (self.workspace_root, self.log_dir, self.rag_dir, self.global_wiki_dir):
            d.mkdir(parents=True, exist_ok=True)


class SafetySettings(BaseModel):
    """Execution guardrails and truncation thresholds."""

    default_budget_usd: float = Field(default=2.0, gt=0.0)
    shell_timeout_sec: float = Field(default=60.0, gt=0.0)
    shell_allowlist_mode: bool = False
    executor_backend: Literal["local", "docker", "auto"] = "local"
    docker_image: str = "python:3.12-slim"
    max_steps: int = Field(default=25, gt=0)
    max_output_chars: int = Field(default=12_000, gt=200)
    head_chars: int = Field(default=4_000, gt=50)
    tail_chars: int = Field(default=6_000, gt=50)
    small_file_overwrite_max_lines: int = Field(default=150, gt=0)
    failed_replace_unlock_threshold: int = Field(default=2, gt=0)


class OrchestratorSettings(BaseModel):
    """Macro/micro loop limits and circuit-breaker thresholds for Phase 2 pipeline."""

    max_fix_rounds: int = Field(default=5, ge=1)
    max_replans: int = Field(default=2, ge=0)
    max_plan_validation_retries: int = Field(default=2, ge=0)
    max_consecutive_same_error: int = Field(default=3, ge=2)
    oscillation_window: int = Field(default=6, ge=3)
    max_no_progress_rounds: int = Field(default=2, ge=2)
    max_node_duration_sec: float = Field(default=1800.0, gt=0.0)
    max_coder_phase_sec: float = Field(default=600.0, gt=0.0)
    max_tester_phase_sec: float = Field(default=600.0, gt=0.0)
    max_critic_phase_sec: float = Field(default=600.0, gt=0.0)
    max_arbitration_phase_sec: float = Field(default=600.0, gt=0.0)
    require_plan_approval: bool = False
    coder_context_budget_chars: int = Field(default=24_000, gt=500)
    tester_context_budget_chars: int = Field(default=16_000, gt=500)


def _default_mcp_roles() -> list[MCPAllowedRole]:
    return ["architect", "critic", "coder"]


class MCPServerConfig(BaseModel):
    """Configuration for a single external MCP Server (Direction A client target)."""

    alias: str = ""
    transport: MCPTransport = "stdio"
    enabled: bool = True
    command: str = ""
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    env_allowlist: list[str] = Field(default_factory=list)
    url: str | None = None
    headers_env: dict[str, str] = Field(default_factory=dict)
    allowed_roles: list[MCPAllowedRole] = Field(default_factory=_default_mcp_roles)
    tool_allowlist: list[str] = Field(default_factory=list)
    tool_denylist: list[str] = Field(default_factory=list)
    timeout_sec: float = Field(default=30.0, gt=0.0, le=300.0)

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> MCPServerConfig:
        if self.transport == "stdio" and self.enabled and not self.command.strip():
            raise ValueError(
                f"MCP server '{self.alias or '<unnamed>'}' uses transport='stdio' "
                "and must specify a non-empty 'command'."
            )
        if self.transport == "http" and self.enabled and not (self.url and self.url.strip()):
            raise ValueError(
                f"MCP server '{self.alias or '<unnamed>'}' uses transport='http' "
                "and must specify a non-empty 'url'."
            )
        return self


class MCPRegistry(BaseModel):
    """Validated view of optional `mcp_servers.yaml`."""

    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_aliases(self) -> MCPRegistry:
        for alias, cfg in self.servers.items():
            if not _MCP_ALIAS_RE.fullmatch(alias):
                raise ValueError(
                    f"Invalid MCP server alias '{alias}': must match ^[a-zA-Z0-9_-]{{1,32}}$."
                )
            if "__" in alias:
                raise ValueError(
                    f"Invalid MCP server alias '{alias}': double underscore '__' is reserved."
                )
            cfg.alias = alias
        return self

    def servers_for_role(self, role: str) -> list[MCPServerConfig]:
        """Return deterministically sorted enabled MCP servers permitted for `role`."""
        return [
            cfg
            for _alias, cfg in sorted(self.servers.items(), key=lambda item: item[0])
            if cfg.enabled and role in cfg.allowed_roles
        ]

    @classmethod
    def load_yaml(cls, path: str | Path) -> MCPRegistry:
        target = Path(path).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"mcp_servers.yaml not found at: {target}")
        with target.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise TypeError(f"Invalid MCP configuration root in {target} (expected mapping).")
        return cls.model_validate(raw)

    def to_yaml_dict(self) -> dict[str, object]:
        """Serialize registry cleanly into the standard mcp_servers.yaml dictionary format."""
        servers_out: dict[str, object] = {}
        for alias, cfg in self.servers.items():
            dumped = cfg.model_dump(exclude={"alias"}, exclude_none=True)
            if cfg.transport == "stdio":
                dumped.pop("url", None)
                if not cfg.headers_env:
                    dumped.pop("headers_env", None)
            else:
                if not cfg.command:
                    dumped.pop("command", None)
                if not cfg.args:
                    dumped.pop("args", None)
                if not cfg.env:
                    dumped.pop("env", None)
                if not cfg.env_allowlist:
                    dumped.pop("env_allowlist", None)
            if not cfg.env:
                dumped.pop("env", None)
            if not cfg.tool_allowlist:
                dumped.pop("tool_allowlist", None)
            servers_out[alias] = dumped
        return {"servers": servers_out}

    def save_yaml(self, path: str | Path) -> Path:
        """Persist configured external MCP servers atomically to mcp_servers.yaml."""
        target = Path(path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        header = (
            "# Agentic SWE External MCP Servers Configuration\n"
            "# Managed via Cockpit MCP Integration Center or manual edit.\n\n"
        )
        dumped = yaml.safe_dump(
            self.to_yaml_dict(),
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
        tmp.write_text(header + dumped, encoding="utf-8")
        tmp.replace(target)
        return target


class AppConfig(BaseModel):
    """Top-level application configuration."""

    paths: StoragePaths
    safety: SafetySettings
    registry: ModelsRegistry
    orchestrator: OrchestratorSettings = Field(default_factory=OrchestratorSettings)
    mcp_registry: MCPRegistry = Field(default_factory=MCPRegistry)
    models_yaml_path: Path | None = None
    mcp_yaml_path: Path | None = None

    @classmethod
    def load(
        cls,
        project_root: str | Path | None = None,
        models_yaml: str | Path | None = None,
        env_file: str | Path | None = None,
        mcp_yaml: str | Path | None = None,
    ) -> AppConfig:
        root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )

        dotenv_path = Path(env_file) if env_file is not None else root / ".env"
        if dotenv_path.is_file():
            load_dotenv(dotenv_path=dotenv_path, override=False)

        workspace_root = Path(
            os.environ.get("AGENT_WORKSPACE_ROOT") or str(root / ".agent_workspace")
        ).resolve()
        log_dir = Path(
            os.environ.get("AGENT_LOG_DIR") or str(workspace_root / "logs")
        ).resolve()
        rag_dir = Path(
            os.environ.get("AGENT_RAG_DIR") or str(workspace_root / "rag")
        ).resolve()
        global_wiki_dir = Path(
            os.environ.get("AGENT_GLOBAL_WIKI_DIR") or str(workspace_root / "global_wiki")
        ).resolve()

        paths = StoragePaths(
            project_root=root,
            workspace_root=workspace_root,
            log_dir=log_dir,
            rag_dir=rag_dir,
            global_wiki_dir=global_wiki_dir,
        )

        safety = SafetySettings(
            default_budget_usd=float(os.environ.get("AGENT_DEFAULT_BUDGET_USD", "2.0")),
            shell_timeout_sec=float(os.environ.get("AGENT_SHELL_TIMEOUT_SEC", "60")),
            max_steps=int(os.environ.get("AGENT_MAX_STEPS", "25")),
        )

        yaml_path = (
            Path(models_yaml).resolve()
            if models_yaml is not None
            else Path(os.environ.get("AGENT_MODELS_YAML") or str(root / "models.yaml")).resolve()
        )
        if not yaml_path.is_file():
            raise FileNotFoundError(f"models.yaml not found at: {yaml_path}")

        with yaml_path.open("r", encoding="utf-8") as fh:
            raw_yaml = yaml.safe_load(fh) or {}

        registry = ModelsRegistry.model_validate(raw_yaml)

        env_mcp = os.environ.get("AGENT_MCP_YAML", "").strip()
        resolved_mcp_path: Path | None = None
        mcp_reg = MCPRegistry()
        if mcp_yaml is not None:
            resolved_mcp_path = Path(mcp_yaml).resolve()
            mcp_reg = MCPRegistry.load_yaml(resolved_mcp_path)
        elif env_mcp:
            resolved_mcp_path = Path(env_mcp).resolve()
            mcp_reg = MCPRegistry.load_yaml(resolved_mcp_path)
        else:
            default_mcp = (root / "mcp_servers.yaml").resolve()
            if default_mcp.is_file():
                resolved_mcp_path = default_mcp
                mcp_reg = MCPRegistry.load_yaml(default_mcp)

        return cls(
            paths=paths,
            safety=safety,
            registry=registry,
            mcp_registry=mcp_reg,
            models_yaml_path=yaml_path,
            mcp_yaml_path=resolved_mcp_path,
        )
