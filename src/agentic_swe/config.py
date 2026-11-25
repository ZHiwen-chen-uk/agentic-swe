"""Path-decoupled configuration and model routing registry for Agentic SWE."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

ProviderType = Literal["openai", "anthropic", "gemini", "openai_compatible"]


class ModelPricing(BaseModel):
    """Per-1M-token USD pricing for cost tracking and budget enforcement."""

    input: float = Field(default=0.0, ge=0.0)
    output: float = Field(default=0.0, ge=0.0)
    cache_read: float = Field(default=0.0, ge=0.0)
    cache_write: float = Field(default=0.0, ge=0.0)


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

    def resolve_api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        val = os.environ.get(self.api_key_env, "").strip()
        return val or None

    def resolve_base_url(self) -> str | None:
        if self.base_url_env:
            env_val = os.environ.get(self.base_url_env, "").strip()
            if env_val:
                return env_val.rstrip("/")
        return self.base_url.rstrip("/") if self.base_url else None


class RoleRouteConfig(BaseModel):
    """Routing policy for an agent role (primary model + ordered fallbacks)."""

    primary: str
    fallbacks: list[str] = Field(default_factory=list)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, gt=0)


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
    max_node_duration_sec: float = Field(default=600.0, gt=0.0)
    require_plan_approval: bool = False
    coder_context_budget_chars: int = Field(default=24_000, gt=500)
    tester_context_budget_chars: int = Field(default=16_000, gt=500)


class AppConfig(BaseModel):
    """Top-level application configuration."""

    paths: StoragePaths
    safety: SafetySettings
    registry: ModelsRegistry
    orchestrator: OrchestratorSettings = Field(default_factory=OrchestratorSettings)

    @classmethod
    def load(
        cls,
        project_root: str | Path | None = None,
        models_yaml: str | Path | None = None,
        env_file: str | Path | None = None,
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
        return cls(paths=paths, safety=safety, registry=registry)
