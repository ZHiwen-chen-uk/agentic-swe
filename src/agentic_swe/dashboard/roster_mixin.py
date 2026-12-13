"""Cockpit AI workstation roster: role seats, plug-in model slots and role-model assignment."""

from __future__ import annotations

import threading
from typing import Any

from agentic_swe.config import (
    AppConfig,
    ModelBillingConfig,
    ModelConfig,
    ModelPricing,
    ProviderType,
    RoleRouteConfig,
)
from agentic_swe.core.cli_workers import CLISubscriptionManager


def infer_ai_brand(model_alias: str, provider: str, model_id: str) -> str:
    """Infer recognizable icon brand for the animated AI workstation stage."""
    blob = f"{model_alias} {provider} {model_id}".lower()
    if "claude" in blob or provider == "anthropic":
        return "claude"
    if "gemini" in blob or provider == "gemini":
        return "gemini"
    if "gpt" in blob or "o1" in blob or "o3" in blob or "codex" in blob or provider == "openai":
        return "gpt"
    if "deepseek" in blob:
        return "deepseek"
    if "qwen" in blob or "ollama" in blob or "local" in blob:
        return "local"
    return "custom"


class RosterMixin:
    """Mixin for CockpitRuntime; state is initialised by CockpitRuntime.__init__."""

    app_config: AppConfig
    cli_workers: CLISubscriptionManager
    _lock: threading.Lock
    _custom_stations: list[dict[str, Any]]
    _extra_role_seats: list[dict[str, Any]]

    def get_roster(self) -> dict[str, Any]:
        """Return tiered AI workstation assignments & extensible model slot metadata."""
        reg = self.app_config.registry

        def _station_for_role(
            role_key: str,
            *,
            tier: str,
            title: str,
            subtitle: str,
            visibility: str = "core",
            preferred_brand_hint: str | None = None,
        ) -> dict[str, Any]:
            route = reg.roles.get(role_key)
            primary_alias = route.primary if route else ""
            fallbacks = list(route.fallbacks) if route else []
            m_cfg = reg.models.get(primary_alias) if primary_alias else None
            brand = (
                infer_ai_brand(m_cfg.alias, m_cfg.provider, m_cfg.model_id)
                if m_cfg is not None
                else (preferred_brand_hint or "custom")
            )
            return {
                "station_id": f"station_{role_key}",
                "role": role_key,
                "seat_index": 1,
                "removable": False,
                "tier": tier,
                "visibility": visibility,
                "title": title,
                "subtitle": subtitle,
                "model_alias": primary_alias or "unassigned",
                "model_id": m_cfg.model_id if m_cfg else "",
                "provider": m_cfg.provider if m_cfg else "custom",
                "brand": brand,
                "fallbacks": fallbacks,
                "temperature": route.temperature if route else 0.1,
                "api_key_configured": (
                    (m_cfg.is_local_free() or m_cfg.resolve_api_key() is not None)
                    if m_cfg is not None
                    else False
                ),
                "extensible": False,
            }

        # Core 4 Seats (Always visible in Main Studio) + On-Demand Pop-up Cubicles (Hidden until active)
        stations: list[dict[str, Any]] = [
            _station_for_role(
                "critic",
                tier="executive",
                visibility="core",
                title="红队反方 · 异议官",
                subtitle="给决策层提反对意见 · 只读源码查证 / Blocker 否决 / 申诉仲裁",
                preferred_brand_hint="claude",
            ),
            _station_for_role(
                "architect",
                tier="executive",
                visibility="core",
                title="方案决策官",
                subtitle="全局架构决策 · DAG 任务拆解 · 接口契约制定",
                preferred_brand_hint="gemini",
            ),
            _station_for_role(
                "coder",
                tier="engineering",
                visibility="core",
                title="核心开发",
                subtitle="src/ 编码实现 · 缺陷自愈",
                preferred_brand_hint="claude",
            ),
            _station_for_role(
                "tester",
                tier="engineering",
                visibility="core",
                title="质量测试",
                subtitle="tests/ 锁测 · 确定性门禁",
                preferred_brand_hint="gpt",
            ),
            # Auxiliary Pop-up Cubicle: hidden when idle, opens a mini Stardew cubicle when activated
            _station_for_role(
                "librarian",
                tier="support",
                visibility="cubicle",
                title="记忆蒸馏",
                subtitle="热 Wiki · 向量 RAG（用时弹出独立隔间）",
                preferred_brand_hint="gemini",
            ),
        ]

        # Include standby cross-model verification cubicle if a secondary GPT model isn't primary
        primaries = {s["model_alias"] for s in stations}
        standby_gpt_alias = next(
            (a for a in ("gpt-5.4", "gpt-4o") if a in reg.models and a not in primaries),
            None,
        )
        if standby_gpt_alias is not None:
            gpt_cfg = reg.models[standby_gpt_alias]
            stations.append(
                {
                    "station_id": "station_gpt_reviewer",
                    "role": "reviewer_fallback",
                    "tier": "support",
                    "visibility": "cubicle",
                    "title": "GPT 异构护航",
                    "subtitle": "跨模型异构复核与降级护航（用时弹出隔间）",
                    "model_alias": gpt_cfg.alias,
                    "model_id": gpt_cfg.model_id,
                    "provider": gpt_cfg.provider,
                    "brand": "gpt",
                    "fallbacks": [],
                    "temperature": 0.1,
                    "api_key_configured": gpt_cfg.resolve_api_key() is not None,
                    "extensible": False,
                }
            )

        role_tier_vis = {
            "architect": ("executive", "core", "方案决策官", "全局架构决策 · 并行方案池"),
            "critic": ("executive", "core", "红队反方", "给决策层提反对意见 · 并行红队池"),
            "coder": (
                "engineering",
                "core",
                "核心开发",
                "并行 Worktree 编码池 · 自动按 DAG 无冲突波次领单",
            ),
            "tester": ("engineering", "core", "质量测试", "并行契约测试池 · 确定性门禁校验"),
            "librarian": ("support", "cubicle", "记忆蒸馏", "异步热 Wiki 与向量 RAG 池"),
        }
        with self._lock:
            for extra in self._extra_role_seats:
                rk = extra["role"]
                alias = extra["model_alias"]
                m_cfg = reg.models.get(alias)
                tier, vis, base_title, base_sub = role_tier_vis.get(
                    rk, ("support", "cubicle", rk, "扩展并行工位")
                )
                seat_idx = int(extra.get("seat_index", 2))
                stations.append(
                    {
                        "station_id": extra["station_id"],
                        "role": rk,
                        "seat_index": seat_idx,
                        "removable": True,
                        "tier": tier,
                        "visibility": vis,
                        "title": extra.get("title") or f"{base_title} #{seat_idx}",
                        "subtitle": base_sub,
                        "model_alias": alias,
                        "model_id": m_cfg.model_id if m_cfg else "",
                        "provider": m_cfg.provider if m_cfg else "custom",
                        "brand": (
                            infer_ai_brand(m_cfg.alias, m_cfg.provider, m_cfg.model_id)
                            if m_cfg is not None
                            else "custom"
                        ),
                        "fallbacks": [],
                        "temperature": 0.1,
                        "api_key_configured": (
                            (m_cfg.is_local_free() or m_cfg.resolve_api_key() is not None)
                            if m_cfg is not None
                            else False
                        ),
                        "extensible": False,
                    }
                )
            for cs in self._custom_stations:
                entry = dict(cs)
                entry.setdefault("visibility", "cubicle")
                entry.setdefault("seat_index", 1)
                entry.setdefault("removable", True)
                stations.append(entry)

        worker_pools: dict[str, list[dict[str, str]]] = {}
        for st in stations:
            rk = st["role"]
            if rk in reg.roles:
                worker_pools.setdefault(rk, []).append(
                    {
                        "station_id": st["station_id"],
                        "model_alias": st["model_alias"],
                    }
                )

        models_info = [
            {
                "alias": alias,
                "provider": cfg.provider,
                "model_id": cfg.model_id,
                "brand": infer_ai_brand(alias, cfg.provider, cfg.model_id),
                "api_key_env": cfg.api_key_env,
                "api_key_configured": cfg.is_local_free() or cfg.resolve_api_key() is not None,
                "is_local_free": cfg.is_local_free(),
                "input_price": cfg.pricing_per_1m.input,
                "output_price": cfg.pricing_per_1m.output,
            }
            for alias, cfg in reg.models.items()
        ]

        role_meta = {
            "architect": (
                "方案决策官 (architect)",
                "规划系统架构、拆解 DAG 节点与接口契约",
                "core",
            ),
            "critic": (
                "红队反方 · 提反对意见 (critic)",
                "只读查证源码、提 Blocker 反对意见、仲裁测试申诉",
                "core",
            ),
            "coder": ("核心开发 (coder)", "编写 src/ 业务代码、在熔断约束下定点修复缺陷", "core"),
            "tester": ("质量测试 (tester)", "编写 tests/ 契约测试并执行确定性集成门禁", "core"),
            "librarian": (
                "记忆蒸馏 (librarian)",
                "异步更新项目热 Wiki 与冷经验向量 RAG（按需隔间）",
                "cubicle",
            ),
        }
        roles_table = []
        ordered_roles = ["architect", "critic", "coder", "tester", "librarian"] + [
            r for r in sorted(reg.roles.keys()) if r not in role_meta
        ]
        for rk in ordered_roles:
            if rk not in reg.roles:
                continue
            route = reg.roles[rk]
            title, desc, vis = role_meta.get(rk, (rk, "自定义 Agent 职能", "cubicle"))
            roles_table.append(
                {
                    "role": rk,
                    "title": title,
                    "description": desc,
                    "visibility": vis,
                    "primary": route.primary,
                    "fallbacks": list(route.fallbacks),
                    "temperature": route.temperature,
                }
            )

        model_presets = [
            {
                "label": "Gemini 4 Neon",
                "alias": "gemini-4-neon",
                "provider": "gemini",
                "model_id": "gemini-4-neon",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 1.25,
                "output_price": 10.0,
            },
            {
                "label": "Gemini 4 Carbon",
                "alias": "gemini-4-carbon",
                "provider": "gemini",
                "model_id": "gemini-4-carbon",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 1.25,
                "output_price": 10.0,
            },
            {
                "label": "Gemini 4 Argon",
                "alias": "gemini-4-argon",
                "provider": "gemini",
                "model_id": "gemini-4-argon",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 1.0,
                "output_price": 6.0,
            },
            {
                "label": "Gemini 4 Hydrogen",
                "alias": "gemini-4-hydrogen",
                "provider": "gemini",
                "model_id": "gemini-4-hydrogen",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 0.5,
                "output_price": 3.0,
            },
            {
                "label": "Gemini 3.8 Flash",
                "alias": "gemini-3.8-flash",
                "provider": "gemini",
                "model_id": "gemini-3.8-flash",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 0.15,
                "output_price": 0.60,
            },
            {
                "label": "Gemini 3.1 Pro",
                "alias": "gemini-3.1-pro",
                "provider": "gemini",
                "model_id": "gemini-3.1-pro-preview",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 1.25,
                "output_price": 10.0,
            },
            {
                "label": "Gemini 3 Flash",
                "alias": "gemini-3-flash",
                "provider": "gemini",
                "model_id": "gemini-3-flash-preview",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 0.15,
                "output_price": 0.60,
            },
            {
                "label": "Gemini 3.1 Flash-Lite",
                "alias": "gemini-3.1-flash-lite",
                "provider": "gemini",
                "model_id": "gemini-3.1-flash-lite",
                "api_key_env": "GEMINI_API_KEY",
                "base_url": "",
                "billing_url": "https://aistudio.google.com/spend",
                "input_price": 0.075,
                "output_price": 0.30,
            },
            {
                "label": "OpenAI GPT-5.5",
                "alias": "gpt-5.5",
                "provider": "openai",
                "model_id": "gpt-5.5",
                "api_key_env": "OPENAI_API_KEY",
                "base_url": "",
                "billing_url": "https://platform.openai.com/settings/organization/billing/overview",
                "input_price": 2.5,
                "output_price": 10.0,
            },
            {
                "label": "OpenAI GPT-5.4-mini",
                "alias": "gpt-5.4-mini",
                "provider": "openai",
                "model_id": "gpt-5.4-mini",
                "api_key_env": "OPENAI_API_KEY",
                "base_url": "",
                "billing_url": "https://platform.openai.com/settings/organization/billing/overview",
                "input_price": 0.4,
                "output_price": 1.6,
            },
            {
                "label": "OpenAI o3",
                "alias": "openai-o3",
                "provider": "openai",
                "model_id": "o3",
                "api_key_env": "OPENAI_API_KEY",
                "base_url": "",
                "billing_url": "https://platform.openai.com/settings/organization/billing/overview",
                "input_price": 2.0,
                "output_price": 8.0,
            },
            {
                "label": "Claude Sonnet 4",
                "alias": "claude-sonnet",
                "provider": "anthropic",
                "model_id": "claude-sonnet-4-20250514",
                "api_key_env": "ANTHROPIC_API_KEY",
                "base_url": "",
                "billing_url": "https://console.anthropic.com/settings/billing",
                "input_price": 3.0,
                "output_price": 15.0,
            },
            {
                "label": "DeepSeek R1",
                "alias": "deepseek-r1",
                "provider": "openai_compatible",
                "model_id": "deepseek-reasoner",
                "api_key_env": "DEEPSEEK_API_KEY",
                "base_url": "https://api.deepseek.com/v1",
                "billing_url": "https://platform.deepseek.com/usage",
                "input_price": 0.55,
                "output_price": 2.19,
            },
            {
                "label": "DeepSeek V3",
                "alias": "deepseek-v3",
                "provider": "openai_compatible",
                "model_id": "deepseek-chat",
                "api_key_env": "DEEPSEEK_API_KEY",
                "base_url": "https://api.deepseek.com/v1",
                "billing_url": "https://platform.deepseek.com/usage",
                "input_price": 0.27,
                "output_price": 1.10,
            },
            {
                "label": "Ollama Qwen3 Coder",
                "alias": "local-qwen3-coder",
                "provider": "openai_compatible",
                "model_id": "qwen3-coder:30b",
                "api_key_env": "LOCAL_LLM_API_KEY",
                "base_url": "http://127.0.0.1:11434/v1",
                "billing_url": "",
                "input_price": 0.0,
                "output_price": 0.0,
            },
        ]

        return {
            "stations": stations,
            "worker_pools": worker_pools,
            "cli_workers": self.cli_workers.build_status_snapshot(),
            "models": models_info,
            "roles": roles_table,
            "available_roles": sorted(reg.roles.keys()),
            "models_yaml_path": str(self.app_config.models_yaml_path or ""),
            "model_presets": model_presets,
            "extensible_providers": [
                {
                    "provider": "openai_compatible",
                    "label": "OpenAI 兼容 (DeepSeek / OpenRouter / Ollama / vLLM / Kimi / GLM)",
                },
                {"provider": "anthropic", "label": "Anthropic (Claude)"},
                {"provider": "openai", "label": "OpenAI (GPT / o-series)"},
                {"provider": "gemini", "label": "Google Gemini"},
            ],
        }

    def _persist_registry_if_requested(self, persist: bool) -> str | None:
        if not persist or self.app_config.models_yaml_path is None:
            return None
        saved = self.app_config.registry.save_yaml(self.app_config.models_yaml_path)
        return str(saved)

    def register_model_slot(
        self,
        *,
        alias: str,
        provider: ProviderType,
        model_id: str,
        api_key_env: str = "",
        base_url: str | None = None,
        billing_url: str | None = None,
        assign_role: str | None = None,
        station_title: str = "",
        station_subtitle: str = "",
        input_price: float = 0.0,
        output_price: float = 0.0,
        persist: bool = False,
        append_seat: bool = False,
    ) -> dict[str, Any]:
        """Dynamically register a new AI model endpoint into the registry & optional workstation slot."""
        cleaned_alias = alias.strip()
        if not cleaned_alias:
            raise ValueError("Model alias cannot be empty.")

        new_cfg = ModelConfig(
            alias=cleaned_alias,
            provider=provider,
            model_id=model_id.strip(),
            api_key_env=api_key_env.strip(),
            base_url=base_url.strip() if base_url else None,
            pricing_per_1m=ModelPricing(input=max(0.0, input_price), output=max(0.0, output_price)),
            billing=ModelBillingConfig(billing_url=billing_url.strip() if billing_url else None),
        )
        # Auto-inherit vendor standard env var (e.g. OPENAI_API_KEY) when left blank
        if not new_cfg.api_key_env:
            new_cfg.api_key_env = new_cfg.resolve_api_key_env()
        reg = self.app_config.registry
        reg.models[cleaned_alias] = new_cfg

        if assign_role:
            role_key = assign_role.strip()
            if append_seat and role_key in reg.roles:
                self._append_extra_seat_locked(
                    role=role_key, model_alias=cleaned_alias, title=station_title.strip()
                )
            elif role_key in reg.roles:
                old_primary = reg.roles[role_key].primary
                fbs = [fb for fb in reg.roles[role_key].fallbacks if fb != cleaned_alias]
                if old_primary and old_primary != cleaned_alias and old_primary not in fbs:
                    fbs.insert(0, old_primary)
                reg.roles[role_key] = RoleRouteConfig(
                    primary=cleaned_alias,
                    fallbacks=fbs,
                    temperature=reg.roles[role_key].temperature,
                    max_tokens=reg.roles[role_key].max_tokens,
                )
            else:
                reg.roles[role_key] = RoleRouteConfig(primary=cleaned_alias)
                with self._lock:
                    self._custom_stations.append(
                        {
                            "station_id": f"station_{role_key}",
                            "role": role_key,
                            "tier": "support",
                            "visibility": "cubicle",
                            "title": station_title.strip() or f"扩展工位 · {role_key}",
                            "subtitle": station_subtitle.strip() or f"自定义 AI 节点 ({provider})",
                            "model_alias": cleaned_alias,
                            "model_id": new_cfg.model_id,
                            "provider": new_cfg.provider,
                            "brand": infer_ai_brand(
                                cleaned_alias, new_cfg.provider, new_cfg.model_id
                            ),
                            "fallbacks": [],
                            "api_key_configured": (
                                new_cfg.is_local_free() or new_cfg.resolve_api_key() is not None
                            ),
                            "extensible": True,
                        }
                    )
        else:
            with self._lock:
                self._custom_stations = [
                    s for s in self._custom_stations if s["model_alias"] != cleaned_alias
                ]
                self._custom_stations.append(
                    {
                        "station_id": f"station_ext_{cleaned_alias}",
                        "role": f"ext_{cleaned_alias}",
                        "tier": "support",
                        "visibility": "cubicle",
                        "title": station_title.strip() or cleaned_alias,
                        "subtitle": station_subtitle.strip() or f"已接入扩展 AI · {provider}",
                        "model_alias": cleaned_alias,
                        "model_id": new_cfg.model_id,
                        "provider": new_cfg.provider,
                        "brand": infer_ai_brand(cleaned_alias, new_cfg.provider, new_cfg.model_id),
                        "fallbacks": [],
                        "api_key_configured": (
                            new_cfg.is_local_free() or new_cfg.resolve_api_key() is not None
                        ),
                        "extensible": True,
                    }
                )

        saved_path = self._persist_registry_if_requested(persist)
        return {"ok": True, "saved_to": saved_path, "roster": self.get_roster()}

    def _append_extra_seat_locked(
        self, *, role: str, model_alias: str, title: str = ""
    ) -> dict[str, Any]:
        with self._lock:
            existing_indices = [
                int(s.get("seat_index", 2)) for s in self._extra_role_seats if s["role"] == role
            ]
            next_idx = max(existing_indices, default=1) + 1
            station_id = f"station_{role}_{next_idx}"
            entry = {
                "station_id": station_id,
                "role": role,
                "seat_index": next_idx,
                "model_alias": model_alias,
                "title": title,
            }
            self._extra_role_seats.append(entry)
            return entry

    def add_role_seat(self, *, role: str, model_alias: str, title: str = "") -> dict[str, Any]:
        """Add a plural parallel worker seat to an existing role pool (e.g. Coder #2, Coder #3)."""
        reg = self.app_config.registry
        if role not in reg.roles:
            raise ValueError(f"Unknown role '{role}'.")
        if model_alias not in reg.models:
            raise ValueError(f"Unknown model alias '{model_alias}'.")
        seat = self._append_extra_seat_locked(
            role=role, model_alias=model_alias, title=title.strip()
        )
        return {"ok": True, "seat": seat, "roster": self.get_roster()}

    def remove_role_seat(self, *, station_id: str) -> dict[str, Any]:
        """Remove an extra plural seat or custom cubicle station."""
        cleaned = station_id.strip()
        with self._lock:
            before_extra = len(self._extra_role_seats)
            self._extra_role_seats = [
                s for s in self._extra_role_seats if s["station_id"] != cleaned
            ]
            before_custom = len(self._custom_stations)
            self._custom_stations = [s for s in self._custom_stations if s["station_id"] != cleaned]
            removed = (len(self._extra_role_seats) < before_extra) or (
                len(self._custom_stations) < before_custom
            )
        if not removed:
            raise ValueError(f"Station '{cleaned}' is not a removable extra seat.")
        return {"ok": True, "removed_station_id": cleaned, "roster": self.get_roster()}

    def assign_role_model(
        self,
        *,
        role: str,
        model_alias: str,
        fallbacks: list[str] | None = None,
        persist: bool = False,
        station_id: str | None = None,
    ) -> dict[str, Any]:
        """Reassign an existing agent role (or a specific plural extra seat) to another model."""
        reg = self.app_config.registry
        if model_alias not in reg.models:
            raise ValueError(f"Unknown model alias '{model_alias}'.")

        # If targeting a specific plural extra seat (e.g. station_coder_2), update only that seat
        if station_id:
            updated_extra = False
            with self._lock:
                for extra in self._extra_role_seats:
                    if extra["station_id"] == station_id:
                        extra["model_alias"] = model_alias
                        updated_extra = True
                        break
            if updated_extra:
                return {"ok": True, "saved_to": None, "roster": self.get_roster()}

        if role not in reg.roles:
            raise ValueError(f"Unknown role '{role}'.")
        route = reg.roles[role]
        if fallbacks is not None:
            cleaned_fbs: list[str] = []
            for fb in fallbacks:
                if fb and fb != model_alias:
                    if fb not in reg.models:
                        raise ValueError(f"Unknown fallback model alias '{fb}'.")
                    if fb not in cleaned_fbs:
                        cleaned_fbs.append(fb)
            fbs = cleaned_fbs
        else:
            old = route.primary
            fbs = [fb for fb in route.fallbacks if fb != model_alias]
            if old and old != model_alias and old not in fbs:
                fbs.insert(0, old)
        reg.roles[role] = RoleRouteConfig(
            primary=model_alias,
            fallbacks=fbs,
            temperature=route.temperature,
            max_tokens=route.max_tokens,
        )
        saved_path = self._persist_registry_if_requested(persist)
        return {"ok": True, "saved_to": saved_path, "roster": self.get_roster()}

    def assign_roles_batch(
        self,
        *,
        assignments: dict[str, dict[str, Any]],
        persist: bool = False,
    ) -> dict[str, Any]:
        """Atomically update multiple role routes (primary + optional fallbacks) and optionally persist."""
        reg = self.app_config.registry
        staged: dict[str, RoleRouteConfig] = {}
        for role, spec in assignments.items():
            if role not in reg.roles:
                raise ValueError(f"Unknown role '{role}'.")
            primary = str(spec.get("primary") or "").strip()
            if primary not in reg.models:
                raise ValueError(f"Role '{role}' references unknown model '{primary}'.")
            raw_fbs = spec.get("fallbacks")
            route = reg.roles[role]
            if isinstance(raw_fbs, list):
                fbs: list[str] = []
                for fb in raw_fbs:
                    fb_s = str(fb).strip()
                    if not fb_s or fb_s == primary:
                        continue
                    if fb_s not in reg.models:
                        raise ValueError(f"Role '{role}' references unknown fallback '{fb_s}'.")
                    if fb_s not in fbs:
                        fbs.append(fb_s)
            else:
                fbs = [fb for fb in route.fallbacks if fb != primary]
            temp = route.temperature
            if spec.get("temperature") is not None:
                temp = float(spec["temperature"])
            staged[role] = RoleRouteConfig(
                primary=primary,
                fallbacks=fbs,
                temperature=temp,
                max_tokens=route.max_tokens,
            )

        for role, new_route in staged.items():
            reg.roles[role] = new_route

        saved_path = self._persist_registry_if_requested(persist)
        return {"ok": True, "saved_to": saved_path, "roster": self.get_roster()}

    def swap_role_models(
        self,
        *,
        role_a: str = "architect",
        role_b: str = "critic",
        persist: bool = True,
    ) -> dict[str, Any]:
        """Atomically swap primary and fallback model chains between two roles (default: architect <-> critic)."""
        reg = self.app_config.registry
        ra = role_a.strip()
        rb = role_b.strip()
        if ra == rb:
            raise ValueError("Cannot swap a role with itself.")
        if ra not in reg.roles:
            raise ValueError(f"Unknown role '{ra}'.")
        if rb not in reg.roles:
            raise ValueError(f"Unknown role '{rb}'.")

        route_a = reg.roles[ra]
        route_b = reg.roles[rb]

        new_a_primary = route_b.primary
        new_b_primary = route_a.primary
        new_a_fbs = [fb for fb in route_b.fallbacks if fb != new_a_primary]
        new_b_fbs = [fb for fb in route_a.fallbacks if fb != new_b_primary]

        reg.roles[ra] = RoleRouteConfig(
            primary=new_a_primary,
            fallbacks=new_a_fbs,
            temperature=route_a.temperature,
            max_tokens=route_a.max_tokens,
        )
        reg.roles[rb] = RoleRouteConfig(
            primary=new_b_primary,
            fallbacks=new_b_fbs,
            temperature=route_b.temperature,
            max_tokens=route_b.max_tokens,
        )
        saved_path = self._persist_registry_if_requested(persist)
        return {
            "ok": True,
            "swapped": {ra: new_a_primary, rb: new_b_primary},
            "saved_to": saved_path,
            "roster": self.get_roster(),
        }
