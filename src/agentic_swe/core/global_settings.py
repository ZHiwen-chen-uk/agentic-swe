"""Persisted global user configuration & output-language rules for Agentic SWE Cockpit.

Stores operator-edited global preferences in `.agent_workspace/global_settings.json`
and renders a deterministic, cache-friendly Layer-1 prompt addendum injected into
Architect, Critic, Coder, Tester, Librarian, and VIP CLI coding workers.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class GlobalSettings(BaseModel):
    """Operator-configurable global rules persisted across Cockpit restarts."""

    version: int = 1
    ui_language: str = Field(default="zh-CN", max_length=24)
    enforce_chinese_ui_descriptions: bool = True
    allow_english_llm_reasoning: bool = True
    allow_english_error_messages: bool = True
    custom_global_instructions: str = Field(default="", max_length=8000)
    updated_at: str | None = None

    def build_prompt_addendum(self) -> str:
        """Render a stable Layer-1 prompt rule block honoring the user's global config."""
        rules: list[str] = []

        if self.enforce_chinese_ui_descriptions:
            rules.append(
                "- User-Facing Workstation & UI Descriptions (MANDATORY Simplified Chinese / 简体中文): "
                "All human-visible descriptions, summaries, task titles/descriptions, acceptance criteria, "
                "review findings/recommendations, allocation briefings, and audit reports shown in the "
                "Cockpit UI (`ArchitectPlan.summary`, `TaskNodeSpec.title`, `TaskNodeSpec.description`, "
                "`TaskNodeSpec.acceptance_criteria`, `CriticReview.summary`, `CriticFinding.claim`, "
                "`CriticFinding.recommendation`, `CoderReport.summary`, `CoderReport.notes`, "
                "`TesterReport.summary`, `LibrarianDigest.summary`, and read-only Markdown audit reports) "
                "MUST be written in clear, concise Simplified Chinese (简体中文)."
            )

        if self.allow_english_llm_reasoning:
            rules.append(
                "- Internal LLM Reasoning & Code Symbols: You MAY think, plan, and invoke tools in "
                "English internally. Always preserve exact English code identifiers, function/class "
                "signatures, file paths, CLI commands, JSON schema keys, and enum literals verbatim."
            )

        if self.allow_english_error_messages:
            rules.append(
                "- Raw Error & Diagnostic Preservation: Raw compiler/linter errors, exception names, "
                "stack traces, pytest failure outputs, and shell stderr/stdout excerpts MAY remain in "
                "their original English without forced translation."
            )

        custom = self.custom_global_instructions.strip()
        if custom:
            rules.append(f"- Operator Custom Global Rules:\n{custom}")

        if not rules:
            return ""

        return (
            "[GLOBAL USER CONFIGURATION & WORKSTATION LANGUAGE RULES]\n"
            + "\n".join(rules)
        )


class GlobalSettingsStore:
    """Thread-safe atomic JSON store for GlobalSettings."""

    def __init__(self, storage_path: str | Path) -> None:
        self.storage_path = Path(storage_path).resolve()
        self._lock = threading.RLock()
        self._settings = self._load()

    def _load(self) -> GlobalSettings:
        if self.storage_path.is_file():
            try:
                raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
                return GlobalSettings.model_validate(raw)
            except (OSError, ValueError) as exc:
                logger.warning("Failed to load global settings %s: %s", self.storage_path, exc)
        return GlobalSettings()

    def _save_locked(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._settings.model_dump_json(indent=2)
        tmp_path = self.storage_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self.storage_path)

    def get(self) -> GlobalSettings:
        with self._lock:
            return self._settings.model_copy(deep=True)

    def update(
        self,
        *,
        ui_language: str | None = None,
        enforce_chinese_ui_descriptions: bool | None = None,
        allow_english_llm_reasoning: bool | None = None,
        allow_english_error_messages: bool | None = None,
        custom_global_instructions: str | None = None,
    ) -> GlobalSettings:
        with self._lock:
            data = self._settings.model_dump()
            if ui_language is not None:
                data["ui_language"] = ui_language.strip() or "zh-CN"
            if enforce_chinese_ui_descriptions is not None:
                data["enforce_chinese_ui_descriptions"] = bool(enforce_chinese_ui_descriptions)
            if allow_english_llm_reasoning is not None:
                data["allow_english_llm_reasoning"] = bool(allow_english_llm_reasoning)
            if allow_english_error_messages is not None:
                data["allow_english_error_messages"] = bool(allow_english_error_messages)
            if custom_global_instructions is not None:
                data["custom_global_instructions"] = custom_global_instructions.strip()
            data["updated_at"] = _utc_now_iso()
            self._settings = GlobalSettings.model_validate(data)
            self._save_locked()
            return self._settings.model_copy(deep=True)

    def reset(self) -> GlobalSettings:
        with self._lock:
            self._settings = GlobalSettings(updated_at=_utc_now_iso())
            self._save_locked()
            return self._settings.model_copy(deep=True)

    def build_prompt_addendum(self) -> str:
        with self._lock:
            return self._settings.build_prompt_addendum()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            cur = self._settings.model_copy(deep=True)
            return {
                **cur.model_dump(),
                "storage_path": str(self.storage_path),
                "prompt_addendum": cur.build_prompt_addendum(),
            }
