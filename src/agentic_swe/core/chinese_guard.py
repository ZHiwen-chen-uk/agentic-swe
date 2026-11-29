"""Pre-workbench Chinese verification and auto-localization guard.

Ensures that human-facing decision-layer explanations (`ArchitectPlan`, `CriticReview`,
read-only Markdown audits, `CriticAmendmentVerdict`) and workbench station summaries
(`Coder`, `Tester`, `VIP CLI`, `Librarian`) are verified to be in Simplified Chinese
*before* they are persisted to `ProjectState` or emitted onto `EventBus` / Cockpit UI.

Design invariants:
1. Zero overhead when text is already Simplified Chinese (even when mixed with English
   code identifiers, file paths, signatures, or raw error tracebacks).
2. Batched single-call localization for structured objects (`ArchitectPlan`, `CriticReview`)
   so an entire plan or review costs at most one small LLM call.
3. Fail-open safety: if the router is unavailable, exhausted, or returns invalid JSON,
   the pipeline never crashes and falls back gracefully.
4. Exact preservation of code symbols, file paths, IDs, CLI commands, and numbers.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any

from agentic_swe.core.llm_router import LLMMessage, LLMRequest, LLMRouter, LLMRouterError

if TYPE_CHECKING:
    from agentic_swe.agents.architect import ArchitectPlan
    from agentic_swe.agents.critic import CriticAmendmentVerdict, CriticReview

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_URL_RE = re.compile(r"https?://\S+")
_PATH_RE = re.compile(
    r"(?:[A-Za-z]:)?(?:[\\/]|\b(?:src|tests|docs|wiki|config|scripts)[\\/])[\w./\\-]+"
)
_SYMBOL_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*::[A-Za-z0-9_.]+|[a-z]+_[a-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b"
)
_TRACEBACK_LINE_RE = re.compile(
    r"^\s*(?:Traceback\b|File\s+\"|FAILED\s+|ERROR\s+|E\s{2,}|"
    r"[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning)\s*:|"
    r"\d+\s+(?:passed|failed|error|errors|skipped|warnings?)\b|"
    r"={3,}|-{3,})"
)

_BREAKER_REASON_ZH: dict[str, str] = {
    "repeated_error": "连续重复相同错误",
    "oscillation_cycle": "修复震荡死循环",
    "no_progress_churn": "连续修改无进展",
    "max_fix_rounds": "达到最大修复轮次",
    "timeout": "节点执行超时",
    "budget_exceeded": "达到花费预算上限",
}

_ERROR_CATEGORY_ZH: dict[str, str] = {
    "syntax": "语法错误",
    "import": "导入错误",
    "assertion": "断言失败",
    "type": "类型检查错误",
    "runtime": "运行时异常",
    "timeout": "执行超时",
    "lint": "代码规范错误",
    "security_audit": "越权修改审计拦截",
    "unknown": "未知错误",
}

_STATUS_ZH: dict[str, str] = {
    "pending": "待执行",
    "planning": "方案规划中",
    "waiting_for_approval": "等待人工审批",
    "running": "执行中",
    "in_progress": "执行中",
    "replanning": "重新规划中",
    "completed": "已完成",
    "paused": "已暂停",
    "aborted": "已中止",
    "escalated": "异常中断",
    "failed": "失败",
    "budget_exceeded": "预算超限",
    "llm_error": "模型调用异常",
    "self_exited": "连续工具报错自动退出",
    "approved": "已批准",
    "rejected": "已驳回",
}

_ROLE_ZH: dict[str, str] = {
    "architect": "方案决策官",
    "critic": "红队反方",
    "coder": "核心开发",
    "tester": "质量测试",
    "librarian": "记忆蒸馏",
}


def localize_role_name(role: str | None) -> str:
    """Map internal role key to concise Simplified Chinese workstation title."""
    if not role:
        return "系统"
    return _ROLE_ZH.get(role.strip().lower(), role)


def localize_breaker_reason(reason: str | None) -> str:
    """Map circuit-breaker reason code to readable Simplified Chinese label."""
    if not reason:
        return "触发保护熔断"
    return _BREAKER_REASON_ZH.get(reason, reason)


def localize_error_category(category: str | None) -> str:
    """Map normalized error category to readable Simplified Chinese label."""
    if not category:
        return "未知错误"
    return _ERROR_CATEGORY_ZH.get(category, category)


def localize_status_label(status: str | None) -> str:
    """Map pipeline/agent/node status code to readable Simplified Chinese label."""
    if not status:
        return "未知状态"
    return _STATUS_ZH.get(status, status)


def strip_non_prose_for_lang_check(text: str) -> str:
    """Remove code blocks, inline symbols, file paths, and raw traceback lines before checking language."""
    if not text:
        return ""
    cleaned = _FENCED_CODE_RE.sub(" ", text)
    kept_lines: list[str] = []
    for line in cleaned.splitlines():
        if _TRACEBACK_LINE_RE.match(line):
            continue
        kept_lines.append(line)
    cleaned = "\n".join(kept_lines)
    cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _PATH_RE.sub(" ", cleaned)
    cleaned = _SYMBOL_RE.sub(" ", cleaned)
    return cleaned


def needs_chinese_localization(text: str | None) -> bool:
    """Return True when natural-language prose is predominantly non-Chinese (e.g. English).

    Returns False for:
    - Empty/whitespace strings
    - Pure code snippets, file paths, identifiers, or raw tracebacks
    - Text already written in Simplified Chinese (even when citing English symbols/paths)
    """
    if not text or not text.strip():
        return False
    prose = strip_non_prose_for_lang_check(text)
    if not prose.strip():
        return False

    cjk_count = len(_CJK_RE.findall(prose))
    latin_words = _LATIN_WORD_RE.findall(prose)
    latin_word_count = len(latin_words)
    latin_char_count = sum(len(w) for w in latin_words)

    if latin_word_count < 3 and latin_char_count < 16:
        return False
    if cjk_count == 0:
        return latin_word_count >= 3 or latin_char_count >= 16

    # When mixed (e.g. a Chinese prefix wrapping an English explanation), require meaningful CJK share.
    cjk_ratio = cjk_count / max(1, cjk_count + latin_char_count)
    return cjk_ratio < 0.14 and latin_word_count >= 6


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class ChineseOutputGuard:
    """Pre-workbench verification & localization gate for decision and station outputs."""

    _BATCH_SYSTEM_PROMPT = (
        "你是软件工程多 Agent 协同工作台的中文展示质检员。\n"
        "任务：将输入 JSON 对象中的所有英文自然语言说明准确、简洁、专业地改写为简体中文。\n"
        "硬性规则：\n"
        "1. 仅返回合法的 JSON 对象，键名（key）必须与输入完全一致，不得增删或改名。\n"
        "2. 严格原样保留所有代码标识符、类名、函数名、参数名、文件路径、行号、命令、JSON 键名与数字（例如 `TimedSerializer`、`max_future_age`、`src/itsdangerous/timed.py`）。\n"
        "3. 如包含原始报错/异常名/pytest 片段，可保留关键英文报错词并用中文说明原因。\n"
        "4. 输出务必简洁自然、符合资深中文软件工程师的表达习惯，不要添加额外解释或 Markdown 代码块包裹。"
    )

    _MARKDOWN_SYSTEM_PROMPT = (
        "你是软件工程多 Agent 协同工作台的中文展示质检员。\n"
        "任务：将给定的技术分析 / 审计 / 决策说明准确、流畅地改写为简体中文 Markdown。\n"
        "硬性规则：\n"
        "1. 保留原有 Markdown 标题层级、列表结构、代码块、文件路径、行号引用与所有英文代码符号。\n"
        "2. 所有面向用户阅读的分析、结论、风险描述、修改建议与解释必须为清晰简洁的简体中文。\n"
        "3. 直接输出改写后的简体中文 Markdown 正文，不要添加额外开场白或套话。"
    )

    def __init__(
        self,
        router: LLMRouter | None,
        *,
        enabled: bool = True,
        preferred_roles: tuple[str, ...] = ("librarian", "architect", "critic", "coder"),
    ) -> None:
        self.router = router
        self.enabled = bool(enabled and router is not None)
        self.preferred_roles = preferred_roles

    def _pick_role(self) -> str | None:
        if self.router is None:
            return None
        registry = getattr(self.router, "registry", None)
        roles_map = getattr(registry, "roles", None)
        if isinstance(roles_map, dict):
            for role in self.preferred_roles:
                if role in roles_map:
                    return role
            for role in roles_map:
                return str(role)
        return self.preferred_roles[0]

    def _complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        node_id: str | None = None,
        max_tokens: int = 2400,
    ) -> str | None:
        if not self.enabled or self.router is None:
            return None
        role = self._pick_role()
        if not role:
            return None
        req = LLMRequest(
            messages=[
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(role="user", content=user_prompt),
            ],
            tools=[],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        try:
            resp = self.router.complete_for_role(
                role=role,
                request=req,
                node_id=node_id or "chinese_output_guard",
            )
            return (resp.content or "").strip() or None
        except (LLMRouterError, RuntimeError, ValueError, TypeError, OSError) as exc:
            logger.debug("ChineseOutputGuard localization skipped due to router error: %s", exc)
            return None

    def ensure_chinese_fields(
        self,
        fields: dict[str, str],
        *,
        node_id: str | None = None,
    ) -> dict[str, str]:
        """Batch-localize only the entries in `fields` that fail `needs_chinese_localization`."""
        result = dict(fields)
        if not self.enabled or not fields:
            return result

        pending = {
            k: v
            for k, v in fields.items()
            if isinstance(v, str) and needs_chinese_localization(v)
        }
        if not pending:
            return result

        payload = json.dumps(pending, ensure_ascii=False, indent=2)
        est_tokens = min(4096, max(800, int(len(payload) * 1.4)))
        raw = self._complete_text(
            system_prompt=self._BATCH_SYSTEM_PROMPT,
            user_prompt=(
                "请将以下 JSON 中每个字段的值改写为简体中文（严格保持原键名，原样保留代码符号与路径）：\n\n"
                f"{payload}"
            ),
            node_id=node_id,
            max_tokens=est_tokens,
        )
        if not raw:
            return result

        parsed = _extract_json_object(raw)
        if not parsed:
            return result

        for key in pending:
            val = parsed.get(key)
            if isinstance(val, str) and val.strip() and _CJK_RE.search(val):
                result[key] = val.strip()
        return result

    def ensure_chinese_text(
        self,
        text: str,
        *,
        context_label: str = "工作台输出",
        node_id: str | None = None,
    ) -> str:
        """Guarantee a single short/medium workbench explanation is Simplified Chinese."""
        if not text or not self.enabled or not needs_chinese_localization(text):
            return text
        localized = self.ensure_chinese_fields(
            {context_label: text},
            node_id=node_id,
        )
        return localized.get(context_label, text)

    def ensure_chinese_markdown(
        self,
        report: str,
        *,
        context_label: str = "架构分析报告",
        node_id: str | None = None,
    ) -> str:
        """Guarantee a Markdown decision/audit report is Simplified Chinese before rendering."""
        if not report or not self.enabled or not needs_chinese_localization(report):
            return report
        est_tokens = min(6000, max(1200, int(len(report) * 1.25)))
        raw = self._complete_text(
            system_prompt=self._MARKDOWN_SYSTEM_PROMPT,
            user_prompt=(
                f"请将以下「{context_label}」改写为简体中文 Markdown（保留所有代码块、文件路径、符号与层级结构）：\n\n"
                f"{report}"
            ),
            node_id=node_id,
            max_tokens=est_tokens,
        )
        if raw and _CJK_RE.search(raw):
            return raw.strip()
        return report

    def ensure_chinese_plan(
        self,
        plan: ArchitectPlan,
        *,
        reasoning_preview: str = "",
    ) -> tuple[ArchitectPlan, str]:
        """Verify and batch-localize ArchitectPlan human-facing fields (+ optional reasoning) in one call."""
        if not self.enabled:
            return plan, reasoning_preview

        fields: dict[str, str] = {"plan_summary": plan.summary}
        for idx, node in enumerate(plan.nodes):
            fields[f"n{idx}_title"] = node.title
            fields[f"n{idx}_desc"] = node.description
            for ac_i, ac in enumerate(node.acceptance_criteria):
                fields[f"n{idx}_ac{ac_i}"] = ac
            for c_i, contract in enumerate(node.interface_contracts):
                if contract.description:
                    fields[f"n{idx}_c{c_i}_desc"] = contract.description
        if reasoning_preview.strip():
            fields["reasoning_preview"] = reasoning_preview

        localized = self.ensure_chinese_fields(fields, node_id="architect_plan")

        updated_nodes = []
        for idx, node in enumerate(plan.nodes):
            new_acs = [
                localized.get(f"n{idx}_ac{ac_i}", ac)
                for ac_i, ac in enumerate(node.acceptance_criteria)
            ]
            new_contracts = [
                contract.model_copy(
                    update={
                        "description": localized.get(
                            f"n{idx}_c{c_i}_desc", contract.description
                        )
                    }
                )
                for c_i, contract in enumerate(node.interface_contracts)
            ]
            updated_nodes.append(
                node.model_copy(
                    update={
                        "title": localized.get(f"n{idx}_title", node.title),
                        "description": localized.get(f"n{idx}_desc", node.description),
                        "acceptance_criteria": new_acs,
                        "interface_contracts": new_contracts,
                    }
                )
            )

        updated_plan = plan.model_copy(
            update={
                "summary": localized.get("plan_summary", plan.summary),
                "nodes": updated_nodes,
            }
        )
        updated_reasoning = localized.get("reasoning_preview", reasoning_preview)
        return updated_plan, updated_reasoning

    def ensure_chinese_critic_review(
        self,
        review: CriticReview,
        *,
        reasoning_preview: str = "",
    ) -> tuple[CriticReview, str]:
        """Verify and batch-localize CriticReview findings & summary (+ optional reasoning) in one call."""
        if not self.enabled:
            return review, reasoning_preview

        fields: dict[str, str] = {"review_summary": review.summary}
        for idx, f in enumerate(review.findings):
            fields[f"f{idx}_claim"] = f.claim
            if f.recommendation:
                fields[f"f{idx}_rec"] = f.recommendation
            if f.verified_evidence:
                fields[f"f{idx}_ev"] = f.verified_evidence
        if reasoning_preview.strip():
            fields["reasoning_preview"] = reasoning_preview

        localized = self.ensure_chinese_fields(fields, node_id="critic_review")

        updated_findings = [
            f.model_copy(
                update={
                    "claim": localized.get(f"f{idx}_claim", f.claim),
                    "recommendation": localized.get(f"f{idx}_rec", f.recommendation),
                    "verified_evidence": localized.get(f"f{idx}_ev", f.verified_evidence),
                }
            )
            for idx, f in enumerate(review.findings)
        ]
        updated_review = review.model_copy(
            update={
                "summary": localized.get("review_summary", review.summary),
                "findings": updated_findings,
            }
        )
        updated_reasoning = localized.get("reasoning_preview", reasoning_preview)
        return updated_review, updated_reasoning

    def ensure_chinese_amendment_verdict(
        self,
        verdict: CriticAmendmentVerdict,
    ) -> CriticAmendmentVerdict:
        """Verify and batch-localize Critic amendment arbitration explanation."""
        if not self.enabled:
            return verdict
        fields: dict[str, str] = {"reason": verdict.reason}
        if verdict.note:
            fields["note"] = verdict.note
        if verdict.verified_evidence:
            fields["verified_evidence"] = verdict.verified_evidence
        localized = self.ensure_chinese_fields(fields, node_id="critic_arbitration")
        return verdict.model_copy(
            update={
                "reason": localized.get("reason", verdict.reason),
                "note": localized.get("note", verdict.note),
                "verified_evidence": localized.get(
                    "verified_evidence", verdict.verified_evidence
                ),
            }
        )
