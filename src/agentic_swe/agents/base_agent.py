"""BaseAgent runtime with 3-layer prompt caching, tool loop, compaction, and schema retry."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from agentic_swe.core.cost_tracker import BudgetExceededError
from agentic_swe.core.llm_router import LLMMessage, LLMRequest, LLMRouter, LLMRouterError
from agentic_swe.core.steering import SteeringSignal
from agentic_swe.tools.executor import BaseExecutor

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

AgentStatus = Literal[
    "completed",
    "max_steps_exceeded",
    "budget_exceeded",
    "validation_failed",
    "llm_error",
    "self_exited",
    "paused",
    "aborted",
]


class ToolTrace(BaseModel):
    """Compact summary of one executed tool action."""

    step: int
    tool: str
    ok: bool
    exit_code: int | None = None
    truncated: bool = False
    log_path: str | None = None
    error: str | None = None


class AgentRunResult[T: BaseModel](BaseModel):
    """Structured outcome of a single BaseAgent execution."""

    status: AgentStatus
    role: str
    content: str = ""
    parsed: Any = None
    steps: int = 0
    tool_calls_count: int = 0
    compacted_count: int = 0
    reasoning_trace: list[str] = Field(default_factory=list)
    tool_traces: list[ToolTrace] = Field(default_factory=list)
    error: str | None = None


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _extract_json_candidate(raw_text: str) -> str:
    """Extract raw JSON object/array from plain text or Markdown fenced block."""
    stripped = raw_text.strip()
    if stripped.startswith(("{", "[")):
        return stripped
    match = _JSON_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    # Fallback: slice from first '{' to last '}'
    lo = stripped.find("{")
    hi = stripped.rfind("}")
    if lo != -1 and hi > lo:
        return stripped[lo : hi + 1]
    return stripped


class BaseAgent:
    """Reusable single-role agent loop built on LLMRouter + BaseExecutor.

    Prompt layout (strictly preserves Provider Prompt Caching prefixes):
      1. Static Prefix  (system message, cache_control=True)  - immutable
      2. Task Snapshot  (initial user message, cache_control=True) - immutable
      3. Dynamic Tail   (assistant / tool / steering / retry turns) - append-only
    """

    def __init__(
        self,
        *,
        role: str,
        system_prompt: str,
        router: LLMRouter,
        executor: BaseExecutor,
        max_steps: int = 25,
        keep_recent_tool_messages: int = 6,
        compact_trigger_chars: int = 40_000,
        compact_char_threshold: int = 800,
        audit_after_shell: bool = True,
        model_override: str | None = None,
        max_consecutive_tool_error_steps: int = 4,
        max_tokens: int | None = None,
    ) -> None:
        self.role = role
        self.system_prompt = system_prompt
        self.router = router
        self.executor = executor
        self.max_steps = max_steps
        self.keep_recent_tool_messages = keep_recent_tool_messages
        self.compact_trigger_chars = compact_trigger_chars
        self.compact_char_threshold = compact_char_threshold
        self.audit_after_shell = audit_after_shell
        self.model_override = model_override
        self.max_consecutive_tool_error_steps = max(2, max_consecutive_tool_error_steps)
        self.max_tokens = max_tokens

    def _compact_dynamic_tail(self, tail: list[LLMMessage]) -> tuple[list[LLMMessage], int]:
        """Fold older verbose tool outputs while keeping recent tool turns verbatim."""
        total_chars = sum(len(m.content) for m in tail)
        if total_chars <= self.compact_trigger_chars:
            return tail, 0

        tool_indices = [idx for idx, msg in enumerate(tail) if msg.role == "tool"]
        if len(tool_indices) <= self.keep_recent_tool_messages:
            return tail, 0

        protected = set(tool_indices[-self.keep_recent_tool_messages :])
        compacted_count = 0
        out: list[LLMMessage] = []

        for idx, msg in enumerate(tail):
            if (
                msg.role == "tool"
                and idx not in protected
                and len(msg.content) > self.compact_char_threshold
            ):
                # Anchor [full_log: ...] strictly to a standalone footer line so reading source
                # files containing regex literals never corrupts `log_ref`.
                log_matches = re.findall(r"(?m)^\[full_log:\s*([^\]]+)\]\s*$", msg.content)
                log_ref = log_matches[-1].strip() if log_matches else "N/A"
                non_empty_lines = [ln.strip() for ln in msg.content.splitlines() if ln.strip()]
                header_summary = " | ".join(non_empty_lines[:2])[:220]
                folded = (
                    f"[COMPACTED earlier tool output: tool={msg.tool_name or 'unknown'}, "
                    f"original_chars={len(msg.content)}, full_log={log_ref}] "
                    f"Header: {header_summary}"
                )
                out.append(msg.model_copy(update={"content": folded}))
                compacted_count += 1
            else:
                out.append(msg)

        return out, compacted_count

    def run(
        self,
        task_prompt: str,
        *,
        node_id: str | None = None,
        output_model: type[T] | None = None,
        max_validation_retries: int = 2,
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[T]:
        # Layer 1 (Static Prefix) & Layer 2 (Task Snapshot): immutable throughout the run
        static_prefix = LLMMessage(
            role="system",
            content=self.system_prompt,
            cache_control=True,
        )
        task_snapshot = LLMMessage(
            role="user",
            content=task_prompt,
            cache_control=True,
        )
        # Layer 3 (Dynamic Tail): strictly appended
        dynamic_tail: list[LLMMessage] = []

        tools = self.executor.get_tool_definitions()
        json_schema = output_model.model_json_schema() if output_model is not None else None

        steps = 0
        tool_calls_count = 0
        total_compacted = 0
        validation_attempts = 0
        in_validation_repair = False
        last_validation_error: str | None = None
        consecutive_failed_tool_steps = 0
        last_failed_step_sig: str | None = None
        same_failed_step_streak = 0
        dynamic_max_tokens: int | None = self.max_tokens
        reasoning_trace: list[str] = []
        tool_traces: list[ToolTrace] = []

        def _poll_steering(step_num: int, completed_steps: int) -> AgentRunResult[T] | None:
            if steering_callback is None:
                return None
            signal = steering_callback(step_num)
            if signal is None:
                return None
            if signal.action == "abort":
                return AgentRunResult(
                    status="aborted",
                    role=self.role,
                    steps=completed_steps,
                    tool_calls_count=tool_calls_count,
                    compacted_count=total_compacted,
                    reasoning_trace=reasoning_trace,
                    tool_traces=tool_traces,
                    error=signal.hint or "Aborted by steering control.",
                )
            if signal.action == "pause":
                return AgentRunResult(
                    status="paused",
                    role=self.role,
                    steps=completed_steps,
                    tool_calls_count=tool_calls_count,
                    compacted_count=total_compacted,
                    reasoning_trace=reasoning_trace,
                    tool_traces=tool_traces,
                    error=signal.hint or "Paused by steering control.",
                )
            if signal.action == "inject_hint" and signal.hint:
                dynamic_tail.append(
                    LLMMessage(
                        role="user",
                        content=f"[HUMAN STEERING HINT]: {signal.hint}",
                    )
                )
            return None

        while steps < self.max_steps or (
            in_validation_repair and validation_attempts <= max_validation_retries
        ):
            steps += 1

            # Check real-time steering control channel before issuing an LLM call
            steered = _poll_steering(steps, steps - 1)
            if steered is not None:
                return steered

            effective_tail, newly_compacted = self._compact_dynamic_tail(dynamic_tail)
            total_compacted += newly_compacted
            messages = [static_prefix, task_snapshot, *effective_tail]

            # Finalization nudge: on the last allowed exploration step (max_steps >= 3),
            # disable further tool calls so Architect/Critic/Tester deliver their final output cleanly.
            is_final_nudge = (
                self.max_steps >= 3
                and steps >= self.max_steps
                and bool(tools)
                and not in_validation_repair
            )
            step_tools = [] if (is_final_nudge or in_validation_repair) else tools
            if is_final_nudge:
                nudge_text = (
                    f"[FINAL STEP BUDGET REACHED ({steps}/{self.max_steps})] "
                    "Do NOT call any more tools. Using the evidence you already gathered, "
                    f"return ONLY a complete, valid JSON object matching '{output_model.__name__}'."
                    if output_model is not None
                    else (
                        f"[FINAL STEP BUDGET REACHED ({steps}/{self.max_steps})] "
                        "Do NOT call any more tools. Using the evidence you already gathered, "
                        "write your complete, well-structured final response directly."
                    )
                )
                messages.append(LLMMessage(role="user", content=nudge_text))

            req_kwargs: dict[str, Any] = {
                "messages": messages,
                "tools": step_tools,
                "json_schema": json_schema,
            }
            if dynamic_max_tokens is not None:
                req_kwargs["max_tokens"] = dynamic_max_tokens
            req = LLMRequest(**req_kwargs)

            try:
                resp = self.router.complete_for_role(
                    role=self.role,
                    request=req,
                    node_id=node_id,
                    model_override=self.model_override,
                )
            except BudgetExceededError as exc:
                return AgentRunResult(
                    status="budget_exceeded",
                    role=self.role,
                    steps=steps,
                    tool_calls_count=tool_calls_count,
                    compacted_count=total_compacted,
                    reasoning_trace=reasoning_trace,
                    tool_traces=tool_traces,
                    error=str(exc),
                )
            except LLMRouterError as exc:
                return AgentRunResult(
                    status="llm_error",
                    role=self.role,
                    steps=steps,
                    tool_calls_count=tool_calls_count,
                    compacted_count=total_compacted,
                    reasoning_trace=reasoning_trace,
                    tool_traces=tool_traces,
                    error=str(exc),
                )

            if resp.reasoning:
                reasoning_trace.append(resp.reasoning)

            if step_callback is not None:
                tool_labels = [
                    f"{tc.name}({tc.arguments.get('path') or tc.arguments.get('command') or tc.arguments.get('pattern') or ''})"
                    for tc in resp.tool_calls[:4]
                ]
                action_desc = (
                    f"调用工具: {', '.join(tool_labels)}"
                    if tool_labels
                    else (
                        "输出阶段响应"
                        if output_model is None
                        else f"生成结构化输出 ({output_model.__name__})"
                    )
                )
                try:
                    step_callback(
                        {
                            "role": self.role,
                            "node_id": node_id,
                            "step": steps,
                            "max_steps": self.max_steps,
                            "model_alias": resp.model_alias or self.model_override or "",
                            "stop_reason": resp.stop_reason,
                            "reasoning_snippet": (resp.reasoning or "")[:1200],
                            "action_summary": action_desc[:260],
                            "tools_called": tool_labels,
                            "content_preview": (resp.content or "")[:800],
                        }
                    )
                except (RuntimeError, ValueError, TypeError, OSError):
                    logger.debug("step_callback failed for role '%s'", self.role, exc_info=True)

            # Re-check steering immediately after LLM return so manual Abort halts before tool execution
            steered_post_llm = _poll_steering(steps, steps)
            if steered_post_llm is not None:
                return steered_post_llm

            # Branch A: Assistant requested one or more tool calls
            if resp.tool_calls:
                in_validation_repair = False
                dynamic_tail.append(
                    LLMMessage(
                        role="assistant",
                        content=resp.content,
                        tool_calls=resp.tool_calls,
                    )
                )
                ran_shell = False
                step_any_ok = False
                step_last_err = ""
                step_call_sigs: list[str] = []
                for tc in resp.tool_calls:
                    steered_mid_step = _poll_steering(steps, steps)
                    if steered_mid_step is not None:
                        return steered_mid_step

                    tool_calls_count += 1
                    result = self.executor.dispatch(tc.name, tc.arguments)
                    if tc.name == "run_shell":
                        ran_shell = True
                    if result.ok:
                        step_any_ok = True
                    else:
                        step_last_err = result.error or f"tool '{tc.name}' failed"
                        step_call_sigs.append(
                            f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)}"
                        )

                    tool_traces.append(
                        ToolTrace(
                            step=steps,
                            tool=tc.name,
                            ok=result.ok,
                            exit_code=result.exit_code,
                            truncated=result.truncated,
                            log_path=result.log_path,
                            error=result.error,
                        )
                    )

                    tool_text = result.to_llm_text()

                    # Deterministic post-shell audit catches run_shell bypass of write allowlist
                    if ran_shell and self.audit_after_shell:
                        audit = self.executor.git_audit_changed_files(
                            enforce_restore_forbidden=True
                        )
                        if not audit.ok and audit.metadata.get("violations"):
                            tool_text += (
                                "\n[SECURITY AUDIT VIOLATION] "
                                f"{audit.error} | {audit.output} "
                                "Stay strictly within your permitted write directories."
                            )
                        ran_shell = False

                    dynamic_tail.append(
                        LLMMessage(
                            role="tool",
                            content=tool_text,
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                        )
                    )

                # Harness self-exit guard: break out cleanly on consecutive failed tool loops
                if step_any_ok:
                    consecutive_failed_tool_steps = 0
                    last_failed_step_sig = None
                    same_failed_step_streak = 0
                else:
                    consecutive_failed_tool_steps += 1
                    sig = "|".join(step_call_sigs)
                    if sig and sig == last_failed_step_sig:
                        same_failed_step_streak += 1
                    else:
                        last_failed_step_sig = sig
                        same_failed_step_streak = 1

                    if (
                        same_failed_step_streak >= 3
                        or consecutive_failed_tool_steps >= self.max_consecutive_tool_error_steps
                    ):
                        return AgentRunResult(
                            status="self_exited",
                            role=self.role,
                            steps=steps,
                            tool_calls_count=tool_calls_count,
                            compacted_count=total_compacted,
                            reasoning_trace=reasoning_trace,
                            tool_traces=tool_traces,
                            error=(
                                f"Agent '{self.role}' self-exited after "
                                f"{consecutive_failed_tool_steps} consecutive failed tool step(s) "
                                f"(identical_streak={same_failed_step_streak}): {step_last_err}"
                            ),
                        )
                continue

            # Branch B: Final text response (optionally validated against Pydantic output_model)
            truncated_stop = (resp.stop_reason or "").strip().lower() in (
                "max_tokens",
                "length",
            )
            if output_model is None:
                if (
                    truncated_stop
                    and not resp.content.strip()
                    and validation_attempts < max_validation_retries
                ):
                    validation_attempts += 1
                    in_validation_repair = True
                    dynamic_max_tokens = min(
                        32_768, max(dynamic_max_tokens or 16_384, 8_192) * 2
                    )
                    dynamic_tail.append(
                        LLMMessage(
                            role="user",
                            content=(
                                f"[OUTPUT TRUNCATED (stop_reason={resp.stop_reason})] "
                                "Your previous reply hit the output token limit during reasoning before "
                                f"emitting text. Output budget has been raised to {dynamic_max_tokens}; "
                                "please write a concise, complete final answer directly."
                            ),
                        )
                    )
                    continue
                return AgentRunResult(
                    status="completed",
                    role=self.role,
                    content=resp.content,
                    steps=steps,
                    tool_calls_count=tool_calls_count,
                    compacted_count=total_compacted,
                    reasoning_trace=reasoning_trace,
                    tool_traces=tool_traces,
                )

            candidate_json = _extract_json_candidate(resp.content)
            try:
                parsed_obj = output_model.model_validate_json(candidate_json)
                return AgentRunResult(
                    status="completed",
                    role=self.role,
                    content=resp.content,
                    parsed=parsed_obj,
                    steps=steps,
                    tool_calls_count=tool_calls_count,
                    compacted_count=total_compacted,
                    reasoning_trace=reasoning_trace,
                    tool_traces=tool_traces,
                )
            except (ValidationError, json.JSONDecodeError) as exc:
                last_validation_error = str(exc)
                validation_attempts += 1
                if validation_attempts > max_validation_retries:
                    return AgentRunResult(
                        status="validation_failed",
                        role=self.role,
                        content=resp.content,
                        steps=steps,
                        tool_calls_count=tool_calls_count,
                        compacted_count=total_compacted,
                        reasoning_trace=reasoning_trace,
                        tool_traces=tool_traces,
                        error=f"Structured output validation failed after {validation_attempts} attempts: {exc}",
                    )
                in_validation_repair = True
                if resp.content:
                    dynamic_tail.append(LLMMessage(role="assistant", content=resp.content))
                if truncated_stop:
                    dynamic_max_tokens = min(
                        32_768, max(dynamic_max_tokens or 16_384, 8_192) * 2
                    )
                    retry_msg = (
                        f"[OUTPUT TRUNCATED (stop_reason={resp.stop_reason})] "
                        "Your previous JSON output was cut off at the token limit before closing. "
                        f"Output token budget has been raised to {dynamic_max_tokens}. "
                        f"Keep descriptions concise and return ONLY a complete, valid JSON object "
                        f"conforming strictly to '{output_model.__name__}'."
                    )
                else:
                    retry_msg = (
                        "[SCHEMA VALIDATION ERROR] Your previous output did not match the "
                        f"required JSON schema '{output_model.__name__}':\n{exc}\n"
                        "Return ONLY a valid JSON object conforming strictly to the schema."
                    )
                dynamic_tail.append(LLMMessage(role="user", content=retry_msg))
                continue

        if last_validation_error is not None:
            return AgentRunResult(
                status="validation_failed",
                role=self.role,
                steps=steps,
                tool_calls_count=tool_calls_count,
                compacted_count=total_compacted,
                reasoning_trace=reasoning_trace,
                tool_traces=tool_traces,
                error=f"Structured output validation failed after {validation_attempts} attempts: {last_validation_error}",
            )

        return AgentRunResult(
            status="max_steps_exceeded",
            role=self.role,
            steps=steps,
            tool_calls_count=tool_calls_count,
            compacted_count=total_compacted,
            reasoning_trace=reasoning_trace,
            tool_traces=tool_traces,
            error=f"Exceeded max_steps limit ({self.max_steps}).",
        )
