"""Unified heterogeneous LLM router with retries, fallbacks, and cost tracking.

Supports:
- OpenAI & OpenAI-compatible endpoints (Ollama / vLLM / OpenRouter)
- Anthropic Messages API (including ephemeral prompt cache & thinking blocks)
- Google Gemini generateContent API (including thought parts & cached token accounting)
"""

from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from agentic_swe.config import ModelConfig, ModelsRegistry
from agentic_swe.core.cost_tracker import CostTracker, TokenUsage
from agentic_swe.core.model_health import ModelHealthRegistry, is_billing_error


class LLMRouterError(RuntimeError):
    """Base error raised by the LLM router."""


class RetryableLLMError(LLMRouterError):
    """Transient provider failure (429, 5xx, timeout, network) eligible for backoff."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_sec: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec
        super().__init__(message)


class NonRetryableLLMError(LLMRouterError):
    """Deterministic failure (400/401/403/missing key) that should fail over immediately."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class ToolCall(BaseModel):
    """Unified tool invocation emitted by an assistant turn."""

    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = None


class ToolDefinition(BaseModel):
    """Provider-neutral JSON Schema tool declaration."""

    name: str
    description: str
    parameters: dict[str, Any]


class LLMMessage(BaseModel):
    """Unified message representation across providers."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    reasoning: str | None = None
    cache_control: bool = False


class LLMRequest(BaseModel):
    """Normalized completion request."""

    messages: list[LLMMessage]
    tools: list[ToolDefinition] = Field(default_factory=list)
    temperature: float | None = None
    max_tokens: int = Field(default=4096, gt=0)
    json_schema: dict[str, Any] | None = None
    # "none" forbids tool calls while still sending the (cache-stable) tool list.
    tool_choice: Literal["auto", "none"] = "auto"


class LLMResponse(BaseModel):
    """Normalized completion response."""

    content: str = ""
    reasoning: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model_alias: str = ""
    provider: str = ""
    model_id: str = ""
    stop_reason: str | None = None
    latency_ms: int = 0


_RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504, 529}


def _raise_for_http_status(resp: httpx.Response, provider: str) -> None:
    if 200 <= resp.status_code < 300:
        return
    snippet = resp.text[:500]
    msg = f"[{provider}] HTTP {resp.status_code}: {snippet}"
    if resp.status_code in _RETRYABLE_STATUS_CODES:
        retry_after = None
        raw_ra = resp.headers.get("retry-after")
        if raw_ra:
            try:
                retry_after = float(raw_ra)
            except ValueError:
                retry_after = None
        raise RetryableLLMError(msg, status_code=resp.status_code, retry_after_sec=retry_after)
    raise NonRetryableLLMError(msg, status_code=resp.status_code)


def _safe_json_loads(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw_arguments": raw}
    return {}


class BaseLLMAdapter(ABC):
    """Abstract adapter translating between unified protocol and provider wire format."""

    @abstractmethod
    def complete(
        self,
        model: ModelConfig,
        request: LLMRequest,
        *,
        timeout_sec: float,
    ) -> LLMResponse:
        raise NotImplementedError


class OpenAIAdapter(BaseLLMAdapter):
    """Adapter for OpenAI and OpenAI-compatible endpoints (Ollama, vLLM, etc.)."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client

    def _post(
        self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout_sec: float
    ) -> httpx.Response:
        try:
            if self._client is not None:
                return self._client.post(url, headers=headers, json=payload, timeout=timeout_sec)
            with httpx.Client(timeout=timeout_sec) as client:
                return client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise RetryableLLMError(f"[openai] Network/timeout error: {exc}") from exc

    def complete(
        self,
        model: ModelConfig,
        request: LLMRequest,
        *,
        timeout_sec: float,
    ) -> LLMResponse:
        api_key = model.resolve_api_key()
        if model.provider == "openai" and not api_key:
            raise NonRetryableLLMError(
                f"Missing API key in env '{model.api_key_env}' for model '{model.alias}'."
            )

        base_url = model.resolve_base_url() or "https://api.openai.com/v1"
        url = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        wire_messages: list[dict[str, Any]] = []
        for msg in request.messages:
            if msg.role == "tool":
                wire_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "call_unknown",
                        "content": msg.content,
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                wire_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            else:
                wire_messages.append({"role": msg.role, "content": msg.content})

        is_oai_reasoning = model.provider == "openai" and model.model_id.lower().startswith(
            ("gpt-5", "o1", "o3", "o4")
        )
        payload: dict[str, Any] = {
            "model": model.model_id,
            "messages": wire_messages,
        }
        if is_oai_reasoning:
            payload["max_completion_tokens"] = request.max_tokens
        else:
            payload["max_tokens"] = request.max_tokens
            if request.temperature is not None:
                payload["temperature"] = request.temperature
        if request.tools and model.supports_tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in request.tools
            ]
            if request.tool_choice == "none":
                payload["tool_choice"] = "none"
        if request.json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "strict": False,
                    "schema": request.json_schema,
                },
            }

        t0 = time.perf_counter()
        resp = self._post(url, headers, payload, timeout_sec)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        _raise_for_http_status(resp, model.provider)

        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls = [
            ToolCall(
                id=tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                name=tc["function"]["name"],
                arguments=_safe_json_loads(tc["function"].get("arguments")),
            )
            for tc in (message.get("tool_calls") or [])
            if isinstance(tc, dict) and "function" in tc
        ]

        raw_usage = data.get("usage") or {}
        prompt_details = raw_usage.get("prompt_tokens_details") or {}
        completion_details = raw_usage.get("completion_tokens_details") or {}
        cached_in = int(prompt_details.get("cached_tokens") or 0)
        total_prompt = int(raw_usage.get("prompt_tokens") or 0)
        uncached_in = max(0, total_prompt - cached_in)

        usage = TokenUsage(
            input_tokens=uncached_in,
            cache_read_tokens=cached_in,
            output_tokens=int(raw_usage.get("completion_tokens") or 0),
            reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0),
        )

        return LLMResponse(
            content=message.get("content") or "",
            reasoning=message.get("reasoning_content"),
            tool_calls=tool_calls,
            usage=usage,
            model_alias=model.alias,
            provider=model.provider,
            model_id=model.model_id,
            stop_reason=choice.get("finish_reason"),
            latency_ms=latency_ms,
        )


_ANTHROPIC_MAX_CACHE_BREAKPOINTS = 4


def _cap_anthropic_cache_breakpoints(payload: dict[str, Any]) -> None:
    """Keep at most 4 cache_control markers (API limit), preferring tools/system and the newest
    message breakpoint; surplus markers on older messages are dropped."""
    fixed = [b for b in payload.get("tools") or [] if "cache_control" in b]
    fixed += [b for b in payload.get("system") or [] if "cache_control" in b]
    msg_blocks = [
        b
        for m in payload.get("messages") or []
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if "cache_control" in b
    ]
    budget = max(0, _ANTHROPIC_MAX_CACHE_BREAKPOINTS - len(fixed))
    if len(msg_blocks) <= budget:
        return
    # Always keep the newest marker; fill the rest from the oldest (stable task snapshot first).
    keep = {id(msg_blocks[-1])} if budget else set()
    for b in msg_blocks[: max(0, budget - 1)]:
        keep.add(id(b))
    for b in msg_blocks:
        if id(b) not in keep:
            b.pop("cache_control", None)


class AnthropicAdapter(BaseLLMAdapter):
    """Adapter for Anthropic Messages API with ephemeral prompt caching support."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client

    def _post(
        self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout_sec: float
    ) -> httpx.Response:
        try:
            if self._client is not None:
                return self._client.post(url, headers=headers, json=payload, timeout=timeout_sec)
            with httpx.Client(timeout=timeout_sec) as client:
                return client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise RetryableLLMError(f"[anthropic] Network/timeout error: {exc}") from exc

    def complete(
        self,
        model: ModelConfig,
        request: LLMRequest,
        *,
        timeout_sec: float,
    ) -> LLMResponse:
        api_key = model.resolve_api_key()
        if not api_key:
            raise NonRetryableLLMError(
                f"Missing API key in env '{model.api_key_env}' for model '{model.alias}'."
            )

        base_url = model.resolve_base_url() or "https://api.anthropic.com"
        url = f"{base_url}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }

        system_blocks: list[dict[str, Any]] = []
        wire_messages: list[dict[str, Any]] = []

        for msg in request.messages:
            if msg.role == "system":
                block: dict[str, Any] = {"type": "text", "text": msg.content}
                if msg.cache_control and model.supports_prompt_cache:
                    block["cache_control"] = {"type": "ephemeral"}
                system_blocks.append(block)
            elif msg.role == "tool":
                tr_block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "call_unknown",
                    "content": msg.content,
                }
                if msg.cache_control and model.supports_prompt_cache:
                    tr_block["cache_control"] = {"type": "ephemeral"}
                if (
                    wire_messages
                    and wire_messages[-1]["role"] == "user"
                    and isinstance(wire_messages[-1]["content"], list)
                    and all(b.get("type") == "tool_result" for b in wire_messages[-1]["content"])
                ):
                    wire_messages[-1]["content"].append(tr_block)
                else:
                    wire_messages.append({"role": "user", "content": [tr_block]})
            elif msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                if msg.cache_control and model.supports_prompt_cache and blocks:
                    blocks[-1]["cache_control"] = {"type": "ephemeral"}
                wire_messages.append(
                    {"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]}
                )
            else:
                user_block: dict[str, Any] = {"type": "text", "text": msg.content}
                if msg.cache_control and model.supports_prompt_cache:
                    user_block["cache_control"] = {"type": "ephemeral"}
                wire_messages.append({"role": "user", "content": [user_block]})

        payload: dict[str, Any] = {
            "model": model.model_id,
            "max_tokens": request.max_tokens,
            "messages": wire_messages,
        }
        if system_blocks:
            payload["system"] = system_blocks
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.tools and model.supports_tools:
            tool_defs = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in request.tools
            ]
            if model.supports_prompt_cache and tool_defs:
                tool_defs[-1]["cache_control"] = {"type": "ephemeral"}
            payload["tools"] = tool_defs
            if request.tool_choice == "none":
                payload["tool_choice"] = {"type": "none"}

        _cap_anthropic_cache_breakpoints(payload)

        t0 = time.perf_counter()
        resp = self._post(url, headers, payload, timeout_sec)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        _raise_for_http_status(resp, "anthropic")

        data = resp.json()
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in data.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text") or "")
            elif btype == "thinking":
                reasoning_parts.append(block.get("thinking") or "")
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        name=block["name"],
                        arguments=_safe_json_loads(block.get("input")),
                    )
                )

        raw_usage = data.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(raw_usage.get("input_tokens") or 0),
            cache_read_tokens=int(raw_usage.get("cache_read_input_tokens") or 0),
            cache_write_tokens=int(raw_usage.get("cache_creation_input_tokens") or 0),
            output_tokens=int(raw_usage.get("output_tokens") or 0),
        )

        return LLMResponse(
            content="\n".join(p for p in text_parts if p),
            reasoning="\n".join(p for p in reasoning_parts if p) or None,
            tool_calls=tool_calls,
            usage=usage,
            model_alias=model.alias,
            provider="anthropic",
            model_id=model.model_id,
            stop_reason=data.get("stop_reason"),
            latency_ms=latency_ms,
        )


_GEMINI_SYNTHETIC_THOUGHT_SIG = "skip_thought_signature_validator"

_GEMINI_ALLOWED_SCHEMA_KEYS = {
    "type",
    "format",
    "description",
    "nullable",
    "enum",
    "maxItems",
    "minItems",
    "minimum",
    "maximum",
    "properties",
    "required",
    "items",
}


def _sanitize_gemini_schema(
    schema: dict[str, Any],
    root_defs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert Pydantic v2 JSON Schema 2020-12 into Gemini REST API OpenAPI 3.0 subset.

    Handles nullable `anyOf`/`oneOf` unions (e.g. `float | None`), resolves local `$ref`,
    and strips unsupported fields such as `exclusiveMinimum`, `exclusiveMaximum`,
    `additionalProperties`, `default`, `title`, and `$defs`.
    """
    if not isinstance(schema, dict):
        return {"type": "string"}

    defs = root_defs
    if defs is None:
        raw_defs = schema.get("$defs") or schema.get("definitions")
        defs = raw_defs if isinstance(raw_defs, dict) else {}

    if "$ref" in schema and isinstance(schema["$ref"], str):
        ref_name = schema["$ref"].rsplit("/", 1)[-1]
        target = defs.get(ref_name)
        if isinstance(target, dict):
            merged = dict(target)
            if "description" in schema and "description" not in merged:
                merged["description"] = schema["description"]
            return _sanitize_gemini_schema(merged, defs)

    # Unwrap Pydantic v2 nullable / union schemas (`anyOf` / `oneOf`)
    for union_key in ("anyOf", "oneOf"):
        variants = schema.get(union_key)
        if isinstance(variants, list) and variants:
            non_null: list[dict[str, Any]] = []
            has_null = False
            for variant in variants:
                if isinstance(variant, dict) and variant.get("type") == "null":
                    has_null = True
                elif isinstance(variant, dict):
                    non_null.append(variant)
            chosen = dict(non_null[0]) if non_null else {"type": "string"}
            if "description" in schema and "description" not in chosen:
                chosen["description"] = schema["description"]
            cleaned = _sanitize_gemini_schema(chosen, defs)
            if has_null:
                cleaned["nullable"] = True
            return cleaned

    out: dict[str, Any] = {}
    desc_notes: list[str] = []

    raw_type = schema.get("type")
    if isinstance(raw_type, list):
        non_null_types = [t for t in raw_type if t != "null"]
        if non_null_types:
            out["type"] = str(non_null_types[0])
        if "null" in raw_type:
            out["nullable"] = True
    elif isinstance(raw_type, str) and raw_type != "null":
        out["type"] = raw_type

    if "exclusiveMinimum" in schema:
        desc_notes.append(f"> {schema['exclusiveMinimum']}")
    if "exclusiveMaximum" in schema:
        desc_notes.append(f"< {schema['exclusiveMaximum']}")

    for key in _GEMINI_ALLOWED_SCHEMA_KEYS:
        if key in ("type", "properties", "required", "items") or key not in schema:
            continue
        val = schema[key]
        if val is not None:
            out[key] = val

    if desc_notes:
        base_desc = str(out.get("description") or "").strip()
        constraint = f"({', '.join(desc_notes)})"
        out["description"] = f"{base_desc} {constraint}".strip() if base_desc else constraint

    raw_props = schema.get("properties")
    if isinstance(raw_props, dict):
        sanitized_props: dict[str, Any] = {}
        for prop_name, prop_schema in raw_props.items():
            sanitized_props[str(prop_name)] = _sanitize_gemini_schema(prop_schema, defs)
        out["properties"] = sanitized_props
        if "type" not in out:
            out["type"] = "object"
        raw_req = schema.get("required")
        if isinstance(raw_req, list):
            req_filtered = [str(r) for r in raw_req if str(r) in sanitized_props]
            if req_filtered:
                out["required"] = req_filtered

    raw_items = schema.get("items")
    if isinstance(raw_items, dict):
        out["items"] = _sanitize_gemini_schema(raw_items, defs)
        if "type" not in out:
            out["type"] = "array"

    if "type" not in out:
        out["type"] = "object" if "properties" in out else "string"

    return out


class GeminiAdapter(BaseLLMAdapter):
    """Adapter for Google Gemini generateContent REST API."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client

    def _post(
        self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout_sec: float
    ) -> httpx.Response:
        try:
            if self._client is not None:
                return self._client.post(url, headers=headers, json=payload, timeout=timeout_sec)
            with httpx.Client(timeout=timeout_sec) as client:
                return client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise RetryableLLMError(f"[gemini] Network/timeout error: {exc}") from exc

    def complete(
        self,
        model: ModelConfig,
        request: LLMRequest,
        *,
        timeout_sec: float,
    ) -> LLMResponse:
        api_key = model.resolve_api_key()
        if not api_key:
            raise NonRetryableLLMError(
                f"Missing API key in env '{model.api_key_env}' for model '{model.alias}'."
            )

        base_url = model.resolve_base_url() or "https://generativelanguage.googleapis.com"
        url = f"{base_url}/v1beta/models/{model.model_id}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    system_texts.append(msg.content)
            elif msg.role == "tool":
                fr_part = {
                    "functionResponse": {
                        "name": msg.tool_name or "tool",
                        "response": {"result": msg.content},
                    }
                }
                if (
                    contents
                    and contents[-1]["role"] == "user"
                    and all("functionResponse" in p for p in contents[-1]["parts"])
                ):
                    contents[-1]["parts"].append(fr_part)
                else:
                    contents.append({"role": "user", "parts": [fr_part]})
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                has_real_sig = any(tc.thought_signature for tc in msg.tool_calls)
                for idx, tc in enumerate(msg.tool_calls):
                    fc_part: dict[str, Any] = {
                        "functionCall": {"name": tc.name, "args": tc.arguments}
                    }
                    if tc.thought_signature:
                        fc_part["thoughtSignature"] = tc.thought_signature
                    elif not has_real_sig and idx == 0:
                        fc_part["thoughtSignature"] = _GEMINI_SYNTHETIC_THOUGHT_SIG
                    parts.append(fc_part)
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            else:
                contents.append({"role": "user", "parts": [{"text": msg.content}]})

        generation_config: dict[str, Any] = {"maxOutputTokens": request.max_tokens}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.json_schema:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_texts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
        if request.tools and model.supports_tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": _sanitize_gemini_schema(t.parameters),
                        }
                        for t in request.tools
                    ]
                }
            ]
            if request.tool_choice == "none":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}

        t0 = time.perf_counter()
        resp = self._post(url, headers, payload, timeout_sec)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        _raise_for_http_status(resp, "gemini")

        data = resp.json()
        cand = (data.get("candidates") or [{}])[0]
        parts = ((cand.get("content") or {}).get("parts")) or []
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for part in parts:
            if "functionCall" in part:
                fc = part["functionCall"]
                sig = part.get("thoughtSignature") or part.get("thought_signature")
                tool_calls.append(
                    ToolCall(
                        name=fc["name"],
                        arguments=_safe_json_loads(fc.get("args")),
                        thought_signature=str(sig) if sig else None,
                    )
                )
            elif "text" in part:
                if part.get("thought"):
                    reasoning_parts.append(part["text"])
                else:
                    text_parts.append(part["text"])

        meta = data.get("usageMetadata") or {}
        total_prompt = int(meta.get("promptTokenCount") or 0)
        cached_in = int(meta.get("cachedContentTokenCount") or 0)
        uncached_in = max(0, total_prompt - cached_in)
        thoughts = int(meta.get("thoughtsTokenCount") or 0)
        out_tokens = int(meta.get("candidatesTokenCount") or 0) + thoughts

        usage = TokenUsage(
            input_tokens=uncached_in,
            cache_read_tokens=cached_in,
            output_tokens=out_tokens,
            reasoning_tokens=thoughts,
        )

        return LLMResponse(
            content="\n".join(p for p in text_parts if p),
            reasoning="\n".join(p for p in reasoning_parts if p) or None,
            tool_calls=tool_calls,
            usage=usage,
            model_alias=model.alias,
            provider="gemini",
            model_id=model.model_id,
            stop_reason=cand.get("finishReason"),
            latency_ms=latency_ms,
        )


class LLMRouter:
    """Role-aware router with retry/backoff, fallback failover, and cost accounting."""

    def __init__(
        self,
        registry: ModelsRegistry,
        cost_tracker: CostTracker | None = None,
        adapters: dict[str, BaseLLMAdapter] | None = None,
        sleep_fn: Any = time.sleep,
        model_health: ModelHealthRegistry | None = None,
    ) -> None:
        self.registry = registry
        self.model_health = model_health
        self.cost_tracker = cost_tracker
        self._sleep = sleep_fn
        openai_adapter = OpenAIAdapter()
        self.adapters: dict[str, BaseLLMAdapter] = {
            "openai": openai_adapter,
            "openai_compatible": openai_adapter,
            "anthropic": AnthropicAdapter(),
            "gemini": GeminiAdapter(),
        }
        if adapters:
            self.adapters.update(adapters)

    def _suspend_if_billing(self, alias: str, status_code: int | None, message: str) -> None:
        """A drained account fails every call until funded: stop calling it for a while."""
        if self.model_health is not None and is_billing_error(status_code, message):
            self.model_health.suspend(alias, message[:300])

    def complete_for_role(
        self,
        role: str,
        request: LLMRequest,
        *,
        node_id: str | None = None,
        model_override: str | None = None,
    ) -> LLMResponse:
        route_max_tokens: int | None = None
        if model_override:
            override_model = self.registry.get_model(model_override)
            if role in self.registry.roles:
                role_chain = self.registry.get_role_chain(role)
                chain = [
                    override_model,
                    *[m for m in role_chain if m.alias != override_model.alias],
                ]
                route = self.registry.roles[role]
                route_max_tokens = route.max_tokens
                default_temp = (
                    route.temperature
                    if route.temperature is not None
                    else self.registry.defaults.temperature
                )
            else:
                chain = [override_model]
                default_temp = self.registry.defaults.temperature
        else:
            chain = self.registry.get_role_chain(role)
            route = self.registry.roles[role]
            route_max_tokens = route.max_tokens
            default_temp = (
                route.temperature
                if route.temperature is not None
                else self.registry.defaults.temperature
            )

        req_updates: dict[str, Any] = {
            "temperature": (
                request.temperature if request.temperature is not None else default_temp
            )
        }
        if "max_tokens" not in request.model_fields_set and route_max_tokens is not None:
            req_updates["max_tokens"] = route_max_tokens
        effective_request = request.model_copy(update=req_updates)

        defaults = self.registry.defaults
        errors: list[str] = []

        health = self.model_health
        if health is not None:
            usable = [m for m in chain if health.is_usable(m.alias)]
            if not usable:
                # Everything is auto-suspended: still try what the user has not switched off,
                # so an expired top-up never deadlocks a run. Manual "disabled" is absolute.
                usable = [m for m in chain if not health.is_manually_disabled(m.alias)]
            if not usable:
                raise LLMRouterError(
                    f"All models for role '{role}' are disabled in the cockpit: "
                    + ", ".join(m.alias for m in chain)
                )
            chain = usable

        for model in chain:
            adapter = self.adapters.get(model.provider)
            if adapter is None:
                errors.append(f"{model.alias}: no adapter for provider '{model.provider}'")
                continue

            for attempt in range(defaults.max_retries + 1):
                # A concurrent worker may have spent the balance or received a stop
                # decision during backoff or before a fallback provider is tried.
                if self.cost_tracker is not None:
                    self.cost_tracker.check_budget()
                try:
                    resp = adapter.complete(
                        model,
                        effective_request,
                        timeout_sec=defaults.timeout_sec,
                    )
                    if not resp.model_alias:
                        resp.model_alias = model.alias
                    if not resp.provider:
                        resp.provider = model.provider
                    if not resp.model_id:
                        resp.model_id = model.model_id

                    if self.cost_tracker is not None:
                        self.cost_tracker.record(
                            role=role,
                            model=model,
                            usage=resp.usage,
                            latency_ms=resp.latency_ms,
                            node_id=node_id,
                            success=True,
                        )
                    return resp

                except RetryableLLMError as exc:
                    if attempt < defaults.max_retries:
                        delay = (
                            exc.retry_after_sec
                            if exc.retry_after_sec is not None
                            else min(
                                defaults.backoff_max_sec,
                                defaults.backoff_base_sec * (2**attempt),
                            )
                        )
                        self._sleep(delay)
                        continue
                    err_msg = f"{model.alias} (retryable exhausted): {exc}"
                    errors.append(err_msg)
                    self._suspend_if_billing(model.alias, exc.status_code, str(exc))
                    if self.cost_tracker is not None:
                        self.cost_tracker.record(
                            role=role,
                            model=model,
                            usage=TokenUsage(),
                            latency_ms=0,
                            node_id=node_id,
                            success=False,
                            error=str(exc),
                            enforce_budget=False,
                        )
                    break

                except NonRetryableLLMError as exc:
                    err_msg = f"{model.alias} (non-retryable): {exc}"
                    errors.append(err_msg)
                    self._suspend_if_billing(model.alias, exc.status_code, str(exc))
                    if self.cost_tracker is not None:
                        self.cost_tracker.record(
                            role=role,
                            model=model,
                            usage=TokenUsage(),
                            latency_ms=0,
                            node_id=node_id,
                            success=False,
                            error=str(exc),
                            enforce_budget=False,
                        )
                    break

        raise LLMRouterError(f"All models failed for role '{role}': " + " | ".join(errors))
