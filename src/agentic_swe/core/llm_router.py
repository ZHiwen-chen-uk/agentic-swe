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
        raise RetryableLLMError(
            msg, status_code=resp.status_code, retry_after_sec=retry_after
        )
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
                tr_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "call_unknown",
                    "content": msg.content,
                }
                if (
                    wire_messages
                    and wire_messages[-1]["role"] == "user"
                    and isinstance(wire_messages[-1]["content"], list)
                    and all(
                        b.get("type") == "tool_result" for b in wire_messages[-1]["content"]
                    )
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
                for tc in msg.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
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
                            "parameters": t.parameters,
                        }
                        for t in request.tools
                    ]
                }
            ]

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
                tool_calls.append(
                    ToolCall(
                        name=fc["name"],
                        arguments=_safe_json_loads(fc.get("args")),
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
    ) -> None:
        self.registry = registry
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

    def complete_for_role(
        self,
        role: str,
        request: LLMRequest,
        *,
        node_id: str | None = None,
        model_override: str | None = None,
    ) -> LLMResponse:
        if self.cost_tracker is not None:
            self.cost_tracker.check_budget()

        if model_override:
            chain = [self.registry.get_model(model_override)]
            default_temp = self.registry.defaults.temperature
        else:
            chain = self.registry.get_role_chain(role)
            route = self.registry.roles[role]
            default_temp = (
                route.temperature
                if route.temperature is not None
                else self.registry.defaults.temperature
            )

        effective_request = request.model_copy(
            update={
                "temperature": (
                    request.temperature if request.temperature is not None else default_temp
                )
            }
        )

        defaults = self.registry.defaults
        errors: list[str] = []

        for model in chain:
            adapter = self.adapters.get(model.provider)
            if adapter is None:
                errors.append(f"{model.alias}: no adapter for provider '{model.provider}'")
                continue

            for attempt in range(defaults.max_retries + 1):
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

        raise LLMRouterError(
            f"All models failed for role '{role}': " + " | ".join(errors)
        )
