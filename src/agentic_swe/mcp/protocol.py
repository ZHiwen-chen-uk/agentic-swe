"""MCP (Model Context Protocol) JSON-RPC 2.0 wire types and stdio framing helpers.

Implements the standard MCP specification (`2024-11-05` / `2025-03-26`) using only
`pydantic` and the Python standard library, matching Agentic SWE's minimal dependency footprint.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import IO, Any, Literal

from pydantic import BaseModel, Field

LATEST_PROTOCOL_VERSION = "2025-03-26"
FALLBACK_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = frozenset(
    {"2024-11-05", "2025-03-26", "2025-06-18"}
)

# Standard JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

JSONRPCId = str | int | None


class MCPError(RuntimeError):
    """Base error raised by MCP client or server operations."""

    def __init__(self, message: str, *, code: int = INTERNAL_ERROR, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class JSONRPCErrorPayload(BaseModel):
    """JSON-RPC 2.0 error object."""

    code: int
    message: str
    data: Any = None


class MCPServerInfo(BaseModel):
    """Implementation metadata exchanged during `initialize`."""

    name: str
    version: str


class MCPToolSpec(BaseModel):
    """Standard MCP Tool descriptor returned by `tools/list`."""

    name: str
    description: str = ""
    inputSchema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class MCPTextContent(BaseModel):
    """Text content item inside an MCP tool result."""

    type: Literal["text"] = "text"
    text: str


class MCPCallToolResult(BaseModel):
    """Standard MCP `tools/call` response payload."""

    content: list[MCPTextContent] = Field(default_factory=list)
    structuredContent: dict[str, Any] | None = None
    isError: bool = False


class MCPResourceSpec(BaseModel):
    """Concrete addressable MCP Resource returned by `resources/list`."""

    uri: str
    name: str
    description: str = ""
    mimeType: str = "application/json"


class MCPResourceTemplateSpec(BaseModel):
    """Parameterized URI template returned by `resources/templates/list`."""

    uriTemplate: str
    name: str
    description: str = ""
    mimeType: str = "application/json"


class MCPResourceContent(BaseModel):
    """Single resource item returned inside `resources/read`."""

    uri: str
    mimeType: str = "text/plain"
    text: str


def make_jsonrpc_result(req_id: JSONRPCId, result: dict[str, Any]) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 success envelope."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }


def make_jsonrpc_error(
    req_id: JSONRPCId,
    code: int,
    message: str,
    *,
    data: Any = None,
) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 error envelope."""
    err_obj: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err_obj["data"] = data
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": err_obj,
    }


def negotiate_protocol_version(client_version: str | None) -> str:
    """Echo supported client MCP version or return stable fallback."""
    if client_version and client_version.strip() in SUPPORTED_PROTOCOL_VERSIONS:
        return client_version.strip()
    return FALLBACK_PROTOCOL_VERSION


_SAFE_TOOL_CHARS_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def format_mcp_tool_name(server_alias: str, raw_tool_name: str) -> str:
    """Format a provider-safe namespaced tool identifier `mcp__<server>__<tool>` (<= 64 chars)."""
    clean_tool = _SAFE_TOOL_CHARS_RE.sub("_", raw_tool_name.strip()).strip("_") or "tool"
    candidate = f"mcp__{server_alias}__{clean_tool}"
    if len(candidate) <= 64:
        return candidate
    digest = uuid.uuid5(uuid.NAMESPACE_OID, f"{server_alias}:{raw_tool_name}").hex[:6]
    prefix_budget = max(8, 64 - 7)
    return f"{candidate[:prefix_budget]}_{digest}"


def parse_mcp_resource_ref(ref: str) -> tuple[str, str] | None:
    """Parse canonical `server_alias::resource_uri` reference string."""
    cleaned = ref.strip()
    if "::" not in cleaned:
        return None
    server_part, uri_part = cleaned.split("::", 1)
    server_alias = server_part.strip()
    uri = uri_part.strip()
    if not server_alias or not uri or " " in server_alias:
        return None
    return server_alias, uri


def read_jsonrpc_message(stream: IO[bytes]) -> dict[str, Any] | None:
    """Read one JSON-RPC message from a binary stream.

    Supports both standard MCP newline-delimited JSON (`{...}\\n`) and LSP-style
    `Content-Length: N\\r\\n\\r\\n` framing for maximum interoperability across clients.
    Returns `None` on clean EOF.
    """
    while True:
        first_line = stream.readline()
        if not first_line:
            return None
        stripped = first_line.strip()
        if not stripped:
            continue

        # Branch 1: LSP-style Content-Length header framing
        if stripped.lower().startswith(b"content-length:"):
            try:
                content_len = int(stripped.split(b":", 1)[1].strip())
            except ValueError as exc:
                raise MCPError(f"Malformed Content-Length header: {exc}", code=PARSE_ERROR) from exc

            # Consume remaining headers until blank line
            while True:
                hdr_line = stream.readline()
                if not hdr_line:
                    return None
                if not hdr_line.strip():
                    break

            body = b""
            remaining = content_len
            while remaining > 0:
                chunk = stream.read(remaining)
                if not chunk:
                    break
                body += chunk
                remaining -= len(chunk)

            try:
                parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise MCPError(f"Invalid JSON payload: {exc}", code=PARSE_ERROR) from exc
            if not isinstance(parsed, dict):
                raise MCPError("JSON-RPC message must be a JSON object.", code=INVALID_REQUEST)
            return parsed

        # Branch 2: Standard MCP newline-delimited UTF-8 JSON
        try:
            parsed = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MCPError(f"Invalid JSON line: {exc}", code=PARSE_ERROR) from exc
        if not isinstance(parsed, dict):
            raise MCPError("JSON-RPC message must be a JSON object.", code=INVALID_REQUEST)
        return parsed


def write_jsonrpc_message(stream: IO[bytes], message: dict[str, Any]) -> None:
    """Write one newline-delimited UTF-8 JSON-RPC message and flush immediately."""
    encoded = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    stream.write(encoded)
    stream.flush()
