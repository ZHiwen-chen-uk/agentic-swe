"""Hardened MCP JSON-RPC 2.0 Client Session supporting `stdio` and Streamable `http`.

Security & reliability invariants:
- `stdio` subprocesses start with `build_safe_shell_env()` (never leaking host LLM API keys)
  plus only explicitly allowlisted `env_allowlist` keys from `MCPServerConfig`.
- Windows process-tree cleanup (`taskkill /F /T` + `CREATE_NO_WINDOW`) prevents console
  flashes and orphan processes when a server hangs or times out.
- Background reader queue enforces strict per-request wall-clock timeouts on blocking pipes.
- `http` transport supports both `application/json` and `text/event-stream` MCP replies,
  plus `Mcp-Session-Id` session continuity.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Self

import httpx

from agentic_swe import __version__
from agentic_swe.config import MCPServerConfig
from agentic_swe.mcp.protocol import (
    LATEST_PROTOCOL_VERSION,
    MCPCallToolResult,
    MCPError,
    MCPResourceContent,
    MCPResourceSpec,
    MCPTextContent,
    MCPToolSpec,
    read_jsonrpc_message,
    write_jsonrpc_message,
)
from agentic_swe.tools.scrubber import (
    build_safe_shell_env,
    resolve_console_python,
    win_subprocess_kwargs,
)

logger = logging.getLogger(__name__)


def _terminate_mcp_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Force-terminate an MCP stdio server subprocess and all child processes."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=creationflags,
                check=False,
            )
    with contextlib.suppress(OSError):
        proc.kill()
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc.wait(timeout=2)


class MCPClientSession:
    """Stateful JSON-RPC 2.0 client session connected to one external MCP Server."""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._req_counter = 0
        self._initialized = False

        # Stdio transport handles
        self._proc: subprocess.Popen[bytes] | None = None
        self._inbox: queue.Queue[dict[str, Any] | Exception | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None

        # HTTP transport handles
        self._external_http_client = http_client is not None
        self._http_client = http_client
        self._mcp_session_id: str | None = None

    def collect_allowed_secret_values(self) -> list[str]:
        """Return secret values explicitly injected into this MCP server for output scrubbing."""
        vals: list[str] = []
        for env_key in self.config.env_allowlist:
            v = os.environ.get(env_key, "").strip()
            if len(v) >= 6:
                vals.append(v)
        for env_key in self.config.headers_env.values():
            v = os.environ.get(env_key, "").strip()
            if len(v) >= 6:
                vals.append(v)
        for k, raw_val in self.config.env.items():
            v = str(raw_val).strip()
            k_low = k.lower()
            is_sensitive_key = any(
                tok in k_low for tok in ("key", "token", "secret", "password", "auth", "cred")
            )
            if len(v) >= 6 and (is_sensitive_key or len(v) >= 16):
                vals.append(v)
        return vals

    def _build_stdio_env(self) -> dict[str, str]:
        env = build_safe_shell_env(extra_env=self.config.env)
        # Only forward host env vars explicitly listed in `env_allowlist`
        for key in self.config.env_allowlist:
            k_clean = key.strip()
            if k_clean and k_clean in os.environ:
                env[k_clean] = os.environ[k_clean]
        return env

    def _resolve_command(self) -> list[str]:
        raw_cmd = self.config.command.strip()
        if raw_cmd.lower() in ("python", "python3", "sys.executable"):
            exe = resolve_console_python(sys.executable)
        else:
            exe = shutil.which(raw_cmd) or raw_cmd
        return [exe, *self.config.args]

    def _ensure_stdio_started(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        cmd = self._resolve_command()
        cwd = Path(self.config.cwd).resolve() if self.config.cwd else None
        new_group = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=cwd,
                env=self._build_stdio_env(),
                **win_subprocess_kwargs(extra_flags=new_group),
            )
        except OSError as exc:
            raise MCPError(
                f"Failed to start MCP stdio server '{self.config.alias}' ({cmd[0]}): {exc}"
            ) from exc

        self._inbox = queue.Queue()
        self._proc = proc

        def _reader_loop() -> None:
            assert proc.stdout is not None
            try:
                while True:
                    msg = read_jsonrpc_message(proc.stdout)
                    if msg is None:
                        self._inbox.put(None)
                        break
                    self._inbox.put(msg)
            except (OSError, ValueError, MCPError) as exc:
                self._inbox.put(exc)

        t = threading.Thread(
            target=_reader_loop,
            daemon=True,
            name=f"mcp-stdio-reader-{self.config.alias}",
        )
        t.start()
        self._reader_thread = t
        self._initialized = False
        return proc

    def _build_http_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._mcp_session_id:
            headers["Mcp-Session-Id"] = self._mcp_session_id
        for hdr_name, env_var in self.config.headers_env.items():
            val = os.environ.get(env_var, "").strip()
            if not val:
                continue
            if hdr_name.lower() == "authorization" and " " not in val:
                headers[hdr_name] = f"Bearer {val}"
            else:
                headers[hdr_name] = val
        return headers

    def _ensure_http_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=self.config.timeout_sec)
        return self._http_client

    @staticmethod
    def _parse_sse_jsonrpc(raw_text: str, req_id: int) -> dict[str, Any]:
        last_obj: dict[str, Any] | None = None
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            data_str = stripped[5:].strip()
            if not data_str:
                continue
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                last_obj = obj
                if obj.get("id") == req_id:
                    return obj
        if last_obj is not None:
            return last_obj
        raise MCPError("No JSON-RPC payload found in MCP SSE response.")

    def _send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params

        if self.config.transport == "stdio":
            proc = self._ensure_stdio_started()
            if proc.stdin is None:
                raise MCPError(f"MCP stdio stdin closed for '{self.config.alias}'.")
            try:
                write_jsonrpc_message(proc.stdin, msg)
            except OSError as exc:
                raise MCPError(
                    f"Failed writing notification to MCP server '{self.config.alias}': {exc}"
                ) from exc
            return

        client = self._ensure_http_client()
        assert self.config.url is not None
        try:
            resp = client.post(
                self.config.url,
                json=msg,
                headers=self._build_http_headers(),
                timeout=self.config.timeout_sec,
            )
            sid = resp.headers.get("mcp-session-id")
            if sid:
                self._mcp_session_id = sid
        except httpx.HTTPError as exc:
            raise MCPError(
                f"HTTP notification to MCP server '{self.config.alias}' failed: {exc}"
            ) from exc

    def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        skip_init: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if not skip_init and not self._initialized:
                self.initialize()

            self._req_counter += 1
            req_id = self._req_counter
            payload: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
            }
            if params is not None:
                payload["params"] = params

            if self.config.transport == "stdio":
                reply = self._request_stdio(req_id, payload)
            else:
                reply = self._request_http(req_id, payload)

            if "error" in reply and reply["error"] is not None:
                err = reply["error"]
                if isinstance(err, dict):
                    raise MCPError(
                        f"MCP server '{self.config.alias}' error ({err.get('code')}): "
                        f"{err.get('message')}",
                        code=int(err.get("code") or -32603),
                        data=err.get("data"),
                    )
                raise MCPError(f"MCP server '{self.config.alias}' error: {err}")

            res = reply.get("result")
            if not isinstance(res, dict):
                raise MCPError(
                    f"Malformed MCP result from '{self.config.alias}' for '{method}'."
                )
            return res

    def _request_stdio(self, req_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._ensure_stdio_started()
        if proc.stdin is None:
            raise MCPError(f"MCP stdio stdin unavailable for '{self.config.alias}'.")
        try:
            write_jsonrpc_message(proc.stdin, payload)
        except OSError as exc:
            self.close()
            raise MCPError(
                f"Broken pipe writing to MCP server '{self.config.alias}': {exc}"
            ) from exc

        deadline = time.monotonic() + self.config.timeout_sec
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise MCPError(
                    f"MCP stdio server '{self.config.alias}' timed out after "
                    f"{self.config.timeout_sec:.1f}s on '{payload.get('method')}'."
                )
            try:
                item = self._inbox.get(timeout=remaining)
            except queue.Empty as exc:
                self.close()
                raise MCPError(
                    f"MCP stdio server '{self.config.alias}' timed out after "
                    f"{self.config.timeout_sec:.1f}s on '{payload.get('method')}'."
                ) from exc

            if item is None:
                self.close()
                raise MCPError(
                    f"MCP stdio server '{self.config.alias}' closed stdout unexpectedly."
                )
            if isinstance(item, Exception):
                self.close()
                raise MCPError(
                    f"Protocol error reading from MCP server '{self.config.alias}': {item}"
                ) from item

            # Ignore server-initiated notifications while waiting for matching req_id
            if "id" not in item:
                continue
            if item.get("id") == req_id:
                return item

    def _request_http(self, req_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._ensure_http_client()
        assert self.config.url is not None
        try:
            resp = client.post(
                self.config.url,
                json=payload,
                headers=self._build_http_headers(),
                timeout=self.config.timeout_sec,
            )
        except httpx.HTTPError as exc:
            raise MCPError(
                f"HTTP request to MCP server '{self.config.alias}' failed: {exc}"
            ) from exc

        if resp.status_code >= 400:
            raise MCPError(
                f"MCP HTTP server '{self.config.alias}' returned status {resp.status_code}: "
                f"{resp.text[:300]}"
            )

        sid = resp.headers.get("mcp-session-id")
        if sid:
            self._mcp_session_id = sid

        ctype = resp.headers.get("content-type", "").lower()
        if "text/event-stream" in ctype:
            return self._parse_sse_jsonrpc(resp.text, req_id)

        try:
            parsed = resp.json()
        except ValueError as exc:
            raise MCPError(
                f"Invalid JSON from MCP HTTP server '{self.config.alias}': {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise MCPError(
                f"Expected JSON object from MCP HTTP server '{self.config.alias}'."
            )
        return parsed

    def initialize(self) -> dict[str, Any]:
        """Perform the MCP `initialize` + `notifications/initialized` handshake."""
        with self._lock:
            if self._initialized:
                return {"alreadyInitialized": True}
            res = self._request(
                "initialize",
                {
                    "protocolVersion": LATEST_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "agentic-swe-client", "version": __version__},
                },
                skip_init=True,
            )
            self._send_notification("notifications/initialized")
            self._initialized = True
            return res

    def list_tools(self) -> list[MCPToolSpec]:
        res = self._request("tools/list")
        raw_tools = res.get("tools")
        if not isinstance(raw_tools, list):
            return []
        out: list[MCPToolSpec] = []
        for item in raw_tools:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                schema = item.get("inputSchema")
                out.append(
                    MCPToolSpec(
                        name=item["name"],
                        description=str(item.get("description") or ""),
                        inputSchema=(
                            schema
                            if isinstance(schema, dict)
                            else {"type": "object", "properties": {}}
                        ),
                    )
                )
        return out

    def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> MCPCallToolResult:
        res = self._request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )
        raw_content = res.get("content")
        texts: list[MCPTextContent] = []
        if isinstance(raw_content, list):
            for block in raw_content:
                if isinstance(block, dict):
                    if block.get("type") == "text" and isinstance(block.get("text"), str):
                        texts.append(MCPTextContent(text=block["text"]))
                    elif "resource" in block and isinstance(block["resource"], dict):
                        r_txt = block["resource"].get("text")
                        if isinstance(r_txt, str):
                            texts.append(MCPTextContent(text=r_txt))
                    else:
                        texts.append(MCPTextContent(text=json.dumps(block, ensure_ascii=False)))
        structured = res.get("structuredContent")
        return MCPCallToolResult(
            content=texts,
            structuredContent=structured if isinstance(structured, dict) else None,
            isError=bool(res.get("isError", False)),
        )

    def list_resources(self) -> list[MCPResourceSpec]:
        res = self._request("resources/list")
        raw_res = res.get("resources")
        if not isinstance(raw_res, list):
            return []
        out: list[MCPResourceSpec] = []
        for item in raw_res:
            if isinstance(item, dict) and isinstance(item.get("uri"), str):
                out.append(
                    MCPResourceSpec(
                        uri=item["uri"],
                        name=str(item.get("name") or item["uri"]),
                        description=str(item.get("description") or ""),
                        mimeType=str(item.get("mimeType") or "text/plain"),
                    )
                )
        return out

    def read_resource(self, uri: str) -> list[MCPResourceContent]:
        res = self._request("resources/read", {"uri": uri})
        raw_contents = res.get("contents")
        if not isinstance(raw_contents, list):
            return []
        out: list[MCPResourceContent] = []
        for item in raw_contents:
            if isinstance(item, dict) and isinstance(item.get("uri"), str):
                text_val = item.get("text")
                if not isinstance(text_val, str):
                    blob_val = item.get("blob")
                    text_val = f"[binary blob: {len(blob_val)} chars]" if isinstance(blob_val, str) else ""
                out.append(
                    MCPResourceContent(
                        uri=item["uri"],
                        mimeType=str(item.get("mimeType") or "text/plain"),
                        text=text_val,
                    )
                )
        return out

    def close(self) -> None:
        with self._lock:
            self._initialized = False
            if self._proc is not None:
                proc = self._proc
                self._proc = None
                if proc.stdin is not None:
                    with contextlib.suppress(OSError):
                        proc.stdin.close()
                _terminate_mcp_process_tree(proc)
            if self._http_client is not None and not self._external_http_client:
                with contextlib.suppress(Exception):
                    self._http_client.close()
                self._http_client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
