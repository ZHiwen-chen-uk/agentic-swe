"""MCPToolBridge: role-scoped external MCP tool & resource aggregator for Direction A.

Bridges external MCP Servers into Agentic SWE while preserving all v2.0 invariants:
1. Deterministic `mcp__<server>__<tool>` naming & lexicographical sorting so Layer 1
   provider prompt caching in `BaseAgent` is never invalidated across steps.
2. Dual role enforcement (`MCPServerConfig.allowed_roles` AND `ExecutorPolicy.allowed_mcp_servers`)
   plus per-server `tool_allowlist` / `tool_denylist`.
3. Mandatory `scrub_secrets()` redaction + head/tail truncation + full log file persistence.
4. Verbatim `read_resource(server, uri)` & `list_resource_index()` for `ContextPacker`.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agentic_swe.config import MCPRegistry, MCPServerConfig
from agentic_swe.core.llm_router import ToolDefinition
from agentic_swe.mcp.client import MCPClientSession
from agentic_swe.mcp.protocol import (
    MCPError,
    MCPResourceSpec,
    MCPToolSpec,
    format_mcp_tool_name,
    parse_mcp_resource_ref,
)
from agentic_swe.tools.schemas import ExecutorPolicy, ToolResult
from agentic_swe.tools.scrubber import scrub_secrets

logger = logging.getLogger(__name__)

SessionFactory = Callable[[MCPServerConfig], MCPClientSession]

__all__ = ["MCPToolBridge", "format_mcp_tool_name", "parse_mcp_resource_ref"]


@dataclass(frozen=True)
class _BoundMCPTool:
    namespaced_name: str
    server_alias: str
    original_name: str
    spec: MCPToolSpec


class MCPToolBridge:
    """Thread-safe pool and schema/resource adapter for configured external MCP Servers."""

    def __init__(
        self,
        registry: MCPRegistry,
        *,
        log_dir: str | Path | None = None,
        extra_secrets: list[str] | None = None,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.registry = registry
        self.log_dir = Path(log_dir).resolve() if log_dir is not None else None
        self.extra_secrets = list(extra_secrets or [])
        self._session_factory: SessionFactory = session_factory or MCPClientSession
        self._lock = threading.RLock()
        self._sessions: dict[str, MCPClientSession] = {}
        self._server_tools_cache: dict[str, list[_BoundMCPTool]] = {}
        self._tool_lookup: dict[str, _BoundMCPTool] = {}
        self._server_resources_cache: dict[str, list[MCPResourceSpec]] = {}

    def has_servers(self) -> bool:
        return any(cfg.enabled for cfg in self.registry.servers.values())

    def allowed_server_aliases_for_role(self, role: str) -> list[str]:
        return [cfg.alias for cfg in self.registry.servers_for_role(role)]

    def _get_session(self, server_alias: str) -> tuple[MCPServerConfig, MCPClientSession]:
        cfg = self.registry.servers.get(server_alias)
        if cfg is None or not cfg.enabled:
            raise MCPError(f"MCP server '{server_alias}' is not configured or disabled.")
        with self._lock:
            sess = self._sessions.get(server_alias)
            if sess is None:
                sess = self._session_factory(cfg)
                self._sessions[server_alias] = sess
            return cfg, sess

    @staticmethod
    def _is_tool_permitted_by_server(cfg: MCPServerConfig, raw_name: str) -> bool:
        if raw_name in cfg.tool_denylist:
            return False
        return not (cfg.tool_allowlist and raw_name not in cfg.tool_allowlist)

    def _load_server_tools(self, server_alias: str) -> list[_BoundMCPTool]:
        with self._lock:
            cached = self._server_tools_cache.get(server_alias)
            if cached is not None:
                return cached

        cfg, sess = self._get_session(server_alias)
        raw_specs = sess.list_tools()
        bound_list: list[_BoundMCPTool] = []
        for spec in raw_specs:
            if not self._is_tool_permitted_by_server(cfg, spec.name):
                continue
            ns_name = format_mcp_tool_name(server_alias, spec.name)
            bound = _BoundMCPTool(
                namespaced_name=ns_name,
                server_alias=server_alias,
                original_name=spec.name,
                spec=spec,
            )
            bound_list.append(bound)

        bound_list.sort(key=lambda b: b.namespaced_name)
        with self._lock:
            self._server_tools_cache[server_alias] = bound_list
            for b in bound_list:
                self._tool_lookup[b.namespaced_name] = b
        return bound_list

    def _effective_servers_for_policy(self, policy: ExecutorPolicy) -> list[str]:
        role_ok = set(self.allowed_server_aliases_for_role(policy.role))
        if policy.allowed_mcp_servers is None:
            return sorted(role_ok)
        if not policy.allowed_mcp_servers:
            return []
        return sorted(alias for alias in set(policy.allowed_mcp_servers) if alias in role_ok)

    def get_tool_definitions(self, policy: ExecutorPolicy) -> list[ToolDefinition]:
        """Return deterministically sorted `ToolDefinition`s permitted for `policy`."""
        defs: list[ToolDefinition] = []
        for alias in self._effective_servers_for_policy(policy):
            try:
                bound_tools = self._load_server_tools(alias)
            except MCPError as exc:
                logger.warning(
                    "Skipping unreachable MCP server '%s' during tool discovery: %s",
                    alias,
                    exc,
                )
                continue

            for b in bound_tools:
                desc_prefix = f"[MCP:{alias}/{b.original_name}] "
                full_desc = (
                    desc_prefix + b.spec.description
                    if b.spec.description
                    else f"{desc_prefix}External MCP tool '{b.original_name}'."
                )
                defs.append(
                    ToolDefinition(
                        name=b.namespaced_name,
                        description=full_desc,
                        parameters=b.spec.inputSchema,
                    )
                )
        defs.sort(key=lambda d: d.name)
        return defs

    def _collect_secrets_for_server(self, server_alias: str) -> list[str]:
        secrets = list(self.extra_secrets)
        with self._lock:
            sess = self._sessions.get(server_alias)
        if sess is not None:
            secrets.extend(sess.collect_allowed_secret_values())
        return secrets

    def _truncate_and_persist(
        self,
        server_alias: str,
        raw_text: str,
        policy: ExecutorPolicy,
    ) -> tuple[str, bool, str | None]:
        scrubbed = scrub_secrets(
            raw_text,
            extra_secrets=self._collect_secrets_for_server(server_alias),
        )
        if len(scrubbed) <= policy.max_output_chars:
            return scrubbed, False, None

        log_path_str: str | None = None
        if self.log_dir is not None:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                fpath = self.log_dir / f"mcp_{server_alias}_{uuid.uuid4().hex[:10]}.log"
                fpath.write_text(scrubbed, encoding="utf-8")
                log_path_str = str(fpath)
            except OSError:
                log_path_str = None

        omitted = max(0, len(scrubbed) - policy.head_chars - policy.tail_chars)
        excerpt = (
            f"{scrubbed[: policy.head_chars]}\n"
            f"... [TRUNCATED {omitted} chars from MCP output] ...\n"
            f"{scrubbed[-policy.tail_chars :]}"
        )
        return excerpt, True, log_path_str

    def dispatch_tool(
        self,
        tool_name: str,
        arguments: dict[str, object],
        *,
        policy: ExecutorPolicy,
    ) -> ToolResult:
        """Validate policy permissions, invoke external MCP tool, and scrub/truncate output."""
        permitted_aliases = set(self._effective_servers_for_policy(policy))
        if not permitted_aliases:
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=f"No external MCP servers are permitted for role '{policy.role}'.",
            )

        # Ensure tool metadata for permitted servers is populated
        with self._lock:
            bound = self._tool_lookup.get(tool_name)
        if bound is None:
            for alias in sorted(permitted_aliases):
                try:
                    self._load_server_tools(alias)
                except MCPError:
                    continue
            with self._lock:
                bound = self._tool_lookup.get(tool_name)

        if bound is None:
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=f"Unknown or unpermitted MCP tool '{tool_name}'.",
            )

        if bound.server_alias not in permitted_aliases:
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=(
                    f"MCP server '{bound.server_alias}' is not permitted for role '{policy.role}'."
                ),
            )

        try:
            _cfg, sess = self._get_session(bound.server_alias)
            call_res = sess.call_tool(bound.original_name, dict(arguments))
        except MCPError as exc:
            err_msg = scrub_secrets(
                str(exc),
                extra_secrets=self._collect_secrets_for_server(bound.server_alias),
            )
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=err_msg,
                metadata={"mcp_server": bound.server_alias, "mcp_tool": bound.original_name},
            )

        joined = "\n".join(c.text for c in call_res.content if c.text).strip()
        output_text, truncated, log_path = self._truncate_and_persist(
            bound.server_alias, joined, policy
        )
        if call_res.isError:
            return ToolResult(
                ok=False,
                tool=tool_name,
                output=output_text,
                error=output_text[:400] or f"MCP tool '{bound.original_name}' reported isError=True.",
                truncated=truncated,
                log_path=log_path,
                metadata={"mcp_server": bound.server_alias, "mcp_tool": bound.original_name},
            )

        return ToolResult(
            ok=True,
            tool=tool_name,
            output=output_text,
            truncated=truncated,
            log_path=log_path,
            metadata={"mcp_server": bound.server_alias, "mcp_tool": bound.original_name},
        )

    def list_resource_index(
        self,
        *,
        role: str = "architect",
        max_entries: int = 60,
    ) -> list[str]:
        """List addressable `server::uri` strings across servers permitted for `role`."""
        entries: list[str] = []
        for alias in self.allowed_server_aliases_for_role(role):
            with self._lock:
                cached = self._server_resources_cache.get(alias)
            if cached is None:
                try:
                    _cfg, sess = self._get_session(alias)
                    cached = sess.list_resources()
                    with self._lock:
                        self._server_resources_cache[alias] = cached
                except MCPError as exc:
                    logger.debug("MCP server '%s' resources/list unavailable: %s", alias, exc)
                    continue

            for r in cached:
                label = f"{alias}::{r.uri}"
                if r.name and r.name != r.uri:
                    label += f" ({r.name})"
                entries.append(label)
                if len(entries) >= max_entries:
                    return entries
        return entries

    def read_resource(
        self,
        server_alias: str,
        uri: str,
        *,
        role: str | None = None,
    ) -> tuple[str, str] | None:
        """Read verbatim text from `server_alias::uri`; returns `(source_label, text)` or `None`."""
        cfg = self.registry.servers.get(server_alias)
        if cfg is None or not cfg.enabled:
            return None
        if role is not None and role not in cfg.allowed_roles:
            return None

        try:
            _cfg, sess = self._get_session(server_alias)
            contents = sess.read_resource(uri)
        except MCPError as exc:
            logger.debug(
                "Failed reading MCP resource '%s::%s': %s", server_alias, uri, exc
            )
            return None

        texts = [c.text for c in contents if c.text.strip()]
        if not texts:
            return None
        combined = "\n\n".join(texts)
        scrubbed = scrub_secrets(
            combined,
            extra_secrets=self._collect_secrets_for_server(server_alias),
            scrub_generic_kv=False,
        )
        return f"mcp:{server_alias}/{uri}", scrubbed

    def close(self) -> None:
        """Shut down all active MCP client sessions cleanly."""
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            sess.close()
