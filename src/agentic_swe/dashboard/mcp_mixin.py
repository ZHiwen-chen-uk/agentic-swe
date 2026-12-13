"""Cockpit control plane for bidirectional MCP integration (thin layer over MCPIntegrationManager)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Literal

from agentic_swe.config import MCPAllowedRole, MCPTransport
from agentic_swe.mcp.manager import ExternalClientId, MCPIntegrationManager


class MCPControlMixin:
    """Mixin for CockpitRuntime; state is initialised by CockpitRuntime.__init__."""

    mcp_manager: MCPIntegrationManager
    _lock: threading.Lock
    _active_workspace: str

    if TYPE_CHECKING:
        # Provided by CockpitRuntime.
        def _record_control_audit(self, action: str, detail: dict[str, Any]) -> None: ...

    def mcp_status(self, *, bind_workspace_preview: bool = False) -> dict[str, Any]:
        with self._lock:
            ws = self._active_workspace
        return self.mcp_manager.build_status_snapshot(
            active_workspace=ws,
            bind_workspace_preview=bind_workspace_preview,
        )

    def upsert_mcp_server(
        self,
        *,
        alias: str,
        transport: MCPTransport = "stdio",
        enabled: bool = True,
        command: str = "",
        args: list[str] | None = None,
        cwd: str | None = None,
        url: str | None = None,
        env_updates: dict[str, str] | None = None,
        remove_env_keys: list[str] | None = None,
        replace_env: bool = False,
        env_allowlist: list[str] | None = None,
        headers_env: dict[str, str] | None = None,
        allowed_roles: list[MCPAllowedRole] | None = None,
        tool_allowlist: list[str] | None = None,
        tool_denylist: list[str] | None = None,
        timeout_sec: float = 30.0,
        previous_alias: str | None = None,
    ) -> dict[str, Any]:
        res = self.mcp_manager.upsert_external_server(
            alias=alias,
            transport=transport,
            enabled=enabled,
            command=command,
            args=args,
            cwd=cwd,
            url=url,
            env_updates=env_updates,
            remove_env_keys=remove_env_keys,
            replace_env=replace_env,
            env_allowlist=env_allowlist,
            headers_env=headers_env,
            allowed_roles=allowed_roles,
            tool_allowlist=tool_allowlist,
            tool_denylist=tool_denylist,
            timeout_sec=timeout_sec,
            previous_alias=previous_alias,
        )
        self._record_control_audit(
            "mcp_server_upsert",
            {
                "alias": res["alias"],
                "transport": transport,
                "enabled": enabled,
                "allowed_roles": allowed_roles,
            },
        )
        return {**res, "snapshot": self.mcp_status()}

    def toggle_mcp_server(self, alias: str, enabled: bool) -> dict[str, Any]:
        res = self.mcp_manager.toggle_external_server(alias, enabled)
        self._record_control_audit("mcp_server_toggle", {"alias": alias, "enabled": enabled})
        return {**res, "snapshot": self.mcp_status()}

    def delete_mcp_server(self, alias: str) -> dict[str, Any]:
        res = self.mcp_manager.delete_external_server(alias)
        self._record_control_audit("mcp_server_delete", {"alias": alias})
        return {**res, "snapshot": self.mcp_status()}

    def import_mcp_servers_json(
        self,
        raw_json: str,
        *,
        default_roles: list[MCPAllowedRole] | None = None,
        fallback_alias: str = "imported-mcp",
        overwrite: bool = True,
    ) -> dict[str, Any]:
        res = self.mcp_manager.import_mcp_json(
            raw_json,
            default_roles=default_roles,
            fallback_alias=fallback_alias,
            overwrite=overwrite,
        )
        self._record_control_audit(
            "mcp_server_import_json",
            {"imported": res["imported"], "overwrite": overwrite},
        )
        return {**res, "snapshot": self.mcp_status()}

    def probe_mcp_server(
        self,
        *,
        alias: str | None = None,
        draft: dict[str, Any] | None = None,
        timeout_sec: float = 12.0,
    ) -> dict[str, Any]:
        return self.mcp_manager.probe_external_server(
            alias=alias,
            draft=draft,
            timeout_sec=timeout_sec,
        )

    def configure_external_mcp_client(
        self,
        client_id: ExternalClientId,
        *,
        action: Literal["install", "remove"] = "install",
        bind_workspace: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            ws = self._active_workspace
        if action == "remove":
            res = self.mcp_manager.remove_from_external_client(client_id)
        else:
            res = self.mcp_manager.install_to_external_client(
                client_id,
                workspace_root=ws,
                bind_workspace=bind_workspace,
            )
        self._record_control_audit(
            "mcp_client_configure",
            {
                "client_id": client_id,
                "action": action,
                "bind_workspace": bind_workspace,
                "workspace_root": ws if bind_workspace else None,
            },
        )
        return {**res, "snapshot": self.mcp_status(bind_workspace_preview=bind_workspace)}

    def self_test_mcp_server(self) -> dict[str, Any]:
        with self._lock:
            ws = self._active_workspace
        return self.mcp_manager.self_test_inbound_server(workspace_root=ws)
