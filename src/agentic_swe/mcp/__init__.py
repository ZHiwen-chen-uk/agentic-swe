"""Model Context Protocol (MCP) Server & Client integration for Agentic SWE."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentic_swe.mcp.protocol import (
    FALLBACK_PROTOCOL_VERSION,
    LATEST_PROTOCOL_VERSION,
    MCPCallToolResult,
    MCPError,
    MCPResourceContent,
    MCPResourceSpec,
    MCPResourceTemplateSpec,
    MCPServerInfo,
    MCPTextContent,
    MCPToolSpec,
    format_mcp_tool_name,
    parse_mcp_resource_ref,
)

if TYPE_CHECKING:
    from agentic_swe.mcp.bridge import MCPToolBridge
    from agentic_swe.mcp.client import MCPClientSession
    from agentic_swe.mcp.manager import MCPIntegrationManager
    from agentic_swe.mcp.server import AgenticSWEMCPServer, create_mcp_server
    from agentic_swe.mcp.workbench import MCPWorkbenchService

__all__ = [
    "FALLBACK_PROTOCOL_VERSION",
    "LATEST_PROTOCOL_VERSION",
    "AgenticSWEMCPServer",
    "MCPCallToolResult",
    "MCPClientSession",
    "MCPError",
    "MCPIntegrationManager",
    "MCPResourceContent",
    "MCPResourceSpec",
    "MCPResourceTemplateSpec",
    "MCPServerInfo",
    "MCPTextContent",
    "MCPToolBridge",
    "MCPToolSpec",
    "MCPWorkbenchService",
    "create_mcp_server",
    "format_mcp_tool_name",
    "parse_mcp_resource_ref",
]


def __getattr__(name: str) -> Any:
    if name == "MCPToolBridge":
        from agentic_swe.mcp.bridge import MCPToolBridge

        return MCPToolBridge
    if name == "MCPClientSession":
        from agentic_swe.mcp.client import MCPClientSession

        return MCPClientSession
    if name == "MCPIntegrationManager":
        from agentic_swe.mcp.manager import MCPIntegrationManager

        return MCPIntegrationManager
    if name in ("AgenticSWEMCPServer", "create_mcp_server"):
        from agentic_swe.mcp import server

        return getattr(server, name)
    if name == "MCPWorkbenchService":
        from agentic_swe.mcp.workbench import MCPWorkbenchService

        return MCPWorkbenchService
    raise AttributeError(f"module 'agentic_swe.mcp' has no attribute '{name}'")
