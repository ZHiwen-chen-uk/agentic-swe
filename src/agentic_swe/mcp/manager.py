"""Bidirectional MCP Integration Manager for the Agentic SWE Cockpit UI.

Manages both MCP directions from a single thread-safe control plane:
1. Direction A (Agentic SWE as MCP Client):
   - CRUD, JSON snippet import, role scoping, secret masking, and atomic persistence
     to `mcp_servers.yaml` with instant in-memory `AppConfig.mcp_registry` hot-reload.
   - Live connection probing (`initialize` + `tools/list` + optional `resources/list`)
     with strict timeout enforcement and Windows process-tree cleanup.
2. Direction B (Agentic SWE as MCP Server):
   - Safe inspection, one-click installation, and removal of the `agentic-swe` stdio
     MCP server entry across Antigravity, Claude Code, Cursor, and Codex CLI configs.
   - Ready-to-copy JSON/TOML/CLI snippets and in-process `AgenticSWEMCPServer` self-test.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Literal

from agentic_swe.config import (
    AppConfig,
    MCPAllowedRole,
    MCPRegistry,
    MCPServerConfig,
    MCPTransport,
)
from agentic_swe.mcp.bridge import MCPToolBridge, format_mcp_tool_name
from agentic_swe.mcp.client import MCPClientSession
from agentic_swe.mcp.protocol import MCPError
from agentic_swe.mcp.server import AgenticSWEMCPServer
from agentic_swe.mcp.workbench import MCPWorkbenchService
from agentic_swe.tools.scrubber import resolve_console_python, scrub_secrets

ExternalClientId = Literal["antigravity", "claude_code", "cursor", "codex"]

_SERVER_ENTRY_KEY = "agentic-swe"
_VALID_ROLES: tuple[MCPAllowedRole, ...] = (
    "architect",
    "critic",
    "coder",
    "tester",
    "librarian",
)
_DEFAULT_IMPORT_ROLES: list[MCPAllowedRole] = ["architect", "critic", "coder"]

EXTERNAL_MCP_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "context7",
        "label": "📚 Context7 实时库文档",
        "alias": "context7",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@upstash/context7-mcp"],
        "url": "",
        "env_allowlist": [],
        "allowed_roles": ["architect", "critic", "coder"],
        "description": "拉取最新第三方框架与 SDK 官方文档切片，减少过时 API 幻觉。",
    },
    {
        "id": "fetch",
        "label": "🌐 Fetch 网页文档抓取",
        "alias": "web_fetch",
        "transport": "stdio",
        "command": "uvx",
        "args": ["mcp-server-fetch"],
        "url": "",
        "env_allowlist": [],
        "allowed_roles": ["architect", "critic", "coder"],
        "description": "抓取指定网页或在线技术规范并转换为干净的 Markdown。",
    },
    {
        "id": "filesystem",
        "label": "📂 Filesystem 外部参考目录",
        "alias": "ref_fs",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
        "url": "",
        "env_allowlist": [],
        "allowed_roles": ["architect", "critic", "coder"],
        "description": "挂载工作区之外的共享协议目录或参考仓库（请在参数末尾改为真实路径）。",
    },
    {
        "id": "python_stdio",
        "label": "🐍 本地 Python MCP 服务",
        "alias": "local_py_mcp",
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "your_mcp_module"],
        "url": "",
        "env_allowlist": [],
        "allowed_roles": ["architect", "critic", "coder"],
        "description": "使用当前 Python 环境启动本地自定义 stdio MCP 模块或脚本。",
    },
    {
        "id": "http_remote",
        "label": "☁️ 远程 / 本地 HTTP MCP",
        "alias": "team_http_mcp",
        "transport": "http",
        "command": "",
        "args": [],
        "url": "http://127.0.0.1:9100/mcp",
        "env_allowlist": [],
        "allowed_roles": ["architect", "critic", "coder"],
        "description": "通过 Streamable HTTP 接入团队内部知识库、RAG 或远程 MCP 网关。",
    },
)

_TOML_SECTION_HEADER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")


def _mask_value(raw: str) -> str:
    val = str(raw)
    if not val:
        return ""
    if len(val) <= 6:
        return "***"
    return f"{val[:2]}***{val[-2:]}"


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def normalize_mcp_alias(raw_name: str, existing: set[str] | None = None) -> str:
    """Sanitize an arbitrary MCP server key into a valid `MCPRegistry` alias."""
    cleaned = raw_name.strip().lstrip("@")
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", cleaned)
    cleaned = re.sub(r"_{2,}", "_", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    cleaned = cleaned.strip("-_")[:32] or "mcp-server"
    if "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    if existing is None or cleaned not in existing:
        return cleaned

    base = cleaned[:28].rstrip("-_") or "mcp"
    idx = 2
    while f"{base}-{idx}" in existing:
        idx += 1
    return f"{base}-{idx}"


def _extract_default_workspace_from_args(args: list[Any]) -> str | None:
    str_args = [str(a) for a in args]
    for idx, item in enumerate(str_args):
        if item == "--default-workspace" and idx + 1 < len(str_args):
            return str_args[idx + 1]
        if item.startswith("--default-workspace="):
            return item.split("=", 1)[1]
    return None


def _upsert_codex_toml_section(
    existing_text: str,
    *,
    server_key: str,
    command: str,
    args: list[str],
) -> str:
    """Upsert `[mcp_servers.<server_key>]` in TOML while preserving all other sections."""
    if existing_text.strip():
        try:
            tomllib.loads(existing_text)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"现有 Codex config.toml 存在语法错误，已拒绝覆盖：{exc}") from exc

    cleaned = _remove_codex_toml_section(existing_text, server_key=server_key)
    cmd_json = json.dumps(command, ensure_ascii=False)
    args_json = "[" + ", ".join(json.dumps(a, ensure_ascii=False) for a in args) + "]"
    block = f"[mcp_servers.{server_key}]\ncommand = {cmd_json}\nargs = {args_json}\n"

    out = f"{cleaned.rstrip()}\n\n{block}" if cleaned.strip() else block
    # Verify generated TOML is strictly valid before touching disk
    tomllib.loads(out)
    return out


def _remove_codex_toml_section(existing_text: str, *, server_key: str) -> str:
    if not existing_text.strip():
        return existing_text
    target_headers = {
        f"mcp_servers.{server_key}",
        f'mcp_servers."{server_key}"',
        f"mcp_servers.'{server_key}'",
    }
    lines = existing_text.splitlines()
    kept: list[str] = []
    skipping = False
    for line in lines:
        m = _TOML_SECTION_HEADER_RE.match(line)
        if m is not None:
            sec_name = m.group(1).strip()
            skipping = sec_name in target_headers or any(
                sec_name.startswith(h + ".") for h in target_headers
            )
        if not skipping:
            kept.append(line)
    out = "\n".join(kept).rstrip()
    return (out + "\n") if out else ""


class MCPIntegrationManager:
    """Thread-safe bidirectional MCP configuration, probing, and IDE client installer."""

    def __init__(
        self,
        app_config: AppConfig,
        *,
        home_dir: Path | None = None,
    ) -> None:
        self.app_config = app_config
        self._explicit_home_dir = Path(home_dir).expanduser().resolve() if home_dir else None
        self._lock = threading.RLock()

    @property
    def home_dir(self) -> Path:
        if self._explicit_home_dir is not None:
            return self._explicit_home_dir
        return Path.home().resolve()

    def resolve_mcp_yaml_path(self) -> Path:
        if self.app_config.mcp_yaml_path is not None:
            return self.app_config.mcp_yaml_path.resolve()
        return (self.app_config.paths.project_root / "mcp_servers.yaml").resolve()

    def resolve_swe_python_executable(self) -> str:
        """Return a console-capable Python executable (never `pythonw.exe`)."""
        venv_py_win = self.app_config.paths.project_root / ".venv" / "Scripts" / "python.exe"
        if venv_py_win.is_file():
            return str(venv_py_win.resolve())
        venv_py_posix = self.app_config.paths.project_root / ".venv" / "bin" / "python"
        if venv_py_posix.is_file():
            return str(venv_py_posix.resolve())
        return resolve_console_python(sys.executable)

    def build_inbound_stdio_spec(
        self,
        *,
        workspace_root: str | None = None,
        bind_workspace: bool = False,
    ) -> tuple[str, list[str]]:
        cmd = self.resolve_swe_python_executable()
        proj_root = str(self.app_config.paths.project_root.resolve())
        args = ["-m", "agentic_swe.mcp", "--project-root", proj_root]
        if bind_workspace and workspace_root and str(workspace_root).strip():
            ws_norm = str(Path(workspace_root).expanduser().resolve())
            args.extend(["--default-workspace", ws_norm])
        return cmd, args

    # === Direction A: External MCP Servers (`mcp_servers.yaml`) ===

    @staticmethod
    def serialize_server(cfg: MCPServerConfig) -> dict[str, Any]:
        env_keys = sorted(cfg.env.keys())
        masked_env = {k: _mask_value(cfg.env[k]) for k in env_keys}
        referenced_env_vars = sorted(
            {
                *(k.strip() for k in cfg.env_allowlist if k.strip()),
                *(v.strip() for v in cfg.headers_env.values() if v.strip()),
            }
        )
        env_status = {
            var_name: bool(os.environ.get(var_name, "").strip())
            for var_name in referenced_env_vars
        }
        return {
            "alias": cfg.alias,
            "enabled": cfg.enabled,
            "transport": cfg.transport,
            "command": cfg.command,
            "args": list(cfg.args),
            "cwd": cfg.cwd,
            "url": cfg.url,
            "env_keys": env_keys,
            "masked_env": masked_env,
            "env_allowlist": list(cfg.env_allowlist),
            "headers_env": dict(cfg.headers_env),
            "env_status": env_status,
            "allowed_roles": list(cfg.allowed_roles),
            "tool_allowlist": list(cfg.tool_allowlist),
            "tool_denylist": list(cfg.tool_denylist),
            "timeout_sec": cfg.timeout_sec,
        }

    def _persist_registry_locked(self, registry: MCPRegistry) -> Path:
        yaml_path = self.resolve_mcp_yaml_path()
        registry.save_yaml(yaml_path)
        self.app_config.mcp_registry = registry
        self.app_config.mcp_yaml_path = yaml_path
        return yaml_path

    def upsert_external_server(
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
        clean_alias = alias.strip()
        if not clean_alias:
            raise ValueError("MCP 服务别名不能为空。")

        with self._lock:
            current_map = {
                k: v.model_copy(deep=True)
                for k, v in self.app_config.mcp_registry.servers.items()
            }
            base_existing = current_map.get(previous_alias or clean_alias) or current_map.get(
                clean_alias
            )
            merged_env: dict[str, str] = (
                {} if (replace_env or base_existing is None) else dict(base_existing.env)
            )
            for rk in remove_env_keys or []:
                merged_env.pop(rk.strip(), None)
            for ek, ev in (env_updates or {}).items():
                ek_clean = ek.strip()
                if not ek_clean:
                    continue
                if ev == "":
                    merged_env.pop(ek_clean, None)
                else:
                    merged_env[ek_clean] = str(ev)

            roles_clean: list[MCPAllowedRole] = (
                list(allowed_roles)
                if allowed_roles is not None
                else (
                    list(base_existing.allowed_roles)
                    if base_existing is not None
                    else list(_DEFAULT_IMPORT_ROLES)
                )
            )
            cfg = MCPServerConfig(
                alias=clean_alias,
                transport=transport,
                enabled=enabled,
                command=command.strip(),
                args=[str(a) for a in (args or []) if str(a) != ""],
                cwd=cwd.strip() if (cwd and cwd.strip()) else None,
                env=merged_env,
                env_allowlist=[s.strip() for s in (env_allowlist or []) if s.strip()],
                url=url.strip() if (url and url.strip()) else None,
                headers_env={
                    k.strip(): v.strip()
                    for k, v in (headers_env or {}).items()
                    if k.strip() and v.strip()
                },
                allowed_roles=roles_clean,
                tool_allowlist=[s.strip() for s in (tool_allowlist or []) if s.strip()],
                tool_denylist=[s.strip() for s in (tool_denylist or []) if s.strip()],
                timeout_sec=float(timeout_sec),
            )
            if previous_alias and previous_alias != clean_alias:
                current_map.pop(previous_alias, None)
            current_map[clean_alias] = cfg
            next_registry = MCPRegistry(servers=current_map)
            yaml_path = self._persist_registry_locked(next_registry)

        return {
            "ok": True,
            "alias": clean_alias,
            "yaml_path": str(yaml_path),
            "server": self.serialize_server(next_registry.servers[clean_alias]),
        }

    def toggle_external_server(self, alias: str, enabled: bool) -> dict[str, Any]:
        clean_alias = alias.strip()
        with self._lock:
            if clean_alias not in self.app_config.mcp_registry.servers:
                raise KeyError(f"未找到名为 '{clean_alias}' 的外部 MCP 服务。")
            current_map = {
                k: v.model_copy(deep=True)
                for k, v in self.app_config.mcp_registry.servers.items()
            }
            target = current_map[clean_alias]
            current_map[clean_alias] = target.model_copy(update={"enabled": bool(enabled)})
            # Re-validate (e.g. enabling a server checks non-empty command/url)
            next_registry = MCPRegistry(servers=current_map)
            yaml_path = self._persist_registry_locked(next_registry)
        return {
            "ok": True,
            "alias": clean_alias,
            "enabled": bool(enabled),
            "yaml_path": str(yaml_path),
            "server": self.serialize_server(next_registry.servers[clean_alias]),
        }

    def delete_external_server(self, alias: str) -> dict[str, Any]:
        clean_alias = alias.strip()
        with self._lock:
            if clean_alias not in self.app_config.mcp_registry.servers:
                raise KeyError(f"未找到名为 '{clean_alias}' 的外部 MCP 服务。")
            current_map = {
                k: v.model_copy(deep=True)
                for k, v in self.app_config.mcp_registry.servers.items()
                if k != clean_alias
            }
            next_registry = MCPRegistry(servers=current_map)
            yaml_path = self._persist_registry_locked(next_registry)
        return {
            "ok": True,
            "deleted": clean_alias,
            "yaml_path": str(yaml_path),
        }

    def import_mcp_json(
        self,
        raw_json: str,
        *,
        default_roles: list[MCPAllowedRole] | None = None,
        fallback_alias: str = "imported-mcp",
        overwrite: bool = True,
    ) -> dict[str, Any]:
        """Import standard `mcpServers` JSON snippets from GitHub / Claude / Cursor / Antigravity."""
        text = raw_json.strip()
        if not text:
            raise ValueError("请粘贴非空的 MCP JSON 配置。")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON 解析失败：{exc}") from exc
        if not isinstance(parsed, dict):
            raise TypeError("MCP JSON 顶层必须是对象（例如包含 mcpServers 字段）。")

        entries: dict[str, Any]
        if isinstance(parsed.get("mcpServers"), dict):
            entries = parsed["mcpServers"]
        elif isinstance(parsed.get("servers"), dict):
            entries = parsed["servers"]
        elif any(k in parsed for k in ("command", "url", "serverUrl")):
            inferred = fallback_alias.strip() or "imported-mcp"
            args_cand = parsed.get("args")
            if isinstance(args_cand, list):
                for tok in reversed(args_cand):
                    s_tok = str(tok).strip()
                    if s_tok and not s_tok.startswith("-"):
                        inferred = s_tok.split("/")[-1].replace("mcp-server-", "")
                        break
            entries = {inferred: parsed}
        else:
            entries = parsed

        if not entries:
            raise ValueError("未在 JSON 中找到任何可导入的 MCP 服务定义。")

        roles_to_use = list(default_roles) if default_roles is not None else list(
            _DEFAULT_IMPORT_ROLES
        )

        with self._lock:
            current_map = {
                k: v.model_copy(deep=True)
                for k, v in self.app_config.mcp_registry.servers.items()
            }
            reserved_names: set[str] = set() if overwrite else set(current_map.keys())
            imported_aliases: list[str] = []

            for raw_key, spec in entries.items():
                if not isinstance(spec, dict):
                    raise TypeError(f"服务 '{raw_key}' 的配置必须是 JSON 对象。")
                alias = normalize_mcp_alias(str(raw_key), existing=reserved_names)
                reserved_names.add(alias)

                raw_url = str(spec.get("url") or spec.get("serverUrl") or "").strip()
                raw_cmd = str(spec.get("command") or "").strip()
                raw_transport = str(spec.get("transport") or spec.get("type") or "").strip().lower()
                transport: MCPTransport = (
                    "http"
                    if (raw_transport in ("http", "streamable-http", "streamable_http") or (raw_url and not raw_cmd))
                    else "stdio"
                )
                raw_args = spec.get("args")
                args_list = (
                    [str(a) for a in raw_args] if isinstance(raw_args, list) else []
                )
                raw_env = spec.get("env")
                static_env: dict[str, str] = {}
                env_allow: list[str] = [
                    str(x).strip()
                    for x in (spec.get("env_allowlist") or [])
                    if str(x).strip()
                ]
                if isinstance(raw_env, dict):
                    for ek, ev in raw_env.items():
                        ek_s = str(ek).strip()
                        ev_s = str(ev).strip()
                        if not ek_s:
                            continue
                        # Recognize `${ENV_VAR}` or `$ENV_VAR` placeholders as host env_allowlist
                        m_env = re.fullmatch(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", ev_s)
                        if m_env:
                            var_ref = m_env.group(1)
                            if var_ref not in env_allow:
                                env_allow.append(var_ref)
                            if var_ref != ek_s and os.environ.get(var_ref):
                                static_env[ek_s] = os.environ[var_ref]
                        elif ev_s:
                            static_env[ek_s] = ev_s

                headers_env: dict[str, str] = {}
                if isinstance(spec.get("headers_env"), dict):
                    for hk, hv in spec["headers_env"].items():
                        if str(hk).strip() and str(hv).strip():
                            headers_env[str(hk).strip()] = str(hv).strip()
                if isinstance(spec.get("headers"), dict):
                    for hk, hv in spec["headers"].items():
                        m_hdr = re.fullmatch(
                            r"(?:Bearer\s+)?\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?",
                            str(hv).strip(),
                            flags=re.IGNORECASE,
                        )
                        if m_hdr and str(hk).strip():
                            headers_env[str(hk).strip()] = m_hdr.group(1)

                spec_roles = spec.get("allowed_roles")
                item_roles: list[MCPAllowedRole] = (
                    [r for r in spec_roles if r in _VALID_ROLES]
                    if isinstance(spec_roles, list)
                    else list(roles_to_use)
                ) or list(_DEFAULT_IMPORT_ROLES)

                enabled = not bool(spec.get("disabled", False)) and bool(
                    spec.get("enabled", True)
                )
                cfg = MCPServerConfig(
                    alias=alias,
                    transport=transport,
                    enabled=enabled,
                    command=raw_cmd,
                    args=args_list,
                    cwd=str(spec["cwd"]).strip() if spec.get("cwd") else None,
                    env=static_env,
                    env_allowlist=env_allow,
                    url=raw_url or None,
                    headers_env=headers_env,
                    allowed_roles=item_roles,
                    tool_allowlist=[
                        str(t).strip()
                        for t in (spec.get("tool_allowlist") or [])
                        if str(t).strip()
                    ],
                    tool_denylist=[
                        str(t).strip()
                        for t in (spec.get("tool_denylist") or [])
                        if str(t).strip()
                    ],
                    timeout_sec=float(spec.get("timeout_sec") or 30.0),
                )
                current_map[alias] = cfg
                imported_aliases.append(alias)

            next_registry = MCPRegistry(servers=current_map)
            yaml_path = self._persist_registry_locked(next_registry)

        return {
            "ok": True,
            "imported": imported_aliases,
            "yaml_path": str(yaml_path),
        }

    def probe_external_server(
        self,
        *,
        alias: str | None = None,
        draft: dict[str, Any] | None = None,
        timeout_sec: float = 12.0,
    ) -> dict[str, Any]:
        """Connect to a saved or draft external MCP server and list its tools & resources."""
        capped_timeout = min(max(float(timeout_sec), 2.0), 25.0)
        probe_cfg: MCPServerConfig

        with self._lock:
            saved = (
                self.app_config.mcp_registry.servers.get(alias.strip())
                if (alias and alias.strip())
                else None
            )

        if draft is not None:
            probe_alias = normalize_mcp_alias(
                str(draft.get("alias") or alias or "draft_probe")
            )
            base_env = dict(saved.env) if (saved is not None and not draft.get("replace_env")) else {}
            for rk in draft.get("remove_env_keys") or []:
                base_env.pop(str(rk).strip(), None)
            if isinstance(draft.get("env_updates"), dict):
                for ek, ev in draft["env_updates"].items():
                    ek_s = str(ek).strip()
                    if ek_s:
                        if ev == "":
                            base_env.pop(ek_s, None)
                        else:
                            base_env[ek_s] = str(ev)
            probe_cfg = MCPServerConfig(
                alias=probe_alias,
                transport="http" if draft.get("transport") == "http" else "stdio",
                enabled=True,
                command=str(draft.get("command") or "").strip(),
                args=[str(a) for a in (draft.get("args") or []) if str(a) != ""],
                cwd=str(draft["cwd"]).strip() if draft.get("cwd") else None,
                env=base_env,
                env_allowlist=[
                    str(s).strip()
                    for s in (draft.get("env_allowlist") or [])
                    if str(s).strip()
                ],
                url=str(draft["url"]).strip() if draft.get("url") else None,
                headers_env={
                    str(k).strip(): str(v).strip()
                    for k, v in (draft.get("headers_env") or {}).items()
                    if str(k).strip() and str(v).strip()
                },
                allowed_roles=[
                    r for r in (draft.get("allowed_roles") or _DEFAULT_IMPORT_ROLES)
                    if r in _VALID_ROLES
                ] or list(_DEFAULT_IMPORT_ROLES),
                tool_allowlist=[
                    str(s).strip()
                    for s in (draft.get("tool_allowlist") or [])
                    if str(s).strip()
                ],
                tool_denylist=[
                    str(s).strip()
                    for s in (draft.get("tool_denylist") or [])
                    if str(s).strip()
                ],
                timeout_sec=capped_timeout,
            )
        elif saved is not None:
            probe_cfg = saved.model_copy(
                update={"enabled": True, "timeout_sec": min(saved.timeout_sec, capped_timeout)}
            )
        else:
            raise KeyError(f"未找到待探测的 MCP 服务 '{alias or ''}'。")

        started = time.perf_counter()
        extra_secrets: list[str] = []
        try:
            with MCPClientSession(probe_cfg) as sess:
                extra_secrets = sess.collect_allowed_secret_values()
                init_res = sess.initialize()
                tools = sess.list_tools()
                resources_supported = True
                try:
                    resources = sess.list_resources()
                except MCPError:
                    resources = []
                    resources_supported = False
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            server_info = init_res.get("serverInfo") if isinstance(init_res, dict) else {}
            if not isinstance(server_info, dict):
                server_info = {}
            tool_rows = [
                {
                    "name": t.name,
                    "namespaced_name": format_mcp_tool_name(probe_cfg.alias, t.name),
                    "description": scrub_secrets(t.description, extra_secrets=extra_secrets)[:240],
                    "permitted": MCPToolBridge._is_tool_permitted_by_server(probe_cfg, t.name),
                }
                for t in tools
            ]
            resource_rows = [
                {
                    "uri": r.uri,
                    "context_ref": f"{probe_cfg.alias}::{r.uri}",
                    "name": scrub_secrets(r.name, extra_secrets=extra_secrets)[:120],
                    "description": scrub_secrets(r.description, extra_secrets=extra_secrets)[:200],
                    "mimeType": r.mimeType,
                }
                for r in resources
            ]
            return {
                "ok": True,
                "alias": probe_cfg.alias,
                "latency_ms": latency_ms,
                "protocol_version": str(init_res.get("protocolVersion") or ""),
                "server_info": {
                    "name": scrub_secrets(str(server_info.get("name") or probe_cfg.alias)),
                    "version": scrub_secrets(str(server_info.get("version") or "")),
                },
                "tools": tool_rows,
                "permitted_tool_count": sum(1 for row in tool_rows if row["permitted"]),
                "resources_supported": resources_supported,
                "resources": resource_rows,
            }
        except (MCPError, OSError, ValueError, RuntimeError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return {
                "ok": False,
                "alias": probe_cfg.alias,
                "latency_ms": latency_ms,
                "error": scrub_secrets(str(exc), extra_secrets=extra_secrets),
                "tools": [],
                "resources": [],
            }

    # === Direction B: Agentic SWE as MCP Server (One-Click External IDE Integration) ===

    def _client_target_specs(self) -> dict[ExternalClientId, dict[str, Any]]:
        home = self.home_dir
        return {
            "antigravity": {
                "client_id": "antigravity",
                "title": "Antigravity",
                "subtitle": "Google Antigravity 全局 MCP 配置 (~/.gemini/config/mcp_config.json)",
                "brand": "gemini",
                "config_path": home / ".gemini" / "config" / "mcp_config.json",
                "format": "json_mcpServers",
                "detected": (
                    (home / ".gemini" / "antigravity").exists()
                    or (home / ".gemini").exists()
                    or shutil.which("agy") is not None
                ),
            },
            "claude_code": {
                "client_id": "claude_code",
                "title": "Claude Code",
                "subtitle": "Anthropic Claude Code 全局配置 (~/.claude.json)",
                "brand": "claude",
                "config_path": home / ".claude.json",
                "format": "json_claude",
                "detected": (
                    (home / ".claude").exists()
                    or (home / ".claude.json").exists()
                    or shutil.which("claude") is not None
                ),
            },
            "cursor": {
                "client_id": "cursor",
                "title": "Cursor",
                "subtitle": "Cursor IDE 全局 MCP 配置 (~/.cursor/mcp.json)",
                "brand": "custom",
                "config_path": home / ".cursor" / "mcp.json",
                "format": "json_mcpServers",
                "detected": (
                    (home / ".cursor").exists() or shutil.which("cursor") is not None
                ),
            },
            "codex": {
                "client_id": "codex",
                "title": "Codex CLI",
                "subtitle": "OpenAI Codex CLI 全局配置 (~/.codex/config.toml)",
                "brand": "gpt",
                "config_path": home / ".codex" / "config.toml",
                "format": "toml_codex",
                "detected": (
                    (home / ".codex").exists() or shutil.which("codex") is not None
                ),
            },
        }

    def inspect_external_clients(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cid, spec in self._client_target_specs().items():
            cpath: Path = spec["config_path"]
            fmt: str = spec["format"]
            exists = cpath.is_file()
            connected = False
            configured_cmd: str | None = None
            configured_ws: str | None = None
            parse_error: str | None = None

            if exists:
                try:
                    raw = cpath.read_text(encoding="utf-8")
                    if raw.strip():
                        if fmt.startswith("json_"):
                            obj = json.loads(raw)
                            mcp_map = obj.get("mcpServers") if isinstance(obj, dict) else None
                            entry = (
                                mcp_map.get(_SERVER_ENTRY_KEY)
                                if isinstance(mcp_map, dict)
                                else None
                            )
                            if isinstance(entry, dict):
                                connected = True
                                configured_cmd = str(entry.get("command") or "")
                                raw_args = entry.get("args")
                                if isinstance(raw_args, list):
                                    configured_ws = _extract_default_workspace_from_args(raw_args)
                        elif fmt == "toml_codex":
                            obj = tomllib.loads(raw)
                            mcp_map = obj.get("mcp_servers") if isinstance(obj, dict) else None
                            entry = (
                                mcp_map.get(_SERVER_ENTRY_KEY)
                                if isinstance(mcp_map, dict)
                                else None
                            )
                            if isinstance(entry, dict):
                                connected = True
                                configured_cmd = str(entry.get("command") or "")
                                raw_args = entry.get("args")
                                if isinstance(raw_args, list):
                                    configured_ws = _extract_default_workspace_from_args(raw_args)
                except (OSError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
                    parse_error = str(exc)

            out.append(
                {
                    "client_id": cid,
                    "title": spec["title"],
                    "subtitle": spec["subtitle"],
                    "brand": spec["brand"],
                    "config_path": str(cpath),
                    "config_exists": exists,
                    "detected": bool(spec["detected"]),
                    "connected": connected,
                    "configured_command": configured_cmd,
                    "configured_workspace": configured_ws,
                    "parse_error": parse_error,
                }
            )
        return out

    def install_to_external_client(
        self,
        client_id: ExternalClientId,
        *,
        workspace_root: str | None = None,
        bind_workspace: bool = False,
    ) -> dict[str, Any]:
        specs = self._client_target_specs()
        if client_id not in specs:
            raise ValueError(f"不支持的外部客户端类型：'{client_id}'")
        spec = specs[client_id]
        cpath: Path = spec["config_path"]
        fmt: str = spec["format"]
        cmd, args = self.build_inbound_stdio_spec(
            workspace_root=workspace_root,
            bind_workspace=bind_workspace,
        )

        with self._lock:
            if fmt.startswith("json_"):
                root_obj: dict[str, Any] = {}
                if cpath.is_file():
                    raw = cpath.read_text(encoding="utf-8")
                    if raw.strip():
                        try:
                            loaded = json.loads(raw)
                        except json.JSONDecodeError as exc:
                            raise ValueError(
                                f"现有配置文件 {cpath} 不是合法的 JSON，已拒绝覆盖：{exc}"
                            ) from exc
                        if not isinstance(loaded, dict):
                            raise TypeError(f"现有配置文件 {cpath} 顶层不是 JSON 对象。")
                        root_obj = loaded
                mcp_servers = root_obj.get("mcpServers")
                if mcp_servers is None:
                    mcp_servers = {}
                elif not isinstance(mcp_servers, dict):
                    raise TypeError(f"配置文件 {cpath} 中的 mcpServers 字段不是对象。")
                entry_payload: dict[str, Any] = {}
                if fmt == "json_claude":
                    entry_payload["type"] = "stdio"
                entry_payload["command"] = cmd
                entry_payload["args"] = args
                mcp_servers[_SERVER_ENTRY_KEY] = entry_payload
                root_obj["mcpServers"] = mcp_servers
                serialized = json.dumps(root_obj, indent=2, ensure_ascii=False) + "\n"
                _atomic_write_text(cpath, serialized)
            elif fmt == "toml_codex":
                existing_raw = cpath.read_text(encoding="utf-8") if cpath.is_file() else ""
                updated_toml = _upsert_codex_toml_section(
                    existing_raw,
                    server_key=_SERVER_ENTRY_KEY,
                    command=cmd,
                    args=args,
                )
                _atomic_write_text(cpath, updated_toml)

        clients = self.inspect_external_clients()
        target_status = next((c for c in clients if c["client_id"] == client_id), None)
        return {
            "ok": True,
            "action": "install",
            "client_id": client_id,
            "config_path": str(cpath),
            "command": cmd,
            "args": args,
            "client": target_status,
            "clients": clients,
        }

    def remove_from_external_client(self, client_id: ExternalClientId) -> dict[str, Any]:
        specs = self._client_target_specs()
        if client_id not in specs:
            raise ValueError(f"不支持的外部客户端类型：'{client_id}'")
        spec = specs[client_id]
        cpath: Path = spec["config_path"]
        fmt: str = spec["format"]
        removed = False

        with self._lock:
            if cpath.is_file():
                raw = cpath.read_text(encoding="utf-8")
                if raw.strip():
                    if fmt.startswith("json_"):
                        try:
                            loaded = json.loads(raw)
                        except json.JSONDecodeError as exc:
                            raise ValueError(
                                f"现有配置文件 {cpath} 不是合法的 JSON，无法安全移除：{exc}"
                            ) from exc
                        if (
                            isinstance(loaded, dict)
                            and isinstance(loaded.get("mcpServers"), dict)
                            and _SERVER_ENTRY_KEY in loaded["mcpServers"]
                        ):
                            loaded["mcpServers"].pop(_SERVER_ENTRY_KEY, None)
                            removed = True
                            serialized = (
                                json.dumps(loaded, indent=2, ensure_ascii=False) + "\n"
                            )
                            _atomic_write_text(cpath, serialized)
                    elif fmt == "toml_codex":
                        try:
                            parsed = tomllib.loads(raw)
                        except tomllib.TOMLDecodeError as exc:
                            raise ValueError(
                                f"现有配置文件 {cpath} 存在 TOML 语法错误，无法安全移除：{exc}"
                            ) from exc
                        mcp_sec = parsed.get("mcp_servers")
                        if isinstance(mcp_sec, dict) and _SERVER_ENTRY_KEY in mcp_sec:
                            updated = _remove_codex_toml_section(
                                raw, server_key=_SERVER_ENTRY_KEY
                            )
                            _atomic_write_text(cpath, updated)
                            removed = True

        clients = self.inspect_external_clients()
        target_status = next((c for c in clients if c["client_id"] == client_id), None)
        return {
            "ok": True,
            "action": "remove",
            "removed": removed,
            "client_id": client_id,
            "config_path": str(cpath),
            "client": target_status,
            "clients": clients,
        }

    def self_test_inbound_server(self, *, workspace_root: str | None = None) -> dict[str, Any]:
        """Run an in-process JSON-RPC handshake + discovery test on AgenticSWEMCPServer."""
        started = time.perf_counter()
        wb = MCPWorkbenchService(
            self.app_config,
            default_workspace=workspace_root,
            probe_cockpit=False,
        )
        srv = AgenticSWEMCPServer(wb)
        init_reply = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            }
        )
        tools_reply = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        res_reply = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        init_res = (init_reply or {}).get("result") or {}
        tools_list = ((tools_reply or {}).get("result") or {}).get("tools") or []
        res_list = ((res_reply or {}).get("result") or {}).get("resources") or []
        return {
            "ok": bool(init_res and tools_list),
            "latency_ms": latency_ms,
            "workspace_root": str(wb.resolve_workspace()),
            "server_info": init_res.get("serverInfo") or {},
            "protocol_version": init_res.get("protocolVersion") or "",
            "tools": [
                {"name": t.get("name"), "description": t.get("description")}
                for t in tools_list
                if isinstance(t, dict)
            ],
            "resources": [
                {"uri": r.get("uri"), "name": r.get("name"), "description": r.get("description")}
                for r in res_list
                if isinstance(r, dict)
            ],
        }

    def build_status_snapshot(
        self,
        *,
        active_workspace: str | None = None,
        bind_workspace_preview: bool = False,
    ) -> dict[str, Any]:
        """Build complete bidirectional MCP UI snapshot for `GET /api/mcp/status`."""
        with self._lock:
            servers_sorted = [
                self.serialize_server(cfg)
                for _alias, cfg in sorted(
                    self.app_config.mcp_registry.servers.items(),
                    key=lambda item: item[0],
                )
            ]
        enabled_ext_count = sum(1 for s in servers_sorted if s["enabled"])
        yaml_path = self.resolve_mcp_yaml_path()

        cmd, args = self.build_inbound_stdio_spec(
            workspace_root=active_workspace,
            bind_workspace=bind_workspace_preview,
        )
        std_json_snippet = json.dumps(
            {"mcpServers": {_SERVER_ENTRY_KEY: {"command": cmd, "args": args}}},
            indent=2,
            ensure_ascii=False,
        )
        claude_json_snippet = json.dumps(
            {
                "mcpServers": {
                    _SERVER_ENTRY_KEY: {
                        "type": "stdio",
                        "command": cmd,
                        "args": args,
                    }
                }
            },
            indent=2,
            ensure_ascii=False,
        )
        codex_toml_snippet = _upsert_codex_toml_section(
            "",
            server_key=_SERVER_ENTRY_KEY,
            command=cmd,
            args=args,
        ).strip()
        cli_quoted = " ".join(f'"{p}"' if (" " in p or "'" in p) else p for p in [cmd, *args])

        clients = self.inspect_external_clients()
        connected_clients_count = sum(1 for c in clients if c["connected"])

        wb_preview = MCPWorkbenchService(
            self.app_config,
            default_workspace=active_workspace,
            probe_cockpit=False,
        )
        srv_preview = AgenticSWEMCPServer(wb_preview)

        return {
            "ok": True,
            "active_workspace": active_workspace or str(self.app_config.paths.project_root),
            "inbound_server": {
                "server_name": _SERVER_ENTRY_KEY,
                "python_command": cmd,
                "args": args,
                "project_root": str(self.app_config.paths.project_root.resolve()),
                "http_endpoint_path": "/mcp",
                "connected_clients_count": connected_clients_count,
                "clients": clients,
                "exposed_tools": [
                    {"name": t.name, "description": t.description}
                    for t in srv_preview.list_tools()
                ],
                "exposed_resources": [
                    {"uri": r.uri, "name": r.name, "description": r.description}
                    for r in srv_preview.list_resources()
                ],
                "snippets": {
                    "mcp_config_json": std_json_snippet,
                    "claude_json": claude_json_snippet,
                    "codex_toml": codex_toml_snippet,
                    "cli_command": cli_quoted,
                },
            },
            "external_servers": {
                "yaml_path": str(yaml_path),
                "yaml_exists": yaml_path.is_file(),
                "total_count": len(servers_sorted),
                "enabled_count": enabled_ext_count,
                "available_roles": list(_VALID_ROLES),
                "presets": list(EXTERNAL_MCP_PRESETS),
                "servers": servers_sorted,
            },
        }
