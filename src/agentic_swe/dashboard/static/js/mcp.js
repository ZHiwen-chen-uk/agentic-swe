// Cockpit front end: MCP integration center (both directions).
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === MCP Bidirectional Integration Center ===
let currentMcpSnapshot = null;
let activeMcpSnippetKey = "mcp_config_json";
const mcpProbeResults = {}; // alias -> probe response

const MCP_ROLE_LABELS = {
  architect: "方案决策",
  critic: "红队反方",
  coder: "核心开发",
  tester: "质量测试",
  librarian: "记忆蒸馏",
};

function syncMcpSummaryBadges(summary) {
  if (!summary) return;
  const extEnabled = Number(summary.enabled_external_count || 0);
  const extTotal = Number(summary.total_external_count || 0);
  const ideConnected = Number(summary.connected_clients_count || 0);
  const activeTotal = extEnabled + ideConnected;

  const navBadge = document.getElementById("navMcpBadge");
  if (navBadge) {
    if (activeTotal > 0 || extTotal > 0) {
      navBadge.style.display = "inline-flex";
      navBadge.textContent = String(activeTotal);
      navBadge.className = "pill mono " + (activeTotal > 0 ? "healthy" : "");
      navBadge.title = `已接入外部 IDE: ${ideConnected} · 已启用外部 MCP 服务: ${extEnabled}/${extTotal}`;
    } else {
      navBadge.style.display = "none";
    }
  }

  const hdrBtn = document.getElementById("headerMcpBtn");
  if (hdrBtn) {
    hdrBtn.className = "pill mono " + (activeTotal > 0 ? "healthy" : "");
    hdrBtn.textContent = activeTotal > 0 ? `🔌 MCP · ${activeTotal}` : "🔌 MCP";
    hdrBtn.title = `MCP 双向接入中心 · 外部 IDE 已挂载 ${ideConnected} 个 · 外部 MCP 已启用 ${extEnabled}/${extTotal}（点击管理）`;
  }
}

function parseMcpArgsInput(rawText) {
  const trimmed = String(rawText || "").trim();
  if (!trimmed) return [];
  if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) return parsed.map((x) => String(x));
    } catch {}
  }
  if (trimmed.includes("\n")) {
    return trimmed.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  }
  // Single-line shell-like split respecting single/double quotes (safe for Windows paths)
  const tokens = [];
  let cur = "";
  let quote = null;
  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed[i];
    if (quote) {
      if (ch === quote) quote = null;
      else cur += ch;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (/\s/.test(ch)) {
      if (cur) { tokens.push(cur); cur = ""; }
    } else {
      cur += ch;
    }
  }
  if (cur) tokens.push(cur);
  return tokens;
}

function parseCsvOrLines(rawText) {
  return String(rawText || "")
    .split(/[\r\n,]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function parseKeyValueLines(rawText) {
  const out = {};
  String(rawText || "").split(/\r?\n/).forEach((line) => {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) return;
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx <= 0) return;
    const k = trimmed.slice(0, eqIdx).trim();
    const v = trimmed.slice(eqIdx + 1).trim();
    if (k && v) out[k] = v;
  });
  return out;
}

function renderProbeDrawerHtml(res) {
  if (!res) return "";
  if (res.loading) {
    return `<div class="mcp-probe-drawer" style="color:var(--cyan);">⏳ 正在握手探测 MCP 服务并拉取工具清单...</div>`;
  }
  if (!res.ok) {
    return `<div class="mcp-probe-drawer err"><strong>❌ 连接探测失败 (${escapeHtml(res.latency_ms ?? "--")} ms)</strong><div style="margin-top:4px;white-space:pre-wrap;word-break:break-word;">${escapeHtml(res.error || "未知连接错误")}</div></div>`;
  }
  const srvName = res.server_info?.name || res.alias || "MCP Server";
  const srvVer = res.server_info?.version ? ` v${res.server_info.version}` : "";
  const tools = Array.isArray(res.tools) ? res.tools : [];
  const resources = Array.isArray(res.resources) ? res.resources : [];
  const toolsHtml = tools.length
    ? `<div style="margin-top:6px;display:flex;flex-direction:column;gap:4px;">` +
      tools.map((t) => `
        <div style="padding:4px 7px;border-radius:6px;background:rgba(255,255,255,0.03);border:1px solid rgba(36,49,73,0.7);${t.permitted ? "" : "opacity:0.5;text-decoration:line-through;"}">
          <code class="mono" style="color:${t.permitted ? "#93c5fd" : "var(--muted)"};font-weight:600;">${escapeHtml(t.namespaced_name)}</code>
          ${!t.permitted ? '<span class="pill warning" style="font-size:10px;padding:0 5px;margin-left:4px;">已被过滤</span>' : ""}
          ${t.description ? `<span style="color:var(--muted);margin-left:6px;">${escapeHtml(t.description)}</span>` : ""}
        </div>
      `).join("") +
      `</div>`
    : `<div style="margin-top:4px;color:var(--muted);">该服务未暴露任何 Tool。</div>`;
  const resHtml = resources.length
    ? `<div style="margin-top:6px;font-size:11px;color:var(--muted);">可引用资源 (<code class="mono">context_refs.mcp_resources</code>)：` +
      resources.map((r) => `<code class="mono" style="color:#86efac;margin-left:5px;">${escapeHtml(r.context_ref)}</code>`).join(" ") +
      `</div>`
    : "";
  return `
    <div class="mcp-probe-drawer ok">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong style="color:#86efac;">✅ 握手成功 · ${escapeHtml(srvName + srvVer)}</strong>
        <span class="mono" style="font-size:11px;color:var(--muted);">${escapeHtml(res.latency_ms)} ms · 可用工具 ${res.permitted_tool_count}/${tools.length} · 资源 ${resources.length}</span>
      </div>
      ${toolsHtml}
      ${resHtml}
    </div>
  `;
}

function renderMcpCenter(snap) {
  if (!snap) return;
  currentMcpSnapshot = snap;
  const inbound = snap.inbound_server || {};
  const ext = snap.external_servers || {};
  const clients = inbound.clients || [];
  const servers = ext.servers || [];

  syncMcpSummaryBadges({
    enabled_external_count: ext.enabled_count || 0,
    total_external_count: ext.total_count || 0,
    connected_clients_count: inbound.connected_clients_count || 0,
  });

  const wsShort = document.getElementById("mcpActiveWsShort");
  if (wsShort) wsShort.textContent = folderBasename(snap.active_workspace || activeWorkspace || "");
  const yamlHint = document.getElementById("mcpYamlPathHint");
  if (yamlHint && ext.yaml_path) yamlHint.textContent = ext.yaml_path;

  // KPI Strip
  const kpiEl = document.getElementById("mcpKpiGrid");
  if (kpiEl) {
    kpiEl.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">已挂载外部 AI IDE</div>
        <div class="kpi-value ${(inbound.connected_clients_count || 0) > 0 ? "green" : ""}">${inbound.connected_clients_count || 0} / ${clients.length || 4}</div>
        <div class="kpi-sub">Antigravity · Claude · Cursor · Codex</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">已启用外部 MCP 服务</div>
        <div class="kpi-value ${(ext.enabled_count || 0) > 0 ? "cyan" : ""}">${ext.enabled_count || 0} <span style="font-size:13px;color:var(--muted);">/ ${ext.total_count || 0}</span></div>
        <div class="kpi-sub">${ext.yaml_exists ? "已持久化至 mcp_servers.yaml" : "尚未创建 mcp_servers.yaml"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">SWE 对外暴露能力</div>
        <div class="kpi-value cyan">${(inbound.exposed_tools || []).length} 工具 · ${(inbound.exposed_resources || []).length} 资源</div>
        <div class="kpi-sub">支持 Stdio 直读与本地 POST /mcp</div>
      </div>
    `;
  }

  // Direction B: External IDE Client Cards
  const clientsGrid = document.getElementById("mcpClientsGrid");
  if (clientsGrid) {
    clientsGrid.innerHTML = clients.map((c) => {
      const isConn = Boolean(c.connected);
      const pillCls = isConn ? "healthy" : (c.detected ? "free" : "");
      const pillTxt = isConn ? "已接入 ✓" : (c.detected ? "已检测到 · 可接入" : "未接入");
      const boundNote = c.configured_workspace
        ? `<div style="font-size:11px;color:#93c5fd;">📌 已绑定默认工作区：<code class="mono">${escapeHtml(c.configured_workspace)}</code></div>`
        : (isConn ? `<div style="font-size:11px;color:#86efac;">🔄 动态工作区模式（自动跟随看板或调用传参）</div>` : "");
      const errNote = c.parse_error
        ? `<div style="font-size:11px;color:#fca5a5;">⚠ 原配置文件解析异常：${escapeHtml(c.parse_error)}</div>`
        : "";
      return `
        <div class="mcp-client-card ${isConn ? "connected" : ""}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <div style="display:flex;align-items:center;gap:8px;min-width:0;">
              ${renderBrandIcon(c.brand || "custom", 19)}
              <strong style="font-size:13.5px;">${escapeHtml(c.title)}</strong>
            </div>
            <span class="pill ${pillCls}">${escapeHtml(pillTxt)}</span>
          </div>
          <div style="font-size:11px;color:var(--muted);line-height:1.4;">${escapeHtml(c.subtitle || "")}</div>
          <div class="mcp-cmd-box" style="font-size:10.5px;color:#94a3b8;">${escapeHtml(c.config_path)}</div>
          ${boundNote}
          ${errNote}
          <div style="display:flex;gap:7px;margin-top:auto;padding-top:3px;">
            <button type="button" class="${isConn ? "" : "primary"}" style="flex:1;justify-content:center;" data-mcp-client-action="install" data-client-id="${escapeHtml(c.client_id)}">
              ${isConn ? "↻ 同步更新配置" : `⚡ 一键接入到 ${escapeHtml(c.title)}`}
            </button>
            ${isConn ? `<button type="button" class="danger" data-mcp-client-action="remove" data-client-id="${escapeHtml(c.client_id)}">断开</button>` : ""}
          </div>
        </div>
      `;
    }).join("");
  }

  // Snippets Box
  renderActiveMcpSnippet();

  // Presets Chips (both on main page and inside Add Server modal)
  const presets = ext.presets || [];
  const presetsHtml = presets.map((p, idx) => `
    <button type="button" class="gs-chip" data-mcp-preset-idx="${idx}" title="${escapeHtml(p.description || "")}">${escapeHtml(p.label)}</button>
  `).join("");
  const barEl = document.getElementById("mcpPresetChipsBar");
  if (barEl) barEl.innerHTML = presetsHtml;
  const modalChipsEl = document.getElementById("mcpModalPresetChips");
  if (modalChipsEl) modalChipsEl.innerHTML = presetsHtml;

  // Direction A: Configured External MCP Servers
  const srvBox = document.getElementById("mcpExternalServersContainer");
  if (srvBox) {
    if (!servers.length) {
      srvBox.innerHTML = `
        <div style="border:1px dashed var(--border-strong);border-radius:11px;padding:20px;text-align:center;background:rgba(255,255,255,0.015);">
          <div style="font-size:13px;font-weight:600;color:var(--text);">当前尚未接入任何外部 MCP 服务</div>
          <div style="font-size:12px;color:var(--muted);margin-top:5px;">你可以点击上方预设模板一键填入，或直接粘贴第三方 MCP 仓库提供的 <code class="mono">mcpServers</code> JSON 配置。</div>
          <div style="display:flex;justify-content:center;gap:8px;margin-top:12px;flex-wrap:wrap;">
            <button type="button" class="primary" onclick="openMcpServerModal()">＋ 手动新增外部 MCP</button>
            <button type="button" onclick="openMcpImportModal()">📥 粘贴 JSON 快速导入</button>
          </div>
        </div>
      `;
    } else {
      srvBox.innerHTML = `<div class="mcp-servers-grid">` + servers.map((s) => {
        const cmdPreview = s.transport === "http"
          ? (s.url || "(未配置 URL)")
          : [s.command, ...(s.args || [])].join(" ");
        const roleBadges = (s.allowed_roles || []).map((r) =>
          `<span class="pill" style="font-size:10.5px;padding:1px 7px;">${escapeHtml(MCP_ROLE_LABELS[r] || r)}</span>`
        ).join(" ");
        const envEntries = Object.entries(s.env_status || {});
        const envBadges = envEntries.map(([k, ok]) =>
          `<span class="pill ${ok ? "healthy" : "warning"} mono" style="font-size:10px;padding:1px 6px;" title="${ok ? "宿主环境变量已就绪" : "当前宿主环境未检测到该变量"}">${ok ? "✓" : "⚠"} ${escapeHtml(k)}</span>`
        ).join(" ");
        const staticKeys = (s.env_keys || []).map((k) =>
          `<span class="pill mono" style="font-size:10px;padding:1px 6px;" title="已保存静态环境变量（脱敏保护）">🔑 ${escapeHtml(k)}=${escapeHtml((s.masked_env || {})[k] || "***")}</span>`
        ).join(" ");
        const probeState = mcpProbeResults[s.alias] || null;
        return `
          <div class="mcp-srv-card ${s.enabled ? "enabled" : "disabled"}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
              <div style="display:flex;align-items:center;gap:7px;min-width:0;">
                <strong class="mono" style="font-size:13.5px;color:#eef4ff;">${escapeHtml(s.alias)}</strong>
                <span class="pill free mono" style="font-size:10px;padding:1px 6px;">${escapeHtml(String(s.transport || "stdio").toUpperCase())}</span>
              </div>
              <span class="pill ${s.enabled ? "healthy" : ""}">${s.enabled ? "已启用" : "已停用"}</span>
            </div>
            <div class="mcp-cmd-box">${escapeHtml(cmdPreview)}</div>
            <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
              <span style="font-size:11px;color:var(--muted);">授权工位：</span>
              ${roleBadges || '<span style="font-size:11px;color:var(--muted);">未分配</span>'}
            </div>
            ${(envBadges || staticKeys) ? `<div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">${envBadges} ${staticKeys}</div>` : ""}
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:auto;padding-top:3px;">
              <button type="button" class="primary" style="padding:5px 9px;" data-mcp-srv-action="probe" data-alias="${escapeHtml(s.alias)}">⚡ 测试连接</button>
              <button type="button" style="padding:5px 9px;" data-mcp-srv-action="toggle" data-alias="${escapeHtml(s.alias)}" data-next-enabled="${s.enabled ? "0" : "1"}">${s.enabled ? "⏸ 停用" : "▶ 启用"}</button>
              <button type="button" style="padding:5px 9px;" data-mcp-srv-action="edit" data-alias="${escapeHtml(s.alias)}">✎ 编辑</button>
              <button type="button" class="danger" style="padding:5px 9px;" data-mcp-srv-action="delete" data-alias="${escapeHtml(s.alias)}">🗑 删除</button>
            </div>
            ${probeState ? renderProbeDrawerHtml(probeState) : ""}
          </div>
        `;
      }).join("") + `</div>`;
    }
  }
}

function renderActiveMcpSnippet() {
  const box = document.getElementById("mcpSnippetBox");
  if (!box || !currentMcpSnapshot) return;
  const snippets = currentMcpSnapshot.inbound_server?.snippets || {};
  box.textContent = snippets[activeMcpSnippetKey] || "";
  document.querySelectorAll("#mcpSnippetTabs .mcp-tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.snippetKey === activeMcpSnippetKey);
  });
}

async function fetchMcpStatus() {
  const bindWs = document.getElementById("mcpBindActiveWorkspaceChk")?.checked ? "1" : "0";
  try {
    const resp = await fetch(`/api/mcp/status?bind_workspace=${bindWs}`, { cache: "no-store" });
    if (resp.ok) {
      renderMcpCenter(await resp.json());
    }
  } catch (err) {
    console.error("Failed to fetch MCP status:", err);
  }
}

function syncMcpTransportFields() {
  const isHttp = document.getElementById("mcpSrvTransport").value === "http";
  document.getElementById("mcpStdioFields").style.display = isHttp ? "none" : "block";
  document.getElementById("mcpHttpFields").style.display = isHttp ? "block" : "none";
}

function fillMcpModalFromPreset(preset) {
  if (!preset) return;
  document.getElementById("mcpSrvAlias").value = preset.alias || "";
  document.getElementById("mcpSrvTransport").value = preset.transport || "stdio";
  document.getElementById("mcpSrvEnabled").checked = true;
  document.getElementById("mcpSrvCommand").value = preset.command || "";
  document.getElementById("mcpSrvArgs").value = (preset.args || []).join("\n");
  document.getElementById("mcpSrvCwd").value = "";
  document.getElementById("mcpSrvUrl").value = preset.url || "";
  document.getElementById("mcpSrvHeadersEnv").value = "";
  document.getElementById("mcpSrvEnvAllow").value = (preset.env_allowlist || []).join(", ");
  const roles = new Set(preset.allowed_roles || ["architect", "critic", "coder"]);
  document.querySelectorAll("#mcpRoleChecks input[type='checkbox']").forEach((cb) => {
    cb.checked = roles.has(cb.value);
  });
  syncMcpTransportFields();
}

function openMcpServerModal(editAlias = null, presetObj = null) {
  document.getElementById("mcpModalError").textContent = "";
  document.getElementById("mcpModalProbeResult").innerHTML = "";
  document.getElementById("mcpSrvStaticEnv").value = "";
  document.getElementById("mcpReplaceEnvChk").checked = false;

  const servers = currentMcpSnapshot?.external_servers?.servers || [];
  const existing = editAlias ? servers.find((s) => s.alias === editAlias) : null;

  if (existing) {
    document.getElementById("mcpModalTitle").textContent = `✎ 编辑外部 MCP 服务 · ${existing.alias}`;
    document.getElementById("mcpPreviousAlias").value = existing.alias;
    document.getElementById("mcpModalPresetsRow").style.display = "none";
    document.getElementById("mcpSrvAlias").value = existing.alias;
    document.getElementById("mcpSrvTransport").value = existing.transport || "stdio";
    document.getElementById("mcpSrvEnabled").checked = existing.enabled !== false;
    document.getElementById("mcpSrvCommand").value = existing.command || "";
    document.getElementById("mcpSrvArgs").value = (existing.args || []).join("\n");
    document.getElementById("mcpSrvCwd").value = existing.cwd || "";
    document.getElementById("mcpSrvUrl").value = existing.url || "";
    document.getElementById("mcpSrvHeadersEnv").value = Object.entries(existing.headers_env || {})
      .map(([k, v]) => `${k}=${v}`).join("\n");
    document.getElementById("mcpSrvEnvAllow").value = (existing.env_allowlist || []).join(", ");
    document.getElementById("mcpSrvTimeout").value = String(existing.timeout_sec || 30);
    document.getElementById("mcpSrvToolAllow").value = (existing.tool_allowlist || []).join(", ");
    document.getElementById("mcpSrvToolDeny").value = (existing.tool_denylist || []).join(", ");
    const roles = new Set(existing.allowed_roles || []);
    document.querySelectorAll("#mcpRoleChecks input[type='checkbox']").forEach((cb) => {
      cb.checked = roles.has(cb.value);
    });
    const savedKeys = existing.env_keys || [];
    const hintEl = document.getElementById("mcpSavedEnvHint");
    const clearWrap = document.getElementById("mcpClearSavedEnvWrap");
    if (savedKeys.length > 0) {
      hintEl.style.display = "block";
      hintEl.textContent = "已保存静态键（留空将自动保留）：" + savedKeys.map((k) => `${k}=${(existing.masked_env || {})[k] || "***"}`).join(" , ");
      clearWrap.style.display = "inline-flex";
    } else {
      hintEl.style.display = "none";
      clearWrap.style.display = "none";
    }
  } else {
    document.getElementById("mcpModalTitle").textContent = "＋ 新增外部 MCP 服务";
    document.getElementById("mcpPreviousAlias").value = "";
    document.getElementById("mcpModalPresetsRow").style.display = "block";
    document.getElementById("mcpServerForm").reset();
    document.getElementById("mcpSrvEnabled").checked = true;
    document.getElementById("mcpSrvTimeout").value = "30";
    document.getElementById("mcpSavedEnvHint").style.display = "none";
    document.getElementById("mcpClearSavedEnvWrap").style.display = "none";
    document.querySelectorAll("#mcpRoleChecks input[type='checkbox']").forEach((cb) => {
      cb.checked = ["architect", "critic", "coder"].includes(cb.value);
    });
    if (presetObj) fillMcpModalFromPreset(presetObj);
  }
  syncMcpTransportFields();
  document.getElementById("mcpServerModal").classList.add("open");
}

function collectMcpModalPayload() {
  const roles = Array.from(document.querySelectorAll("#mcpRoleChecks input[type='checkbox']:checked"))
    .map((cb) => cb.value);
  const prev = document.getElementById("mcpPreviousAlias").value.trim();
  return {
    alias: document.getElementById("mcpSrvAlias").value.trim(),
    previous_alias: prev || null,
    transport: document.getElementById("mcpSrvTransport").value,
    enabled: document.getElementById("mcpSrvEnabled").checked,
    command: document.getElementById("mcpSrvCommand").value.trim(),
    args: parseMcpArgsInput(document.getElementById("mcpSrvArgs").value),
    cwd: document.getElementById("mcpSrvCwd").value.trim() || null,
    url: document.getElementById("mcpSrvUrl").value.trim() || null,
    headers_env: parseKeyValueLines(document.getElementById("mcpSrvHeadersEnv").value),
    env_allowlist: parseCsvOrLines(document.getElementById("mcpSrvEnvAllow").value),
    env_updates: parseKeyValueLines(document.getElementById("mcpSrvStaticEnv").value),
    replace_env: document.getElementById("mcpReplaceEnvChk").checked,
    allowed_roles: roles,
    tool_allowlist: parseCsvOrLines(document.getElementById("mcpSrvToolAllow").value),
    tool_denylist: parseCsvOrLines(document.getElementById("mcpSrvToolDeny").value),
    timeout_sec: Number.parseFloat(document.getElementById("mcpSrvTimeout").value) || 30.0,
  };
}

function openMcpImportModal() {
  document.getElementById("mcpImportError").textContent = "";
  document.getElementById("mcpImportModal").classList.add("open");
  document.getElementById("mcpImportJsonInput").focus();
}

document.getElementById("refreshMcpBtn")?.addEventListener("click", fetchMcpStatus);
document.getElementById("mcpBindActiveWorkspaceChk")?.addEventListener("change", fetchMcpStatus);
document.getElementById("openMcpAddServerBtn")?.addEventListener("click", () => openMcpServerModal());
document.getElementById("openMcpImportModalBtn")?.addEventListener("click", openMcpImportModal);
document.getElementById("mcpSrvTransport")?.addEventListener("change", syncMcpTransportFields);
document.getElementById("cancelMcpModalBtn")?.addEventListener("click", () => {
  document.getElementById("mcpServerModal").classList.remove("open");
});
document.getElementById("cancelMcpImportBtn")?.addEventListener("click", () => {
  document.getElementById("mcpImportModal").classList.remove("open");
});

document.getElementById("mcpSnippetTabs")?.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-snippet-key]");
  if (!btn) return;
  activeMcpSnippetKey = btn.dataset.snippetKey;
  renderActiveMcpSnippet();
});

document.getElementById("copyMcpSnippetBtn")?.addEventListener("click", async () => {
  const txt = document.getElementById("mcpSnippetBox")?.textContent || "";
  const btn = document.getElementById("copyMcpSnippetBtn");
  try {
    await navigator.clipboard.writeText(txt);
    if (btn) {
      const orig = btn.textContent;
      btn.textContent = "✓ 已复制";
      setTimeout(() => { btn.textContent = orig; }, 1600);
    }
  } catch {
    alert("复制失败，请手动选中下方代码块复制。");
  }
});

document.getElementById("runMcpSelfTestBtn")?.addEventListener("click", async () => {
  const box = document.getElementById("mcpSelfTestBox");
  if (!box) return;
  box.innerHTML = `<div class="mcp-probe-drawer" style="color:var(--cyan);">⏳ 正在自检本机 Agentic SWE MCP Server...</div>`;
  try {
    const resp = await fetch("/api/mcp/self_test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      box.innerHTML = `<div class="mcp-probe-drawer err">❌ 自检异常：${escapeHtml(data.error || resp.status)}</div>`;
      return;
    }
    const toolChips = (data.tools || []).map((t) => `<code class="mono" style="color:#93c5fd;margin-right:6px;">${escapeHtml(t.name)}</code>`).join("");
    const resChips = (data.resources || []).map((r) => `<code class="mono" style="color:#86efac;margin-right:6px;">${escapeHtml(r.uri)}</code>`).join("");
    box.innerHTML = `
      <div class="mcp-probe-drawer ok">
        <div><strong style="color:#86efac;">✅ 本机 SWE MCP Server 自检通过 (${escapeHtml(data.latency_ms)} ms)</strong> · 协议 ${escapeHtml(data.protocol_version)} · 默认工作区 <code class="mono">${escapeHtml(data.workspace_root)}</code></div>
        <div style="margin-top:5px;">暴露工具：${toolChips}</div>
        <div style="margin-top:3px;">暴露资源：${resChips}</div>
      </div>
    `;
  } catch (err) {
    box.innerHTML = `<div class="mcp-probe-drawer err">❌ 请求失败：${escapeHtml(String(err))}</div>`;
  }
});

document.getElementById("mcpClientsGrid")?.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-mcp-client-action]");
  if (!btn || btn.disabled) return;
  const action = btn.dataset.mcpClientAction;
  const clientId = btn.dataset.clientId;
  const bindWs = Boolean(document.getElementById("mcpBindActiveWorkspaceChk")?.checked);
  btn.disabled = true;
  try {
    const resp = await fetch("/api/mcp/clients/configure", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ client_id: clientId, action, bind_workspace: bindWs }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      alert((action === "remove" ? "移除接入失败：" : "一键接入失败：") + (data.error || resp.status));
      return;
    }
    if (data.snapshot) renderMcpCenter(data.snapshot);
    else await fetchMcpStatus();
  } catch (err) {
    alert("操作失败：" + String(err));
  } finally {
    btn.disabled = false;
  }
});

document.addEventListener("click", (e) => {
  const chip = e.target.closest("button[data-mcp-preset-idx]");
  if (!chip) return;
  const presets = currentMcpSnapshot?.external_servers?.presets || [];
  const preset = presets[Number(chip.dataset.mcpPresetIdx)];
  if (!preset) return;
  if (document.getElementById("mcpServerModal")?.classList.contains("open")) {
    fillMcpModalFromPreset(preset);
  } else {
    openMcpServerModal(null, preset);
  }
});

document.getElementById("mcpExternalServersContainer")?.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-mcp-srv-action]");
  if (!btn || btn.disabled) return;
  const action = btn.dataset.mcpSrvAction;
  const alias = btn.dataset.alias;
  if (!alias) return;

  if (action === "edit") {
    openMcpServerModal(alias);
    return;
  }
  if (action === "delete") {
    if (!confirm(`确定删除外部 MCP 服务「${alias}」吗？`)) return;
    btn.disabled = true;
    try {
      const resp = await fetch("/api/mcp/servers/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ alias }),
      });
      const data = await resp.json();
      if (!resp.ok) { alert("删除失败：" + (data.error || resp.status)); return; }
      delete mcpProbeResults[alias];
      if (data.snapshot) renderMcpCenter(data.snapshot);
    } finally {
      btn.disabled = false;
    }
    return;
  }
  if (action === "toggle") {
    const nextEnabled = btn.dataset.nextEnabled === "1";
    btn.disabled = true;
    try {
      const resp = await fetch("/api/mcp/servers/toggle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ alias, enabled: nextEnabled }),
      });
      const data = await resp.json();
      if (!resp.ok) { alert("切换状态失败：" + (data.error || resp.status)); return; }
      if (data.snapshot) renderMcpCenter(data.snapshot);
    } finally {
      btn.disabled = false;
    }
    return;
  }
  if (action === "probe") {
    mcpProbeResults[alias] = { loading: true };
    renderMcpCenter(currentMcpSnapshot);
    try {
      const resp = await fetch("/api/mcp/servers/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ alias, timeout_sec: 15.0 }),
      });
      const data = await resp.json();
      mcpProbeResults[alias] = resp.ok ? data : { ok: false, error: data.error || `HTTP ${resp.status}` };
    } catch (err) {
      mcpProbeResults[alias] = { ok: false, error: String(err) };
    }
    renderMcpCenter(currentMcpSnapshot);
  }
});

document.getElementById("probeDraftMcpBtn")?.addEventListener("click", async () => {
  const errEl = document.getElementById("mcpModalError");
  const probeBox = document.getElementById("mcpModalProbeResult");
  errEl.textContent = "";
  const draft = collectMcpModalPayload();
  if (!draft.alias) {
    errEl.textContent = "请先填写服务别名";
    return;
  }
  probeBox.innerHTML = renderProbeDrawerHtml({ loading: true });
  try {
    const resp = await fetch("/api/mcp/servers/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ alias: draft.previous_alias || draft.alias, draft, timeout_sec: 15.0 }),
    });
    const data = await resp.json();
    probeBox.innerHTML = renderProbeDrawerHtml(resp.ok ? data : { ok: false, error: data.error || `HTTP ${resp.status}` });
  } catch (err) {
    probeBox.innerHTML = renderProbeDrawerHtml({ ok: false, error: String(err) });
  }
});

document.getElementById("mcpServerForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const errEl = document.getElementById("mcpModalError");
  errEl.textContent = "";
  const payload = collectMcpModalPayload();
  try {
    const resp = await fetch("/api/mcp/servers/upsert", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      errEl.textContent = data.error || "保存 MCP 服务失败";
      return;
    }
    document.getElementById("mcpServerModal").classList.remove("open");
    if (data.snapshot) renderMcpCenter(data.snapshot);
    else await fetchMcpStatus();
  } catch (err) {
    errEl.textContent = "请求失败：" + String(err);
  }
});

document.getElementById("fillDemoMcpJsonBtn")?.addEventListener("click", () => {
  document.getElementById("mcpImportJsonInput").value = JSON.stringify({
    mcpServers: {
      context7: {
        command: "npx",
        args: ["-y", "@upstash/context7-mcp"],
      },
    },
  }, null, 2);
});

document.getElementById("mcpImportForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const errEl = document.getElementById("mcpImportError");
  errEl.textContent = "";
  const raw_json = document.getElementById("mcpImportJsonInput").value.trim();
  const default_roles = Array.from(document.querySelectorAll("#mcpImportRoleChecks input[type='checkbox']:checked"))
    .map((cb) => cb.value);
  const overwrite = document.getElementById("mcpImportOverwriteChk").checked;
  try {
    const resp = await fetch("/api/mcp/servers/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_json, default_roles, overwrite }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      errEl.textContent = data.error || "解析导入失败";
      return;
    }
    document.getElementById("mcpImportModal").classList.remove("open");
    document.getElementById("mcpImportJsonInput").value = "";
    if (data.snapshot) renderMcpCenter(data.snapshot);
    else await fetchMcpStatus();
  } catch (err) {
    errEl.textContent = "请求失败：" + String(err);
  }
});
