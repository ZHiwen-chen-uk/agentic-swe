// Cockpit front end: Project folders, per-project sessions and the parent-folder guard.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Workspace Folder Picker, Multi-Session Per Project & Parent-Folder Guard ===
let activeSessionId = null;
let activeSessionTitle = "新会话";
let hydratedSessionKey = null;
let recentWorkspacesCache = [];
let projectSessionsMap = {};
const expandedProjects = new Set();
let initialWorkspaceInspectionChecked = false;
const forceConfirmedWorkspaces = new Set();
let activeWsInspection = null;
let pendingWorkspaceRunContext = null; // { hasPendingRun: bool }

function syncActiveSessionHeader(sessionId, title) {
  if (sessionId) activeSessionId = sessionId;
  activeSessionTitle = (title || "新会话").trim() || "新会话";
  const lbl = document.getElementById("activeSessionLabel");
  if (lbl) lbl.textContent = activeSessionTitle;
  const pill = document.getElementById("activeSessionPill");
  if (pill) pill.title = `当前会话：${activeSessionTitle}（点击重命名）`;
}

function applySessionSwitchPayload(data) {
  stationStates = {};
  agentTraces = (data.status && data.status.agent_traces) ? { ...data.status.agent_traces } : {};
  document.getElementById("inlineApprovalSlot").innerHTML = "";
  delete document.getElementById("inlineApprovalSlot").dataset.budgetSig;
  document.getElementById("inlineDagSlot").innerHTML = "";
  document.getElementById("eventFeed").innerHTML = "";

  const statusObj = data.status || {};
  const nextWs = data.workspace_root || statusObj.workspace_root || activeWorkspace;
  const nextSid = data.session_id || statusObj.active_session_id || null;
  const nextTitle = statusObj.active_session_title || data.session?.title || "新会话";
  if (nextWs) expandedProjects.add(nextWs);
  if (statusObj.project_sessions && typeof statusObj.project_sessions === "object") {
    projectSessionsMap = { ...projectSessionsMap, ...statusObj.project_sessions };
  } else if (nextWs && Array.isArray(data.sessions)) {
    projectSessionsMap[nextWs] = data.sessions;
  }

  syncActiveSessionHeader(nextSid, nextTitle);
  setActiveWorkspace(nextWs, data.recent || statusObj.recent_workspaces || null, statusObj.workspace_memory || null);
  hydrateWorkspaceChatMessages(nextWs, statusObj.chat_messages || [], nextSid);
  (data.events || []).forEach((ev) => {
    appendEventRow(ev);
    applyEventToStations(ev);
  });
  renderWorkstationFloor();
  switchView("codex");
}

function closeWorkspaceConfirmModal() {
  document.getElementById("workspaceConfirmModal")?.classList.remove("open");
  pendingWorkspaceRunContext = null;
}

async function acceptRecommendedWorkspace(targetPath, parentToClean, autoStartAfterSwitch) {
  closeWorkspaceConfirmModal();
  await switchWorkspace(targetPath, parentToClean, true);
  if (autoStartAfterSwitch) {
    await handleComposerSubmit({ workspaceOverride: targetPath });
  }
}

function openWorkspaceConfirmModal(inspection, runCtx = null) {
  if (!inspection) return;
  activeWsInspection = inspection;
  pendingWorkspaceRunContext = runCtx;
  const hasPendingRun = Boolean(runCtx && runCtx.hasPendingRun);

  document.getElementById("wsConfirmTitle").textContent = "⚠️ " + (inspection.title || "检测到疑似误选外层父目录");
  document.getElementById("wsConfirmMessage").textContent = inspection.message || "当前选中的目录不包含标准项目结构，请确认。";
  document.getElementById("wsConfirmCurrentPath").textContent = inspection.workspace_root || activeWorkspace || "";

  const candidates = Array.isArray(inspection.candidates) ? inspection.candidates : [];
  const wrap = document.getElementById("wsConfirmCandidatesWrap");
  const listEl = document.getElementById("wsConfirmCandidatesList");
  const primaryBtn = document.getElementById("wsConfirmPrimaryBtn");

  if (candidates.length > 0) {
    wrap.style.display = "flex";
    listEl.innerHTML = candidates.map((c, idx) => {
      const badges = (c.markers || []).map((m) => `<span class="pill" style="font-size:10px;padding:1px 6px;">${escapeHtml(m)}</span>`).join(" ");
      const actionLabel = hasPendingRun ? "✅ 切换并立即执行任务" : "✅ 切换到此项目";
      return `
        <div class="dag-node-row completed" style="align-items:center;gap:10px;">
          <div style="min-width:0;flex:1;">
            <div><strong>📁 ${escapeHtml(c.name)}</strong> ${idx === 0 ? '<span class="pill healthy" style="font-size:10px;">推荐</span>' : ""}</div>
            <div class="mono" style="font-size:11px;color:var(--muted);margin-top:2px;word-break:break-all;">${escapeHtml(c.path)}</div>
            <div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap;">${badges}</div>
          </div>
          <button type="button" class="primary ws-cand-pick-btn" data-cand-idx="${idx}" style="white-space:nowrap;">${actionLabel}</button>
        </div>
      `;
    }).join("");

    listEl.querySelectorAll(".ws-cand-pick-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-cand-idx") || 0);
        const chosen = candidates[idx];
        if (chosen) {
          acceptRecommendedWorkspace(chosen.path, inspection.workspace_root, hasPendingRun);
        }
      });
    });

    const first = candidates[0];
    primaryBtn.style.display = "inline-flex";
    primaryBtn.textContent = hasPendingRun
      ? `✅ 切换到「${first.name}」并启动任务`
      : `✅ 切换到「${first.name}」`;
    primaryBtn.onclick = () => acceptRecommendedWorkspace(first.path, inspection.workspace_root, hasPendingRun);
  } else {
    wrap.style.display = "none";
    listEl.innerHTML = "";
    primaryBtn.style.display = "none";
    primaryBtn.onclick = null;
  }

  document.getElementById("workspaceConfirmModal")?.classList.add("open");
}

document.getElementById("closeWsConfirmModalBtn")?.addEventListener("click", closeWorkspaceConfirmModal);
document.getElementById("wsConfirmCancelBtn")?.addEventListener("click", closeWorkspaceConfirmModal);
document.getElementById("wsConfirmForceBtn")?.addEventListener("click", async () => {
  const targetWs = activeWsInspection?.workspace_root || activeWorkspace;
  const shouldStart = Boolean(pendingWorkspaceRunContext && pendingWorkspaceRunContext.hasPendingRun);
  if (targetWs) forceConfirmedWorkspaces.add(targetWs);
  closeWorkspaceConfirmModal();
  if (shouldStart) {
    await handleComposerSubmit({ forceWorkspace: true });
  } else if (targetWs) {
    document.getElementById("composerHintLine").textContent = `当前项目: ${targetWs} · ⚠ 已手动确认使用当前外层目录`;
  }
});

function formatWorkspaceMemoryBadge(wm) {
  if (!wm || (!wm.wiki_file_count && !wm.rag_count && !wm.run_count)) {
    return "独立记忆库已就绪";
  }
  return `🧠 已载入项目记忆：${wm.wiki_file_count || 0} 篇 Wiki · ${wm.rag_count || 0} 条经验 · ${wm.run_count || 0} 次历史任务`;
}

function hydrateWorkspaceChatMessages(wsPath, messages, sessionId = null) {
  const box = document.getElementById("chatMessages");
  box.innerHTML = "";
  seenChatEventIds.clear();
  const list = Array.isArray(messages) ? messages : [];
  if (list.length > 0) {
    document.getElementById("welcomeHero").style.display = "none";
    list.forEach((m) => {
      if (m.event_key) seenChatEventIds.add(m.event_key);
      appendChatBubble(m.role_label || "系统", m.text || "", m.cls || "");
    });
  } else {
    document.getElementById("welcomeHero").style.display = "block";
  }
  hydratedSessionKey = wsPath ? `${wsPath}::${sessionId || ""}` : null;
}

function setActiveWorkspace(pathStr, recentList = null, wmSummary = null) {
  if (!pathStr) return;
  activeWorkspace = pathStr;
  expandedProjects.add(pathStr);
  document.getElementById("activeFolderLabel").textContent = folderBasename(pathStr);
  document.getElementById("headerPickFolderBtn").title = pathStr;
  const memTag = wmSummary ? ` · ${formatWorkspaceMemoryBadge(wmSummary)}` : "";
  document.getElementById("composerHintLine").textContent = `当前项目: ${pathStr}${memTag}`;
  if (Array.isArray(recentList)) recentWorkspacesCache = recentList;
  if (recentWorkspacesCache.length) renderRecentWorkspaces(recentWorkspacesCache, projectSessionsMap);
}

async function switchWorkspace(pathStr, removePrevious = null, skipInspectModal = false) {
  if (!pathStr) return;
  const payload = { workspace_root: pathStr };
  if (removePrevious) payload.remove_previous = removePrevious;
  const resp = await fetch("/api/workspace/select", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("composerHintLine").textContent = "⚠ 切换项目失败: " + (data.error || resp.status);
    return;
  }
  applySessionSwitchPayload(data);
  await fetchCockpitStatus();
  if (document.getElementById("view-knowledge")?.classList.contains("active")) {
    fetchKnowledge();
  }
  if (document.getElementById("view-mcp")?.classList.contains("active")) {
    fetchMcpStatus();
  }
  const insp = data.workspace_inspection || data.status?.workspace_inspection;
  if (!skipInspectModal && insp && insp.needs_confirmation && !forceConfirmedWorkspaces.has(data.workspace_root)) {
    openWorkspaceConfirmModal(insp, { hasPendingRun: false });
  }
}

async function createNewSession(wsPath = null) {
  const targetWs = wsPath || activeWorkspace;
  if (!targetWs) {
    document.getElementById("composerHintLine").textContent = "请先选择项目文件夹";
    return;
  }
  const resp = await fetch("/api/sessions/create", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ workspace_root: targetWs }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("composerHintLine").textContent = "⚠ 新建会话失败: " + (data.error || resp.status);
    return;
  }
  applySessionSwitchPayload(data);
  await fetchCockpitStatus();
  document.getElementById("composerInput")?.focus();
}

async function selectSession(wsPath, sessionId) {
  if (!wsPath || !sessionId) return;
  if (wsPath === activeWorkspace && sessionId === activeSessionId) {
    switchView("codex");
    return;
  }
  const resp = await fetch("/api/sessions/select", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ workspace_root: wsPath, session_id: sessionId }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("composerHintLine").textContent = "⚠ 切换会话失败: " + (data.error || resp.status);
    return;
  }
  applySessionSwitchPayload(data);
  await fetchCockpitStatus();
}

async function renameSession(wsPath, sessionId, currentTitle = "") {
  if (!wsPath || !sessionId) return;
  const next = prompt("重命名会话：", currentTitle || "新会话");
  if (next === null) return;
  const cleaned = next.trim();
  if (!cleaned) return;
  const resp = await fetch("/api/sessions/rename", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ workspace_root: wsPath, session_id: sessionId, title: cleaned }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("composerHintLine").textContent = "⚠ 重命名会话失败: " + (data.error || resp.status);
    return;
  }
  if (wsPath === activeWorkspace && sessionId === activeSessionId) {
    syncActiveSessionHeader(sessionId, data.title || cleaned);
  }
  if (Array.isArray(data.sessions)) {
    projectSessionsMap[wsPath] = data.sessions;
  }
  renderRecentWorkspaces(recentWorkspacesCache, projectSessionsMap);
  await fetchCockpitStatus();
}

async function deleteSession(wsPath, sessionId, title = "", msgCount = 0) {
  if (!wsPath || !sessionId) return;
  if (msgCount > 0 && !confirm(`确定删除会话「${title || "新会话"}」吗？（项目 Wiki 与历史记忆库不受影响）`)) {
    return;
  }
  const resp = await fetch("/api/sessions/delete", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ workspace_root: wsPath, session_id: sessionId }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("composerHintLine").textContent = "⚠ 删除会话失败: " + (data.error || resp.status);
    return;
  }
  if (Array.isArray(data.sessions)) {
    projectSessionsMap[wsPath] = data.sessions;
  }
  if (wsPath === activeWorkspace) {
    applySessionSwitchPayload({
      ...data,
      session_id: data.active_session_id,
    });
  }
  renderRecentWorkspaces(recentWorkspacesCache, projectSessionsMap);
  await fetchCockpitStatus();
}

function renderRecentWorkspaces(list, projSessMap = null) {
  if (Array.isArray(list)) recentWorkspacesCache = list;
  if (projSessMap && typeof projSessMap === "object") {
    projectSessionsMap = { ...projectSessionsMap, ...projSessMap };
  }
  const box = document.getElementById("recentWsList");
  if (!box) return;
  const projects = recentWorkspacesCache || [];
  if (!projects.length) {
    box.innerHTML = '<div class="empty">点击上方「＋ 项目」</div>';
    return;
  }
  if (activeWorkspace && !expandedProjects.has(activeWorkspace)) {
    expandedProjects.add(activeWorkspace);
  }
  box.innerHTML = projects.map((p) => {
    const isActiveProj = p === activeWorkspace;
    const isExpanded = expandedProjects.has(p);
    const sessions = Array.isArray(projectSessionsMap[p]) ? projectSessionsMap[p] : [];
    const sessCount = sessions.length || 1;
    const sessionsHtml = isExpanded ? `
      <div class="ws-session-list">
        ${sessions.map((s) => {
          const isActSess = isActiveProj && s.session_id === activeSessionId;
          const stCls = s.last_status || "idle";
          const ttl = s.title || "新会话";
          const msgCnt = Number(s.message_count || 0);
          return `
            <div class="ws-session-item ${isActSess ? "active" : ""}"
                 data-action="select-session"
                 data-ws="${escapeHtml(p)}"
                 data-sid="${escapeHtml(s.session_id)}"
                 title="${escapeHtml(ttl)}${s.preview ? "\n" + escapeHtml(s.preview) : ""}">
              <span class="ws-sess-dot ${escapeHtml(stCls)}"></span>
              <span class="ws-sess-title">${escapeHtml(ttl)}</span>
              <span class="ws-sess-actions">
                <button type="button" class="ws-sess-act"
                        data-action="rename-session"
                        data-ws="${escapeHtml(p)}"
                        data-sid="${escapeHtml(s.session_id)}"
                        data-title="${escapeHtml(ttl)}"
                        title="重命名会话">✎</button>
                <button type="button" class="ws-sess-act danger"
                        data-action="delete-session"
                        data-ws="${escapeHtml(p)}"
                        data-sid="${escapeHtml(s.session_id)}"
                        data-title="${escapeHtml(ttl)}"
                        data-count="${msgCnt}"
                        title="删除会话">×</button>
              </span>
            </div>
          `;
        }).join("")}
      </div>
    ` : "";
    return `
      <div class="ws-project-group ${isActiveProj ? "active" : ""}">
        <div class="ws-project-row ${isActiveProj ? "active" : ""}">
          <button type="button" class="ws-project-toggle"
                  data-action="toggle-project"
                  data-ws="${escapeHtml(p)}"
                  title="${isExpanded ? "收起会话列表" : "展开会话列表"}">${isExpanded ? "▾" : "▸"}</button>
          <button type="button" class="ws-project-btn"
                  data-action="select-project"
                  data-ws="${escapeHtml(p)}"
                  title="${escapeHtml(p)}">
            <span>📁</span>
            <span class="ws-project-name">${escapeHtml(folderBasename(p))}</span>
            <span class="ws-sess-count">${sessCount}</span>
          </button>
          <button type="button" class="ws-project-new-btn"
                  data-action="new-session"
                  data-ws="${escapeHtml(p)}"
                  title="在 ${escapeHtml(folderBasename(p))} 下新建会话">＋</button>
        </div>
        ${sessionsHtml}
      </div>
    `;
  }).join("");
}

document.getElementById("recentWsList")?.addEventListener("click", (e) => {
  const target = e.target.closest("[data-action]");
  if (!target) return;
  const action = target.dataset.action;
  const ws = target.dataset.ws;
  const sid = target.dataset.sid;
  if (action === "toggle-project" && ws) {
    e.stopPropagation();
    if (expandedProjects.has(ws)) expandedProjects.delete(ws);
    else expandedProjects.add(ws);
    renderRecentWorkspaces(recentWorkspacesCache, projectSessionsMap);
    return;
  }
  if (action === "select-project" && ws) {
    expandedProjects.add(ws);
    if (ws === activeWorkspace) {
      renderRecentWorkspaces(recentWorkspacesCache, projectSessionsMap);
      switchView("codex");
      return;
    }
    switchWorkspace(ws);
    return;
  }
  if (action === "new-session" && ws) {
    e.stopPropagation();
    expandedProjects.add(ws);
    createNewSession(ws);
    return;
  }
  if (action === "rename-session" && ws && sid) {
    e.stopPropagation();
    renameSession(ws, sid, target.dataset.title || "");
    return;
  }
  if (action === "delete-session" && ws && sid) {
    e.stopPropagation();
    deleteSession(ws, sid, target.dataset.title || "", Number(target.dataset.count || 0));
    return;
  }
  if (action === "select-session" && ws && sid) {
    selectSession(ws, sid);
  }
});

document.getElementById("headerNewSessionBtn")?.addEventListener("click", () => {
  createNewSession(activeWorkspace);
});
document.getElementById("activeSessionPill")?.addEventListener("click", () => {
  if (activeWorkspace && activeSessionId) {
    renameSession(activeWorkspace, activeSessionId, activeSessionTitle);
  }
});

async function triggerNativeFolderPicker() {
  const resp = await fetch("/api/workspace/pick", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ initial_dir: activeWorkspace || null }),
  });
  if (resp.ok) {
    const data = await resp.json();
    if (data.ok && data.workspace_root) {
      if (data.status) {
        applySessionSwitchPayload(data);
        await fetchCockpitStatus();
        const insp = data.workspace_inspection || data.status?.workspace_inspection;
        if (insp && insp.needs_confirmation && !forceConfirmedWorkspaces.has(data.workspace_root)) {
          openWorkspaceConfirmModal(insp, { hasPendingRun: false });
        }
      } else {
        await switchWorkspace(data.workspace_root);
      }
      return;
    }
  }
  openDirectoryBrowser(activeWorkspace);
}

async function openDirectoryBrowser(targetPath = null) {
  const qs = targetPath ? "?path=" + encodeURIComponent(targetPath) : "";
  const resp = await fetch("/api/workspace/browse" + qs, { cache: "no-store" });
  if (!resp.ok) return;
  const data = await resp.json();
  document.getElementById("dirManualInput").value = data.current || "";
  document.getElementById("dirUpBtn").dataset.parent = data.parent || "";
  document.getElementById("dirBrowserList").innerHTML = (data.directories || []).map((d) => `
    <button type="button" class="dir-item" onclick="openDirectoryBrowser('${escapeHtml(d.path).replace(/\\/g, "\\\\")}')">
      <span>📁</span><span>${escapeHtml(d.name)}</span>
    </button>
  `).join("") || '<div class="empty">此目录下无子文件夹</div>';
  document.getElementById("dirModal").classList.add("open");
}

document.getElementById("headerPickFolderBtn").addEventListener("click", triggerNativeFolderPicker);
document.getElementById("sidebarPickFolderBtn").addEventListener("click", triggerNativeFolderPicker);
document.getElementById("browseFolderBtn").addEventListener("click", () => openDirectoryBrowser(activeWorkspace));
document.getElementById("dirUpBtn").addEventListener("click", () => {
  const p = document.getElementById("dirUpBtn").dataset.parent;
  if (p) openDirectoryBrowser(p);
});
document.getElementById("dirNativeBtn").addEventListener("click", () => {
  document.getElementById("dirModal").classList.remove("open");
  triggerNativeFolderPicker();
});
document.getElementById("cancelDirBtn").addEventListener("click", () => {
  document.getElementById("dirModal").classList.remove("open");
});
document.getElementById("confirmDirBtn").addEventListener("click", () => {
  const chosen = document.getElementById("dirManualInput").value.trim();
  document.getElementById("dirModal").classList.remove("open");
  if (chosen) switchWorkspace(chosen);
});
