// Cockpit front end: Conversation thread, composer and live SSE event feed.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Codex Thread & Composer ===
function appendChatBubble(roleLabel, text, cls = "") {
  document.getElementById("welcomeHero").style.display = "none";
  const box = document.getElementById("chatMessages");
  const wrap = document.createElement("div");
  wrap.className = "chat-msg";
  const isRight = cls === "user" || cls === "hint";
  wrap.innerHTML = `
    <div class="chat-role ${isRight ? "right" : ""}">${escapeHtml(roleLabel)}</div>
    <div class="chat-bubble ${cls}">${formatChatRichText(text)}</div>
  `;
  box.appendChild(wrap);
  const thread = document.getElementById("codexThread");
  thread.scrollTop = thread.scrollHeight;
}

document.querySelectorAll(".prompt-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("composerInput").value = chip.dataset.prompt || "";
    document.getElementById("composerInput").focus();
  });
});

  // === Max Task Cost Budget Control & Live Warning Approval ===
  let budgetInitialized = false;
  let editingBudgetTarget = null;
  const BUDGET_STORAGE_KEY = "agentic_swe_budget_usd";

  function currentBudgetTarget() {
    if (!currentStatus?.running) return {};
    return {
      workspace_root: currentStatus.workspace_root,
      run_id: currentStatus.active_run_id,
      request_id: currentStatus.steering?.pending_budget_request?.request_id,
    };
  }

  function getSelectedBudgetUsd() {
    const el = document.getElementById("optBudgetUsd");
    const parsed = Number.parseFloat(el ? el.value : "2.0");
    if (!Number.isFinite(parsed) || parsed < 0.2) return 2.0;
    return Math.round(parsed * 100) / 100;
  }

  function syncBudgetInputDisplay(value, persistLocal = false) {
    const el = document.getElementById("optBudgetUsd");
    const n = Number(value);
    if (!el || !Number.isFinite(n) || n <= 0) return;
    if (document.activeElement !== el) {
      el.value = n.toFixed(2);
    }
    if (persistLocal) {
      try { localStorage.setItem(BUDGET_STORAGE_KEY, n.toFixed(2)); } catch {}
    }
  }

  async function applyManualBudgetChange() {
    const el = document.getElementById("optBudgetUsd");
    if (!el) return;
    let val = Number.parseFloat(el.value);
    if (!Number.isFinite(val) || val < 0.2) val = 0.2;
    if (val > 500) val = 500;
    val = Math.round(val * 100) / 100;
    el.value = val.toFixed(2);
    const target = editingBudgetTarget ?? currentBudgetTarget();
    try {
      const resp = await fetch("/api/runs/budget", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ budget_usd: val, ...target }),
      });
      if (resp.ok) {
        try { localStorage.setItem(BUDGET_STORAGE_KEY, val.toFixed(2)); } catch {}
        document.getElementById("composerHintLine").textContent = `💰 单次任务最大花费上限已更新为 $${val.toFixed(2)}（接近 85% 时将暂停并弹窗确认）`;
      } else {
        document.getElementById("composerHintLine").textContent = "预算未更改，请核对当前任务和待处理审批。";
        budgetInitialized = false;
      }
      fetchCockpitStatus();
    } catch (err) {
      console.error("Failed to update budget:", err);
    }
  }

  (() => {
    const el = document.getElementById("optBudgetUsd");
    if (!el) return;
    try {
      const saved = Number.parseFloat(localStorage.getItem(BUDGET_STORAGE_KEY) || "");
      if (Number.isFinite(saved) && saved >= 0.2) {
        el.value = saved.toFixed(2);
        budgetInitialized = true;
      }
    } catch {}
    el.addEventListener("focus", () => { editingBudgetTarget = currentBudgetTarget(); });
    el.addEventListener("change", applyManualBudgetChange);
    el.addEventListener("blur", () => { editingBudgetTarget = null; });
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        el.blur();
      }
    });
    document.getElementById("liveBudgetPill")?.addEventListener("click", () => {
      el.focus();
      el.select();
    });
  })();

  async function handleComposerSubmit(opts = {}) {
  const inp = document.getElementById("composerInput");
  const text = inp.value.trim();
  if (!text) return;

  const isRunning = Boolean(currentStatus && currentStatus.running);
  if (isRunning) {
    if (await sendSteering("inject_hint", text)) {
      appendChatBubble("实时引导 (INJECT_HINT)", text, "hint");
      inp.value = "";
    }
    return;
  }

  const targetWs = opts.workspaceOverride || activeWorkspace;
  if (!targetWs) {
    document.getElementById("composerHintLine").textContent = "请先点击左上角 📁 选择项目文件夹";
    return;
  }
  const allowForce = Boolean(opts.forceWorkspace || forceConfirmedWorkspaces.has(targetWs));

  const selectedBudgetUsd = getSelectedBudgetUsd();
  const resp = await fetch("/api/runs/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      goal: text,
      workspace_root: targetWs,
      session_id: (targetWs === activeWorkspace ? activeSessionId : null),
      budget_usd: selectedBudgetUsd,
      topology_mode: (document.getElementById("optTopologyMode")?.value || "auto"),
      enable_parallel: document.getElementById("optParallel").checked,
      enable_critic: document.getElementById("optCritic").checked,
      require_approval: document.getElementById("optApproval").checked,
      enable_librarian: document.getElementById("optLibrarian").checked,
      read_only_audit: document.getElementById("optReadOnly").checked,
      force_workspace: allowForce,
    }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    if (resp.status === 409 && data.code === "WORKSPACE_CONFIRMATION_REQUIRED" && data.workspace_inspection) {
      document.getElementById("composerHintLine").textContent = "⚠ 已拦截启动：检测到疑似误选外层父目录，请在弹窗中确认项目路径";
      openWorkspaceConfirmModal(data.workspace_inspection, { hasPendingRun: true });
      return;
    }
    document.getElementById("composerHintLine").textContent = "启动失败: " + (data.error || resp.status);
    return;
  }
  if (demoTimer) { clearInterval(demoTimer); demoTimer = null; document.getElementById("demoSimBtn").classList.remove("active"); document.getElementById("demoSimBtn").textContent = "▶ 演示"; }
  if (data.session_id) {
    activeSessionId = data.session_id;
    hydratedSessionKey = `${data.workspace_root || targetWs}::${data.session_id}`;
  }
  stationStates = {};
  agentTraces = {};
  seenChatEventIds.clear();
  renderWorkstationFloor();
  appendChatBubble(`你 · ${folderBasename(targetWs)}`, text, "user");
  inp.value = "";
  document.getElementById("eventFeed").innerHTML = "";
  fetchCockpitStatus();
}

document.getElementById("composerSendBtn").addEventListener("click", () => handleComposerSubmit());
document.getElementById("composerInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    handleComposerSubmit();
  }
});

async function sendSteering(action, hint = "") {
  if (!currentStatus?.running || !currentStatus.active_run_id || !currentStatus.workspace_root) {
    fetchCockpitStatus();
    return false;
  }
  const resp = await fetch("/api/steering", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      action, hint,
      workspace_root: currentStatus.workspace_root,
      run_id: currentStatus.active_run_id,
    }),
  });
  if (!resp.ok) {
    document.getElementById("composerHintLine").textContent = "干预未发送，请核对当前项目和任务。";
  }
  fetchCockpitStatus();
  return resp.ok;
}
async function resetWorkspaceState() {
  const resp = await fetch("/api/runs/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason: "Operator reset workspace from Cockpit UI" }),
  });
  if (!resp.ok) {
    document.getElementById("composerHintLine").textContent = "工作台未重置，请核对当前任务后重试。";
    fetchCockpitStatus();
    return;
  }
  const data = await resp.json();
  if (data.aborting) {
    document.getElementById("composerHintLine").textContent = data.message || "已发送强制中止信号，等待当前调用退出...";
  } else {
    stationStates = {};
    agentTraces = {};
    seenChatEventIds.clear();
    document.getElementById("chatMessages").innerHTML = "";
    document.getElementById("inlineApprovalSlot").innerHTML = "";
    delete document.getElementById("inlineApprovalSlot").dataset.budgetSig;
    document.getElementById("inlineDagSlot").innerHTML = "";
    document.getElementById("eventFeed").innerHTML = "";
    document.getElementById("welcomeHero").style.display = "block";
    const hudEl = document.getElementById("pixelHudSpeech");
    if (hudEl) hudEl.textContent = "工作台已复位 · 所有工位待命";
    if (activeWorkspace) {
      document.getElementById("composerHintLine").textContent = `当前项目: ${activeWorkspace}`;
    }
    renderWorkstationFloor();
  }
  fetchCockpitStatus();
}
document.getElementById("btnPause").addEventListener("click", () => sendSteering("pause"));
document.getElementById("btnResume").addEventListener("click", () => sendSteering("resume"));
document.getElementById("btnAbort").addEventListener("click", () => sendSteering("abort", "Operator aborted"));
document.getElementById("headerAbortBtn").addEventListener("click", () => sendSteering("abort", "Operator force aborted from header"));
document.getElementById("headerResetBtn").addEventListener("click", resetWorkspaceState);

async function decidePlan(decision) {
  await fetch("/api/approvals/plan", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decision, note: "Decided in Cockpit" }),
  });
  fetchCockpitStatus();
}
async function decideAmendment(requestId, decision) {
  await fetch("/api/approvals/amendment", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ request_id: requestId, decision, note: "Decided in Cockpit" }),
  });
  fetchCockpitStatus();
}
async function decideDependency(requestId, decision) {
  let note = "Decided in Cockpit";
  if (decision === "rejected") {
    const reason = prompt("拒绝原因（会反馈给 Agent，可留空）：", "");
    if (reason === null) return;
    if (reason.trim()) note = reason.trim();
  }
  await fetch("/api/approvals/dependency", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ request_id: requestId, decision, note }),
  });
  fetchCockpitStatus();
}
async function decideBudget(approved, addUsd, button) {
  const card = button.closest(".budget-approval-box");
  if (!card) return;
  let amount = 0;
  if (approved) {
    if (addUsd !== null && Number.isFinite(Number(addUsd))) {
      amount = Number(addUsd);
    } else {
      const inp = card.querySelector("#budgetAddCustomInput");
      amount = Number.parseFloat(inp ? inp.value : "2.0");
    }
    if (!Number.isFinite(amount) || amount <= 0) {
      document.getElementById("composerHintLine").textContent = "⚠ 请输入大于 0 的追加预算金额";
      return;
    }
  }
  const resp = await fetch("/api/approvals/budget", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      workspace_root: card.dataset.workspaceRoot,
      run_id: card.dataset.runId,
      request_id: card.dataset.requestId,
      approved: Boolean(approved),
      add_usd: approved ? Math.round(amount * 100) / 100 : 0,
      note: approved ? "Approved in Cockpit UI" : "Declined in Cockpit UI",
    }),
  });
  if (!resp.ok) {
    document.getElementById("composerHintLine").textContent = "这次预算审批已失效，请核对最新请求。";
  }
  const appSlot = document.getElementById("inlineApprovalSlot");
  if (appSlot) delete appSlot.dataset.budgetSig;
  fetchCockpitStatus();
}

async function fetchCockpitStatus() {
  const resp = await fetch("/api/cockpit/status", { cache: "no-store" });
  if (!resp.ok) return;
  const data = await resp.json();
  currentStatus = data;
  if (data.agent_traces && typeof data.agent_traces === "object") {
    agentTraces = { ...agentTraces, ...data.agent_traces };
    if (inspectedTarget) renderAgentInspector();
  }

  if (data.active_session_id || data.active_session_title) {
    syncActiveSessionHeader(data.active_session_id || activeSessionId, data.active_session_title || activeSessionTitle);
  }
  if (data.project_sessions && typeof data.project_sessions === "object") {
    projectSessionsMap = { ...projectSessionsMap, ...data.project_sessions };
  } else if (data.workspace_root && Array.isArray(data.sessions)) {
    projectSessionsMap[data.workspace_root] = data.sessions;
  }

  if (!activeWorkspace && data.workspace_root) {
    setActiveWorkspace(data.workspace_root, data.recent_workspaces, data.workspace_memory || null);
  } else if (data.recent_workspaces) {
    renderRecentWorkspaces(data.recent_workspaces, projectSessionsMap);
  }
  const nextSessionKey = data.workspace_root
    ? `${data.workspace_root}::${data.active_session_id || ""}`
    : null;
  if (nextSessionKey && hydratedSessionKey !== nextSessionKey) {
    hydrateWorkspaceChatMessages(data.workspace_root, data.chat_messages || [], data.active_session_id || null);
  }
  if (!initialWorkspaceInspectionChecked && data.workspace_inspection) {
    initialWorkspaceInspectionChecked = true;
    if (
      !data.running &&
      data.workspace_inspection.needs_confirmation &&
      !forceConfirmedWorkspaces.has(data.workspace_root)
    ) {
      openWorkspaceConfirmModal(data.workspace_inspection, { hasPendingRun: false });
    }
  }

  const st = data.state;
  const statusText = st ? st.status : (data.running ? "running" : "idle");
  const pill = document.getElementById("runStatePill");
  pill.className = "pill " + statusText;
  pill.textContent = data.active_run_id ? fmtPipelineStatus(statusText) : "空闲";
  if (data.global_settings && typeof data.global_settings === "object") {
    currentGlobalSettings = data.global_settings;
  }
  if (data.mcp_summary && typeof data.mcp_summary === "object") {
    syncMcpSummaryBadges(data.mcp_summary);
  }

  const topoPill = document.getElementById("topologyPill");
  if (topoPill) {
    if (st && st.active_tier) {
      const escList = st.topology_escalations || [];
      const chainTxt = escList.length
        ? `${escList[0].from_tier}➔${st.active_tier}`
        : st.active_tier;
      topoPill.style.display = "inline-flex";
      topoPill.textContent = `🧭 ${chainTxt}`;
      topoPill.title = st.difficulty_assessment?.rationale || `当前激活拓扑档位：${st.active_tier}`;
    } else {
      topoPill.style.display = "none";
    }
  }

  const ckptPill = document.getElementById("ckptPill");
  if (st && st.last_good_commit_sha) {
    ckptPill.style.display = "inline-flex";
    ckptPill.textContent = "SHA " + st.last_good_commit_sha.slice(0, 8);
  } else {
    ckptPill.style.display = "none";
  }

  // Live Task Spend / Max Budget Pill in Top Header + Composer Sync
  const lb = data.live_budget || null;
  const liveBudgetPill = document.getElementById("liveBudgetPill");
  if (lb) {
    const spent = Number(lb.spent_usd || 0);
    const limit = Number(lb.budget_usd || lb.default_budget_usd || 2.0);
    const pct = Number(lb.pct_used || 0);
    if (data.running || !budgetInitialized) {
      syncBudgetInputDisplay(data.running ? limit : (lb.default_budget_usd || limit), false);
      budgetInitialized = true;
    }
    if (liveBudgetPill) {
      const displayLim = (data.running || spent > 0) ? limit : getSelectedBudgetUsd();
      const pillCls = pct >= 100 ? "critical" : (pct >= 80 ? "warning" : (data.running ? "healthy" : ""));
      const planShare = Number(lb.planning_share_pct || 0);
      const planUsd = Number(lb.planning_cost_usd || 0);
      liveBudgetPill.className = "pill mono budget-live-pill " + pillCls;
      liveBudgetPill.textContent = (data.running || spent > 0)
        ? `💰 $${spent.toFixed(3)} / $${displayLim.toFixed(2)} (${pct.toFixed(0)}%)`
        : `💰 上限 $${displayLim.toFixed(2)}`;
      if (spent > 0) {
        liveBudgetPill.title = `总花费 $${spent.toFixed(4)}（其中规划与辩论 $${planUsd.toFixed(4)}，占比 ${planShare.toFixed(1)}%）`;
      }
    }
  }

  // Always-accessible header Abort / Reset controls
  const hdrAbort = document.getElementById("headerAbortBtn");
  const hdrReset = document.getElementById("headerResetBtn");
  if (hdrAbort) hdrAbort.style.display = data.running ? "inline-flex" : "none";
  if (hdrReset) {
    const hasSessionState = Boolean(data.active_run_id || data.last_error || st);
    hdrReset.style.display = (!data.running && hasSessionState) ? "inline-flex" : "none";
  }

  // Never leave pixel desks spinning in "working" after run has stopped/errored
  if (!data.running && !demoTimer) {
    const hasWorking = Object.values(stationStates).some((v) => v && v.state === "working");
    if (hasWorking) {
      stopAllWorkingStations(statusText === "completed" ? "待命" : "已停止");
      renderWorkstationFloor();
    }
  }

  if (!data.running && (data.last_error || (st && st.status === "escalated" && st.escalation_summary))) {
    const errHint = data.last_error || st.escalation_summary;
    document.getElementById("composerHintLine").textContent = "⚠ 上次运行异常中断: " + String(errHint).slice(0, 140);
  }

  // Composer running vs idle mode
  const steerBtns = document.getElementById("liveSteerBtns");
  const sendBtn = document.getElementById("composerSendBtn");
  const inp = document.getElementById("composerInput");
  if (data.running) {
    steerBtns.style.display = "inline-flex";
    sendBtn.textContent = "⚡ 注入提示";
    inp.placeholder = "流水线运行中：输入实时热干预提示词 (INJECT_HINT)，Enter 立即注入...";
  } else {
    steerBtns.style.display = "none";
    sendBtn.textContent = "▶ 发送启动";
    inp.placeholder = "输入研发目标，按 Enter 启动多 Agent 协作（Shift+Enter 换行）...";
  }

  const steer = data.steering || {};
  document.getElementById("steeringStateHint").textContent = steer.waiting_budget_approval
    ? "💰 等待预算确认（任务已暂停）"
    : (steer.paused ? "⏸ 已暂停" : (steer.aborted ? "⏹ 已中止" : ""));

  // Inline Approval Banner inside Codex thread (Budget Warning + Plan Approval + Amendments)
  const appSlot = document.getElementById("inlineApprovalSlot");
  const pendingAmends = steer.pending_amendments || [];
  const pendingDeps = steer.pending_dependencies || [];
  const pendingBudget = steer.waiting_budget_approval ? steer.pending_budget_request : null;
  if (pendingBudget || steer.waiting_plan_approval || pendingAmends.length || pendingDeps.length) {
    document.getElementById("welcomeHero").style.display = "none";
    const budgetSig = pendingBudget
      ? `${pendingBudget.request_id}:${lb?.budget_usd}:${steer.waiting_plan_approval}:${pendingAmends.length}`
      : "";
    if (pendingBudget && appSlot.dataset.budgetSig === budgetSig) {
      // Preserve custom USD amount input focus/edits across 5s status polls
    } else {
      let html = "";
      if (pendingBudget) {
        const bSpent = Number(pendingBudget.spent_usd || 0);
        const bLim = Number(lb?.budget_usd || pendingBudget.budget_usd || 2);
        const bPct = 100 * bSpent / bLim;
        const bSug = Number(pendingBudget.suggested_add_usd || 2);
        const roleMap = pendingBudget.by_role_usd || {};
        const roleSummary = Object.entries(roleMap)
          .sort((a, b) => Number(b[1]) - Number(a[1]))
          .map(([k, v]) => `${k}: $${Number(v).toFixed(3)}`)
          .join(" · ");
        html += `
          <div class="budget-approval-box" data-run-id="${escapeHtml(pendingBudget.run_id)}"
               data-workspace-root="${escapeHtml(pendingBudget.workspace_root)}"
               data-request-id="${escapeHtml(pendingBudget.request_id)}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <div>
                <strong style="color:#fde68a;font-size:13.5px;">⚠ 即将达到本次任务花费上限（任务流已暂停）</strong>
                <div style="font-size:11px;color:#cbd5e1;margin-top:2px;">已同步弹出 Windows 系统提示框，您可在系统弹窗或此处直接决定是否追加预算</div>
              </div>
              <span class="pill warning mono">$${bSpent.toFixed(4)} / $${bLim.toFixed(2)} (${bPct.toFixed(1)}%)</span>
            </div>
            <div class="budget-stage-card"><strong style="color:#93c5fd;">当前任务阶段报告：</strong>\n${escapeHtml(pendingBudget.stage_summary || "任务执行中")}${roleSummary ? `\n\n<span style="color:#94a3b8;font-family:var(--mono);font-size:11px;">角色花费：${escapeHtml(roleSummary)}</span>` : ""}</div>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                <button type="button" class="mini-btn" onclick="decideBudget(true, 1, this)">+$1 继续</button>
                <button type="button" class="mini-btn" onclick="decideBudget(true, 2, this)">+$2 继续</button>
                <button type="button" class="mini-btn" onclick="decideBudget(true, 5, this)">+$5 继续</button>
                <span style="font-size:11px;color:var(--muted);margin-left:4px;">自定义 +$</span>
                <input type="number" id="budgetAddCustomInput" class="budget-add-input" step="0.5" min="0.2" max="500" value="${bSug.toFixed(2)}" />
                <button type="button" class="success" onclick="decideBudget(true, null, this)">✅ 允许加额继续</button>
              </div>
              <button type="button" class="danger" onclick="decideBudget(false, 0, this)">⏹ 拒绝加额并停止</button>
            </div>
          </div>
        `;
      }
      if (steer.waiting_plan_approval || pendingAmends.length || pendingDeps.length) {
        html += '<div class="approval-inline">';
        if (steer.waiting_plan_approval) {
          const disputes = st?.pending_disputes || [];
          const disputeCards = disputes.map((dp) => `
            <div style="margin-top:8px;padding:8px 10px;border-radius:8px;background:#0b1220;border:1px solid rgba(245,158,11,0.35);font-size:11.5px;line-height:1.45;">
              <div style="font-weight:600;color:#fcd34d;">⚖ 争议项 ${escapeHtml(dp.finding_id || "")} · 节点 <code class="mono">${escapeHtml(dp.node_id || "全局")}</code> (${escapeHtml(dp.location || "N/A")})</div>
              <div style="margin-top:4px;color:#fca5a5;"><strong>红队反例：</strong>${escapeHtml(dp.critic_claim || "")}${dp.critic_counterexample ? ` · 反例：${escapeHtml(dp.critic_counterexample)}` : ""}</div>
              <div style="margin-top:3px;color:#93c5fd;"><strong>决策官处置 (${escapeHtml(dp.architect_disposition || "")})：</strong>${escapeHtml(dp.architect_rationale || "未附说明")}</div>
              <div style="margin-top:3px;color:#cbd5e1;"><strong>中立 Arbiter 意见 (${escapeHtml(dp.arbiter_ruling || "")})：</strong>${escapeHtml(dp.arbiter_rationale || "")}</div>
            </div>
          `).join("");
          html += `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
              <div style="flex:1;min-width:240px;">
                <strong>⚠ 等待方案审批 (WAIT_FOR_APPROVAL)</strong>
                <div style="font-size:12px;color:var(--muted);margin-top:3px;white-space:pre-wrap;">${escapeHtml(st?.plan_summary || st?.escalation_summary || "请确认当前 DAG 方案")}</div>
                ${disputeCards}
              </div>
              <div style="display:flex;gap:6px;">
                <button class="success" onclick="decidePlan('approved')">✓ 批准执行</button>
                <button class="danger" onclick="decidePlan('rejected')">✕ 驳回</button>
              </div>
            </div>
          `;
        }
        for (const dep of pendingDeps) {
          const who = dep.requested_by === "coder" ? "核心开发" : "质量测试";
          const kind = dep.purpose === "runtime"
            ? "运行时依赖（批准后会写入 pyproject.toml）"
            : "开发工具（只安装到项目虚拟环境）";
          html += `
            <div style="margin-top:8px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
              <div style="min-width:0;">
                <strong>📦 申请安装未声明的依赖：<code class="mono">${escapeHtml(dep.package)}</code></strong>
                <div style="font-size:12px;color:var(--muted);margin-top:3px;">${escapeHtml(who)}申请 · ${escapeHtml(kind)}</div>
                <div style="font-size:12px;color:var(--muted);margin-top:3px;white-space:pre-wrap;">${escapeHtml(dep.reason || "")}</div>
              </div>
              <div style="display:flex;gap:6px;">
                <button class="success" onclick="decideDependency('${escapeHtml(dep.request_id)}','approved')">批准安装并继续</button>
                <button class="danger" onclick="decideDependency('${escapeHtml(dep.request_id)}','rejected')">拒绝</button>
              </div>
            </div>
          `;
        }
        for (const req of pendingAmends) {
          html += `
            <div style="margin-top:8px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
              <div><strong>⚖ 契约测试申诉</strong> · ${escapeHtml(req.reason)}</div>
              <div style="display:flex;gap:6px;">
                <button class="success" onclick="decideAmendment('${escapeHtml(req.request_id)}','approved')">批准</button>
                <button class="danger" onclick="decideAmendment('${escapeHtml(req.request_id)}','rejected')">驳回</button>
              </div>
            </div>
          `;
        }
        html += "</div>";
      }
      appSlot.innerHTML = html;
      if (budgetSig) appSlot.dataset.budgetSig = budgetSig;
      else delete appSlot.dataset.budgetSig;
    }
  } else {
    appSlot.innerHTML = "";
    delete appSlot.dataset.budgetSig;
  }

  // Inline DAG Card inside Codex thread
  const dagSlot = document.getElementById("inlineDagSlot");
  if (st && st.execution_order && st.execution_order.length) {
    const openNodes = new Set(Array.from(dagSlot.querySelectorAll("details[data-node-id][open]"), (el) => el.dataset.nodeId));
    document.getElementById("welcomeHero").style.display = "none";
    const debateHtml = (st.debate_history || []).map((d) => `
      <div style="font-size:11px;padding:5px 8px;border-radius:7px;background:#0c1220;border:1px solid var(--border);margin-bottom:7px;">
        <strong>红队评审 第 ${d.round_num} 轮</strong>: ${d.approved ? "✅ 放行" : "⛔ 阻塞驳回"} · ${escapeHtml(d.summary)}
      </div>
    `).join("");
    const nodesHtml = st.execution_order.map((nid) => {
      const n = st.nodes[nid];
      if (!n) return "";
      const canRetry = !data.running && ["escalated", "aborted", "paused"].includes(st.status) && n.status !== "completed";
      const missingDeps = (n.depends_on || []).filter((dep) => st.nodes[dep]?.status !== "completed");
      const manualSelected = externalRepairChoice === `${st.run_id}:${n.id}`;
      const repairWorkspace = n.verification_evidence?.retained_worktree?.worktree_path || st.workspace_root;
      return `
        <details class="dag-node-row ${escapeHtml(n.status)}" data-node-id="${escapeHtml(n.id)}" ${openNodes.has(n.id) ? "open" : ""} style="display:block;">
          <summary style="cursor:pointer;display:flex;justify-content:space-between;gap:12px;align-items:center;">
          <div style="min-width:0;">
            <div><strong class="mono" style="font-size:12px;">${escapeHtml(n.id)}</strong> · ${escapeHtml(n.title)}</div>
            <div style="font-size:11px;color:var(--muted);margin-top:2px;">
              <code class="mono">${escapeHtml((n.target_files || []).join(", "))}</code> · 轮次 ${n.fix_rounds || 0}
              ${n.commit_sha ? ` · 检查点 <code class="mono">${escapeHtml(n.commit_sha.slice(0, 8))}</code>` : ""}
            </div>
          </div>
          <span class="pill ${escapeHtml(n.status)}">${escapeHtml(fmtPipelineStatus(n.status))}</span>
          </summary>
          <div style="font-size:12px;color:var(--muted);padding:8px 0;white-space:pre-wrap;">${escapeHtml(n.description || "")}${n.last_failure?.summary ? `\n最近问题：${escapeHtml(n.last_failure.summary)}` : ""}</div>
          ${n.verification_evidence?.retained_worktree?.worktree_path ? `<div style="font-size:12px;color:var(--muted);">手动修复位置：<code>${escapeHtml(n.verification_evidence.retained_worktree.worktree_path)}</code></div>` : ""}
          ${canRetry ? (missingDeps.length ? `<div style="font-size:12px;color:var(--muted);">请先完成前置任务：${escapeHtml(missingDeps.join(", "))}</div>` : `
            <div style="display:flex;gap:8px;flex-wrap:wrap;padding:4px 0;">
              <button type="button" class="success" data-retry-node="${escapeHtml(n.id)}" data-retry-mode="repair">↻ 软重启：由 SWE 自行修复</button>
              <button type="button" data-manual-node="${escapeHtml(n.id)}">🛠 手动或外援修复</button>
            </div>
            ${manualSelected ? `<div style="padding:8px 0;font-size:12px;color:var(--muted);">
              请在 <code>${escapeHtml(repairWorkspace || "")}</code> 中自行修改，或使用 Codex 等外部工具修复。SWE 会在此等待。<br>
              验证时将按你已审阅处理当前任务列出的测试文件，验证期间这些文件会锁定。<br>
              修复完成后点击下方按钮；验证未通过时会保留现场，供你继续修复或选择软重启。
              <div style="margin-top:8px;"><button type="button" data-retry-node="${escapeHtml(n.id)}" data-retry-mode="verify">✓ 修复完成，验证并继续</button></div>
            </div>` : ""}`) : ""}
        </details>
      `;
    }).join("");
    dagSlot.innerHTML = `
      <div class="dag-card">
        <div class="dag-card-head">
          <strong>🧭 执行计划 DAG · ${escapeHtml(st.plan_summary || st.run_id)}</strong>
          <span class="pill ${escapeHtml(st.status)}">${escapeHtml(fmtPipelineStatus(st.status))}</span>
        </div>
        ${debateHtml}
        ${nodesHtml}
      </div>
    `;
  } else {
    dagSlot.innerHTML = "";
  }
}

document.getElementById("inlineDagSlot").addEventListener("click", async (event) => {
  const manualButton = event.target.closest("button[data-manual-node]");
  if (manualButton) {
    externalRepairChoice = `${currentStatus?.state?.run_id}:${manualButton.dataset.manualNode}`;
    await fetchCockpitStatus();
    return;
  }
  const button = event.target.closest("button[data-retry-node]");
  if (!button || button.disabled) return;
  button.disabled = true;
  try {
    const response = await fetch("/api/runs/retry-node", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: currentStatus?.state?.run_id,
        node_id: button.dataset.retryNode, mode: button.dataset.retryMode }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "无法继续任务");
    await fetchCockpitStatus();
  } catch (error) {
    alert("继续任务失败：" + String(error.message || error));
    button.disabled = false;
  }
});

// === Live SSE Event Feed ===
function appendEventRow(ev) {
  const feed = document.getElementById("eventFeed");
  const row = document.createElement("div");
  row.className = "ev-row";
  const t = ev.event_type || "EVENT";
  let cls = "";
  if (t.includes("FAILED") || t.includes("VIOLATION") || t.includes("TRIPPED") || t.includes("CONFLICT") || t.includes("ESCALATED") || t.includes("COOLDOWN")) cls = "err";
  else if (t.includes("PASSED") || t.includes("COMPLETED") || t.includes("MERGED") || t.includes("SAVED") || t === "BUDGET_INCREASED") cls = "ok";
  else if (t.includes("WAIT") || t.includes("REPLAN") || t.includes("STEERING") || t.includes("CRITIC") || t.includes("FAILOVER") || t === "BUDGET_WARNING") cls = "warn";
  row.innerHTML = `
    <span class="ev-time">${escapeHtml(fmtTime(ev.timestamp).slice(11))}</span>
    <div><span class="ev-tag ${cls}">${escapeHtml(t)}</span>${escapeHtml(ev.summary || "")}</div>
  `;
  feed.appendChild(row);
  feed.scrollTop = feed.scrollHeight;
}
document.getElementById("clearFeedBtn").addEventListener("click", () => {
  document.getElementById("eventFeed").innerHTML = "";
});

function connectSse() {
  const dot = document.getElementById("sseDot");
  const es = new EventSource("/api/events/stream");
  es.onopen = () => { dot.classList.add("ok"); dot.title = "SSE 实时已连接"; };
  es.onmessage = (msg) => {
    try {
      const ev = JSON.parse(msg.data);
      appendEventRow(ev);
      applyEventToStations(ev);
      fetchCockpitStatus();
      if (ev.event_type === "COST_TICK") fetchBilling();
    } catch {}
  };
  es.onerror = () => { dot.classList.remove("ok"); dot.title = "SSE 重连中..."; };
}
