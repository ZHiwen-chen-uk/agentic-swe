// Cockpit front end: Billing view, all-machine HUD and calibration modal.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Full Billing View + All-Machine HUD + Calibration Modal ===
function renderBillingFull(snap) {
  currentBilling = snap;
  if (snap.hud) currentHud = snap.hud;
  syncHudDisplayBtn();
  renderBillingWheel(snap);

  const hud = currentHud;
  const ext = hud?.external || null;
  const remText = snap.total_remaining_usd !== null ? fmtUsd(snap.total_remaining_usd, 2) : "待校准/直读";
  const extMonthTok = Number(ext?.month_all_tokens || 0);
  const extMonthUsd = Number(ext?.month_ext_equiv_usd || 0);
  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">API 总剩余余额</div><div class="kpi-value ${snap.total_remaining_usd !== null ? "green" : ""}">${remText}</div><div class="kpi-sub">含实时直读与校准共 ${snap.calibrated_accounts_count} 账户</div></div>
    <div class="kpi-card"><div class="kpi-label">SWE 今日 API 消耗</div><div class="kpi-value">${fmtUsd(snap.today_spend_usd)}</div><div class="kpi-sub">SWE 累计 ${fmtUsd(snap.total_spend_usd)}</div></div>
    <div class="kpi-card"><div class="kpi-label">SWE 本月 API 消耗</div><div class="kpi-value">${fmtUsd(snap.month_spend_usd)}</div><div class="kpi-sub">${snap.accounts.length} 个模型账户</div></div>
    <div class="kpi-card"><div class="kpi-label">全机 30 天总 Token</div><div class="kpi-value cyan">${fmtCompact(extMonthTok)}</div><div class="kpi-sub">会员外部等价省下 ${fmtUsd(extMonthUsd, 2)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Prompt Cache 节省</div><div class="kpi-value cyan">${fmtUsd(snap.total_cache_savings_usd)}</div><div class="kpi-sub">命中率 ${((snap.overall_cache_hit_rate || 0) * 100).toFixed(1)}%</div></div>
  `;

  // Render All-Machine 24h Token Bars & External Sources Plan Value
  const allHintEl = document.getElementById("allMachineSummaryHint");
  if (allHintEl) {
    if (ext) {
      const pend = ext.pending_files > 0 ? ` · 后台续扫 ${ext.pending_files} 个大文件` : "";
      allHintEl.textContent = `已增量索引 ${ext.indexed_files} 个 ~/.claude 与 ~/.codex 会话日志 · 今日全机 ${fmtCompact(ext.today_all_tokens)} tok${pend}`;
    } else {
      allHintEl.textContent = "等待本机日志增量扫描...";
    }
  }
  const chart24El = document.getElementById("hud24hFullChart");
  if (chart24El) {
    chart24El.innerHTML = renderHud24hSvg(hud?.hourly_bars_24h || [], 680, 96);
  }
  const extGridEl = document.getElementById("hudExternalSourcesGrid");
  if (extGridEl) {
    const srcs = ext?.sources || [];
    extGridEl.innerHTML = srcs.map((src) => {
      const bIcon = renderBrandIcon(src.source === "claude" ? "claude" : "gpt", 17);
      const paybackBadge = src.plan_payback_multiple != null
        ? `<span class="pill healthy">${escapeHtml(src.plan_name || "订阅")} 已回本 ${Number(src.plan_payback_multiple).toFixed(2)}x</span>`
        : `<span class="pill">${escapeHtml(src.plan_name || "按 API 挂牌价折算")}</span>`;
      return `
        <div class="hud-ext-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <div style="display:flex;align-items:center;gap:7px;font-weight:700;font-size:13px;">${bIcon}<span>${escapeHtml(src.label)}</span></div>
            ${paybackBadge}
          </div>
          <div style="display:flex;justify-content:space-between;font-size:11.5px;color:var(--muted);margin-top:2px;">
            <span>30d 等价 API 价值：<strong class="mono" style="color:#86efac;">${fmtUsd(src.month_equiv_usd, 2)}</strong></span>
            <span>今日等价：<strong class="mono" style="color:var(--text);">${fmtUsd(src.today_equiv_usd, 2)}</strong></span>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);">
            <span>今日 <strong class="mono" style="color:var(--text);">${fmtCompact(src.today_tokens)}</strong> · 7d <strong class="mono" style="color:var(--text);">${fmtCompact(src.week_tokens)}</strong> · 30d <strong class="mono" style="color:var(--text);">${fmtCompact(src.month_tokens)}</strong></span>
            <span>24h 活跃会话 ${src.active_sessions_24h} / ${src.sessions_count}</span>
          </div>
        </div>
      `;
    }).join("");
  }

  document.getElementById("accountsGrid").innerHTML = (snap.accounts || []).map((acc) => {
    const cls = acc.status || "uncalibrated";
    const safeUrl = safeHttpUrl(acc.billing_url);
    let main = "未校准", sub = "点击「校准余额」或配置支持直读的 API Key", pct = 0;
    if (acc.is_local_free) {
      main = "$0.00"; sub = "本地零费用模型"; pct = 100;
    } else if (acc.baseline_balance_usd !== null) {
      main = fmtUsd(acc.estimated_remaining_usd, 3);
      sub = `基准 ${fmtUsd(acc.baseline_balance_usd, 2)} − 已扣 ${fmtUsd(acc.spend_since_calibration_usd, 4)}`;
      if (acc.live_balance !== null) {
        sub += ` · 官方直读 ${fmtMoney(acc.live_balance, acc.live_currency, 2)}`;
      }
      pct = acc.remaining_pct || 0;
    } else if (acc.mode === "live_api" && acc.live_balance !== null) {
      main = fmtMoney(acc.live_balance, acc.live_currency, 2);
      sub = `🟢 API 实时余额直读 (${acc.live_source === "official_api" ? "官方接口" : "中转接口"})`;
      pct = acc.status === "critical" ? 8 : (acc.status === "warning" ? 30 : 88);
    }
    if (acc.burn_rate_usd_per_day != null && acc.burn_rate_usd_per_day > 0) {
      const runTxt = acc.runs_out_at ? ` · 预计 ${fmtCountdownTo(acc.runs_out_at).replace("后重置", "耗尽")}` : "";
      sub += ` · 🔥 ${fmtUsd(acc.burn_rate_usd_per_day, 2)}/天${runTxt}`;
    }
    return `
      <div class="account-card ${cls}">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>${escapeHtml(acc.display_name)}</strong>
          <span class="pill ${cls}">${escapeHtml(acc.mode === "live_api" && acc.baseline_balance_usd === null ? "实时直读" : (STATUS_LABELS[cls] || cls))}</span>
        </div>
        <div class="balance-box">
          <div style="display:flex;justify-content:space-between;align-items:baseline;">
            <span class="mono" style="font-size:20px;font-weight:700;">${main}</span>
            <span style="font-size:11px;color:var(--muted);">${acc.remaining_pct !== null ? acc.remaining_pct.toFixed(1) + "%" : ""}</span>
          </div>
          <div style="font-size:11px;color:var(--muted);margin-top:3px;">${escapeHtml(sub)}</div>
          <div class="bar-track"><div class="bar-fill ${cls}" style="width:${Math.max(0, Math.min(100, pct))}%"></div></div>
        </div>
        <div style="display:flex;gap:8px;">
          ${safeUrl ? `<a class="btn-link" style="flex:1;justify-content:center;" href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer">官方计费页 ↗</a>` : ""}
          ${!acc.is_local_free ? `<button class="primary" style="flex:1;justify-content:center;" onclick="openCalModal('${escapeHtml(acc.account_id)}')">校准余额</button>` : ""}
        </div>
      </div>
    `;
  }).join("");

  const pts = snap.daily_spend || [];
  const sum14 = pts.reduce((s, p) => s + Number(p.spend_usd || 0), 0);
  document.getElementById("dailyTotalHint").textContent = `14 天合计 ${fmtUsd(sum14)}`;
  const maxVal = Math.max(...pts.map((p) => Number(p.spend_usd || 0)), 0.0001);
  const W = 640, H = 150, pL = 20, pR = 10, pT = 12, pB = 26;
  const plotW = W - pL - pR, plotH = H - pT - pB;
  const step = plotW / Math.max(pts.length, 1), barW = Math.max(10, Math.min(26, step * 0.56));
  const bars = pts.map((p, i) => {
    const v = Number(p.spend_usd || 0), bh = Math.max(v > 0 ? 3 : 0, (v / maxVal) * plotH);
    const x = pL + i * step + (step - barW) / 2, y = pT + plotH - bh;
    return `<g><rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="#5b8cff"><title>${escapeHtml(p.date)}: ${fmtUsd(v)}</title></rect>${i % 2 === 0 ? `<text x="${(x + barW / 2).toFixed(1)}" y="${H - 8}" fill="#8b9bb8" font-size="10" text-anchor="middle" font-family="monospace">${escapeHtml(p.date.slice(5))}</text>` : ""}</g>`;
  }).join("");
  document.getElementById("dailyChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${bars}</svg>`;

  document.getElementById("ledgerFilesHint").textContent = `已扫描 ${snap.scanned_files.length} 个 SWE 账本`;
  const ticks = snap.recent_ticks || [];
  document.getElementById("ticksBody").innerHTML = ticks.length ? ticks.map((t) => `
    <tr>
      <td class="mono">${escapeHtml(fmtTime(t.timestamp))}</td>
      <td class="mono">${escapeHtml(t.run_id)}</td>
      <td>${escapeHtml(t.role)}</td>
      <td class="mono">${escapeHtml(t.model_alias)}</td>
      <td class="mono">${fmtCompact(t.input_tokens)} / ${fmtCompact(t.cache_read_tokens)} / ${fmtCompact(t.output_tokens)}</td>
      <td class="mono">${fmtUsd(t.cost_usd, 6)}</td>
    </tr>
  `).join("") : '<tr><td colspan="6" class="empty">暂无 COST_TICK 流水</td></tr>';
}

async function fetchBilling() {
  const resp = await fetch("/api/billing/summary", { cache: "no-store" });
  if (resp.ok) renderBillingFull(await resp.json());
}
document.getElementById("refreshBillingBtn").addEventListener("click", () => triggerHudRefresh(false));

function fillCalFields(acc) {
  document.getElementById("calAccountId").value = acc.account_id;
  document.getElementById("calBalance").value = acc.estimated_remaining_usd ?? "";
  document.getElementById("calWarn").value = acc.warn_threshold_usd ?? "";
  document.getElementById("calBudget").value = acc.monthly_budget_usd ?? "";
  document.getElementById("calUrl").value = acc.billing_url || "";
  document.getElementById("calNote").value = acc.calibration_note || "";
  document.getElementById("clearCalBtn").style.visibility = acc.baseline_balance_usd !== null ? "visible" : "hidden";
}

function openCalModal(accountId) {
  const acc = (currentBilling?.accounts || []).find((a) => a.account_id === accountId);
  if (!acc) return;
  document.getElementById("modalTitle").textContent = `校准余额 · ${acc.display_name}`;
  document.getElementById("calAccountSelectRow").style.display = "none";
  document.getElementById("modalError").textContent = "";
  fillCalFields(acc);
  document.getElementById("calModal").classList.add("open");
}

function openQuickCalibrateModal() {
  const cloud = (currentBilling?.accounts || []).filter((a) => !a.is_local_free);
  if (!cloud.length) return;
  const sel = document.getElementById("calAccountSelect");
  sel.innerHTML = cloud.map((a) => `<option value="${escapeHtml(a.account_id)}">${escapeHtml(a.display_name)}</option>`).join("");
  document.getElementById("modalTitle").textContent = "快速校准账户余额";
  document.getElementById("calAccountSelectRow").style.display = "block";
  document.getElementById("modalError").textContent = "";
  fillCalFields(cloud[0]);
  sel.onchange = () => {
    const hit = cloud.find((a) => a.account_id === sel.value);
    if (hit) fillCalFields(hit);
  };
  document.getElementById("calModal").classList.add("open");
}

document.getElementById("cancelCalBtn").addEventListener("click", () => {
  document.getElementById("calModal").classList.remove("open");
});
document.getElementById("calForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    account_id: document.getElementById("calAccountId").value,
    balance_usd: parseFloat(document.getElementById("calBalance").value),
    note: document.getElementById("calNote").value.trim(),
  };
  const w = document.getElementById("calWarn").value.trim();
  const b = document.getElementById("calBudget").value.trim();
  const u = document.getElementById("calUrl").value.trim();
  if (w !== "") payload.warn_threshold_usd = parseFloat(w);
  if (b !== "") payload.monthly_budget_usd = parseFloat(b);
  if (u !== "") payload.billing_url = u;
  const resp = await fetch("/api/billing/calibrate", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) { document.getElementById("modalError").textContent = data.error || "保存失败"; return; }
  document.getElementById("calModal").classList.remove("open");
  if (data.snapshot) renderBillingFull(data.snapshot);
});
document.getElementById("clearCalBtn").addEventListener("click", async () => {
  const id = document.getElementById("calAccountId").value;
  const resp = await fetch("/api/billing/calibrate/" + encodeURIComponent(id), { method: "DELETE" });
  const data = await resp.json();
  if (resp.ok && data.snapshot) {
    document.getElementById("calModal").classList.remove("open");
    renderBillingFull(data.snapshot);
  }
});
