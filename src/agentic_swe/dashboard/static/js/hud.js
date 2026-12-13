// Cockpit front end: Agent HUD dock and hover panel.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Agent HUD Simple Mode Edge Dock & Frosted Bento Hover Panel ===
let currentHud = null;
let hudQuotaDisplay = (typeof localStorage !== "undefined" && localStorage.getItem("sweHudQuotaDisplay") === "remaining")
  ? "remaining"
  : "used"; // "used" | "remaining"
let hudMetricView = "percent"; // "percent" | "burn" | "pace"
let hudHoverCloseTimer = null;
let hudRefreshing = false;

function fmtMoney(amount, currency = "USD", digits = 2) {
  const num = Number(amount || 0);
  if (currency === "CNY") return `¥${num.toFixed(digits)}`;
  return fmtUsd(num, digits);
}

function fmtCountdownTo(isoStr) {
  if (!isoStr) return "";
  const targetMs = Date.parse(isoStr);
  if (!Number.isFinite(targetMs)) return "";
  const diffSec = Math.round((targetMs - Date.now()) / 1000);
  if (diffSec <= 0) return "即将重置";
  if (diffSec < 3600) return `${Math.max(1, Math.floor(diffSec / 60))}m`;
  if (diffSec < 86400) {
    const h = Math.floor(diffSec / 3600);
    const m = Math.floor((diffSec % 3600) / 60);
    return m > 0 ? `${h}h ${m}m` : `${h}h`;
  }
  const d = Math.floor(diffSec / 86400);
  const h = Math.floor((diffSec % 86400) / 3600);
  return h > 0 ? `${d}d ${h}h` : `${d}d`;
}

function fmtQuotaPctText(usedPct) {
  const u = Math.max(0, Math.min(100, Number(usedPct || 0)));
  return hudQuotaDisplay === "remaining" ? `${(100 - u).toFixed(0)}%` : `${u.toFixed(0)}%`;
}

function quotaBarShare(usedPct) {
  const u = Math.max(0, Math.min(100, Number(usedPct || 0)));
  return hudQuotaDisplay === "remaining" ? (100 - u) : u;
}

function hudLevelColor(status) {
  if (status === "critical") return "#ff453a";
  if (status === "warning") return "#ffd23f";
  if (status === "healthy") return "#3ddc84";
  return "#8e8e93";
}

function syncHudDisplayBtn() {
  const btn = document.getElementById("hudDisplayModeBtn");
  if (btn) btn.textContent = hudQuotaDisplay === "remaining" ? "显示：剩余%" : "显示：已用%";
}

function toggleHudQuotaDisplay() {
  hudQuotaDisplay = hudQuotaDisplay === "used" ? "remaining" : "used";
  try { localStorage.setItem("sweHudQuotaDisplay", hudQuotaDisplay); } catch {}
  syncHudDisplayBtn();
  renderAgentHudEdgeDock();
  renderHudPopover();
  if (currentCliWorkers) renderCliWorkersWidgets(currentCliWorkers);
}

function cycleHudMetricView() {
  const order = ["percent", "burn", "pace"];
  hudMetricView = order[(order.indexOf(hudMetricView) + 1) % order.length];
  renderHudPopover();
}

function fmtHudWindowMetric(w) {
  // The reading predates the window's reset: the old percentage no longer applies.
  if (w.reset_elapsed) return `<span style="color:#98989d;">已重置</span>`;
  if (hudMetricView === "burn") {
    if (w.burn_rate_pct_per_hour != null && w.burn_rate_pct_per_hour > 0) {
      const rateTxt = `${Number(w.burn_rate_pct_per_hour).toFixed(1)}%/h`;
      if (w.before_reset && w.exhausts_at) {
        return `<span style="color:#ff453a;">${escapeHtml(rateTxt)}</span>`;
      }
      return escapeHtml(rateTxt);
    }
    return `<span style="color:#98989d;">--</span>`;
  }
  if (hudMetricView === "pace") {
    if (w.pace_delta_pct != null && w.pace_status !== "unknown") {
      const d = Number(w.pace_delta_pct);
      const col = w.pace_status === "ahead" ? "#ffd23f" : (w.pace_status === "behind" ? "#3ddc84" : "#f5f5f7");
      return `<span style="color:${col};">${d >= 0 ? "+" : ""}${d.toFixed(0)}%</span>`;
    }
    return escapeHtml(fmtQuotaPctText(w.used_pct));
  }
  return escapeHtml(fmtQuotaPctText(w.used_pct));
}

// Exact agent-hud-open segmented ring SVG path builder (arcs.ts)
function hudArcPath(cx, r, startDeg, endDeg) {
  const span = endDeg - startDeg;
  if (span < 0.05 || r <= 0) return "";
  const pt = (deg) => {
    const rad = (deg * Math.PI) / 180;
    return `${(cx + r * Math.sin(rad)).toFixed(2)} ${(cx - r * Math.cos(rad)).toFixed(2)}`;
  };
  if (span >= 359.95) {
    return `M${pt(startDeg)}A${r.toFixed(2)} ${r.toFixed(2)} 0 1 1 ${pt(startDeg + 180)}A${r.toFixed(2)} ${r.toFixed(2)} 0 1 1 ${pt(startDeg)}Z`;
  }
  return `M${pt(startDeg)}A${r.toFixed(2)} ${r.toFixed(2)} 0 ${span > 180 ? 1 : 0} 1 ${pt(endDeg)}`;
}

function renderSegmentedRingSvg(items, size = 32, strokeWidth = 2.6) {
  const list = Array.isArray(items) && items.length ? items.slice(0, 4) : [{ percent: 0, color: "#8e8e93", empty: true }];
  const n = list.length;
  const cx = size / 2;
  const r = cx - strokeWidth / 2 - 0.5;
  const spansByN = {
    1: [[0, 360]],
    2: [[-90, 90], [90, 270]],
    3: [[-60, 60], [60, 180], [180, 300]],
    4: [[-90, 0], [0, 90], [90, 180], [180, 270]],
  };
  const spans = spansByN[n] || spansByN[1];
  const inset = n === 1 ? 0 : ((2.6 + strokeWidth) / 2 / r) * (180 / Math.PI);
  const trackCol = "rgba(255,255,255,0.14)";
  const paths = spans.map(([rawS, rawE], i) => {
    const s = rawS + inset;
    const e = rawE - inset;
    const item = list[i];
    const share = item.empty ? 0 : Math.max(0, Math.min(100, Number(item.percent || 0)));
    const fillE = s + ((e - s) * share) / 100;
    const whole = (e - s) >= 359.9;
    const cap = whole ? "butt" : "round";
    let out = `<path d="${hudArcPath(cx, r, s, e)}" fill="none" stroke="${trackCol}" stroke-width="${strokeWidth}" stroke-linecap="${cap}"></path>`;
    if (share > 0.5) {
      out += `<path d="${hudArcPath(cx, r, s, fillE)}" fill="none" stroke="${item.color}" stroke-width="${strokeWidth}" stroke-linecap="round"></path>`;
    }
    return out;
  }).join("");
  return `<svg class="hud-ring-svg" viewBox="0 0 ${size} ${size}" aria-hidden="true">${paths}</svg>`;
}

function renderHud24hSvg(bars, width = 320, height = 46) {
  const items = Array.isArray(bars) ? bars : [];
  if (!items.length) return `<div style="font-size:10.5px;color:#98989d;padding:6px 0;">暂无 24h Token 记录</div>`;
  const maxTok = Math.max(...items.map((b) => Number(b.total_tokens || 0)), 1);
  const pL = 2, pR = 2, pT = 4, pB = 13;
  const plotW = width - pL - pR, plotH = height - pT - pB;
  const step = plotW / items.length;
  const bw = Math.max(4, Math.min(10, step * 0.64));
  const cols = items.map((b, i) => {
    const x = pL + i * step + (step - bw) / 2;
    const tot = Number(b.total_tokens || 0);
    const sweH = (Number(b.swe_tokens || 0) / maxTok) * plotH;
    const claudeH = (Number(b.claude_tokens || 0) / maxTok) * plotH;
    const codexH = (Number(b.codex_tokens || 0) / maxTok) * plotH;
    let curY = pT + plotH;
    let rects = `<rect x="${x.toFixed(1)}" y="${pT}" width="${bw.toFixed(1)}" height="${plotH}" rx="1.5" fill="rgba(255,255,255,0.04)"></rect>`;
    if (sweH > 0.4) {
      curY -= sweH;
      rects += `<rect x="${x.toFixed(1)}" y="${curY.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1.5, sweH).toFixed(1)}" rx="1.5" fill="#60a5fa"></rect>`;
    }
    if (claudeH > 0.4) {
      curY -= claudeH;
      rects += `<rect x="${x.toFixed(1)}" y="${curY.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1.5, claudeH).toFixed(1)}" rx="1.5" fill="#c084fc"></rect>`;
    }
    if (codexH > 0.4) {
      curY -= codexH;
      rects += `<rect x="${x.toFixed(1)}" y="${curY.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1.5, codexH).toFixed(1)}" rx="1.5" fill="#2dd4bf"></rect>`;
    }
    const tip = `${b.hour_label} · ${fmtCompact(tot)} tok (SWE ${fmtCompact(b.swe_tokens || 0)} · Claude ${fmtCompact(b.claude_tokens || 0)} · Codex ${fmtCompact(b.codex_tokens || 0)})`;
    const lbl = (i % 6 === 0 || i === items.length - 1)
      ? `<text x="${(x + bw / 2).toFixed(1)}" y="${height - 1}" fill="#6e6e73" font-size="8" text-anchor="middle" font-family="monospace">${escapeHtml((b.hour_label || "").slice(0, 2))}</text>`
      : "";
    return `<g><title>${escapeHtml(tip)}</title>${rects}${lbl}</g>`;
  }).join("");
  return `<svg viewBox="0 0 ${width} ${height}" style="width:100%;height:auto;display:block;">${cols}</svg>`;
}

function renderAgentHudEdgeDock() {
  const dock = document.getElementById("agentHudEdgeDock");
  if (!dock) return;
  const hud = currentHud;
  const vendors = (hud && Array.isArray(hud.vendors)) ? hud.vendors : [
    { vendor: "claude", brand: "claude", title: "Claude Code", status: "stale", windows: [] },
    { vendor: "codex", brand: "gpt", title: "Codex", status: "stale", windows: [] },
    { vendor: "antigravity", brand: "gemini", title: "Antigravity", status: "stale", windows: [] },
  ];

  const rimColors = [];
  let worstLevel = "healthy";
  const rank = { healthy: 0, stale: 1, warning: 2, critical: 3 };
  const bumpLevel = (lvl) => {
    if ((rank[lvl] || 0) > (rank[worstLevel] || 0)) worstLevel = lvl;
  };

  const marksHtml = vendors.slice(0, 3).map((v) => {
    const wins = Array.isArray(v.windows) ? v.windows : [];
    const hasWins = wins.length > 0;
    const ringItems = hasWins
      ? wins.slice(0, 4).map((w) => ({
          percent: quotaBarShare(w.used_pct),
          color: hudLevelColor(w.status),
        }))
      : [{ percent: 0, color: "#8e8e93", empty: true }];
    const levelCol = hudLevelColor(v.status);
    if (hasWins) {
      rimColors.push(levelCol);
      bumpLevel(v.status);
    }
    const numText = hasWins && v.tightest_used_pct != null
      ? fmtQuotaPctText(v.tightest_used_pct)
      : "--";
    const numStyle = (v.status === "warning" || v.status === "critical")
      ? `color:${levelCol};`
      : "";
    return `
      <div class="hud-dock-mark" onclick="event.stopPropagation(); switchView('billing')" title="${escapeHtml(v.title)}">
        <div class="hud-dock-ring-wrap">
          ${renderSegmentedRingSvg(ringItems, 34, 2.6)}
          <div class="hud-dock-logo">${renderBrandIcon(v.brand, 14)}</div>
        </div>
        <span class="hud-dock-num" style="${numStyle}">${escapeHtml(numText)}</span>
      </div>
    `;
  }).join("");

  // 4th mark: API / Relay Balance (or Today's Spend when uncalibrated) for a balanced 4-column dock
  const calAccs = (currentBilling?.accounts || []).filter(
    (a) => !a.is_local_free && (a.baseline_balance_usd !== null || a.mode === "live_api")
  );
  let balTxt = fmtUsd(currentBilling?.today_spend_usd || 0, 2);
  let balPct = 0;
  let balStatus = "stale";
  let balTitle = "API 消费（点击校准余额）";
  if (calAccs.length > 0) {
    const firstAcc = calAccs[0];
    const isLive = firstAcc.mode === "live_api" && firstAcc.live_balance != null;
    if (isLive) {
      balTxt = firstAcc.live_currency === "CNY"
        ? `¥${Math.round(firstAcc.live_balance)}`
        : `$${Math.round(firstAcc.live_balance)}`;
    } else if (currentBilling?.total_remaining_usd != null) {
      const rem = Number(currentBilling.total_remaining_usd);
      balTxt = rem >= 100 ? `$${Math.round(rem)}` : `$${rem.toFixed(1)}`;
    }
    balStatus = calAccs.some((a) => a.status === "critical")
      ? "critical"
      : (calAccs.some((a) => a.status === "warning") ? "warning" : "healthy");
    const totalBase = calAccs.reduce((s, a) => s + Number(a.baseline_balance_usd || a.live_balance || 0), 0);
    const totalRem = Number(currentBilling?.total_remaining_usd ?? firstAcc.live_balance ?? 0);
    balPct = totalBase > 0 ? Math.max(4, Math.min(100, (totalRem / totalBase) * 100)) : 80;
    balTitle = "API 账户剩余余额";
    rimColors.push(hudLevelColor(balStatus));
    bumpLevel(balStatus);
  } else if (Number(currentBilling?.today_spend_usd || 0) > 0) {
    balStatus = "healthy";
    balPct = 35;
  }
  const balCol = hudLevelColor(balStatus);
  const balRing = balPct > 0
    ? [{ percent: balPct, color: balCol }]
    : [{ percent: 0, color: "#8e8e93", empty: true }];
  const balMark = `
    <div class="hud-dock-mark" onclick="event.stopPropagation(); switchView('billing')" title="${escapeHtml(balTitle)}">
      <div class="hud-dock-ring-wrap">
        ${renderSegmentedRingSvg(balRing, 34, 2.6)}
        <div class="hud-dock-logo" style="font-size:12px;font-weight:700;color:#f5f5f7;">$</div>
      </div>
      <span class="hud-dock-num" style="${balStatus === "warning" || balStatus === "critical" ? `color:${balCol};` : ""}">${escapeHtml(balTxt)}</span>
    </div>
  `;

  dock.innerHTML = `${marksHtml}${balMark}`;

  const rimEl = document.getElementById("hudSidebarRim");
  if (rimEl) {
    const rimGrad = rimColors.length > 1
      ? `linear-gradient(90deg, ${rimColors.join(", ")})`
      : (rimColors[0] || "linear-gradient(90deg, #3ddc84, #60a5fa)");
    rimEl.style.background = rimGrad;
  }
  const dotEl = document.getElementById("hudLiveDot");
  if (dotEl) {
    dotEl.style.background = hudLevelColor(worstLevel);
  }
}

function renderBillingWheel(snap) {
  if (snap && snap.hud) currentHud = snap.hud;
  const todayEl = document.getElementById("wheelToday");
  if (todayEl) {
    if (snap.total_remaining_usd !== null && snap.calibrated_accounts_count > 0) {
      todayEl.textContent = `余 ${fmtUsd(snap.total_remaining_usd, 2)}`;
      todayEl.title = `API 剩余 ${fmtUsd(snap.total_remaining_usd, 2)} · 今日消耗 ${fmtUsd(snap.today_spend_usd, 3)} · 本月 ${fmtUsd(snap.month_spend_usd, 2)}`;
    } else {
      todayEl.textContent = `今日 ${fmtUsd(snap.today_spend_usd, 2)}`;
      todayEl.title = `今日消耗 ${fmtUsd(snap.today_spend_usd, 3)} · 本月 ${fmtUsd(snap.month_spend_usd, 2)} · 缓存省 ${fmtUsd(snap.total_cache_savings_usd, 3)}`;
    }
  }
  renderAgentHudEdgeDock();
  renderHudPopover();
}

function renderHudPopover() {
  const pop = document.getElementById("hudHoverPopover");
  if (!pop) return;
  const hud = currentHud;
  const vendors = (hud && Array.isArray(hud.vendors)) ? hud.vendors : [];
  const calAccs = (currentBilling?.accounts || []).filter((a) => !a.is_local_free && (a.baseline_balance_usd !== null || a.mode === "live_api"));

  const vendorCards = vendors.map((v) => {
    const wins = Array.isArray(v.windows) ? v.windows : [];
    const planHtml = v.plan ? `<span class="hud-plan-tag">${escapeHtml(v.plan)}</span>` : "";
    const acctHtml = v.account_label ? `<span class="hud-bento-acct">${escapeHtml(v.account_label)}</span>` : "";
    let rowsHtml = "";
    if (wins.length > 0) {
      rowsHtml = wins.map((w) => {
        const fillPct = quotaBarShare(w.used_pct);
        const rstTxt = w.reset_elapsed ? "等待新读数" : fmtCountdownTo(w.reset_at);
        const paceTick = (w.expected_used_pct != null && hudQuotaDisplay === "used")
          ? `<span class="hud-pace-tick" style="left:${Math.max(1, Math.min(99, Number(w.expected_used_pct))).toFixed(1)}%;"></span>`
          : "";
        return `
          <div class="hud-q-row">
            <span class="hud-q-lbl">${escapeHtml(w.short_label || w.name)}</span>
            <div class="hud-q-track">
              <div class="hud-q-fill ${escapeHtml(w.status || "healthy")}" style="width:${fillPct.toFixed(1)}%;"></div>
              ${paceTick}
            </div>
            <span class="hud-q-right">
              <span class="hud-q-val">${fmtHudWindowMetric(w)}</span>
              ${rstTxt ? `<span class="hud-q-rst">${escapeHtml(rstTxt)}</span>` : ""}
            </span>
          </div>
        `;
      }).join("");
      if (v.notice) {
        rowsHtml += `<div style="font-size:10px;color:#6e6e73;margin-top:4px;">${escapeHtml(v.notice)}</div>`;
      }
    } else {
      const agyAct = v.vendor === "antigravity" && v.installed
        ? `<button type="button" class="hud-foot-btn active" style="margin-top:5px;" onclick="event.stopPropagation(); triggerHudRefresh(true)">按需查询 /usage</button>`
        : "";
      rowsHtml = `<div style="font-size:11px;color:#98989d;line-height:1.4;">${escapeHtml(v.notice || "暂无官方配额数据")}</div>${agyAct}`;
    }
    return `
      <div class="hud-bento-card ${wins.length > 0 ? "clickable" : ""}" ${wins.length > 0 ? 'onclick="event.stopPropagation(); cycleHudMetricView()" title="点击切换：百分比 / 燃烧率 / 配速"' : ""}>
        <div class="hud-bento-hdr">
          <div class="hud-bento-title">${renderBrandIcon(v.brand, 14)}<span>${escapeHtml(v.title)}</span>${planHtml}</div>
          ${acctHtml}
        </div>
        ${rowsHtml}
      </div>
    `;
  }).join("");

  const balanceCard = calAccs.length > 0 ? `
    <div class="hud-bento-card">
      <div class="hud-bento-hdr" style="margin-bottom:4px;">
        <span class="hud-bento-title" style="font-size:11.5px;color:#98989d;">余额</span>
        <span style="font-size:10px;color:#6e6e73;">API / 中转</span>
      </div>
      ${calAccs.slice(0, 4).map((a) => {
        const isLive = a.mode === "live_api" && a.live_balance != null;
        const amtStr = isLive ? fmtMoney(a.live_balance, a.live_currency, 2) : fmtUsd(a.estimated_remaining_usd, 2);
        const col = hudLevelColor(a.status);
        return `<div class="hud-bal-line"><span style="color:rgba(245,245,247,0.85);">${escapeHtml(a.display_name)}</span><span style="font-weight:600;color:${col};">${amtStr}</span></div>`;
      }).join("")}
    </div>
  ` : "";

  const tok24 = Number(hud?.tokens_24h_total || 0);
  const usd24 = Number(hud?.equiv_usd_24h_total || 0);
  const metricLabel = hudMetricView === "burn" ? "燃烧率" : (hudMetricView === "pace" ? "配速" : (hudQuotaDisplay === "remaining" ? "剩余%" : "已用%"));

  pop.innerHTML = `
    ${vendorCards}
    ${balanceCard}
    <div class="hud-bento-card" style="margin-bottom:6px;">
      <div class="hud-bento-hdr" style="margin-bottom:3px;">
        <span class="hud-bento-title" style="font-size:11.5px;color:#98989d;">近 24 小时 Tokens</span>
        <span style="font-size:11px;font-weight:600;color:#f5f5f7;">${fmtCompact(tok24)} <span style="color:#98989d;font-weight:500;">· ${fmtUsd(usd24, 2)}</span></span>
      </div>
      ${renderHud24hSvg(hud?.hourly_bars_24h, 316, 46)}
    </div>
    <div class="hud-panel-footer">
      <div style="display:flex;gap:2px;">
        <button type="button" class="hud-foot-btn ${hudMetricView !== "percent" ? "active" : ""}" onclick="event.stopPropagation(); cycleHudMetricView()">${escapeHtml(metricLabel)}</button>
        <button type="button" class="hud-foot-btn" onclick="event.stopPropagation(); toggleHudQuotaDisplay()">${hudQuotaDisplay === "remaining" ? "切已用" : "切剩余"}</button>
        <button type="button" class="hud-foot-btn" onclick="event.stopPropagation(); triggerHudRefresh(false)">${hudRefreshing ? "刷新中…" : "刷新"}</button>
      </div>
      <button type="button" class="hud-foot-btn" style="color:#0a84ff;" onclick="event.stopPropagation(); switchView('billing'); scheduleCloseHudPopover();">计费中心 ↗</button>
    </div>
  `;
}

async function triggerHudRefresh(includeAgy = false) {
  if (hudRefreshing) return;
  hudRefreshing = true;
  renderHudPopover();
  try {
    const resp = await fetch("/api/hud/refresh", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ include_agy: Boolean(includeAgy) }),
    });
    if (resp.ok) {
      const data = await resp.json();
      if (data.hud) currentHud = data.hud;
      if (data.cli_workers) {
        currentCliWorkers = data.cli_workers;
        renderCliWorkersWidgets(currentCliWorkers);
      }
      if (data.billing) renderBillingFull(data.billing);
    }
  } catch (err) {
    console.error("HUD refresh error:", err);
  } finally {
    hudRefreshing = false;
    renderAgentHudEdgeDock();
    renderHudPopover();
  }
}

function openHudPopover() {
  if (hudHoverCloseTimer) { clearTimeout(hudHoverCloseTimer); hudHoverCloseTimer = null; }
  const pop = document.getElementById("hudHoverPopover");
  if (pop) {
    renderHudPopover();
    pop.classList.add("open");
    pop.setAttribute("aria-hidden", "false");
  }
}

function scheduleCloseHudPopover() {
  if (hudHoverCloseTimer) clearTimeout(hudHoverCloseTimer);
  hudHoverCloseTimer = setTimeout(() => {
    const pop = document.getElementById("hudHoverPopover");
    if (pop) {
      pop.classList.remove("open");
      pop.setAttribute("aria-hidden", "true");
    }
  }, 180);
}

document.getElementById("billingWheelCard")?.addEventListener("mouseenter", openHudPopover);
document.getElementById("billingWheelCard")?.addEventListener("mouseleave", scheduleCloseHudPopover);
document.getElementById("hudHoverPopover")?.addEventListener("mouseenter", openHudPopover);
document.getElementById("hudHoverPopover")?.addEventListener("mouseleave", scheduleCloseHudPopover);

document.getElementById("billingWheelCard").addEventListener("click", (e) => {
  if (e.target.id === "quickCalBtn") return;
  switchView("billing");
});
document.getElementById("quickCalBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  openQuickCalibrateModal();
});
document.getElementById("hudDisplayModeBtn")?.addEventListener("click", toggleHudQuotaDisplay);
document.getElementById("refreshAgyQuotaBtn")?.addEventListener("click", () => triggerHudRefresh(true));
renderAgentHudEdgeDock();
