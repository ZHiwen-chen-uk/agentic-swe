// Cockpit front end: Workstation studio: animated seats, clock/atmosphere, model badges, pop-up cubicles.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Auto-Expanding Multi-Seat Stardew Studio + On-Demand Pop-up Cubicles ===
let stageViewMode = "pixel"; // "pixel" | "card"
let pixelFrame = 0;
let hoveredSlotId = null;
let pixelPackets = []; // glowing scrolls & red-team objection bolts between desks
let pixelSparks = [];  // rising pixel particles & debate sparks
let manualOpenCubicles = new Set(); // auxiliary roles manually peeked by user

const PX_W = 360;
const PX_SCALE = 3; // 3x Hi-DPI backing store: razor-sharp pixel art + ultra-crisp vector logos
let PX_H = 268;
let dynamicLayout = {
  slots: [],
  execRows: 1,
  engRows: 1,
  balconyBottom: 124,
  railingY: 128,
  engStartY: 156,
  totalH: 268,
};

const SHORT_ROLE_LABELS = {
  architect: "方案决策",
  critic: "红队反方",
  coder: "核心开发",
  tester: "质量测试",
  reviewer_fallback: "验证复核",
  librarian: "记忆蒸馏",
};

function getRoutingMode() {
  return routingMode === "api_first" ? "api_first" : "cli_first";
}

function syncRoutingModeUi(mode) {
  routingMode = mode === "api_first" ? "api_first" : "cli_first";
  const cliBtn = document.getElementById("modeCliFirstBtn");
  const apiBtn = document.getElementById("modeApiFirstBtn");
  if (cliBtn) cliBtn.classList.toggle("active", routingMode === "cli_first");
  if (apiBtn) apiBtn.classList.toggle("active", routingMode === "api_first");
  const hint = document.getElementById("routingModeHint");
  if (hint) {
    hint.textContent = routingMode === "cli_first" ? "👑 会员 CLI 优先" : "⚡ API 额度优先";
  }
}

async function switchRoutingMode(nextMode) {
  const norm = nextMode === "api_first" ? "api_first" : "cli_first";
  syncRoutingModeUi(norm);
  renderWorkstationFloor();
  try {
    const resp = await fetch("/api/cli_workers/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ routing_mode: norm }),
    });
    if (resp.ok) {
      const data = await resp.json();
      if (data.roster) currentRoster = data.roster;
      if (data.cli_workers) {
        currentCliWorkers = data.cli_workers;
        renderCliWorkersWidgets(currentCliWorkers);
      }
      renderWorkstationFloor();
    }
  } catch (err) {
    console.error("Failed to switch routing mode:", err);
  }
}

document.getElementById("modeCliFirstBtn")?.addEventListener("click", () => switchRoutingMode("cli_first"));
document.getElementById("modeApiFirstBtn")?.addEventListener("click", () => switchRoutingMode("api_first"));

function getStationLive(station) {
  if (!station) return { state: "idle", text: "待命" };
  return (
    stationStates[station.station_id] ||
    stationStates[station.role] ||
    { state: "idle", text: "待命" }
  );
}

// Dynamically lay out studio floorplan based on routingMode ("cli_first" vs "api_first")!
function computeDynamicStudioLayout() {
  const mode = getRoutingMode();
  const stations = currentRoster?.stations || [];
  const coreStations = stations.filter(
    (s) => s.visibility === "core" || ["architect", "critic", "coder", "tester"].includes(s.role)
  );

  // Count how many seats exist per role (so plural roles show "#1", "#2", "#3" cleanly!)
  const roleCounts = {};
  for (const st of coreStations) {
    roleCounts[st.role] = (roleCounts[st.role] || 0) + 1;
  }
  const roleSeen = {};
  const makeLabel = (st) => {
    roleSeen[st.role] = (roleSeen[st.role] || 0) + 1;
    const base = SHORT_ROLE_LABELS[st.role] || st.title.slice(0, 4);
    if ((roleCounts[st.role] || 1) > 1) {
      const shortBase = base.length > 2 ? base.slice(-2) : base;
      return `${shortBase} #${roleSeen[st.role]}`;
    }
    return base;
  };

  const execStations = coreStations
    .filter((s) => s.tier === "executive")
    .sort((a, b) => {
      const ra = a.role === "architect" ? 0 : 1;
      const rb = b.role === "architect" ? 0 : 1;
      return ra !== rb ? ra - rb : (a.seat_index || 1) - (b.seat_index || 1);
    });
  const engStations = coreStations
    .filter((s) => s.tier === "engineering")
    .sort((a, b) => {
      const ra = a.role === "coder" ? 0 : 1;
      const rb = b.role === "coder" ? 0 : 1;
      return ra !== rb ? ra - rb : (a.seat_index || 1) - (b.seat_index || 1);
    });

  const defaultVipSeats = [
    { seat_id: "cli_antigravity", title: "Antigravity CLI", short_label: "AGY CLI", brand: "gemini", provider_name: "Google 会员", status: "ready", status_label: "就绪", enabled: true, installed: true, window_calls: 0, window_limit: 20, window_pct: 0, cooldown_remaining_sec: 0 },
    { seat_id: "cli_codex", title: "Codex CLI", short_label: "Codex CLI", brand: "gpt", provider_name: "ChatGPT 会员", status: "ready", status_label: "就绪", enabled: true, installed: true, window_calls: 0, window_limit: 20, window_pct: 0, cooldown_remaining_sec: 0 },
    { seat_id: "cli_claude", title: "Claude Code CLI", short_label: "Claude CLI", brand: "claude", provider_name: "Claude 会员", status: "disabled", status_label: "未启用", enabled: false, installed: true, window_calls: 0, window_limit: 20, window_pct: 0, cooldown_remaining_sec: 0 },
  ];
  const vipSeats = (currentCliWorkers?.seats && currentCliWorkers.seats.length)
    ? currentCliWorkers.seats
    : defaultVipSeats;

  const slots = [];
  const ROW_H = 88;
  const PER_ROW = 3;

  const placeTierRows = (list, startY, tier) => {
    const rows = Math.max(1, Math.ceil(list.length / PER_ROW));
    for (let r = 0; r < rows; r++) {
      const slice = list.slice(r * PER_ROW, (r + 1) * PER_ROW);
      const n = slice.length;
      const y = startY + r * ROW_H;
      let xs = [180], w = 94;
      if (n === 2) { xs = [108, 252]; w = 90; }
      else if (n >= 3) { xs = [66, 180, 294]; w = 82; }
      slice.forEach((st, idx) => {
        slots.push({
          id: st.station_id,
          station_id: st.station_id,
          role: st.role,
          tier,
          facing: "front",
          x: xs[idx],
          y,
          w,
          h: 52,
          row: r,
          label: makeLabel(st),
          station: st,
        });
      });
    }
    return rows;
  };

  // Row 1 (Both Modes): 2nd Floor Executive Council Balcony
  const execRows = placeTierRows(execStations, 100, "executive");
  const balconyBottom = 56 + execRows * 68 + (execRows - 1) * 20;
  const railingY = balconyBottom + 4;

  // === UNIFIED SPLIT-WING FLOORPLAN (ALIGNED ACROSS BOTH CLI-FIRST & API-FIRST!) ===
  // Left Zone (x=10..258): Row 2 & Row 3 cleanly swap between VIP CLI seats and API Coder row(s)!
  // Right Side Wing (x=270..354): Verification & Quality Testing ALWAYS grouped on the right facing LEFT toward Coders!
  const coderStations = engStations.filter((s) => s.role === "coder");
  const coderRowH = 84;
  const coderRows = Math.max(1, Math.ceil(coderStations.length / PER_ROW));
  const row2BaseY = railingY + 72;

  let vipRowY;
  let coderStartY;
  let leftBottomY;
  if (mode === "cli_first") {
    vipRowY = row2BaseY;
    coderStartY = vipRowY + 90;
    leftBottomY = coderStartY + (coderRows - 1) * coderRowH;
  } else {
    coderStartY = row2BaseY;
    const lastCoderY = coderStartY + (coderRows - 1) * coderRowH;
    vipRowY = lastCoderY + 90;
    leftBottomY = vipRowY;
  }

  // VIP CLI row (Row 2 in cli_first, Row 3 in api_first)
  const vipXs = [52, 134, 216];
  vipSeats.slice(0, 3).forEach((seat, idx) => {
    slots.push({
      id: seat.seat_id,
      station_id: seat.seat_id,
      seat_id: seat.seat_id,
      role: "vip_cli",
      tier: "vip_cli",
      facing: "front",
      x: vipXs[idx],
      y: vipRowY,
      w: 72,
      h: 52,
      row: 0,
      label: seat.short_label || seat.title.slice(0, 9),
      cliSeat: seat,
      station: {
        station_id: seat.seat_id,
        role: "vip_cli",
        title: `👑 ${seat.title}`,
        model_alias: seat.provider_name,
        brand: seat.brand,
      },
    });
  });

  // API Coder solo row(s) (Row 3 in cli_first, Row 2 in api_first)
  for (let r = 0; r < coderRows; r++) {
    const slice = coderStations.slice(r * PER_ROW, (r + 1) * PER_ROW);
    const n = slice.length;
    const y = coderStartY + r * coderRowH;
    let xs = [134], w = 90;
    if (n === 2) { xs = [84, 184]; w = 78; }
    else if (n >= 3) { xs = [52, 134, 216]; w = 72; }
    slice.forEach((st, idx) => {
      slots.push({
        id: st.station_id,
        station_id: st.station_id,
        role: st.role,
        tier: "engineering",
        facing: "front",
        x: xs[idx],
        y,
        w,
        h: 52,
        row: r,
        label: makeLabel(st),
        station: st,
      });
    });
  }

  // Right Side Wing (Both Modes): Verification (reviewer_fallback) + Quality Testing (tester) facing LEFT toward Coders!
  const verifierStations = stations.filter((s) => s.role === "reviewer_fallback");
  const testerStations = engStations.filter((s) => s.role === "tester");
  const qaStations = [...verifierStations, ...testerStations];
  const topRowY = row2BaseY;
  const botRowY = mode === "cli_first" ? coderStartY : vipRowY;
  let qaYs = [];
  if (qaStations.length === 1) {
    qaYs = [Math.round((topRowY + botRowY) / 2)];
  } else if (qaStations.length === 2) {
    qaYs = [topRowY - 4, botRowY + 2];
  } else {
    qaYs = qaStations.map((_, i) => topRowY - 6 + i * 84);
  }
  qaStations.forEach((st, idx) => {
    slots.push({
      id: st.station_id,
      station_id: st.station_id,
      role: st.role,
      tier: "qa_side",
      facing: "left",
      x: 314,
      y: qaYs[idx],
      w: 70,
      h: 68,
      row: idx,
      label: st.role === "reviewer_fallback" ? "验证复核" : makeLabel(st),
      station: st,
    });
  });
  const lastQaY = qaYs.length ? qaYs[qaYs.length - 1] : botRowY;
  const totalH = Math.max(leftBottomY + 52, lastQaY + 52);

  PX_H = totalH;
  dynamicLayout = {
    mode,
    slots,
    execRows,
    engRows: coderRows,
    balconyBottom,
    railingY,
    vipRowY,
    coderStartY,
    coderRowH,
    qaWingX: 266,
    qaTopY: railingY + 26,
    qaBottomY: totalH - 10,
    engStartY: coderStartY,
    vipDividerY: railingY + 22,
    vipY: vipRowY,
    totalH,
  };

  const canvas = document.getElementById("pixelOfficeCanvas");
  if (canvas) {
    if (canvas.width !== PX_W * PX_SCALE) canvas.width = PX_W * PX_SCALE;
    if (canvas.height !== PX_H * PX_SCALE) canvas.height = PX_H * PX_SCALE;
  }
  const swapBtn = document.getElementById("swapExecRolesBtn");
  if (swapBtn) {
    const hasArch = execStations.some((s) => s.role === "architect");
    const hasCrit = execStations.some((s) => s.role === "critic");
    if (hasArch && hasCrit && execStations.length === 2) {
      swapBtn.style.display = "inline-flex";
      swapBtn.style.top = `${((84 / totalH) * 100).toFixed(2)}%`;
    } else if (hasArch && hasCrit) {
      swapBtn.style.display = "inline-flex";
      swapBtn.style.top = `${((68 / totalH) * 100).toFixed(2)}%`;
    } else {
      swapBtn.style.display = "none";
    }
  }
  return dynamicLayout;
}

function spawnPixelPacket(fromKey, toKey, color = "#fde047", isObjection = false) {
  const slots = dynamicLayout.slots || [];
  const a = slots.find((s) => s.station_id === fromKey || s.role === fromKey);
  const b = slots.find((s) => s.station_id === toKey || s.role === toKey);
  if (!a) return;
  const startPt = a.facing === "left" ? { x: a.x - 24, y: a.y } : { x: a.x, y: a.y - 16 };
  const pts = [startPt];
  const stairTopY = dynamicLayout.railingY - 4;
  const stairBotY = dynamicLayout.railingY + 34;
  if (!b) {
    // Packet heading out bottom threshold into an on-demand Pop-up Cubicle!
    pts.push({ x: 180, y: PX_H - 26 }, { x: 180, y: PX_H - 4 });
    pixelPackets.push({ pts, seg: 0, t: 0, color, isObjection });
    return;
  }
  const endPt = b.facing === "left" ? { x: b.x - 24, y: b.y } : { x: b.x, y: b.y - 16 };
  if (a.tier === "executive" && b.tier === "executive") {
    pts.push({ x: (a.x + b.x) / 2, y: Math.min(a.y, b.y) - 24 });
  } else if (a.tier === "executive" && b.tier !== "executive") {
    pts.push({ x: 180, y: stairTopY }, { x: 180, y: stairBotY }, { x: endPt.x, y: stairBotY });
  } else if (a.tier !== "executive" && b.tier === "executive") {
    pts.push({ x: startPt.x, y: stairBotY }, { x: 180, y: stairBotY }, { x: 180, y: stairTopY });
  } else if (b.tier === "qa_side" && a.tier !== "qa_side") {
    pts.push({ x: 264, y: startPt.y }, { x: 264, y: endPt.y });
  } else if (a.tier === "qa_side" && b.tier !== "qa_side") {
    pts.push({ x: 264, y: startPt.y }, { x: 264, y: endPt.y });
  } else {
    pts.push({ x: (startPt.x + endPt.x) / 2, y: (startPt.y + endPt.y) / 2 - 14 });
  }
  pts.push(endPt);
  pixelPackets.push({ pts, seg: 0, t: 0, color, isObjection });
}

function resolvePixelSlotBinding(slot) {
  if (slot.station) return { station: slot.station, occupied: true };
  const stations = currentRoster?.stations || [];
  const match = stations.find((s) => s.station_id === slot.station_id || s.role === slot.role);
  if (match) return { station: match, occupied: true };
  return { station: null, occupied: false };
}

// Crisp integer pixel line helper (zero anti-aliased blur)
function drawPxLine(ctx, x0, y0, x1, y1, col, thickness = 1) {
  ctx.fillStyle = col;
  let ix0 = Math.round(x0), iy0 = Math.round(y0);
  const ix1 = Math.round(x1), iy1 = Math.round(y1);
  const dx = Math.abs(ix1 - ix0), dy = Math.abs(iy1 - iy0);
  const sx = ix0 < ix1 ? 1 : -1, sy = iy0 < iy1 ? 1 : -1;
  let err = dx - dy;
  const off = Math.floor(thickness / 2);
  while (true) {
    ctx.fillRect(ix0 - off, iy0 - off, thickness, thickness);
    if (ix0 === ix1 && iy0 === iy1) break;
    const e2 = 2 * err;
    if (e2 > -dy) { err -= dy; ix0 += sx; }
    if (e2 < dx) { err += dx; iy0 += sy; }
  }
}

// Crisp integer pixel ring helper (for OpenAI interlocking rosette & halos)
function drawPxRing(ctx, cx, cy, r, col, thick = 1, steps = 28) {
  ctx.fillStyle = col;
  for (let i = 0; i < steps; i++) {
    const a = (i / steps) * Math.PI * 2;
    const x = Math.round(cx + Math.cos(a) * r);
    const y = Math.round(cy + Math.sin(a) * r);
    ctx.fillRect(x, y, thick, thick);
  }
}

// Hi-Bit Animated Company Logo Spirits (Claude / GPT / Gemini / DeepSeek / Local / Custom)
function drawBrandLogoSprite(ctx, brand, cx, cy, f, state) {
  const px = (x, y, w, h, col) => { ctx.fillStyle = col; ctx.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h)); };
  const working = state === "working";
  const alert = state === "alert";
  const done = state === "done";

  // Soft floating hover + alert shake (GPT stays completely still for crisp geometric clarity)
  const floatY = brand === "gpt"
    ? 0
    : (working
      ? Math.round(Math.sin(f * 0.42) * 2.4)
      : Math.round(Math.sin(f * 0.14 + cx * 0.05) * 1.4));
  const jitterX = alert && (f % 4 < 2) ? 1 : (alert && (f % 4 >= 2) ? -1 : 0);
  const lx = Math.round(cx + jitterX);
  const ly = Math.round(cy + floatY);

  // Subtle glowing pedestal shadow directly beneath the hovering logo
  const shadowW = working ? 18 : 14;
  px(cx - shadowW / 2, cy + 14, shadowW, 3, "rgba(0,0,0,0.34)");
  if (working || alert) {
    const auraCol = alert ? "rgba(239,68,68,0.24)" : ((BRAND_COLORS[brand] || "#5b8cff") + "30");
    const pulseR = 16 + ((f >> 2) % 3);
    px(lx - pulseR, ly - pulseR + 2, pulseR * 2, pulseR * 2 - 4, auraCol);
    px(lx - pulseR + 3, ly - pulseR, pulseR * 2 - 6, pulseR * 2, auraCol);
  }

  if (brand === "claude") {
    // Anthropic Claude — High-Detail Rotating 10-Ray Terracotta Sunburst Logo
    const rot = working ? (f * 0.075) : (Math.sin(f * 0.045) * 0.14);
    const rays = 10;
    // Drop shadow pass
    for (let i = 0; i < rays; i++) {
      const a = rot + (i * Math.PI * 2) / rays;
      const len = (i % 2 === 0 ? 12.5 : 8.5) + (working && (f % 6 < 3) ? 1 : 0);
      drawPxLine(ctx, lx + 1, ly + 1, lx + 1 + Math.cos(a) * len, ly + 1 + Math.sin(a) * len, "#6b2618", 2);
    }
    // Main terracotta rays
    for (let i = 0; i < rays; i++) {
      const a = rot + (i * Math.PI * 2) / rays;
      const len = (i % 2 === 0 ? 12.5 : 8.5) + (working && (f % 6 < 3) ? 1 : 0);
      drawPxLine(ctx, lx, ly, lx + Math.cos(a) * len, ly + Math.sin(a) * len, "#e07a5f", 2);
      drawPxLine(ctx, lx, ly, lx + Math.cos(a) * (len * 0.58), ly + Math.sin(a) * (len * 0.58), "#f4a261", 1);
    }
    // Radiant core hub
    px(lx - 3, ly - 3, 6, 6, "#f4a261");
    px(lx - 2, ly - 2, 4, 4, "#fde68a");
    px(lx - 1, ly - 1, 2, 2, "#fff7ed");
    // Orbiting amber spark dots when working
    if (working) {
      for (let k = 0; k < 3; k++) {
        const oa = f * 0.2 + k * 2.09;
        px(lx + Math.cos(oa) * 15, ly + Math.sin(oa) * 14, 2, 2, "#fde68a");
      }
    }
  } else if (brand === "gpt") {
    // OpenAI GPT — Static 3x Hi-DPI Official Monochrome Blossom Emblem (Zero Rotation, Razor-Sharp)
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    // Soft working/alert halo ring outside the badge
    if (working || alert) {
      const haloPulse = 15.2 + Math.sin(f * 0.28) * 1.2;
      ctx.beginPath();
      ctx.arc(lx, ly, haloPulse, 0, Math.PI * 2);
      ctx.fillStyle = alert ? "rgba(239, 68, 68, 0.24)" : "rgba(241, 245, 249, 0.18)";
      ctx.fill();
    }
    // Crisp dark-obsidian circular medallion with clean hairline rim
    ctx.beginPath();
    ctx.arc(lx, ly, 13.4, 0, Math.PI * 2);
    ctx.fillStyle = "#090b10";
    ctx.fill();
    ctx.lineWidth = working ? 1.45 : 1.1;
    ctx.strokeStyle = alert ? "#f87171" : (working ? "#f8fafc" : "#64748b");
    ctx.stroke();

    // Geometrically exact official OpenAI 6-petal interlocking blossom (completely stationary)
    if (OPENAI_BLOSSOM_PATH2D) {
      const s = 19.6 / 24;
      ctx.translate(lx - 12 * s, ly - 12 * s);
      ctx.scale(s, s);
      ctx.fillStyle = "#ffffff";
      ctx.fill(OPENAI_BLOSSOM_PATH2D);
    }
    ctx.restore();
    ctx.imageSmoothingEnabled = false;
    // Subtle monochrome glints orbiting outside the medallion only when working
    if (working) {
      for (let k = 0; k < 2; k++) {
        const oa = f * 0.2 + k * Math.PI;
        px(lx + Math.cos(oa) * 16.5, ly + Math.sin(oa) * 16.5, 2, 2, "#ffffff");
      }
    }
  } else if (brand === "gemini") {
    // Google Gemini — High-Detail Pixel Gradient 4-Point Concave Sparkle Logo
    const pulse = working ? Math.sin(f * 0.38) * 1.4 : Math.sin(f * 0.1) * 0.5;
    const r = Math.round(13 + pulse);
    // Pixel-by-pixel exact concave 4-point star
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        const v = Math.pow(Math.abs(dx) / r, 0.66) + Math.pow(Math.abs(dy) / r, 0.66);
        if (v <= 1.0) {
          const t = (dx + dy + 2 * r) / (4 * r); // 0..1 diagonal gradient
          let col;
          if (v > 0.88) col = "#1e2a5e"; // crisp Hi-Bit outline
          else if (t < 0.32) col = "#38bdf8";
          else if (t < 0.55) col = "#60a5fa";
          else if (t < 0.78) col = "#818cf8";
          else col = "#c084fc";
          px(lx + dx, ly + dy, 1, 1, col);
        }
      }
    }
    // Luminous white inner star core
    px(lx - 1, ly - 4, 2, 8, "#e0f2fe");
    px(lx - 4, ly - 1, 8, 2, "#e0f2fe");
    px(lx - 1, ly - 1, 2, 2, "#ffffff");
    // Two twinkling satellite starlets
    const tw1 = (f >> 2) % 3 !== 0;
    const tw2 = ((f >> 2) + 1) % 3 !== 0;
    if (tw1) {
      px(lx + 10, ly - 11, 1, 5, "#bae6fd");
      px(lx + 8, ly - 9, 5, 1, "#bae6fd");
      px(lx + 10, ly - 9, 1, 1, "#ffffff");
    }
    if (tw2) {
      px(lx - 11, ly + 8, 1, 3, "#ddd6fe");
      px(lx - 12, ly + 9, 3, 1, "#ddd6fe");
    }
  } else if (brand === "deepseek") {
    // DeepSeek — High-Detail Animated Cyan Pixel Whale Emblem
    const tailWag = (f >> 2) % 2;
    px(lx - 10, ly - 4, 16, 10, "#0c4a6e"); // outline
    px(lx - 9, ly - 3, 14, 8, "#0284c7");   // whale body
    px(lx - 7, ly - 5, 10, 3, "#38bdf8");   // crown highlight
    px(lx - 8, ly + 2, 11, 3, "#bae6fd");   // light belly
    px(lx - 6, ly - 1, 2, 2, "#0f172a");    // eye
    px(lx - 6, ly - 1, 1, 1, "#ffffff");    // eye glint
    // Animated tail fin
    px(lx + 5, ly - 1, 4, 4, "#0284c7");
    px(lx + 8, ly - 5 + tailWag, 4, 4, "#38bdf8");
    px(lx + 8, ly + 1 + tailWag, 4, 3, "#0284c7");
    // Water spout sparkles when working
    if (working) {
      const sp = (f >> 1) % 3;
      px(lx - 2, ly - 8 - sp, 2, 2, "#7dd3fc");
      px(lx - 5, ly - 9 - sp, 2, 1, "#e0f2fe");
      px(lx + 1, ly - 9 - sp, 2, 1, "#e0f2fe");
    }
  } else {
    // Local / Ollama / Custom Extensible AI — Glowing Faceted Pixel Prism Core
    const cMain = BRAND_COLORS[brand] || "#f472b6";
    const cHi = brand === "local" ? "#ddd6fe" : "#fbcfe8";
    const cDark = brand === "local" ? "#3b0764" : "#701a45";
    for (let dy = -10; dy <= 10; dy++) {
      const span = 10 - Math.abs(dy);
      px(lx - span, ly + dy, span * 2, 1, Math.abs(dy) >= 9 ? cDark : cMain);
    }
    px(lx - 4, ly - 4, 8, 8, cHi);
    px(lx - 2, ly - 2, 4, 4, "#ffffff");
    // Orbiting microchip bits
    const oa = f * (working ? 0.22 : 0.07);
    px(lx + Math.cos(oa) * 13, ly + Math.sin(oa) * 9, 2, 2, cHi);
    px(lx - Math.cos(oa) * 13, ly - Math.sin(oa) * 9, 2, 2, cMain);
  }

  // Emit rising sparkling particles when active
  if (working && f % 5 === 0) {
    pixelSparks.push({
      x: lx + ((f % 5) - 2) * 5,
      y: ly - 12,
      vx: ((f % 3) - 1) * 0.22,
      vy: -0.75,
      life: 22,
      color: alert ? "#fca5a5" : (BRAND_COLORS[brand] || "#fde68a"),
    });
  }

  // Crisp floating pixel status badge (✓ done / ! alert)
  if (done) {
    px(lx + 12, ly - 16, 11, 11, "#14532d");
    px(lx + 13, ly - 15, 9, 9, "#22c55e");
    px(lx + 14, ly - 11, 2, 2, "#ffffff");
    px(lx + 16, ly - 9, 2, 2, "#ffffff");
    px(lx + 18, ly - 11, 2, 2, "#ffffff");
    px(lx + 19, ly - 13, 2, 2, "#ffffff");
  } else if (alert) {
    const blink = (f >> 2) % 2 === 0;
    px(lx + 12, ly - 17, 11, 12, "#7f1d1d");
    px(lx + 13, ly - 16, 9, 10, blink ? "#ef4444" : "#dc2626");
    px(lx + 16, ly - 14, 3, 5, "#ffffff");
    px(lx + 16, ly - 8, 3, 2, "#ffffff");
  }
}

function drawStardewPlant(ctx, x, y, f, phase = 0) {
  const px = (ax, ay, w, h, col) => { ctx.fillStyle = col; ctx.fillRect(Math.round(ax), Math.round(ay), Math.round(w), Math.round(h)); };
  const sw = Math.round(Math.sin(f * 0.09 + phase));
  // Ground shadow
  px(x + 2, y + 22, 16, 4, "rgba(0,0,0,0.28)");
  // Terracotta pot with rim highlight & dark soil
  px(x + 4, y + 14, 12, 10, "#9e4b2e");
  px(x + 5, y + 14, 9, 9, "#bf603e");
  px(x + 6, y + 15, 3, 7, "#d97a54");
  px(x + 2, y + 11, 16, 4, "#bf603e");
  px(x + 3, y + 11, 14, 1, "#e58c65");
  px(x + 4, y + 12, 12, 2, "#4a2a19");
  // Lush layered Stardew leaves
  px(x + 8, y + 6, 4, 7, "#1b4332");
  px(x + 2 + sw, y + 3, 7, 7, "#2d6a4f");
  px(x + 3 + sw, y + 4, 4, 4, "#40916c");
  px(x + 11 - sw, y + 2, 7, 7, "#2d6a4f");
  px(x + 12 - sw, y + 3, 4, 4, "#52b788");
  px(x + 5 + sw, y - 2, 9, 7, "#40916c");
  px(x + 7 + sw, y - 1, 5, 4, "#74c69d");
  px(x + 8 + sw, y - 3, 4, 3, "#95d5b2");
}

// === Real-Time Local Clock & Stardew Day/Night Atmosphere ===
function getRealTimeAtmosphere() {
  const now = new Date();
  const h = now.getHours();
  const m = now.getMinutes();
  const s = now.getSeconds();
  const ms = now.getMilliseconds();
  const hourFloat = h + m / 60 + s / 3600;
  const hh = String(h).padStart(2, "0");
  const mm = String(m).padStart(2, "0");

  if (hourFloat >= 5.5 && hourFloat < 8.5) {
    const prog = (hourFloat - 5.5) / 3.0;
    return {
      now, h, m, s, ms, hourFloat, timeText: `🌅 ${hh}:${mm}`,
      phase: "dawn",
      sky: ["#3a4b8a", "#7b5e96", "#d98477", "#f7c78a"],
      pineDark: "#1c3842", pineLight: "#295259",
      houseRoof: "#4a3346", houseLight: false,
      cloudCol: "#ffe4d6", cloudShade: "#e8b4a8",
      wallCol: "#593b2a", beamCol: "#351f14", wainscot: "#784e32",
      planks: ["#945f38", "#8a5733", "#9b653d", "#82512f"],
      lanternLit: hourFloat < 7.0,
      sunProgress: prog * 0.25,
      showStars: hourFloat < 6.4,
      showMoon: false,
      showSun: true,
      sunCol: "#fde047",
      sunBeam: "rgba(255, 222, 168, 0.14)",
      ambientTint: "rgba(255, 196, 140, 0.06)",
    };
  }
  if (hourFloat >= 8.5 && hourFloat < 17.0) {
    const prog = (hourFloat - 8.5) / 8.5;
    return {
      now, h, m, s, ms, hourFloat, timeText: `☀️ ${hh}:${mm}`,
      phase: "day",
      sky: ["#3592e6", "#5bb4f7", "#8cd3fc", "#c7ecff"],
      pineDark: "#1b593a", pineLight: "#2c784c",
      houseRoof: "#9e3b33", houseLight: false,
      cloudCol: "#ffffff", cloudShade: "#dbeafe",
      wallCol: "#634330", beamCol: "#3b2417", wainscot: "#825638",
      planks: ["#9e673d", "#945f37", "#a66d42", "#8b5833"],
      lanternLit: false,
      sunProgress: 0.15 + prog * 0.72,
      showStars: false,
      showMoon: false,
      showSun: true,
      sunCol: "#fef08a",
      sunBeam: "rgba(255, 248, 214, 0.16)",
      ambientTint: null,
    };
  }
  if (hourFloat >= 17.0 && hourFloat < 19.5) {
    const prog = (hourFloat - 17.0) / 2.5;
    return {
      now, h, m, s, ms, hourFloat, timeText: `🌇 ${hh}:${mm}`,
      phase: "sunset",
      sky: ["#2c235c", "#7c345d", "#d95d43", "#f6b74c"],
      pineDark: "#1a1f36", pineLight: "#2b2540",
      houseRoof: "#3d2236", houseLight: prog > 0.35,
      cloudCol: "#ffd0a6", cloudShade: "#c96e6b",
      wallCol: "#543526", beamCol: "#301c13", wainscot: "#73472d",
      planks: ["#8c5631", "#824e2c", "#945b35", "#7a4929"],
      lanternLit: true,
      sunProgress: 0.78 + prog * 0.22,
      showStars: prog > 0.65,
      showMoon: false,
      showSun: prog < 0.85,
      sunCol: "#fb923c",
      sunBeam: "rgba(251, 146, 60, 0.13)",
      ambientTint: "rgba(234, 88, 12, 0.08)",
    };
  }
  // Night (19:30 .. 05:30)
  const nightElapsed = hourFloat >= 19.5 ? (hourFloat - 19.5) : (hourFloat + 4.5);
  const moonProg = Math.max(0, Math.min(1, nightElapsed / 10.0));
  return {
    now, h, m, s, ms, hourFloat, timeText: `🌙 ${hh}:${mm}`,
    phase: "night",
    sky: ["#09132e", "#10214a", "#193369", "#22427d"],
    pineDark: "#0b2233", pineLight: "#0f2d40",
    houseRoof: "#14223b", houseLight: true,
    cloudCol: null, cloudShade: null,
    wallCol: "#472f22", beamCol: "#29170f", wainscot: "#664028",
    planks: ["#80502e", "#764829", "#875431", "#6f4326"],
    lanternLit: true,
    sunProgress: moonProg,
    showStars: true,
    showMoon: true,
    showSun: false,
    sunCol: "#fde68a",
    sunBeam: null,
    ambientTint: "rgba(10, 18, 42, 0.16)",
  };
}

function drawPixelOffice() {
  const canvas = document.getElementById("pixelOfficeCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(PX_SCALE, 0, 0, PX_SCALE, 0, 0);
  ctx.imageSmoothingEnabled = false;
  const f = pixelFrame;
  const atm = getRealTimeAtmosphere();

  const px = (x, y, w, h, col) => { ctx.fillStyle = col; ctx.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h)); };

  // ==================== 1. REAL-TIME COZY TIMBER & PLASTER BACK WALL (y=0..52) ====================
  px(0, 0, PX_W, 52, atm.wallCol);
  px(0, 0, PX_W, 5, atm.beamCol);
  px(0, 5, PX_W, 2, "#63402a");
  px(0, 7, PX_W, 1, "#24150d");
  for (let x = 0; x < PX_W; x += 45) {
    px(x, 7, 4, 30, "#3a2419");
    px(x + 1, 7, 1, 30, "#593927");
  }
  // Lower oak wainscoting paneling (y=36..52)
  px(0, 36, PX_W, 16, atm.wainscot);
  px(0, 35, PX_W, 2, "#9c6942");
  px(0, 37, PX_W, 1, "#452918");
  for (let x = 6; x < PX_W; x += 22) {
    px(x, 39, 16, 10, "#5b3923");
    px(x + 1, 40, 14, 8, atm.wainscot);
  }
  px(0, 50, PX_W, 2, "#3a2214");

  // Large Real-Time Sky Windows (Dawn / Day / Sunset / Night!)
  [[14, 9], [280, 9]].forEach(([wx, wy], wi) => {
    px(wx - 2, wy - 1, 70, 34, "#3b2315");
    px(wx, wy, 66, 30, "#7c4e2e");
    px(wx + 1, wy + 1, 64, 1, "#a66f45");
    // 4-band real-time sky gradient
    px(wx + 4, wy + 4, 58, 6, atm.sky[0]);
    px(wx + 4, wy + 10, 58, 6, atm.sky[1]);
    px(wx + 4, wy + 16, 58, 5, atm.sky[2]);
    px(wx + 4, wy + 21, 58, 5, atm.sky[3]);

    // Stars & periodic shooting star (night / dusk / early dawn)
    if (atm.showStars) {
      const stars = [[9, 7], [19, 11], [29, 6], [42, 13], [52, 7], [14, 16], [36, 9], [56, 15]];
      stars.forEach(([sx, sy], si) => {
        const phase = ((f >> 3) + si + wi * 2) % 5;
        const col = phase === 0 ? "#ffffff" : (phase === 2 ? "#fde68a" : "#93c5fd");
        px(wx + sx, wy + sy, phase === 0 ? 2 : 1, 1, col);
      });
      const shoot = f % 140;
      if (wi === 0 && atm.phase === "night" && shoot < 16) {
        const sx = wx + 48 - shoot * 2;
        const sy = wy + 6 + Math.floor(shoot * 0.7);
        px(sx, sy, 2, 1, "#ffffff");
        px(sx + 2, sy - 1, 3, 1, "#fde68a");
        px(sx + 5, sy - 2, 2, 1, "rgba(147,197,253,0.6)");
      }
    }

    // Real-time Sun or Crescent Moon arcing across Left Window
    if (wi === 0 && atm.showSun) {
      const sx = wx + 10 + Math.round(atm.sunProgress * 42);
      const arcY = Math.round(Math.sin(atm.sunProgress * Math.PI) * 8);
      const sy = wy + 15 - arcY;
      px(sx - 4, sy - 4, 11, 11, "rgba(254,240,138,0.24)");
      px(sx - 2, sy - 3, 7, 9, atm.sunCol);
      px(sx - 3, sy - 2, 9, 7, atm.sunCol);
      px(sx - 1, sy - 1, 5, 5, "#ffffff");
    } else if (wi === 0 && atm.showMoon) {
      const mxMoon = wx + 10 + Math.round(atm.sunProgress * 42);
      const arcY = Math.round(Math.sin(atm.sunProgress * Math.PI) * 7);
      const myMoon = wy + 13 - arcY;
      px(mxMoon - 2, myMoon - 1, 9, 9, "rgba(253,230,138,0.16)");
      px(mxMoon, myMoon, 5, 7, "#fde68a");
      px(mxMoon - 1, myMoon + 1, 7, 5, "#fde68a");
      px(mxMoon + 2, myMoon + 1, 5, 5, atm.sky[0]);
    }

    // Drifting fluffy Stardew clouds during dawn / day / sunset
    if (atm.cloudCol) {
      const drift1 = Math.floor((f * 0.14 + wi * 24) % 52);
      const c1x = wx + 5 + drift1;
      if (c1x + 12 < wx + 61) {
        px(c1x + 2, wy + 7, 8, 3, atm.cloudCol);
        px(c1x, wy + 9, 12, 3, atm.cloudCol);
        px(c1x + 1, wy + 11, 10, 1, atm.cloudShade);
      }
      const drift2 = Math.floor((f * 0.09 + wi * 11 + 26) % 50);
      const c2x = wx + 5 + drift2;
      if (c2x + 10 < wx + 61) {
        px(c2x + 2, wy + 13, 6, 2, atm.cloudCol);
        px(c2x, wy + 14, 10, 2, atm.cloudShade);
      }
    }

    // Distant pine silhouettes & Stardew farmhouse roof
    if (wi === 0) {
      px(wx + 6, wy + 21, 10, 5, atm.pineDark);
      px(wx + 9, wy + 18, 4, 3, atm.pineDark);
      px(wx + 22, wy + 22, 12, 4, atm.pineLight);
      px(wx + 44, wy + 20, 14, 6, atm.pineDark);
      px(wx + 48, wy + 17, 6, 3, atm.pineDark);
    } else {
      px(wx + 8, wy + 20, 8, 6, atm.pineDark);
      px(wx + 10, wy + 17, 4, 3, atm.pineDark);
      px(wx + 20, wy + 19, 10, 7, atm.pineLight);
      px(wx + 22, wy + 16, 6, 3, atm.pineLight);
      px(wx + 42, wy + 20, 12, 6, atm.houseRoof);
      px(wx + 44, wy + 18, 8, 2, atm.houseRoof);
      px(wx + 46, wy + 22, 3, 2, atm.houseLight ? "#fbbf24" : "#334155");
    }

    // Wooden window muntins & sill ledge
    px(wx + 32, wy + 4, 2, 22, "#7c4e2e");
    px(wx + 4, wy + 15, 58, 2, "#7c4e2e");
    px(wx - 2, wy + 29, 70, 4, "#9c6942");
    px(wx - 2, wy + 32, 70, 2, "#4a2c19");
  });

  // Framed Blueprint & Red-Team Crest Wall Hangings flanking Clock
  px(114, 12, 36, 22, "#593822");
  px(116, 14, 32, 18, "#102847");
  px(120, 18, 5, 4, "#38bdf8");
  px(130, 17, 5, 4, "#60a5fa");
  px(130, 24, 5, 4, "#34d399");
  px(140, 21, 5, 4, "#fde047");
  px(125, 19, 5, 1, "#93c5fd");
  px(135, 22, 5, 1, "#93c5fd");

  px(210, 12, 36, 22, "#593822");
  px(212, 14, 32, 18, "#38151d");
  px(224, 17, 8, 9, "#e07a5f");
  px(225, 18, 6, 6, "#fde68a");
  px(226, 26, 4, 2, "#e07a5f");
  px(227, 19, 2, 4, "#b91c1c");

  // Grand Stardew Real-Time Pendulum Wall Clock (Synced to Local System Clock!)
  px(166, 6, 28, 38, "#3b2214");
  px(168, 8, 24, 34, "#754829");
  px(169, 8, 22, 2, "#a36c43");
  px(171, 10, 18, 17, "#f7e9cd"); // ivory dial
  px(179, 11, 2, 1, "#593822");   // 12
  px(179, 25, 2, 1, "#593822");   // 6
  px(172, 18, 1, 2, "#593822");   // 9
  px(187, 18, 1, 2, "#593822");   // 3
  const hourAng = (((atm.h % 12) + atm.m / 60) / 12) * Math.PI * 2 - Math.PI / 2;
  const minAng = ((atm.m + atm.s / 60) / 60) * Math.PI * 2 - Math.PI / 2;
  const secAng = (atm.s / 60) * Math.PI * 2 - Math.PI / 2;
  // Hour hand (short, bold), Minute hand (longer), Second hand (red)
  drawPxLine(ctx, 180, 18, 180 + Math.cos(hourAng) * 4.2, 18 + Math.sin(hourAng) * 4.2, "#2b1910", 2);
  drawPxLine(ctx, 180, 18, 180 + Math.cos(minAng) * 6.4, 18 + Math.sin(minAng) * 6.4, "#3b2214", 1);
  drawPxLine(ctx, 180, 18, 180 + Math.cos(secAng) * 6.8, 18 + Math.sin(secAng) * 6.8, "#dc2626", 1);
  px(179, 17, 2, 2, "#2b1910");
  // Real 1Hz swinging golden pendulum synced to actual seconds
  px(173, 29, 14, 11, "#21130c");
  const pendX = 180 + Math.round(Math.sin((atm.s + atm.ms / 1000) * Math.PI) * 4.5);
  drawPxLine(ctx, 180, 30, pendX, 37, "#d97706", 1);
  px(pendX - 2, 36, 4, 4, "#fde047");

  // Wall Sconce Lanterns (Automatically light up at sunset/night/early dawn, rest unlit in daytime!)
  [[95, 22], [265, 22]].forEach(([lx, ly]) => {
    px(lx - 2, ly + 4, 4, 6, "#2c3748");
    px(lx - 4, ly - 3, 8, 8, "#475569");
    if (atm.lanternLit) {
      const fl = (f >> 2) % 3;
      px(lx - 11, ly - 10, 22, 22, fl === 0 ? "rgba(245,158,11,0.12)" : "rgba(253,224,71,0.18)");
      px(lx - 6, ly - 5, 12, 12, "rgba(253,224,71,0.20)");
      px(lx - 3, ly - 2, 6, 6, "#f59e0b");
      px(lx - 2, ly - 2 + (fl === 1 ? -1 : 0), 4, 4, "#fef08a");
      px(lx - 1, ly - 1, 2, 2, "#ffffff");
    } else {
      px(lx - 3, ly - 2, 6, 6, "#64748b");
      px(lx - 2, ly - 1, 4, 4, "#94a3b8");
    }
  });

  // ==================== 2. REAL-TIME HONEY-OAK PLANK FLOOR (y=52..PX_H) ====================
  const plankShades = atm.planks;
  for (let y = 52; y < PX_H; y += 8) {
    const row = Math.floor((y - 52) / 8);
    px(0, y, PX_W, 8, plankShades[row % plankShades.length]);
    px(0, y, PX_W, 1, "rgba(255,220,175,0.08)");
    px(0, y + 7, PX_W, 1, "#52301a");
    const off = (row % 3) * 19;
    for (let x = off; x < PX_W; x += 56) {
      px(x, y, 1, 7, "#59351d");
      px(x + 1, y + 1, 1, 6, "rgba(255,220,175,0.06)");
      px(x + 18, y + 3, 6, 1, "rgba(62,34,18,0.22)");
    }
  }
  px(0, 52, PX_W, 4, "rgba(0,0,0,0.20)");

  // Warm Slanting Sunlight Shafts across balcony floor during dawn/day/sunset!
  if (atm.sunBeam) {
    [[18, 52], [284, 52]].forEach(([bx, by]) => {
      for (let step = 0; step < 34; step += 2) {
        px(bx + Math.floor(step * 0.45), by + step, 54 - Math.floor(step * 0.3), 2, atm.sunBeam);
      }
    });
  }

  // ==================== 3. 2ND FLOOR EXECUTIVE COUNCIL BALCONY (AUTO-EXPANDABLE) ====================
  const lay = dynamicLayout;
  const execSlots = lay.slots.filter((s) => s.tier === "executive");
  const engSlots = lay.slots.filter((s) => s.tier === "engineering");
  const rugH = Math.max(66, lay.balconyBottom - 58);
  const rugX = execSlots.length >= 3 ? 20 : 56;
  const rugW = execSlots.length >= 3 ? 320 : 248;

  // Ornate Crimson & Gold Woven Council Rug
  px(rugX, 58, rugW, rugH, "#5e1723");
  px(rugX + 2, 60, rugW - 4, rugH - 4, "#8c2635");
  px(rugX + 6, 63, rugW - 12, rugH - 10, "#a63344");
  px(rugX + 8, 65, rugW - 16, 2, "#e9c46a");
  px(rugX + 8, 58 + rugH - 9, rugW - 16, 2, "#e9c46a");
  px(rugX + 8, 65, 2, rugH - 14, "#e9c46a");
  px(rugX + rugW - 10, 65, 2, rugH - 14, "#e9c46a");
  for (let ty = 61; ty < 58 + rugH - 3; ty += 4) {
    px(rugX - 3, ty, 3, 2, "#e9c46a");
    px(rugX + rugW, ty, 3, 2, "#e9c46a");
  }

  // Executive Council Center Debate Medallion (when 2 classic seats face each other on Row 0)
  const archLive = execSlots.some((s) => s.role === "architect" && getStationLive(s.station).state === "working") ? "working" : "idle";
  const critLiveState = execSlots.find((s) => s.role === "critic" && getStationLive(s.station).state === "alert")
    ? "alert"
    : (execSlots.some((s) => s.role === "critic" && getStationLive(s.station).state === "working") ? "working" : "idle");
  const debateActive = archLive === "working" || critLiveState === "working" || critLiveState === "alert";
  if (execSlots.length === 2) {
    const mx = 180, my = 84;
    if (debateActive) {
      const isClash = critLiveState === "alert";
      const bridgeCol = isClash ? "rgba(239,68,68,0.45)" : "rgba(253,224,71,0.35)";
      const dashOff = (f >> 1) % 8;
      for (let bx = 136; bx <= 224; bx += 8) px(bx + (dashOff % 4), my, 5, 2, bridgeCol);
      px(mx - 12, my - 11, 24, 22, isClash ? "rgba(239,68,68,0.28)" : "rgba(253,224,71,0.22)");
    }
    px(mx - 9, my - 8, 18, 16, "#5e1723");
    px(mx - 8, my - 7, 16, 14, debateActive ? "#7f1d1d" : "#78202d");
    drawPxLine(ctx, mx - 5, my - 4, mx + 5, my + 4, debateActive ? "#fde047" : "#e9c46a", 2);
    drawPxLine(ctx, mx + 5, my - 4, mx - 5, my + 4, debateActive ? "#fca5a5" : "#e9c46a", 2);
    px(mx - 1, my - 1, 2, 2, "#ffffff");

    // Detailed Sleeping Stardew Orange Tabby Cat on teal cushion (left balcony)
    const catBreath = (f >> 4) % 2;
    px(10, 104, 38, 16, "rgba(0,0,0,0.22)");
    px(12, 102, 34, 16, "#1d5d63");
    px(14, 104, 30, 12, "#2b8087");
    px(16, 105, 26, 10, "#389ca3");
    px(19, 105 + catBreath, 20, 9 - catBreath, "#d97736");
    px(21, 104 + catBreath, 16, 3, "#f29f58");
    px(24, 105 + catBreath, 2, 6 - catBreath, "#a84c18");
    px(29, 105 + catBreath, 2, 6 - catBreath, "#a84c18");
    px(34, 106 + catBreath, 2, 5 - catBreath, "#a84c18");
    px(16, 103, 9, 8, "#e68a45");
    px(16, 101, 2, 2, "#c46224");
    px(23, 101, 2, 2, "#c46224");
    px(17, 102, 1, 1, "#f7b2a1");
    px(18, 107, 2, 1, "#3b261c");
    px(22, 107, 2, 1, "#3b261c");
    px(20, 108, 1, 1, "#f4978e");
    px(17, 111, 3, 2, "#fff5eb");
    const twag = Math.round(Math.sin(f * 0.22) * 1.5);
    px(38, 108, 4, 3, "#c46224");
    px(41, 106 + twag, 3, 3, "#d97736");
    if ((f >> 4) % 3 !== 2) {
      const zy = 96 - ((f >> 2) % 5);
      px(13, zy, 4, 1, "#fef08a");
      px(15, zy + 1, 1, 1, "#fef08a");
      px(14, zy + 2, 1, 1, "#fef08a");
      px(13, zy + 3, 4, 1, "#fef08a");
    }
    drawStardewPlant(ctx, 322, 92, f, 0);
  }

  // Dynamic Balcony Carved Railing + Grand Carpeted Central Stairs
  const rY = lay.railingY;
  px(0, rY, 154, 13, "#472a18");
  px(0, rY, 154, 3, "#a87046");
  px(0, rY + 3, 154, 2, "#7c4e2e");
  px(206, rY, 154, 13, "#472a18");
  px(206, rY, 154, 3, "#a87046");
  px(206, rY + 3, 154, 2, "#7c4e2e");
  for (let rx = 10; rx < 148; rx += 14) {
    px(rx, rY + 5, 4, 8, "#7d5030");
    px(rx + 1, rY + 5, 1, 8, "#a87046");
  }
  for (let rx = 214; rx < 354; rx += 14) {
    px(rx, rY + 5, 4, 8, "#7d5030");
    px(rx + 1, rY + 5, 1, 8, "#a87046");
  }
  px(149, rY - 3, 6, 6, "#e9c46a"); px(150, rY - 2, 3, 2, "#fef08a");
  px(205, rY - 3, 6, 6, "#e9c46a"); px(206, rY - 2, 3, 2, "#fef08a");
  px(154, rY - 2, 52, 28, "#54321c");
  for (let st = 0; st < 5; st++) {
    const sy = rY - 1 + st * 5;
    px(156, sy, 48, 4, "#9e6b43");
    px(156, sy + 4, 48, 1, "#4d2e19");
    px(167, sy, 26, 4, "#9e2b3b");
    px(169, sy, 22, 1, "#e9c46a");
  }
  px(0, rY + 13, 154, 4, "rgba(0,0,0,0.20)");
  px(206, rY + 13, 154, 4, "rgba(0,0,0,0.20)");

  // ==================== 4 & 5. UNIFIED 1ST FLOOR SPLIT-WING ARCHITECTURE (BOTH MODES ALIGNED) ====================
  {
    const qaX = lay.qaWingX || 266;
    const qTop = lay.qaTopY || (lay.railingY + 26);
    const qBot = lay.qaBottomY || (PX_H - 10);

    // --- VIP CLI Obsidian-Gold Carpet (follows Row 2 in cli_first OR Row 3 in api_first, Zero Text) ---
    const vRugY = lay.vipRowY - 38;
    const vRugH = 68;
    px(10, vRugY, qaX - 18, vRugH, "#1c1528");
    px(12, vRugY + 2, qaX - 22, vRugH - 4, "#271f38");
    px(15, vRugY + 4, qaX - 28, 1, "#d4a24c");
    px(15, vRugY + vRugH - 5, qaX - 28, 1, "#d4a24c");
    px(15, vRugY + 4, 1, vRugH - 8, "#d4a24c");
    px(qaX - 14, vRugY + 4, 1, vRugH - 8, "#d4a24c");
    // Tiny golden brass crown jewel inlaid into top center of VIP rug (no text)
    px(126, vRugY - 3, 18, 8, "#1f1526");
    px(127, vRugY - 2, 16, 6, "#30213d");
    px(130, vRugY + 1, 10, 2, "#fde047");
    px(130, vRugY - 1, 2, 2, "#fde047");
    px(134, vRugY - 2, 2, 3, "#fde047");
    px(138, vRugY - 1, 2, 2, "#fde047");

    // --- Dedicated API Coder Solo Row Emerald Rug(s) (follows Row 3 in cli_first OR Row 2 in api_first) ---
    for (let cr = 0; cr < lay.engRows; cr++) {
      const rugY = lay.coderStartY + cr * (lay.coderRowH || 84) + 18;
      const rX = 14;
      const rW = qaX - 26;
      px(rX, rugY, rW, 18, "#174347");
      px(rX + 2, rugY + 2, rW - 4, 14, "#236369");
      px(rX + 5, rugY + 4, rW - 10, 2, "#52b788");
      px(rX + 5, rugY + 12, rW - 10, 2, "#52b788");
      for (let gx = rX + 14; gx < rX + rW - 10; gx += 18) {
        px(gx, rugY + 7, 4, 4, "#a7f3d0");
        px(gx + 1, rugY + 8, 2, 2, "#236369");
      }
    }

    // Cozy Left Mini Bookshelf & Plant flanking single Coder seat in its dedicated row
    if (engSlots.length === 1) {
      const bTop = lay.coderStartY - 28;
      px(14, bTop, 30, 52, "#382113");
      px(16, bTop + 2, 26, 48, "#633c23");
      px(12, bTop - 2, 34, 4, "#8c5834");
      const bookPal = ["#dc2626", "#2563eb", "#eab308", "#16a34a", "#9333ea"];
      for (let sh = 0; sh < 3; sh++) {
        const sy = bTop + 6 + sh * 14;
        px(18, sy, 22, 11, "#29180e");
        for (let b = 0; b < 4; b++) {
          px(19 + b * 5, sy + 2, 4, 9, bookPal[(b + sh * 2) % bookPal.length]);
        }
      }
      drawStardewPlant(ctx, 218, lay.coderStartY - 8, f, 1.8);
    }

    // --- Vertical Oak Partition Rail + Right Side Verification & QA Wing (ALWAYS on right side!) ---
    px(qaX - 3, qTop, 5, qBot - qTop, "#472a18");
    px(qaX - 2, qTop, 2, qBot - qTop, "#8c5834");
    px(qaX - 4, qTop - 2, 7, 4, "#e9c46a");
    px(qaX - 4, qBot - 2, 7, 4, "#e9c46a");

    // Indigo-Teal Vertical Inspection Carpet inside Right QA Wing
    px(qaX + 5, qTop, PX_W - qaX - 11, qBot - qTop, "#14273d");
    px(qaX + 7, qTop + 2, PX_W - qaX - 15, qBot - qTop - 4, "#1b3652");
    px(qaX + 9, qTop + 4, PX_W - qaX - 19, 1, "#38bdf8");
    px(qaX + 9, qBot - 5, PX_W - qaX - 19, 1, "#38bdf8");
    px(qaX + 9, qTop + 4, 1, qBot - qTop - 8, "#52b788");
    px(PX_W - 10, qTop + 4, 1, qBot - qTop - 8, "#38bdf8");

    // Animated horizontal QA ⇄ Coder inspection beams crossing the divider!
    const qaSlots = lay.slots.filter((s) => s.tier === "qa_side");
    const qaActive = qaSlots.some((s) => {
      const st = getStationLive(s.station).state;
      return st === "working" || st === "alert";
    });
    const qaAlert = qaSlots.some((s) => getStationLive(s.station).state === "alert");
    for (const qs of qaSlots) {
      px(qaX - 4, qs.y - 10, 7, 20, "#2b1a10");
      const beamCol = qaAlert
        ? "rgba(239,68,68,0.65)"
        : (qaActive ? "rgba(56,189,248,0.65)" : "rgba(116,198,157,0.34)");
      const shift = qaActive ? ((f >> 1) % 6) : 0;
      for (let bx = qaX - 16; bx <= qaX + 10; bx += 6) {
        px(bx - shift * 0.5, qs.y - 1, 3, 2, beamCol);
      }
      // Left-pointing inspection arrow chevron facing Coder group!
      px(qaX - 18, qs.y - 2, 2, 4, beamCol);
      px(qaX - 20, qs.y - 1, 2, 2, beamCol);
    }
  }

  // Subtle real-time ambient veil over timber floor & furniture (so glowing logos & monitors pop at night!)
  if (atm.ambientTint) {
    px(0, 52, PX_W, PX_H - 52, atm.ambientTint);
  }

  // ==================== 6. DRAW WORKSTATION DESKS + ANIMATED COMPANY LOGOS ====================
  let activeBubble = null;
  for (const slot of lay.slots) {
    const { station, occupied } = resolvePixelSlotBinding(slot);
    const isExec = slot.tier === "executive";
    const isCritic = slot.role === "critic";
    const isVip = slot.tier === "vip_cli";
    const cliSeat = slot.cliSeat || null;
    const rawLive = getStationLive(station);
    // Merge live SSE state with persisted CLI cooldown/disabled state
    let live = rawLive;
    if (isVip && cliSeat) {
      if (rawLive.state === "idle") {
        if (cliSeat.status === "cooldown") {
          live = { state: "cooldown", text: `💤 ${cliSeat.status_label} · 已自动接力` };
        } else if (cliSeat.status === "disabled") {
          live = { state: "disabled", text: "未启用（点击开启）" };
        } else if (cliSeat.status === "not_installed") {
          live = { state: "disabled", text: "未安装 CLI（点击查看）" };
        } else {
          live = { state: "idle", text: `就绪 · 5h ${cliSeat.window_calls}/${cliSeat.window_limit}` };
        }
      }
    }
    const working = live.state === "working";
    const done = live.state === "done";
    const alert = live.state === "alert";
    const cooldown = live.state === "cooldown";
    const disabledSeat = live.state === "disabled";

    // --- SIDE-FACING QA / VERIFICATION DESK (ROTATED 90° FACING LEFT TOWARD CODER GROUP!) ---
    if (slot.facing === "left" && occupied && station) {
      const deskX = Math.round(slot.x - 30);
      const deskY = Math.round(slot.y - 26);
      const deskW = 20;
      const deskH = 52;

      // Floor drop shadow beneath side-facing desk
      px(deskX - 2, deskY + 4, deskW + 4, deskH, "rgba(0,0,0,0.28)");

      // Vertical beveled wooden desk facing LEFT toward Coder group
      const isVer = slot.role === "reviewer_fallback";
      const dOut = isVer ? "#232a3d" : "#243b3e";
      const dTop = isVer ? "#4a5568" : "#5e7a6d";
      const dHi = isVer ? "#94a3b8" : "#86c5a8";
      const dFront = isVer ? "#334155" : "#3a574d";

      // Left front apron & drawers facing LEFT toward the Coder rows!
      px(deskX, deskY, deskW, deskH, dOut);
      px(deskX + 1, deskY + 2, 5, deskH - 4, dFront);     // left-facing front apron
      px(deskX + 1, deskY + 7, 3, 14, dOut);              // upper left-facing drawer
      px(deskX + 2, deskY + 13, 1, 3, "#e9c46a");         // brass pull facing left
      px(deskX + 1, deskY + 31, 3, 14, dOut);             // lower left-facing drawer
      px(deskX + 2, deskY + 37, 1, 3, "#e9c46a");         // brass pull facing left
      // Tabletop surface (right portion of desk)
      px(deskX + 6, deskY + 1, deskW - 7, deskH - 2, dTop);
      px(deskX + 6, deskY + 1, 2, deskH - 2, dHi);        // beveled tabletop highlight

      // Side-profile Pixel Monitor facing the QA Agent on the right (back facing Coder group)
      const monX = deskX + 6;
      const monY = Math.round(slot.y - 11);
      px(monX, monY, 7, 22, "#0f172a");                   // monitor casing
      px(monX + 5, monY + 1, 2, 20, working ? "#064e3b" : (alert ? "#7f1d1d" : "#1e293b")); // glowing screen edge facing agent
      if (working) {
        const sc = (f >> 1) % 4;
        px(monX + 5, monY + 3 + sc * 2, 2, 3, "#34d399");
        px(monX + 5, monY + 11, 2, 4, "#38bdf8");
        px(monX + 7, monY + 2, 4, 18, "rgba(56,189,248,0.18)"); // screen glow cast onto agent
      } else if (alert) {
        px(monX + 5, monY + 4, 2, 14, "#ef4444");
        px(monX + 7, monY + 2, 4, 18, "rgba(239,68,68,0.22)");
      } else if (done) {
        px(monX + 5, monY + 5, 2, 12, "#22c55e");
      } else if ((f >> 3) % 2 === 0) {
        px(monX + 5, monY + 9, 2, 4, "#38bdf8");
      }

      // Vertical mini mechanical keyboard along right edge of desk (directly in front of agent!)
      px(deskX + 14, Math.round(slot.y - 8), 4, 16, "#1e293b");
      px(deskX + 15, Math.round(slot.y - 7), 2, 14, "#334155");
      if (working) {
        px(deskX + 15, Math.round(slot.y - 6) + ((f * 3) % 11), 2, 2, "#fde047");
      }

      // Top corner: Emerald/Cyan QA Inspection Lamp casting light leftward toward Coders
      px(deskX + 8, deskY + 3, 7, 6, isVer ? "#38bdf8" : "#22c55e");
      px(deskX + 9, deskY + 4, 5, 4, isVer ? "#bae6fd" : "#bbf7d0");
      // Bottom corner: Mini ceramic coffee mug + steam
      px(deskX + 9, deskY + deskH - 9, 5, 5, "#f8fafc");
      px(deskX + 10, deskY + deskH - 8, 3, 2, "#6b3e26");
      if ((f >> 2) % 2 === 0) px(deskX + 11, deskY + deskH - 12, 1, 2, "rgba(255,255,255,0.5)");

      // QA Agent Logo Spirit sitting on the RIGHT behind the desk, facing LEFT toward Coders!
      drawBrandLogoSprite(ctx, station.brand, slot.x + 12, slot.y - 1, f, live.state);

      // Crisp Compact Nameplate directly below the side QA station
      const plateW = 66;
      const plateX = Math.round(slot.x - plateW / 2 - 2);
      const plateY = deskY + deskH + 3;
      px(plateX, plateY, plateW, 11, "#102033");
      px(plateX + 1, plateY + 1, plateW - 2, 9, "#1c334d");
      px(plateX + 3, plateY + 3, 4, 4, BRAND_COLORS[station.brand] || "#38bdf8");
      ctx.fillStyle = "#e0f2fe";
      ctx.font = "bold 8.5px 'Microsoft YaHei', 'PingFang SC', sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(slot.label, plateX + plateW / 2 + 3, plateY + 5.8);

      if (working || alert || hoveredSlotId === slot.id) {
        activeBubble = `${station.title} (${station.model_alias}): ${live.text}`;
      }

      if (hoveredSlotId === slot.id) {
        const bx = deskX - 3;
        const by = deskY - 4;
        const bw = 68;
        const bh = deskH + 20;
        px(bx, by, 7, 2, "#fde047"); px(bx, by, 2, 7, "#fde047");
        px(bx + bw - 7, by, 7, 2, "#fde047"); px(bx + bw - 2, by, 2, 7, "#fde047");
        px(bx, by + bh - 2, 7, 2, "#fde047"); px(bx, by + bh - 7, 2, 7, "#fde047");
        px(bx + bw - 7, by + bh - 2, 7, 2, "#fde047"); px(bx + bw - 2, by + bh - 7, 2, 7, "#fde047");
      }
      continue;
    }

    const dw = slot.w;
    const dx = Math.round(slot.x - dw / 2);
    const dy = Math.round(slot.y - 6);

    // Desk floor drop shadow
    px(dx + 2, dy + 22, dw - 4, 4, "rgba(0,0,0,0.32)");

    // Hovering Animated Company Logo Spirit behind/above desk!
    if (occupied && station) {
      if (disabledSeat || cooldown) ctx.globalAlpha = cooldown ? 0.55 : 0.36;
      drawBrandLogoSprite(ctx, station.brand, slot.x, slot.y - 24, f, cooldown ? "idle" : live.state);
      ctx.globalAlpha = 1.0;

      // Golden Pixel Crown floating above every VIP Subscription CLI Seat!
      if (isVip) {
        const crY = Math.round(slot.y - 45 + (working ? Math.sin(f * 0.4) * 1.5 : 0));
        const crCol = disabledSeat ? "#64748b" : (cooldown ? "#f59e0b" : "#fde047");
        const crShade = disabledSeat ? "#475569" : "#b45309";
        px(slot.x - 6, crY + 4, 12, 2, crShade);
        px(slot.x - 6, crY + 2, 12, 2, crCol);
        px(slot.x - 6, crY, 2, 2, crCol);
        px(slot.x - 1, crY - 1, 2, 3, crCol);
        px(slot.x + 4, crY, 2, 2, crCol);
        if (!disabledSeat && !cooldown) {
          px(slot.x - 1, crY + 2, 2, 1, "#ffffff");
        }
      }

      // Floating animated Zzz when a VIP CLI seat is in cooldown protection!
      if (cooldown) {
        const zy = Math.round(slot.y - 44 - ((f >> 2) % 6));
        px(slot.x + 11, zy, 5, 1, "#fca5a5");
        px(slot.x + 14, zy + 1, 1, 1, "#fca5a5");
        px(slot.x + 13, zy + 2, 1, 1, "#fca5a5");
        px(slot.x + 11, zy + 3, 5, 1, "#fca5a5");
        px(slot.x + 17, zy - 5, 4, 1, "#fde68a");
        px(slot.x + 19, zy - 4, 1, 1, "#fde68a");
        px(slot.x + 17, zy - 3, 4, 1, "#fde68a");
      }

      if (working || alert || cooldown || hoveredSlotId === slot.id) {
        activeBubble = `${station.title} (${station.model_alias}): ${live.text}`;
      }
    } else {
      // Empty Extensible AI Bay: Pulsing Holographic Cyan [+] Summoning Core
      const bob = Math.round(Math.sin(f * 0.16) * 2);
      px(slot.x - 16, slot.y - 36 + bob, 32, 24, "rgba(56,189,248,0.16)");
      px(slot.x - 13, slot.y - 33 + bob, 26, 18, "#0c2540");
      px(slot.x - 13, slot.y - 33 + bob, 26, 1, "#38bdf8");
      px(slot.x - 13, slot.y - 16 + bob, 26, 1, "#38bdf8");
      px(slot.x - 2, slot.y - 30 + bob, 4, 12, "#38bdf8");
      px(slot.x - 6, slot.y - 26 + bob, 12, 4, "#38bdf8");
      px(slot.x - 1, slot.y - 25 + bob, 2, 2, "#e0f2fe");
      if (hoveredSlotId === slot.id) {
        activeBubble = "预留扩展 AI 工位 · 点击接入 DeepSeek / Ollama / 自定义 AI";
      }
    }

    // Richly Detailed Beveled Wooden Desk (or Obsidian-Gold VIP CLI Desk)
    const deskOuter = isVip ? "#1c1426" : (isCritic ? "#4d1e24" : (isExec ? "#472716" : "#52321c"));
    const deskTop = isVip ? "#3c2a4d" : (isCritic ? "#853d38" : (isExec ? "#8c5432" : "#945f39"));
    const deskHi = isVip ? "#d4a24c" : (isCritic ? "#ad5950" : (isExec ? "#b5764c" : "#b87c50"));
    const deskFront = isVip ? "#291d36" : (isCritic ? "#5e272b" : (isExec ? "#633920" : "#6e4326"));

    px(dx, dy, dw, 17, deskOuter);
    px(dx + 1, dy + 1, dw - 2, 8, deskTop);       // tabletop surface
    px(dx + 1, dy + 1, dw - 2, 2, deskHi);        // front-top highlight (gold inlay for VIP!)
    px(dx + 2, dy + 9, dw - 4, 7, deskFront);     // desk apron & drawers
    if (isVip && cliSeat) {
      // Live Pixel 5h Window Quota Progress Meter directly inlaid on VIP Desk front apron!
      const meterX = dx + 6;
      const meterW = dw - 12;
      const pct = Math.max(0, Math.min(100, Number(cliSeat.window_pct || 0)));
      const fillW = Math.round((pct / 100) * (meterW - 2));
      px(meterX, dy + 11, meterW, 4, "#0d0914");
      const barCol = cooldown ? "#ef4444" : (disabledSeat ? "#475569" : (pct >= 80 ? "#f59e0b" : "#22c55e"));
      if (cooldown) {
        px(meterX + 1, dy + 12, meterW - 2, 2, "#ef4444");
      } else if (fillW > 0) {
        px(meterX + 1, dy + 12, fillW, 2, barCol);
      }
    } else {
      // Left & Right Drawer outlines + golden brass knobs
      px(dx + 5, dy + 10, 18, 5, deskOuter);
      px(dx + 6, dy + 11, 16, 3, deskTop);
      px(dx + 13, dy + 12, 3, 1, "#e9c46a");
      px(dx + dw - 23, dy + 10, 18, 5, deskOuter);
      px(dx + dw - 22, dy + 11, 16, 3, deskTop);
      px(dx + dw - 15, dy + 12, 3, 1, "#e9c46a");
    }
    // Wooden Desk Legs
    px(dx + 3, dy + 17, 5, 6, "#361e11");
    px(dx + dw - 8, dy + 17, 5, 6, "#361e11");

    if (occupied) {
      // Crisp Pixel Monitor on Desk (centered)
      const mw = 26, mh = 15;
      const mx = slot.x - mw / 2;
      const my = dy - 10;
      px(mx, my, mw, mh, isVip ? "#3b2c4a" : "#1e293b");
      px(mx + 1, my + 1, mw - 2, mh - 2,
        cooldown ? "#2b0d14" : (disabledSeat ? "#0b0f18" : (working ? (isVip ? "#062618" : "#082032") : (alert ? "#2b0d14" : "#0f172a")))
      );
      // Glass highlight pixel
      px(mx + 2, my + 2, 2, 1, "rgba(255,255,255,0.22)");
      if (cooldown) {
        // Amber/Red Cooldown Warning Bars on VIP Terminal
        const fl = (f >> 3) % 2 === 0;
        px(mx + 4, my + 4, 18, 2, fl ? "#ef4444" : "#f59e0b");
        px(mx + 6, my + 8, 14, 2, "#fca5a5");
        px(mx + 9, my + 11, 8, 1, "#fde68a");
      } else if (disabledSeat) {
        px(mx + 8, my + 7, 10, 1, "#334155");
      } else if (working) {
        // Live scrolling multi-color code / CLI terminal lines!
        const sc = (f >> 1) % 5;
        if (isVip) {
          // Bright green CLI prompt `>_` + streaming output
          px(mx + 3, my + 3, 2, 1, "#4ade80"); px(mx + 4, my + 4, 2, 1, "#4ade80"); px(mx + 3, my + 5, 2, 1, "#4ade80");
          px(mx + 7, my + 4, 7 + ((sc * 3) % 9), 1, "#86efac");
          px(mx + 3, my + 7, 10 + (((sc + 1) * 4) % 10), 1, "#fde047");
          px(mx + 3, my + 10, 8 + (((sc + 2) * 3) % 11), 1, "#38bdf8");
        } else {
          px(mx + 3, my + 3, 7 + ((sc * 3) % 9), 1, "#34d399");
          px(mx + 5, my + 5, 6 + (((sc + 1) * 5) % 10), 1, "#60a5fa");
          px(mx + 3, my + 7, 8 + (((sc + 2) * 3) % 11), 1, "#fde047");
          px(mx + 5, my + 9, 5 + ((sc * 4) % 11), 1, "#f472b6");
          px(mx + 3, my + 11, 4 + (((sc + 3) * 3) % 9), 1, "#38bdf8");
        }
      } else if (alert) {
        px(mx + 3, my + 4, 18, 2, "#ef4444");
        px(mx + 5, my + 8, 14, 2, "#fca5a5");
      } else if (done) {
        px(mx + 4, my + 5, 16, 1, "#22c55e");
        px(mx + 4, my + 8, 12, 1, "#86efac");
      } else if (isVip) {
        // Ready VIP CLI Terminal `>_` blinking green cursor!
        px(mx + 3, my + 5, 2, 1, "#22c55e");
        px(mx + 4, my + 6, 2, 1, "#22c55e");
        px(mx + 3, my + 7, 2, 1, "#22c55e");
        if ((f >> 3) % 2 === 0) px(mx + 8, my + 7, 3, 1, "#4ade80");
      } else {
        px(mx + 3, my + 5, 6, 1, "#334155");
        if ((f >> 3) % 2 === 0) px(mx + 10, my + 5, 2, 1, "#60a5fa"); // blinking cursor
      }
      // Monitor stand + mini mechanical keyboard with active blinking keys
      px(slot.x - 3, my + mh, 6, 2, "#334155");
      px(slot.x - 9, dy + 2, 18, 4, "#1e293b");
      px(slot.x - 8, dy + 3, 16, 2, "#334155");
      if (working) {
        px(slot.x - 7 + ((f * 3) % 13), dy + 3, 2, 1, "#fde047");
        px(slot.x - 5 + ((f * 5) % 11), dy + 4, 2, 1, "#38bdf8");
      }

      // Steaming Ceramic Coffee Mug (right corner of desk)
      const mugX = dx + dw - 12;
      px(mugX, dy - 2, 6, 6, isVip ? "#fde68a" : "#f8fafc");
      px(mugX + 1, dy - 1, 4, 2, "#6b3e26"); // coffee inside
      px(mugX + 6, dy, 2, 3, isVip ? "#d4a24c" : "#e2e8f0");     // handle
      if (!disabledSeat) {
        const stPhase = (f >> 2) % 4;
        px(mugX + 2 + (stPhase % 2), dy - 5 - stPhase, 1, 2, "rgba(255,255,255,0.58)");
        px(mugX + 4 - (stPhase % 2), dy - 7 - ((stPhase + 2) % 3), 1, 2, "rgba(255,255,255,0.34)");
      }

      // Left Desk Specialty Prop
      if (isVip) {
        // VIP CLI Status Beacon Lantern on left desk edge
        const bCol = cooldown ? "#ef4444" : (disabledSeat ? "#475569" : (working ? "#4ade80" : "#22c55e"));
        px(dx + 6, dy - 5, 6, 6, "#1e1b2e");
        px(dx + 7, dy - 4, 4, 4, bCol);
        if (!disabledSeat) px(dx + 8, dy - 3, 2, 2, "#ffffff");
      } else if (isCritic) {
        // Red-Team Banker's Lamp + Audit Magnifying Glass
        px(dx + 5, dy - 7, 8, 4, "#dc2626");
        px(dx + 6, dy - 7, 6, 1, "#fca5a5");
        px(dx + 8, dy - 3, 2, 5, "#d97706");
        px(dx + 4, dy + 1, 10, 3, "rgba(252,165,165,0.22)");
      } else if (isExec) {
        // Emerald Banker's Lamp on Architect's Executive Desk
        px(dx + 5, dy - 7, 8, 4, "#16a34a");
        px(dx + 6, dy - 7, 6, 1, "#86efac");
        px(dx + 8, dy - 3, 2, 5, "#d97706");
        px(dx + 4, dy + 1, 10, 3, "rgba(253,224,71,0.22)");
      } else if (slot.role === "librarian") {
        // Stacked Parchment Scrolls
        px(dx + 5, dy - 2, 9, 4, "#fef3c7");
        px(dx + 6, dy - 1, 7, 1, "#d97706");
      } else {
        // Tiny potted succulent or sticky note pad
        px(dx + 6, dy - 1, 6, 4, "#fde047");
        px(dx + 7, dy, 4, 1, "#ca8a04");
      }
    }

    // Crisp Wooden Nameplate for normal desks; pure text-free Golden LED Plaque for VIP CLI seats
    const plateW = Math.min(dw - 2, 76);
    const plateX = Math.round(slot.x - plateW / 2);
    const plateY = dy + 18;
    if (isVip) {
      // Text-free golden-brass status bar with live LED pips & decorative trim
      px(plateX + 8, plateY + 1, plateW - 16, 8, cooldown ? "#7f1d1d" : "#a17428");
      px(plateX + 9, plateY + 2, plateW - 18, 6, cooldown ? "#3b1117" : "#22192e");
      const pipCol = cooldown ? "#ef4444" : (disabledSeat ? "#64748b" : (working ? "#4ade80" : "#22c55e"));
      px(plateX + 12, plateY + 3, 4, 4, pipCol);
      // 5-segment pixel status bar (pure pixel graphics, zero text)
      const pct = Math.max(0, Math.min(100, Number(cliSeat?.window_pct || 0)));
      const segLit = cooldown ? 5 : Math.ceil((pct / 100) * 5);
      for (let seg = 0; seg < 5; seg++) {
        const sx = plateX + 20 + seg * 7;
        const lit = seg < segLit;
        const segCol = cooldown
          ? "#ef4444"
          : (disabledSeat ? "#334155" : (lit ? (pct >= 80 ? "#f59e0b" : "#34d399") : "#3b2c4a"));
        px(sx, plateY + 4, 5, 2, segCol);
      }
    } else {
      px(plateX, plateY, plateW, 12, "#24150d");
      px(plateX + 1, plateY + 1, plateW - 2, 10, isCritic ? "#3b151c" : "#342014");
      const pipCol = occupied && station ? (BRAND_COLORS[station.brand] || "#5b8cff") : "#38bdf8";
      px(plateX + 3, plateY + 4, 4, 4, pipCol);
      ctx.fillStyle = isCritic ? "#fecaca" : "#f5e6ca";
      ctx.font = "bold 9px 'Microsoft YaHei', 'PingFang SC', sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const plateText = slot.id === "ext" && occupied && station ? station.title.slice(0, 5) : slot.label;
      ctx.fillText(plateText, slot.x + 3, plateY + 6.5);
    }

    // Stardew Golden Hover Selection Brackets
    if (hoveredSlotId === slot.id) {
      const bx = dx - 3;
      const by = slot.y - 42;
      const bw = dw + 6;
      const bh = 68;
      px(bx, by, 7, 2, "#fde047"); px(bx, by, 2, 7, "#fde047");
      px(bx + bw - 7, by, 7, 2, "#fde047"); px(bx + bw - 2, by, 2, 7, "#fde047");
      px(bx, by + bh - 2, 7, 2, "#fde047"); px(bx, by + bh - 7, 2, 7, "#fde047");
      px(bx + bw - 7, by + bh - 2, 7, 2, "#fde047"); px(bx + bw - 2, by + bh - 7, 2, 7, "#fde047");
    }
  }

  // ==================== 7. TRAVELING PIXEL SCROLLS & RED-TEAM OBJECTION BOLTS ====================
  for (let i = pixelPackets.length - 1; i >= 0; i--) {
    const pk = pixelPackets[i];
    pk.t += 0.065;
    if (pk.t >= 1) {
      pk.seg += 1;
      pk.t = 0;
    }
    if (pk.seg >= pk.pts.length - 1) {
      // Arrival burst sparks!
      const endPt = pk.pts[pk.pts.length - 1];
      for (let s = 0; s < 6; s++) {
        const ang = (s / 6) * Math.PI * 2;
        pixelSparks.push({
          x: endPt.x,
          y: endPt.y,
          vx: Math.cos(ang) * 1.1,
          vy: Math.sin(ang) * 1.1,
          life: 14,
          color: pk.isObjection ? "#ef4444" : pk.color,
        });
      }
      pixelPackets.splice(i, 1);
      continue;
    }
    const p0 = pk.pts[pk.seg];
    const p1 = pk.pts[pk.seg + 1];
    const x = p0.x + (p1.x - p0.x) * pk.t;
    const y = p0.y + (p1.y - p0.y) * pk.t;
    if (pk.isObjection) {
      // Crimson Red-Team Objection Seal (!)
      px(x - 7, y - 6, 14, 12, "rgba(239,68,68,0.38)");
      px(x - 5, y - 4, 10, 8, "#dc2626");
      px(x - 4, y - 3, 8, 6, "#fef2f2");
      px(x - 1, y - 2, 2, 3, "#dc2626");
      px(x - 1, y + 2, 2, 1, "#dc2626");
    } else {
      // Glowing Parchment Scroll Packet
      px(x - 7, y - 5, 14, 10, "rgba(253,224,71,0.32)");
      px(x - 5, y - 3, 10, 6, "#fff7e2");
      px(x - 6, y - 2, 2, 4, "#d97706");
      px(x + 4, y - 2, 2, 4, "#d97706");
      px(x - 2, y - 1, 4, 2, pk.color);
    }
  }

  // ==================== 8. RISING SPARKS & CLASH PARTICLES ====================
  for (let i = pixelSparks.length - 1; i >= 0; i--) {
    const sp = pixelSparks[i];
    sp.x += sp.vx || 0;
    sp.y += sp.vy ?? -0.6;
    sp.life -= 1;
    if (sp.life <= 0) {
      pixelSparks.splice(i, 1);
      continue;
    }
    px(sp.x, sp.y, 2, 2, sp.color);
  }

  // Yellow "!" over stations whose model is suspended (out of credits) or switched off
  drawModelHealthBadges(ctx, lay, f);
  if (!activeBubble && modelAlertHits.length) {
    activeBubble = "⚠ 有模型因额度不足已暂停使用 · 点击工位上的黄色感叹号管理";
  }

  // Update Stardew Wooden Dialogue HUD Bar + Live System Clock Readout
  const clockEl = document.getElementById("pixelClockReadout");
  if (clockEl) clockEl.textContent = atm.timeText;
  const hudEl = document.getElementById("pixelHudSpeech");
  if (hudEl && activeBubble) {
    hudEl.textContent = "💬 " + activeBubble;
  } else if (hudEl && !demoTimer && (!currentStatus || !currentStatus.running)) {
    hudEl.textContent = "🏡 工作室就绪 · 二楼：方案决策 ⚔ 红队反方";
  }
}

// === Model availability badges (auto-suspended / manually disabled models) ===
var modelAlertHits = []; // var: read by the draw loop, which may start before this line runs
function stationModelAliases(station) {
  return [station.model_alias, ...(station.fallbacks || [])]
    .filter((a, i, all) => a && a !== "unassigned" && all.indexOf(a) === i);
}
function drawModelHealthBadges(ctx, lay, f) {
  modelAlertHits = [];
  const mh = currentStatus?.model_health || {};
  if (!Object.keys(mh).length) return;
  for (const slot of lay.slots) {
    const { station, occupied } = resolvePixelSlotBinding(slot);
    if (!occupied || !station) continue;
    const issues = stationModelAliases(station).filter((a) => mh[a] && !mh[a].usable);
    if (!issues.length) continue;
    const S = 15; // badge size in virtual pixels
    const bx = Math.round(slot.facing === "left" ? slot.x + 10 : slot.x + (slot.w || 40) / 2 - S - 2);
    const by = Math.round(slot.y - 50 - ((f >> 4) % 2)); // gentle 1px bob
    const glow = (f >> 3) % 2 === 0;
    ctx.fillStyle = "rgba(0,0,0,0.5)";
    ctx.fillRect(bx, by + 2, S + 1, S + 1);
    ctx.fillStyle = "#3b2a00";
    ctx.fillRect(bx - 1, by - 1, S + 2, S + 2);
    ctx.fillStyle = glow ? "#fde047" : "#facc15";
    ctx.fillRect(bx, by, S, S);
    ctx.fillStyle = "#3b2a00";
    ctx.fillRect(bx + 6, by + 3, 3, 6);
    ctx.fillRect(bx + 6, by + 11, 3, 2);
    modelAlertHits.push({ x: bx - 4, y: by - 4, w: S + 8, h: S + 8, station });
  }
}
function findModelBadgeAtEvent(e) {
  const canvas = document.getElementById("pixelOfficeCanvas");
  if (!canvas || !modelAlertHits.length) return null;
  const rect = canvas.getBoundingClientRect();
  const vx = ((e.clientX - rect.left) / rect.width) * PX_W;
  const vy = ((e.clientY - rect.top) / rect.height) * PX_H;
  return modelAlertHits.find((h) => vx >= h.x && vx <= h.x + h.w && vy >= h.y && vy <= h.y + h.h) || null;
}
let modelHealthStation = null;
function fmtUntil(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return isNaN(d) ? "" : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}
function renderModelHealthModal() {
  const station = modelHealthStation;
  const body = document.getElementById("mhBody");
  if (!station || !body) return;
  document.getElementById("mhTitle").textContent = `⚠ 模型可用性 · ${station.title || station.role}`;
  const mh = currentStatus?.model_health || {};
  body.innerHTML = stationModelAliases(station).map((alias, idx) => {
    const h = mh[alias];
    const mode = h?.manual || "auto";
    let statusText = "✓ 正常";
    let color = "#22c55e";
    if (mode === "disabled") { statusText = "⛔ 已手动停用"; color = "#ef4444"; }
    else if (h?.suspended && mode === "enabled") { statusText = `✓ 强制使用（仍在额度异常暂停期，至 ${fmtUntil(h.suspended_until)}）`; color = "#facc15"; }
    else if (h?.suspended) { statusText = `⚠ 已自动暂停，至 ${fmtUntil(h.suspended_until)}`; color = "#facc15"; }
    else if (mode === "enabled") { statusText = "✓ 始终使用"; }
    return `
      <div style="border:1px solid var(--border);border-radius:9px;padding:9px 10px;">
        <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;align-items:center;">
          <div><strong class="mono">${escapeHtml(alias)}</strong>
            <span style="font-size:11px;color:var(--muted);"> · ${idx === 0 ? "主模型" : `备用 #${idx}`}</span></div>
          <span style="font-size:12px;color:${color};">${escapeHtml(statusText)}</span>
        </div>
        ${h?.reason ? `<div style="font-size:11px;color:var(--muted);margin-top:4px;white-space:pre-wrap;">${escapeHtml(h.reason.slice(0, 240))}</div>` : ""}
        <div style="display:flex;gap:6px;margin-top:8px;flex-wrap:wrap;align-items:center;">
          <select data-mh-alias="${escapeHtml(alias)}" style="font-size:12px;">
            <option value="auto" ${mode === "auto" ? "selected" : ""}>自动（额度异常时自动暂停）</option>
            <option value="enabled" ${mode === "enabled" ? "selected" : ""}>始终使用</option>
            <option value="disabled" ${mode === "disabled" ? "selected" : ""}>停用</option>
          </select>
          <button type="button" class="mini-btn" data-mh-save="${escapeHtml(alias)}">保存</button>
          ${h?.suspended ? `<button type="button" class="success" data-mh-resume="${escapeHtml(alias)}">已充值，恢复使用</button>` : ""}
        </div>
      </div>`;
  }).join("");
}
function openModelHealthModal(station) {
  modelHealthStation = station;
  renderModelHealthModal();
  document.getElementById("modelHealthModal").classList.add("open");
}
async function setModelUsage(alias, mode, clearSuspension = false) {
  const res = await fetch("/api/models/usage", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alias, mode, clear_suspension: clearSuspension }),
  });
  const data = await res.json();
  if (!res.ok) { alert("保存失败：" + (data.error || res.status)); return; }
  if (currentStatus) currentStatus.model_health = data.model_health || {};
  renderModelHealthModal();
}
document.getElementById("mhCloseBtn")?.addEventListener("click", () => {
  document.getElementById("modelHealthModal").classList.remove("open");
});
document.getElementById("modelHealthModal")?.addEventListener("click", (e) => {
  if (e.target.id === "modelHealthModal") e.currentTarget.classList.remove("open");
  const save = e.target.closest("button[data-mh-save]");
  if (save) {
    const alias = save.dataset.mhSave;
    const sel = [...document.querySelectorAll("select[data-mh-alias]")].find((s) => s.dataset.mhAlias === alias);
    setModelUsage(alias, sel ? sel.value : "auto");
    return;
  }
  const resume = e.target.closest("button[data-mh-resume]");
  if (resume) setModelUsage(resume.dataset.mhResume, "auto", true);
});

function findPixelSlotAtEvent(e) {
  const canvas = document.getElementById("pixelOfficeCanvas");
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  const vx = ((e.clientX - rect.left) / rect.width) * PX_W;
  const vy = ((e.clientY - rect.top) / rect.height) * PX_H;
  for (const slot of (dynamicLayout.slots || [])) {
    if (slot.facing === "left") {
      if (vx >= slot.x - 34 && vx <= slot.x + 34 && vy >= slot.y - 32 && vy <= slot.y + 42) {
        return slot;
      }
    } else if (vx >= slot.x - slot.w / 2 && vx <= slot.x + slot.w / 2 && vy >= slot.y - 42 && vy <= slot.y + 26) {
      return slot;
    }
  }
  return null;
}

function setStudioEditMode(enabled) {
  studioEditMode = Boolean(enabled);
  const btn = document.getElementById("toggleEditModeBtn");
  const banner = document.getElementById("studioEditBanner");
  const wrap = document.getElementById("pixelStageWrap");
  if (btn) {
    btn.classList.toggle("edit-active", studioEditMode);
    btn.textContent = studioEditMode ? "✓ 完成编辑" : "✎ 编辑";
  }
  if (banner) banner.classList.toggle("open", studioEditMode);
  if (wrap) wrap.classList.toggle("editing-outline", studioEditMode);
  renderWorkstationFloor();
}

let execSwapInFlight = false;
async function swapExecutiveRoles(evt = null) {
  if (evt) evt.stopPropagation();
  if (execSwapInFlight) return;
  execSwapInFlight = true;
  const btn = document.getElementById("swapExecRolesBtn");
  if (btn) {
    btn.classList.remove("swapping");
    void btn.offsetWidth;
    btn.classList.add("swapping");
  }
  spawnPixelPacket("architect", "critic", "#fde047", false);
  spawnPixelPacket("critic", "architect", "#60a5fa", false);
  try {
    const resp = await fetch("/api/cockpit/roster/swap", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role_a: "architect", role_b: "critic", persist: true }),
    });
    const data = await resp.json();
    if (resp.ok && data.roster) {
      currentRoster = data.roster;
      renderWorkstationFloor();
      if (inspectedTarget) renderAgentInspector();
      const sw = data.swapped || {};
      const hudEl = document.getElementById("pixelHudSpeech");
      if (hudEl && sw.architect && sw.critic) {
        hudEl.textContent = `⇄ 已互换模型：方案决策 → ${sw.architect} ｜ 红队反方 → ${sw.critic}`;
      }
      const hintEl = document.getElementById("composerHintLine");
      if (hintEl && sw.architect && sw.critic) {
        hintEl.textContent = `⇄ 方案决策 (${sw.architect}) 与 红队反方 (${sw.critic}) 已互换并保存`;
      }
    }
  } catch (err) {
    console.error("Failed to swap architect and critic:", err);
  } finally {
    execSwapInFlight = false;
  }
}
document.getElementById("swapExecRolesBtn")?.addEventListener("click", swapExecutiveRoles);

document.getElementById("toggleEditModeBtn")?.addEventListener("click", () => {
  setStudioEditMode(!studioEditMode);
});
document.getElementById("exitEditModeBtn")?.addEventListener("click", () => {
  setStudioEditMode(false);
});

function handleStationClick(roleKey, stationId = null) {
  if (studioEditMode) {
    openStationModal(roleKey, stationId);
  } else {
    openAgentInspector({ kind: "station", role: roleKey, stationId });
  }
}

function handleCliSeatClick(seatId) {
  if (studioEditMode) {
    openCliSeatModal(seatId);
  } else {
    openAgentInspector({ kind: "vip_cli", role: "coder", stationId: seatId, seatId });
  }
}

function synthesizeAllocationFromState(roleKey) {
  const st = currentStatus?.state;
  if (!st) return "";
  if (roleKey === "architect") {
    const order = st.execution_order || [];
    if (order.length) {
      const lines = [`已将本次任务拆分为 ${order.length} 个执行节点：`];
      order.forEach((nid, idx) => {
        const n = (st.nodes || {})[nid];
        if (!n) return;
        const targets = (n.target_files || []).join(", ") || "无改动";
        const tests = (n.test_files || []).join(", ") || "自动测试";
        const deps = (n.depends_on || []).length ? n.depends_on.join(", ") : "无（可并行）";
        const nodeStatusZh = { pending: "待执行", in_progress: "执行中", completed: "已完成", failed: "失败" }[n.status] || n.status;
        lines.push(
          `${idx + 1}. [${n.id}] ${n.title}（状态：${nodeStatusZh}）\n` +
          `   · 分配核心开发（Coder）：${targets}\n` +
          `   · 分配质量测试（Tester）：${tests}\n` +
          `   · 前置依赖：${deps}`
        );
      });
      return lines.join("\n");
    }
  }
  if (roleKey === "critic" && (st.debate_history || []).length) {
    return st.debate_history.map((d) =>
      `第 ${d.round_num} 轮红队复核：${d.approved ? "✅ 批准放行" : "⛔ 提出 Blocker 反对意见"}\n${d.summary || ""}`
    ).join("\n\n");
  }
  if (roleKey === "coder" || roleKey === "tester") {
    const nodes = Object.values(st.nodes || {});
    if (nodes.length) {
      return nodes.map((n) => {
        const detail = roleKey === "coder" ? (n.last_coder_summary || "待执行") : (n.last_tester_summary || (n.last_failure?.summary || "待验证"));
        const nodeStatusZh = { pending: "待执行", in_progress: "执行中", completed: "已完成", failed: "失败" }[n.status] || n.status;
        return `· [${n.id}] ${n.title}（${nodeStatusZh} · 第 ${n.fix_rounds || 0} 轮）\n  ${detail}`;
      }).join("\n");
    }
  }
  return "";
}

function openAgentInspector(target) {
  inspectedTarget = target;
  renderAgentInspector();
  document.getElementById("agentInspectorModal")?.classList.add("open");
}

function renderAgentInspector() {
  if (!inspectedTarget) return;
  const modal = document.getElementById("agentInspectorModal");
  if (!modal) return;

  let title = "模型工位";
  let modelAlias = "--";
  let brand = "custom";
  let live = { state: "idle", text: "待命" };
  let trace = null;
  let allocationTitle = "🧭 任务拆分与分配简报";
  let allocationText = "";
  let outputText = "";

  if (inspectedTarget.kind === "vip_cli") {
    const seat = (currentCliWorkers?.seats || []).find((s) => s.seat_id === inspectedTarget.seatId);
    title = seat ? `👑 ${seat.title}` : "👑 会员 CLI 专席";
    modelAlias = seat ? `${seat.provider_name} · ${seat.window_calls}/${seat.window_limit} (5h窗口)` : "--";
    brand = seat?.brand || "gpt";
    live = stationStates[inspectedTarget.seatId] || { state: seat?.status === "cooldown" ? "alert" : "idle", text: seat?.status_label || "就绪" };
    trace = agentTraces[inspectedTarget.seatId] || null;
    allocationTitle = "👑 会员 CLI 专席状态与配额";
    allocationText = seat
      ? `当前状态：${seat.status_label}（今日已调用 ${seat.today_calls} 次 · 累计 ${seat.total_calls} 次）\n` +
        `执行路径：${seat.binary_path || "未检测到"}\n` +
        (seat.cooldown_reason ? `冷却原因：${seat.cooldown_reason}` : "运行正常，按当前优先策略自动接单。")
      : "";
    outputText = trace?.output_summary || seat?.last_error || "暂无本次会话的 CLI 执行输出。";
  } else {
    const stations = currentRoster?.stations || [];
    const stObj = (inspectedTarget.stationId ? stations.find((s) => s.station_id === inspectedTarget.stationId) : null)
      || stations.find((s) => s.role === inspectedTarget.role);
    const roleKey = stObj?.role || inspectedTarget.role || "";
    title = stObj?.title || roleKey;
    modelAlias = stObj?.model_alias || "--";
    brand = stObj?.brand || "custom";
    live = getStationLive(stObj || { role: roleKey, station_id: inspectedTarget.stationId });
    trace = agentTraces[stObj?.station_id || ""] || agentTraces[roleKey] || null;

    if (roleKey === "architect") allocationTitle = "🧭 决策拆分与任务分配（通俗简报）";
    else if (roleKey === "critic") allocationTitle = "⚔ 红队审查与异议结论";
    else if (roleKey === "coder") allocationTitle = "💻 负责模块与代码改动摘要";
    else if (roleKey === "tester") allocationTitle = "🧪 测试校验与门禁结果";
    else allocationTitle = "📋 当前职能状态";

    allocationText = trace?.allocation_text || synthesizeAllocationFromState(roleKey);
    if (!allocationText) {
      allocationText = roleKey === "architect"
        ? "尚未下达任务或正在查阅仓库源码，方案定案后将在此用简明方式展示任务拆解与各工位分配。"
        : "当前暂无分配记录，任务流转到此工位时会自动更新。";
    }
    outputText = trace?.output_summary
      || (roleKey === "architect" ? (currentStatus?.state?.plan_summary || "") : "")
      || "暂无最终输出。";
  }

  const stateLabels = { working: "思考 / 执行中", done: "已完成", alert: "异常 / 警告", cooldown: "冷却保护", idle: "待命" };
  const pillClsMap = { working: "running", done: "completed", alert: "failed", cooldown: "warning", idle: "" };
  const stState = trace?.status || live.state || "idle";

  document.getElementById("inspBrandIcon").innerHTML = renderBrandIcon(brand, 26);
  document.getElementById("inspTitle").textContent = title;
  document.getElementById("inspModelAlias").textContent = trace?.model_alias || modelAlias;
  const statusPill = document.getElementById("inspStatusPill");
  statusPill.className = "pill " + (pillClsMap[stState] || "");
  statusPill.textContent = stateLabels[stState] || live.text || "待命";

  const stepBadge = document.getElementById("inspStepBadge");
  if (trace && trace.step) {
    stepBadge.textContent = trace.max_steps ? `Step ${trace.step}/${trace.max_steps}` : `Step ${trace.step}`;
    stepBadge.className = "pill " + (stState === "working" ? "running" : "");
  } else {
    stepBadge.textContent = live.text || "待命";
    stepBadge.className = "pill";
  }

  document.getElementById("inspAllocationTitle").textContent = allocationTitle;
  document.getElementById("inspNodeBadge").textContent = trace?.node_id ? `节点: ${trace.node_id}` : "";
  document.getElementById("inspAllocationBody").innerHTML = formatChatRichText(allocationText);

  document.getElementById("inspActionHint").textContent = trace?.action_summary || "";
  const thinkingText = trace?.reasoning
    || (stState === "working" ? `正在执行：${trace?.action_summary || live.text || "处理中..."}` : "暂无思维链记录（部分轻量模型或尚未运行的工位不返回独立 reasoning 文本）。");
  document.getElementById("inspThinkingBody").textContent = thinkingText;

  document.getElementById("inspUpdatedAt").textContent = trace?.updated_at ? `更新于 ${fmtTime(trace.updated_at).slice(11)}` : "";
  document.getElementById("inspOutputBody").innerHTML = formatChatRichText(outputText);

  const stepsSec = document.getElementById("inspStepsSec");
  const stepsList = document.getElementById("inspStepsList");
  const recentSteps = trace?.recent_steps || [];
  const toolTraces = trace?.tool_traces || [];
  if (recentSteps.length || toolTraces.length) {
    stepsSec.style.display = "block";
    const rows = recentSteps.length
      ? recentSteps.slice(-8).map((s) => `<div class="insp-step-item">Step ${escapeHtml(s.step)} · ${escapeHtml(s.action)}</div>`).join("")
      : toolTraces.slice(-8).map((t) => `<div class="insp-step-item">Step ${escapeHtml(t.step)} · ${escapeHtml(t.tool)} ${t.ok ? "✓" : "✕ " + escapeHtml(t.error || "")}</div>`).join("");
    stepsList.innerHTML = rows;
  } else {
    stepsSec.style.display = "none";
  }
}

function closeAgentInspector() {
  inspectedTarget = null;
  document.getElementById("agentInspectorModal")?.classList.remove("open");
}
document.getElementById("closeInspModalBtn")?.addEventListener("click", closeAgentInspector);
document.getElementById("closeInspModalTopBtn")?.addEventListener("click", closeAgentInspector);
document.getElementById("agentInspectorModal")?.addEventListener("click", (e) => {
  if (e.target.id === "agentInspectorModal") closeAgentInspector();
});

const pxCanvas = document.getElementById("pixelOfficeCanvas");
if (pxCanvas) {
  pxCanvas.addEventListener("mousemove", (e) => {
    const hit = findPixelSlotAtEvent(e);
    hoveredSlotId = hit ? hit.id : null;
  });
  pxCanvas.addEventListener("mouseleave", () => { hoveredSlotId = null; });
  pxCanvas.addEventListener("click", (e) => {
    const badge = findModelBadgeAtEvent(e);
    if (badge) {
      openModelHealthModal(badge.station);
      return;
    }
    const hit = findPixelSlotAtEvent(e);
    if (!hit) return;
    if (hit.tier === "vip_cli" && hit.seat_id) {
      handleCliSeatClick(hit.seat_id);
      return;
    }
    const { station, occupied } = resolvePixelSlotBinding(hit);
    if (occupied && station) handleStationClick(station.role, station.station_id);
    else if (studioEditMode) openAddAiModal();
  });
}

document.getElementById("toggleStageModeBtn").addEventListener("click", () => {
  stageViewMode = stageViewMode === "pixel" ? "card" : "pixel";
  const btn = document.getElementById("toggleStageModeBtn");
  document.getElementById("pixelStageContainer").style.display = stageViewMode === "pixel" ? "block" : "none";
  document.getElementById("aiFloor").style.display = stageViewMode === "card" ? "block" : "none";
  btn.textContent = stageViewMode === "pixel" ? "像素" : "卡片";
});

// === On-Demand Pop-up Stardew Mini-Cubicles (Hidden when idle, spawned when active!) ===
function getAuxiliaryStations() {
  const stations = currentRoster?.stations || [];
  return stations.filter((s) => {
    // reviewer_fallback now sits permanently in the Right Side QA Wing in BOTH routing modes!
    if (s.role === "reviewer_fallback") return false;
    return s.visibility === "cubicle" || !["architect", "critic", "coder", "tester"].includes(s.role);
  });
}

function isCubicleVisible(station) {
  const live = getStationLive(station);
  const activeByState = Boolean(live && live.state && live.state !== "idle");
  return activeByState || manualOpenCubicles.has(station.station_id) || manualOpenCubicles.has(station.role);
}

function toggleAuxCubicle(stationId) {
  if (manualOpenCubicles.has(stationId)) manualOpenCubicles.delete(stationId);
  else manualOpenCubicles.add(stationId);
  renderWorkstationFloor();
}

function drawAuxCubicleCanvas(canvas, station) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(PX_SCALE, 0, 0, PX_SCALE, 0, 0);
  ctx.imageSmoothingEnabled = false;
  const W = 176, H = 104, f = pixelFrame;
  const atm = getRealTimeAtmosphere();
  const px = (x, y, w, h, col) => { ctx.fillStyle = col; ctx.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h)); };
  const live = getStationLive(station);
  const working = live.state === "working";
  const alert = live.state === "alert";
  const done = live.state === "done";

  // Cozy wooden cubicle walls synced with real-time day/night tone
  px(0, 0, W, 28, atm.wallCol);
  px(0, 0, W, 4, atm.beamCol);
  px(0, 24, W, 4, atm.wainscot);
  px(0, 24, W, 1, "#9c6942");
  // Hanging ceiling lamp (bright amber cone at night/sunset, subtle daylight cone in daytime)
  px(87, 4, 2, 6, "#334155");
  px(84, 9, 8, 4, atm.lanternLit ? "#f59e0b" : "#94a3b8");
  px(86, 10, 4, 2, atm.lanternLit ? "#fef08a" : "#e2e8f0");
  if (atm.lanternLit || working) {
    px(64, 13, 48, 26, working ? "rgba(253,224,71,0.14)" : "rgba(253,224,71,0.08)");
  }

  // Real-time honey-oak plank floor
  for (let y = 28; y < H; y += 8) {
    px(0, y, W, 8, atm.planks[((y / 8) | 0) % atm.planks.length]);
    px(0, y + 7, W, 1, "#52301a");
  }
  // Small cubicle rug
  const rugCol = station.brand === "gpt" ? "#1e293b" : (station.role === "librarian" ? "#3b235a" : "#164e63");
  const rugTrim = station.brand === "gpt" ? "#e2e8f0" : (station.role === "librarian" ? "#c084fc" : "#38bdf8");
  px(36, 36, 104, 58, rugCol);
  px(38, 38, 100, 54, "rgba(0,0,0,0.18)");
  px(39, 39, 98, 1, rugTrim);
  px(39, 90, 98, 1, rugTrim);

  // Left Specialty Corner Prop
  if (station.role === "librarian") {
    // Mini 3-shelf Stardew Bookcase
    px(8, 32, 24, 46, "#382113");
    px(10, 34, 20, 42, "#633c23");
    for (let sh = 0; sh < 3; sh++) {
      const sy = 37 + sh * 13;
      px(11, sy, 18, 10, "#29180e");
      ["#dc2626", "#2563eb", "#eab308", "#16a34a"].forEach((c, bi) => px(12 + bi * 4, sy + 2, 3, 8, c));
    }
  } else {
    // Compact Stardew potted plant in cubicle corner
    drawStardewPlant(ctx, 8, 52, f, station.role.length);
  }

  // Right Blueprint / Shield Wall Prop
  px(144, 34, 24, 34, "#3a2214");
  px(146, 36, 20, 30, station.brand === "gpt" ? "#0d1117" : "#0d2744");
  px(149, 40, 14, 2, rugTrim);
  px(149, 46, 10, 2, rugTrim);
  px(149, 52, 12, 2, rugTrim);

  // Hovering Animated Company Logo Spirit
  drawBrandLogoSprite(ctx, station.brand, 88, 52, f, live.state);

  // Compact Beveled Wooden Cubicle Desk
  const dx = 46, dy = 68, dw = 84;
  px(dx, dy, dw, 16, "#4d2e1b");
  px(dx + 1, dy + 1, dw - 2, 7, "#8c5934");
  px(dx + 1, dy + 1, dw - 2, 2, "#b57a4e");
  px(dx + 2, dy + 8, dw - 4, 7, "#633a20");
  px(dx + 4, dy + 16, 4, 6, "#361e11");
  px(dx + dw - 8, dy + 16, 4, 6, "#361e11");

  // Pixel Monitor + Live Code + Coffee Mug
  const mx = 75, my = dy - 9;
  px(mx, my, 26, 14, "#1e293b");
  px(mx + 1, my + 1, 24, 12, working ? "#082032" : "#0f172a");
  if (working) {
    const sc = (f >> 1) % 4;
    px(mx + 3, my + 3, 8 + (sc * 2), 1, "#34d399");
    px(mx + 3, my + 6, 12 - sc, 1, "#60a5fa");
    px(mx + 3, my + 9, 6 + (sc * 3), 1, "#fde047");
  } else if (done) {
    px(mx + 4, my + 6, 16, 1, "#22c55e");
  } else if (alert) {
    px(mx + 4, my + 6, 16, 2, "#ef4444");
  }
  // Coffee mug
  px(dx + dw - 12, dy - 2, 5, 5, "#f8fafc");
  if ((f >> 2) % 2 === 0) px(dx + dw - 10, dy - 5, 1, 2, "rgba(255,255,255,0.5)");
}

function syncAuxCubiclesDom() {
  const auxList = getAuxiliaryStations();
  const tray = document.getElementById("auxCubiclesTray");
  const dockPills = document.getElementById("auxDockPills");
  if (!tray || !dockPills) return;

  const visibleAux = auxList.filter(isCubicleVisible);

  // Update quiet standby dock pills (lets user manually peek/hide any auxiliary cubicle)
  dockPills.innerHTML = auxList.map((st) => {
    const open = isCubicleVisible(st);
    const live = getStationLive(st);
    const dotCol = BRAND_COLORS[st.brand] || "#5b8cff";
    return `<button type="button" class="aux-peek-btn ${open ? "open" : ""}" onclick="toggleAuxCubicle('${escapeHtml(st.station_id)}')" title="${escapeHtml(st.subtitle)}">
      <i class="dot-sq" style="background:${dotCol};margin-right:3px;"></i>${escapeHtml(st.title)}${live.state !== "idle" ? " · 活跃" : ""}
    </button>`;
  }).join("") + `<button type="button" class="aux-peek-btn" style="border-style:dashed;color:var(--cyan);" onclick="openAddAiModal()">＋ 扩展 AI</button>`;

  // Reconcile popped-up cubicle DOM cards keyed by station_id
  const wantedIds = new Set(visibleAux.map((s) => s.station_id));
  Array.from(tray.children).forEach((el) => {
    if (!wantedIds.has(el.dataset.stationId)) el.remove();
  });

  for (const st of visibleAux) {
    const live = getStationLive(st);
    let card = tray.querySelector(`.cubicle-pop[data-station-id="${CSS.escape(st.station_id)}"]`);
    if (!card) {
      card = document.createElement("div");
      card.className = "cubicle-pop";
      card.dataset.stationId = st.station_id;
      card.innerHTML = `
        <div class="cubicle-head">
          <span>🚪 隔间 · ${escapeHtml(st.title)}</span>
          <div style="display:flex;align-items:center;gap:4px;">
            <span class="mono" style="font-size:9px;opacity:0.8;">${escapeHtml(st.model_alias)}</span>
            <button type="button" class="cubicle-close" title="收起小隔间">✕</button>
          </div>
        </div>
        <canvas class="cubicle-canvas" width="528" height="312"></canvas>
        <div class="cubicle-foot"></div>
      `;
      card.querySelector(".cubicle-close").addEventListener("click", () => {
        manualOpenCubicles.delete(st.station_id);
        manualOpenCubicles.delete(st.role);
        if (stationStates[st.station_id]) stationStates[st.station_id] = { state: "idle", text: "待命" };
        if (stationStates[st.role]) stationStates[st.role] = { state: "idle", text: "待命" };
        renderWorkstationFloor();
      });
      card.querySelector(".cubicle-canvas").addEventListener("click", () => handleStationClick(st.role, st.station_id));
      tray.appendChild(card);
    }
    const foot = card.querySelector(".cubicle-foot");
    if (foot) foot.textContent = `💬 ${st.model_alias}: ${live.text}`;
  }
}

function drawAllVisibleAuxCubicles() {
  const tray = document.getElementById("auxCubiclesTray");
  if (!tray || !tray.children.length) return;
  const auxMap = Object.fromEntries(getAuxiliaryStations().map((s) => [s.station_id, s]));
  Array.from(tray.children).forEach((card) => {
    const st = auxMap[card.dataset.stationId];
    const c = card.querySelector("canvas");
    if (st && c) drawAuxCubicleCanvas(c, st);
  });
}

// Crisp 15fps Hi-Bit animation heartbeat for main studio + any popped-up cubicles
setInterval(() => {
  pixelFrame = (pixelFrame + 1) % 100000;
  if (stageViewMode === "pixel") {
    drawPixelOffice();
    drawAllVisibleAuxCubicles();
  }
}, 66);

function renderWorkstationFloor() {
  if (!currentRoster) return;
  computeDynamicStudioLayout();
  const stations = currentRoster.stations || [];
  const coreStations = stations.filter(
    (s) => s.visibility === "core" || ["architect", "critic", "coder", "tester"].includes(s.role)
  );
  const execList = stations
    .filter((s) => s.tier === "executive")
    .sort((a, b) => (a.role === "architect" ? -1 : b.role === "architect" ? 1 : 0));
  const engList = stations.filter((s) => s.tier === "engineering");
  const suppList = stations.filter((s) => s.tier === "support");

  // Legend shows all core seats + 3 VIP Subscription CLI seats cleanly!
  const legendEl = document.getElementById("pixelLegendBar");
  if (legendEl) {
    const coreChips = coreStations.map((st) => {
      const live = getStationLive(st);
      const col = BRAND_COLORS[st.brand] || "#5b8cff";
      const tip = studioEditMode ? `点击切换模型 · ${st.subtitle}` : `点击查看思考状态与输出 · ${st.subtitle}`;
      return `
        <span class="pixel-chip ${escapeHtml(live.state)}" onclick="handleStationClick('${escapeHtml(st.role)}','${escapeHtml(st.station_id)}')" title="${escapeHtml(tip)}">
          <i class="dot-sq" style="background:${col};"></i>
          <span>${escapeHtml(st.title)}</span>
          <span style="opacity:0.7;font-family:var(--mono);">${escapeHtml(st.model_alias)}</span>
        </span>
      `;
    }).join("");
    const vipChips = (currentCliWorkers?.seats || []).map((seat) => {
      const live = stationStates[seat.seat_id];
      const cls = live?.state === "working" ? "working"
        : (live?.state === "cooldown" || seat.status === "cooldown" ? "cooldown"
        : (seat.status === "ready" ? "vip" : "disabled"));
      const dot = cls === "cooldown" ? "#ef4444" : (seat.status === "ready" ? "#22c55e" : "#64748b");
      const tag = cls === "cooldown" ? (seat.status_label || "冷却中") : (seat.status === "ready" ? `${seat.window_calls}/${seat.window_limit}` : seat.status_label);
      const tip = studioEditMode ? `点击配置会员 CLI 专席 · ${seat.provider_name}` : `点击查看会员 CLI 状态与输出 · ${seat.provider_name}`;
      return `
        <span class="pixel-chip ${cls}" onclick="handleCliSeatClick('${escapeHtml(seat.seat_id)}')" title="${escapeHtml(tip)}">
          <i class="dot-sq" style="background:${dot};"></i>
          <span>👑 ${escapeHtml(seat.short_label)}</span>
          <span style="opacity:0.8;font-family:var(--mono);">${escapeHtml(tag)}</span>
        </span>
      `;
    }).join("");
    legendEl.innerHTML = coreChips + vipChips;
  }
  syncAuxCubiclesDom();
  drawPixelOffice();
  drawAllVisibleAuxCubicles();

  // Also render VIP CLI cards in Card Mode
  const tierVipEl = document.getElementById("tierVipCli");
  if (tierVipEl) {
    tierVipEl.innerHTML = (currentCliWorkers?.seats || []).map((seat) => {
      const live = stationStates[seat.seat_id] || {
        state: seat.status === "cooldown" ? "alert" : "idle",
        text: `${seat.status_label} · ${seat.window_calls}/${seat.window_limit}`,
      };
      const color = BRAND_COLORS[seat.brand] || "#f5d07a";
      return `
        <div class="desk-card ${escapeHtml(live.state)}" style="--desk-color:${color};border-color:rgba(233,196,106,0.45);"
             onclick="handleCliSeatClick('${escapeHtml(seat.seat_id)}')"
             title="${studioEditMode ? "点击配置会员 CLI 专席" : "点击查看会员 CLI 状态与输出"}">
          <div class="avatar-ring">${renderBrandIcon(seat.brand, 19)}</div>
          <div class="desk-title">👑 ${escapeHtml(seat.short_label)}</div>
          <div class="desk-model">${escapeHtml(seat.provider_name)}</div>
          <div class="desk-bubble">${escapeHtml(live.text)}</div>
        </div>
      `;
    }).join("");
  }

  function renderDesk(st, isExec = false) {
    const live = getStationLive(st);
    const color = BRAND_COLORS[st.brand] || "#5b8cff";
    const dots = live.state === "working" ? `<span class="typing-dots"><i></i><i></i><i></i></span>` : "";
    const criticCls = st.role === "critic" ? "critic-seat" : "";
    const tip = studioEditMode ? `点击切换该工位模型 · ${st.subtitle}` : `点击查看该工位思考状态与输出 · ${st.subtitle}`;
    return `
      <div class="desk-card ${isExec ? "executive" : ""} ${criticCls} ${escapeHtml(live.state)}"
           style="--desk-color:${color};"
           onclick="handleStationClick('${escapeHtml(st.role)}','${escapeHtml(st.station_id)}')"
           title="${escapeHtml(tip)}">
        <div class="avatar-ring">${renderBrandIcon(st.brand, isExec ? 22 : 19)}</div>
        <div class="desk-title">${escapeHtml(st.title)}</div>
        <div class="desk-model">${escapeHtml(st.model_alias)}</div>
        <div class="desk-bubble">${escapeHtml(live.text)}${dots}</div>
      </div>
    `;
  }

  const tierExecEl = document.getElementById("tierExecutive");
  if (execList.length === 2 && execList[0].role === "architect" && execList[1].role === "critic") {
    tierExecEl.classList.add("has-swap");
    tierExecEl.innerHTML =
      renderDesk(execList[0], true) +
      `<button type="button" class="card-exec-swap-btn" onclick="swapExecutiveRoles(event)" title="一键互换「方案决策」与「红队反方」模型" aria-label="互换方案决策与红队反方模型"><svg width="14" height="12" viewBox="0 0 14 12" shape-rendering="crispEdges" aria-hidden="true"><rect x="1" y="2" width="10" height="1" fill="#fde047"/><rect x="9" y="0" width="1" height="5" fill="#fde047"/><rect x="10" y="1" width="1" height="3" fill="#fde047"/><rect x="11" y="2" width="1" height="1" fill="#fef08a"/><rect x="3" y="9" width="10" height="1" fill="#f5d07a"/><rect x="4" y="7" width="1" height="5" fill="#f5d07a"/><rect x="3" y="8" width="1" height="3" fill="#f5d07a"/><rect x="2" y="9" width="1" height="1" fill="#fff7ed"/></svg></button>` +
      renderDesk(execList[1], true);
  } else {
    tierExecEl.classList.remove("has-swap");
    tierExecEl.innerHTML = execList.map((s) => renderDesk(s, true)).join("");
  }
  document.getElementById("tierEngineering").innerHTML = engList.map((s) => renderDesk(s, false)).join("");

  const extSlotHtml = `
    <div class="desk-card ext-slot" onclick="openAddAiModal()" title="预留扩展接口：点击追加并行工位或接入新 AI 模型">
      <div style="font-size:18px;color:var(--cyan);margin-bottom:3px;">＋</div>
      <div class="desk-title" style="color:var(--cyan);">预留 AI 工位</div>
      <div class="desk-model">追加复数工位 / 新厂商</div>
    </div>
  `;
  document.getElementById("tierSupport").innerHTML =
    suppList.map((s) => renderDesk(s, false)).join("") + extSlotHtml;

  // Animate SVG energy conduits based on active stations
  const anyActive = (role) => stations.some((s) => s.role === role && getStationLive(s).state === "working");
  const execActive = anyActive("critic") || anyActive("architect");
  const coderActive = anyActive("coder");
  const testerActive = anyActive("tester");
  const libActive = anyActive("librarian");
  document.getElementById("condExecLeft").classList.toggle("active", execActive || coderActive);
  document.getElementById("condExecMid").classList.toggle("active", execActive || testerActive);
  document.getElementById("condExecRight").classList.toggle("active", execActive || anyActive("reviewer_fallback"));
  document.getElementById("condSuppLeft").classList.toggle("active", libActive);
  document.getElementById("condSuppMid").classList.toggle("active", coderActive || testerActive);
  document.getElementById("condSuppRight").classList.toggle("active", false);
  document.getElementById("coderTesterLoopBadge").classList.toggle("active", coderActive || testerActive);
}

const seenChatEventIds = new Set();

function stopAllWorkingStations(idleText = "已停止") {
  for (const [key, val] of Object.entries(stationStates)) {
    if (val && val.state === "working") {
      stationStates[key] = { state: "idle", text: idleText };
    }
  }
}

function updateLocalAgentTrace(ev) {
  const et = ev.event_type || "";
  const data = ev.data || {};
  const role = ev.role || "";
  const wid = data.worker_id || (role ? `station_${role}` : "");
  const keys = [wid, role].filter(Boolean);
  for (const k of keys) {
    if (!agentTraces[k]) {
      agentTraces[k] = {
        key: k, role: role || k, model_alias: "", status: "idle",
        step: 0, max_steps: 0, node_id: null, action_summary: "",
        reasoning: "", allocation_text: "", allocation: [],
        output_summary: "", recent_steps: [], tool_traces: [], updated_at: ev.timestamp,
      };
    }
    const entry = agentTraces[k];
    entry.updated_at = ev.timestamp || entry.updated_at;
    if (ev.node_id) entry.node_id = ev.node_id;
    if (data.model_alias) entry.model_alias = data.model_alias;
    if (et === "AGENT_STEP") {
      entry.status = "working";
      if (data.step) entry.step = data.step;
      if (data.max_steps) entry.max_steps = data.max_steps;
      entry.action_summary = data.action_summary || ev.summary || "";
      if (data.reasoning_snippet) entry.reasoning = data.reasoning_snippet;
      if (data.content_preview) {
        const trimmedPreview = String(data.content_preview).trim();
        if (trimmedPreview && !trimmedPreview.startsWith("{") && !trimmedPreview.startsWith("```json")) {
          entry.output_summary = trimmedPreview;
        }
      }
      entry.recent_steps = [...(entry.recent_steps || []), { step: entry.step, action: entry.action_summary }].slice(-12);
    } else if (et === "ARCHITECT_PLAN_CREATED") {
      entry.status = "done";
      entry.action_summary = data.read_only_audit ? "只读分析完成" : "方案规划完成";
      if (data.summary) entry.output_summary = data.summary;
      if (data.allocation_text) entry.allocation_text = data.allocation_text;
      if (data.reasoning_preview) entry.reasoning = data.reasoning_preview;
      if (Array.isArray(data.tool_traces)) entry.tool_traces = data.tool_traces;
    } else if (et === "CRITIC_REVIEW_FINISHED" || et === "DELIVERY_REVIEW_FINISHED") {
      const ok = et === "DELIVERY_REVIEW_FINISHED" ? data.passed === true : data.approved !== false;
      entry.status = ok ? "done" : "alert";
      entry.action_summary = ev.summary || "";
      if (data.summary) entry.output_summary = data.summary;
      if (Array.isArray(data.blocker_details) && data.blocker_details.length) {
        entry.allocation_text = "发现 Blocker 反对意见：\n" + data.blocker_details.map((b) => `- ${b}`).join("\n");
      } else if (et === "DELIVERY_REVIEW_FINISHED") {
        entry.allocation_text = ok
          ? "红队终审通过：代码与测试差异均符合验收标准。"
          : `红队终审未通过，已退回 ${data.repair_role === "coder" ? "核心开发" : "质量测试"} 返工。`;
      } else if (ok) {
        entry.allocation_text = "红队查证完成：未发现 Blocker 级别漏洞，批准放行。";
      }
      if (data.reasoning_preview) entry.reasoning = data.reasoning_preview;
      if (Array.isArray(data.tool_traces)) entry.tool_traces = data.tool_traces;
    } else if (et === "CODER_FINISHED") {
      entry.status = data.status === "completed" ? "done" : "alert";
      entry.action_summary = ev.summary || "";
      if (data.output_summary) entry.output_summary = data.output_summary;
      if (Array.isArray(data.modified_files) && data.modified_files.length) {
        entry.allocation_text = "本次修改文件：" + data.modified_files.join(", ");
      }
      if (data.reasoning_preview) entry.reasoning = data.reasoning_preview;
      if (Array.isArray(data.tool_traces)) entry.tool_traces = data.tool_traces;
    } else if (et === "TESTER_FINISHED") {
      const passedFlag = ("verified_passed" in data) ? (data.verified_passed === true) : Boolean(data.reported_passed);
      entry.status = passedFlag ? "done" : "alert";
      entry.action_summary = ev.summary || "";
      const outSum = data.output_summary || "";
      const failOut = data.failure_output || "";
      entry.output_summary = failOut ? `${outSum}\n\n${failOut}`.trim() : outSum;
      if (data.reasoning_preview) entry.reasoning = data.reasoning_preview;
      if (Array.isArray(data.tool_traces)) entry.tool_traces = data.tool_traces;
    } else if (et === "CLI_WORKER_COOLDOWN" || et === "CLI_PARTIAL_WORK_KEPT") {
      entry.status = "cooldown";
      entry.action_summary = ev.summary || "";
      entry.output_summary = data.reason || ev.summary || "";
    } else if (et === "PIPELINE_ESCALATED" || et === "PIPELINE_ABORTED" || et === "PIPELINE_PAUSED") {
      entry.status = "alert";
      entry.action_summary = ev.summary || "";
    }
  }
  if (inspectedTarget) renderAgentInspector();
}

function applyEventToStations(ev) {
  updateLocalAgentTrace(ev);
  const et = ev.event_type || "";
  const wid = ev.data?.worker_id || null;
  const nodeLabel = ev.node_id ? ` [${ev.node_id}]` : "";
  const evKey = ev.event_id || `${et}:${ev.timestamp || ""}:${(ev.summary || "").slice(0, 40)}`;
  if (et === "AGENT_STEP") {
    const target = wid || ev.role || "";
    if (target) {
      const stepTxt = ev.data?.step ? `Step ${ev.data.step}/${ev.data.max_steps || "?"}` : "思考中";
      stationStates[target] = { state: "working", text: `${stepTxt}${nodeLabel}` };
    }
  } else if (et === "ARCHITECT_STARTED") {
    stationStates.architect = { state: "working", text: "起草 DAG 决策方案" };
  } else if (et === "ARCHITECT_PLAN_CREATED" || et === "DAG_VALIDATED") {
    stationStates.architect = { state: "done", text: "方案已提审" };
    spawnPixelPacket("architect", "critic", "#60a5fa", false);
    if (et === "ARCHITECT_PLAN_CREATED" && !seenChatEventIds.has(evKey)) {
      seenChatEventIds.add(evKey);
      const planText = ev.data?.summary || ev.summary || "";
      if (planText) appendChatBubble("方案决策官 (Architect)", planText, "plan");
    }
  } else if (et === "CRITIC_REVIEW_STARTED" || et === "DELIVERY_REVIEW_STARTED") {
    stationStates.critic = {
      state: "working",
      text: et === "DELIVERY_REVIEW_STARTED" ? `红队交付终审${nodeLabel}` : "红队查证 · 找漏洞",
    };
  } else if (et === "DELIVERY_REVIEW_FINISHED") {
    const ok = ev.data?.passed === true;
    stationStates.critic = {
      state: ok ? "done" : "alert",
      text: ok ? `交付终审通过 ✓${nodeLabel}` : `终审打回返工!${nodeLabel}`,
    };
    const nextTarget = ev.data?.repair_role === "coder" ? "coder" : "tester";
    spawnPixelPacket("critic", ok ? "librarian" : nextTarget, ok ? "#22c55e" : "#ef4444", !ok);
  } else if (et === "CRITIC_REVIEW_FINISHED") {
    const ok = ev.data?.approved !== false;
    const isAudit = Boolean(ev.data?.read_only_audit);
    if (isAudit) {
      stationStates.critic = { state: "done", text: "反方自检完成 ✓" };
      if (!seenChatEventIds.has(evKey)) {
        seenChatEventIds.add(evKey);
        const criticTxt = ev.data?.summary || ev.summary || "";
        if (criticTxt) appendChatBubble("⚔ 红队反方 (Critic) 修改与优化意见", criticTxt, "plan");
      }
    } else if (ok) {
      stationStates.critic = { state: "done", text: "无 Blocker · 放行 ✓" };
      spawnPixelPacket("critic", "coder", "#22c55e", false);
    } else {
      stationStates.critic = { state: "alert", text: "提出 Blocker 反对意见!" };
      spawnPixelPacket("critic", "architect", "#ef4444", true);
    }
  } else if (et === "CODER_STARTED") {
    const isCli = Boolean(ev.data?.cli_mode) || String(wid || "").startsWith("cli_");
    stationStates[wid || "coder"] = {
      state: "working",
      text: isCli ? `👑 会员 CLI 编码中${nodeLabel}` : `编写 src/ 代码${nodeLabel}`,
    };
  } else if (et === "CODER_FINISHED") {
    const isCli = Boolean(ev.data?.cli_mode) || String(wid || "").startsWith("cli_");
    stationStates[wid || "coder"] = {
      state: "done",
      text: isCli ? `👑 CLI 提交变更${nodeLabel}` : `提交 WIP 变更${nodeLabel}`,
    };
    spawnPixelPacket(wid || "coder", "tester", isCli ? "#fde047" : "#f1f5f9", false);
    if (isCli) fetchCliWorkers();
  } else if (et === "CLI_WORKER_COOLDOWN") {
    const reason = ev.data?.failure_kind || "rate_limit";
    stationStates[wid || "cli_codex"] = {
      state: "cooldown",
      text: `💤 触顶冷却 (${reason})`,
    };
    fetchCliWorkers();
  } else if (et === "CLI_PARTIAL_WORK_KEPT") {
    stationStates[wid || "cli_codex"] = {
      state: "cooldown",
      text: `💾 超时，已保留部分改动${nodeLabel}`,
    };
    spawnPixelPacket(wid || "cli_codex", "tester", "#fde047", false);
    fetchCliWorkers();
  } else if (et === "WORKER_FAILOVER") {
    const fromId = ev.data?.from_worker_id || "cli_codex";
    const toId = ev.data?.to_worker_id || "coder";
    spawnPixelPacket(fromId, toId, "#fbbf24", false);
    const hudEl = document.getElementById("pixelHudSpeech");
    if (hudEl) hudEl.textContent = "⚡ " + (ev.summary || `自动接力: ${fromId} → ${toId}`);
  } else if (et === "TESTER_STARTED") {
    stationStates[wid || "tester"] = { state: "working", text: `运行锁定测试${nodeLabel}` };
  } else if (et === "TESTER_FINISHED") {
    const passed = (ev.data && "verified_passed" in ev.data) ? (ev.data.verified_passed === true) : Boolean(ev.data?.reported_passed);
    stationStates[wid || "tester"] = {
      state: passed ? "done" : "alert",
      text: passed ? `测试通过 ✓${nodeLabel}` : `发现失败${nodeLabel}`,
    };
  } else if (et === "INTEGRATION_GATE_PASSED") {
    stationStates[wid || "tester"] = { state: "done", text: `门禁通过 ✓${nodeLabel}` };
    spawnPixelPacket(wid || "tester", "librarian", "#a78bfa", false);
  } else if (et === "INTEGRATION_GATE_FAILED" || et === "AUDIT_VIOLATION" || et === "CIRCUIT_BREAKER_TRIPPED") {
    stationStates[wid || "tester"] = { state: "alert", text: `拦截/触发修复${nodeLabel}` };
    stationStates.critic = { state: "working", text: "介入仲裁诊断" };
    spawnPixelPacket(wid || "tester", "coder", "#ef4444", true);
  } else if (et === "BUDGET_WARNING") {
    stopAllWorkingStations("等待预算确认");
    const hudEl = document.getElementById("pixelHudSpeech");
    if (hudEl) hudEl.textContent = "💰 " + (ev.summary || "即将达到花费上限，任务流已暂停等待确认");
    if (!seenChatEventIds.has(evKey)) {
      seenChatEventIds.add(evKey);
      const stageTxt = ev.data?.stage_summary ? `\n\n**当前任务阶段**\n${ev.data.stage_summary}` : "";
      appendChatBubble(
        "💰 预算预警 · 任务流已暂停",
        `${ev.summary || "即将达到单次任务最大花费上限。"}${stageTxt}\n\n请在弹出的 Windows 提示框或下方确认条中选择追加预算继续，或停止任务。`,
        "error"
      );
    }
  } else if (et === "BUDGET_INCREASED") {
    const newLim = Number(ev.data?.new_budget_usd);
    if (Number.isFinite(newLim) && newLim > 0) {
      syncBudgetInputDisplay(newLim, true);
    }
    const hudEl = document.getElementById("pixelHudSpeech");
    if (hudEl) hudEl.textContent = "✅ " + (ev.summary || "预算已追加，任务流恢复执行");
    if (!seenChatEventIds.has(evKey)) {
      seenChatEventIds.add(evKey);
      appendChatBubble("💰 预算已追加 · 任务继续", ev.summary || "已批准增加预算，任务流继续执行。", "plan");
    }
  } else if (et === "ROLLBACK_EXECUTED") {
    const hudEl = document.getElementById("pixelHudSpeech");
    if (hudEl) hudEl.textContent = "↩ " + (ev.summary || "已原子回滚至安全检查点");
  } else if (et === "LIBRARIAN_DISTILLED") {
    stationStates.librarian = { state: "done", text: "Wiki/RAG 已更新" };
  } else if (et === "PIPELINE_ESCALATED" || et === "PIPELINE_ABORTED" || et === "PIPELINE_PAUSED") {
    const label = et === "PIPELINE_ABORTED" ? "已中止" : (et === "PIPELINE_PAUSED" ? "已暂停" : "异常中断");
    stopAllWorkingStations(label);
    const targetRole = wid || ev.role || null;
    if (targetRole) {
      stationStates[targetRole] = { state: "alert", text: `${label}${nodeLabel}` };
    }
    const hudEl = document.getElementById("pixelHudSpeech");
    if (hudEl) hudEl.textContent = `⚠ ${label}: ${(ev.summary || "").slice(0, 90)}`;
    if (!seenChatEventIds.has(evKey)) {
      seenChatEventIds.add(evKey);
      const title = et === "PIPELINE_ABORTED"
        ? "⏹ 任务已中止 (已原子回滚)"
        : (et === "PIPELINE_PAUSED" ? "⏸ 任务已暂停" : "⚠ 流水线异常中断 · 已触发保护回滚");
      appendChatBubble(title, ev.summary || "请查看右侧事件流，或点击顶部「🔄 重置工作台」重新开始。", "error");
    }
  } else if (et === "PIPELINE_COMPLETED") {
    stopAllWorkingStations("待命");
    stationStates.architect = { state: "done", text: "蓝图交付 ✓" };
    stationStates.critic = { state: "done", text: "红队验收 ✓" };
    (currentRoster?.stations || []).filter((s) => s.role === "coder").forEach((s) => {
      stationStates[s.station_id] = { state: "done", text: "Checkpoint ✓" };
    });
    (currentRoster?.stations || []).filter((s) => s.role === "tester").forEach((s) => {
      stationStates[s.station_id] = { state: "done", text: "回归全绿 ✓" };
    });
    if (!seenChatEventIds.has(evKey)) {
      seenChatEventIds.add(evKey);
      appendChatBubble("✅ 协作任务完成", ev.summary || "全部 DAG 节点已通过确定性门禁并落盘检查点。", "plan");
    }
  }
  renderWorkstationFloor();
}

// 1-Click Live Animation Demo (Automatically showcases parallel execution across plural Coders!)
const DEMO_SCRIPT = [
  {
    states: {
      architect: { state: "working", text: "起草 DAG 决策方案" },
      critic: { state: "idle", text: "待命查证" },
      coder: { state: "idle", text: "待命" },
      tester: { state: "idle", text: "待命" },
      reviewer_fallback: { state: "idle", text: "待命" },
      librarian: { state: "idle", text: "待命" },
    },
    packet: ["architect", "critic", "#60a5fa", false],
  },
  {
    states: {
      architect: { state: "idle", text: "等待红队质询" },
      critic: { state: "alert", text: "提反对意见：发现 Blocker 漏洞！" },
      coder: { state: "idle", text: "等待定案" },
      tester: { state: "idle", text: "等待定案" },
      reviewer_fallback: { state: "idle", text: "待命" },
      librarian: { state: "idle", text: "待命" },
    },
    packet: ["critic", "architect", "#ef4444", true],
  },
  {
    states: {
      architect: { state: "working", text: "吸纳反对意见，修订方案" },
      critic: { state: "working", text: "只读复核源码证据" },
      coder: { state: "idle", text: "准备接单" },
      tester: { state: "idle", text: "准备锁测" },
      reviewer_fallback: { state: "idle", text: "待命" },
      librarian: { state: "idle", text: "待命" },
    },
    packet: ["architect", "critic", "#60a5fa", false],
  },
  {
    states: {
      architect: { state: "done", text: "DAG 终版定案 ✓" },
      critic: { state: "done", text: "无 Blocker · 批准放行 ✓" },
      coder: { state: "idle", text: "API 热备待命" },
      cli_codex: { state: "working", text: "👑 会员 CLI 领单编写 src/" },
      cli_antigravity: { state: "idle", text: "就绪 · 备援待命" },
      tester: { state: "idle", text: "等待 Diff" },
      reviewer_fallback: { state: "idle", text: "待命" },
      librarian: { state: "idle", text: "待命" },
    },
    packet: ["critic", "cli_codex", "#fde047", false],
  },
  {
    states: {
      architect: { state: "done", text: "契约锁定 ✓" },
      critic: { state: "done", text: "监控熔断与接力" },
      coder: { state: "idle", text: "API 兜底就绪" },
      cli_codex: { state: "cooldown", text: "💤 触顶冷却 · Worktree 已回滚" },
      cli_antigravity: { state: "working", text: "⚡ 零卡死接力 · 继续编码" },
      tester: { state: "idle", text: "等待 Diff" },
      reviewer_fallback: { state: "idle", text: "待命" },
      librarian: { state: "idle", text: "待命" },
    },
    packet: ["cli_codex", "cli_antigravity", "#fbbf24", false],
  },
  {
    states: {
      architect: { state: "done", text: "契约锁定 ✓" },
      critic: { state: "done", text: "监控熔断指标" },
      coder: { state: "done", text: "Harness 审计通过" },
      cli_codex: { state: "cooldown", text: "💤 冷却保护中" },
      cli_antigravity: { state: "done", text: "👑 提交 src/ Diff ✓" },
      tester: { state: "working", text: "跑 Pytest & 门禁" },
      reviewer_fallback: { state: "working", text: "弹出小隔间 · GPT 双验" },
      librarian: { state: "idle", text: "待命" },
    },
    packet: ["cli_antigravity", "tester", "#fde047", false],
  },
  {
    states: {
      architect: { state: "done", text: "全部完成 ✓" },
      critic: { state: "done", text: "主干验收 ✓" },
      coder: { state: "done", text: "Checkpoint ✓" },
      cli_antigravity: { state: "done", text: "会员额度已记账 ✓" },
      tester: { state: "done", text: "回归全绿 ✓" },
      reviewer_fallback: { state: "idle", text: "已收起" },
      librarian: { state: "working", text: "弹出小隔间 · 蒸馏 Wiki" },
    },
    packet: ["tester", "librarian", "#a78bfa", false],
  },
];
document.getElementById("demoSimBtn").addEventListener("click", () => {
  const btn = document.getElementById("demoSimBtn");
  if (demoTimer) {
    clearInterval(demoTimer);
    demoTimer = null;
    stationStates = {};
    manualOpenCubicles.clear();
    btn.classList.remove("active");
    btn.textContent = "▶ 演示";
    renderWorkstationFloor();
    return;
  }
  btn.classList.add("active");
  btn.textContent = "⏹ 停止";
  demoStepIdx = 0;
  const tick = () => {
    const frameSpec = DEMO_SCRIPT[demoStepIdx];
    stationStates = JSON.parse(JSON.stringify(frameSpec.states));
    if (frameSpec.parallelCoders) {
      const coderSlots = (dynamicLayout.slots || []).filter((s) => s.role === "coder");
      coderSlots.forEach((cs, idx) => {
        stationStates[cs.station_id] = { state: "working", text: `Worktree #${idx + 1} 编码中` };
        spawnPixelPacket("critic", cs.station_id, "#22c55e", false);
      });
    } else if (frameSpec.packet) {
      spawnPixelPacket(...frameSpec.packet);
    }
    renderWorkstationFloor();
    demoStepIdx = (demoStepIdx + 1) % DEMO_SCRIPT.length;
  };
  tick();
  demoTimer = setInterval(tick, 2400);
});

async function fetchRoster() {
  const resp = await fetch("/api/cockpit/roster", { cache: "no-store" });
  if (resp.ok) {
    currentRoster = await resp.json();
    if (currentRoster.cli_workers) {
      currentCliWorkers = currentRoster.cli_workers;
      renderCliWorkersWidgets(currentCliWorkers);
    }
    renderWorkstationFloor();
  }
}

async function fetchCliWorkers() {
  const resp = await fetch("/api/cli_workers/status", { cache: "no-store" });
  if (resp.ok) {
    currentCliWorkers = await resp.json();
    renderCliWorkersWidgets(currentCliWorkers);
    renderWorkstationFloor();
  }
}

function renderCliWorkersWidgets(cliSnap) {
  if (!cliSnap || !cliSnap.seats) return;
  if (cliSnap.routing_mode) syncRoutingModeUi(cliSnap.routing_mode);
  const seats = cliSnap.seats;

  // 1. Compact strip inside Bottom-Left Billing Wheel Card (Official Quota + Local Fallback)
  const stripEl = document.getElementById("wheelVipStrip");
  if (stripEl) {
    const modeTitle = hudQuotaDisplay === "remaining" ? "👑 会员官方剩余配额" : "👑 会员官方配额 (5h/7d)";
    const header = `<div class="wheel-vip-title"><span>${modeTitle}</span><span>${cliSnap.active_ready_count}/3 就绪</span></div>`;
    const rows = seats.map((s) => {
      const isCd = s.status === "cooldown";
      const isOff = s.status === "disabled" || s.status === "not_installed";
      const hasOff = s.official_used_pct != null && Array.isArray(s.official_windows) && s.official_windows.length > 0;
      const usedPct = hasOff ? Number(s.official_used_pct) : Number(s.window_pct || 0);
      const fillPct = isCd ? 100 : (hasOff ? quotaBarShare(usedPct) : Math.max(0, Math.min(100, usedPct)));
      const barCls = isCd || usedPct >= 90 ? "cooldown" : (isOff ? "off" : (usedPct >= 70 ? "warn" : ""));
      const dotCol = isCd || usedPct >= 90 ? "#ef4444" : (isOff ? "#64748b" : (usedPct >= 70 ? "#f59e0b" : "#22c55e"));
      let valText = s.status_label;
      if (!isCd && !isOff) {
        valText = hasOff ? fmtQuotaPctText(usedPct) : `${s.window_calls}/${s.window_limit}`;
      } else if (isOff && hasOff) {
        valText = fmtQuotaPctText(usedPct);
      }
      return `
        <div class="wheel-vip-row" onclick="event.stopPropagation(); openCliSeatModal('${escapeHtml(s.seat_id)}')" title="点击配置 ${escapeHtml(s.title)}">
          <span class="wheel-vip-name"><i class="dot-sq" style="background:${dotCol};flex-shrink:0;"></i>${escapeHtml(s.short_label)}</span>
          <div class="wheel-vip-bar"><div class="wheel-vip-fill ${barCls}" style="width:${fillPct.toFixed(1)}%"></div></div>
          <span class="wheel-vip-val ${isCd || s.official_exhausted ? "cooldown" : ""}">${escapeHtml(valText)}</span>
        </div>
      `;
    }).join("");
    stripEl.innerHTML = header + rows;
  }

  // 2. Detailed VIP CLI Cards inside Billing Center Page (Official Multi-Window + Burn Rate)
  const gridEl = document.getElementById("vipCliBillingGrid");
  if (gridEl) {
    const hintEl = document.getElementById("vipBillingSummaryHint");
    if (hintEl) {
      hintEl.textContent = `已安装 ${cliSnap.installed_count}/3 · 就绪 ${cliSnap.active_ready_count} · 冷却 ${cliSnap.cooldown_count} · 官方配额 ≥98% 自动预熔断切备用`;
    }
    gridEl.innerHTML = seats.map((s) => {
      const isCd = s.status === "cooldown";
      const isOff = s.status === "disabled" || s.status === "not_installed";
      const offWins = Array.isArray(s.official_windows) ? s.official_windows : [];
      const pillCls = isCd || s.official_exhausted ? "critical" : (s.status === "ready" ? "healthy" : "warning");
      const planBadge = s.official_plan ? `<span class="hud-plan-tag" style="margin-left:5px;">${escapeHtml(s.official_plan)}</span>` : "";

      let quotaBody = "";
      if (offWins.length > 0) {
        quotaBody = offWins.map((w) => {
          const wShare = quotaBarShare(w.used_pct);
          const wCls = w.status === "critical" ? "critical" : (w.status === "warning" ? "warning" : "healthy");
          const rst = w.reset_elapsed ? "已重置 · 等待新读数" : fmtCountdownTo(w.reset_at);
          const burnNote = (w.burn_rate_pct_per_hour != null && w.burn_rate_pct_per_hour > 0)
            ? ` · 🔥 ${Number(w.burn_rate_pct_per_hour).toFixed(1)}%/h`
            : "";
          return `
            <div style="margin-bottom:7px;">
              <div class="vip-cli-meta">
                <span>${escapeHtml(w.short_label || w.name)} <small style="opacity:0.8;">${escapeHtml(rst + burnNote)}</small></span>
                <strong class="mono" style="color:var(--text);">${w.reset_elapsed ? "--" : escapeHtml(fmtQuotaPctText(w.used_pct))}</strong>
              </div>
              <div class="bar-track" style="margin-top:3px;"><div class="bar-fill ${wCls}" style="width:${wShare.toFixed(1)}%"></div></div>
            </div>
          `;
        }).join("");
      } else {
        const barCls = isCd ? "critical" : (s.window_pct >= 80 ? "warning" : "healthy");
        const pct = isCd ? 100 : Math.max(0, Math.min(100, Number(s.window_pct || 0)));
        quotaBody = `
          <div class="vip-cli-meta">
            <span>SWE 本地 ${s.window_hours}h 窗口</span>
            <strong class="mono" style="color:var(--text);">${s.window_calls} / ${s.window_limit} (${s.window_pct}%)</strong>
          </div>
          <div class="bar-track" style="margin-top:5px;"><div class="bar-fill ${barCls}" style="width:${pct}%"></div></div>
        `;
      }
      const subNotice = s.official_notice
        ? `<div style="margin-top:4px;font-size:10px;color:var(--muted);">${escapeHtml(s.official_notice)}</div>`
        : "";

      return `
        <div class="vip-cli-card ${isCd ? "cooldown" : (isOff ? "disabled" : "")}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <div style="display:flex;align-items:center;gap:7px;">
              ${renderBrandIcon(s.brand, 18)}
              <div>
                <div style="font-size:13px;font-weight:700;display:flex;align-items:center;">👑 ${escapeHtml(s.title)}${planBadge}</div>
                <div style="font-size:10px;color:var(--muted);">${escapeHtml(s.official_account || s.provider_name)} · ${s.installed ? "已安装" : "未安装"}</div>
              </div>
            </div>
            <span class="pill ${pillCls}">${escapeHtml(s.official_exhausted ? "配额已满" : s.status_label)}</span>
          </div>
          <div class="balance-box" style="padding:8px 10px;">
            ${quotaBody}
            <div class="vip-cli-meta" style="margin-top:5px;">
              <span>SWE 今日 ${s.today_calls} 次</span>
              <span class="mono">SWE Tokens ${fmtCompact(s.window_total_tokens)}</span>
            </div>
            ${subNotice}
            ${isCd && s.cooldown_reason ? `<div style="margin-top:5px;font-size:10px;color:#fca5a5;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(s.cooldown_reason)}">⚠ ${escapeHtml(s.cooldown_reason)}</div>` : ""}
          </div>
          <div class="vip-cli-actions">
            <button type="button" style="flex:1;justify-content:center;padding:5px 8px;" onclick="quickToggleCliSeat('${escapeHtml(s.seat_id)}', ${!s.enabled})">${s.enabled ? "⏸ 停用" : "▶ 启用"}</button>
            ${s.seat_id === "cli_antigravity" && s.installed ? `<button type="button" style="padding:5px 8px;" onclick="triggerHudRefresh(true)">⚡ 查 /usage</button>` : ""}
            ${isCd ? `<button type="button" class="warn" style="padding:5px 8px;" onclick="quickClearCliCooldown('${escapeHtml(s.seat_id)}')">解除冷却</button>` : ""}
            <button type="button" class="primary" style="padding:5px 9px;" onclick="openCliSeatModal('${escapeHtml(s.seat_id)}')">⚙ 配置</button>
          </div>
        </div>
      `;
    }).join("");
  }
}

async function configureCliSeatApi(payload) {
  const resp = await fetch("/api/cli_workers/configure", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || "更新 VIP CLI 配置失败");
  if (data.roster) currentRoster = data.roster;
  if (data.cli_workers) {
    currentCliWorkers = data.cli_workers;
    renderCliWorkersWidgets(currentCliWorkers);
  }
  renderWorkstationFloor();
  return data;
}

async function quickToggleCliSeat(seatId, enabled) {
  try {
    await configureCliSeatApi({ seat_id: seatId, enabled });
  } catch (e) {
    console.error(e);
  }
}

async function quickClearCliCooldown(seatId) {
  try {
    await configureCliSeatApi({ seat_id: seatId, clear_cooldown: true });
    delete stationStates[seatId];
    renderWorkstationFloor();
  } catch (e) {
    console.error(e);
  }
}

function openCliSeatModal(seatId) {
  const seat = (currentCliWorkers?.seats || []).find((s) => s.seat_id === seatId);
  if (!seat) return;
  editingCliSeatId = seatId;
  document.getElementById("cliModalSeatId").value = seat.seat_id;
  document.getElementById("cliModalTitle").textContent = `👑 ${seat.title} · ${seat.provider_name}`;
  const pill = document.getElementById("cliModalStatusPill");
  pill.textContent = seat.status_label;
  pill.className = "pill " + (seat.status === "cooldown" ? "critical" : (seat.status === "ready" ? "healthy" : "warning"));
  document.getElementById("cliModalError").textContent = "";
  document.getElementById("cliModalWindowCount").textContent = `${seat.window_calls} / ${seat.window_limit} (${seat.window_pct}%)`;
  const bar = document.getElementById("cliModalWindowBar");
  bar.style.width = `${Math.max(0, Math.min(100, seat.status === "cooldown" ? 100 : seat.window_pct))}%`;
  bar.className = "bar-fill " + (seat.status === "cooldown" ? "critical" : (seat.window_pct >= 80 ? "warning" : "healthy"));
  document.getElementById("cliModalTodayText").textContent = `今日调用 ${seat.today_calls} 次 · 累计 ${seat.total_calls} 次`;
  document.getElementById("cliModalTokensText").textContent = `5h 解析 Tokens: ${fmtCompact(seat.window_total_tokens)}`;
  const cdNote = document.getElementById("cliModalCooldownNote");
  if (seat.status === "cooldown") {
    cdNote.style.display = "block";
    cdNote.textContent = `💤 冷却保护中（${seat.status_label}）：${seat.cooldown_reason || "达到用量上限"}`;
  } else if (seat.last_error) {
    cdNote.style.display = "block";
    cdNote.textContent = `最近异常：${seat.last_error}`;
  } else {
    cdNote.style.display = "none";
  }
  document.getElementById("cliModalBinPath").textContent = seat.binary_path || "未检测到二进制文件";
  document.getElementById("cliModalLoginCmd").textContent = seat.login_command;
  document.getElementById("cliModalInstallCmd").textContent = seat.install_command;
  document.getElementById("cliModalEnabled").checked = Boolean(seat.enabled);
  document.getElementById("cliModalLimit").value = seat.window_limit;
  document.getElementById("cliModalHours").value = seat.window_hours;
  document.getElementById("cliModalBinOverride").value = seat.binary_override || "";
  document.getElementById("cliModalClearCooldownBtn").style.display = seat.status === "cooldown" ? "inline-flex" : "none";
  document.getElementById("cliSeatModal").classList.add("open");
}

document.getElementById("cancelCliModalBtn").addEventListener("click", () => {
  document.getElementById("cliSeatModal").classList.remove("open");
});
document.getElementById("cliModalClearCooldownBtn").addEventListener("click", async () => {
  if (!editingCliSeatId) return;
  try {
    await configureCliSeatApi({ seat_id: editingCliSeatId, clear_cooldown: true });
    delete stationStates[editingCliSeatId];
    document.getElementById("cliSeatModal").classList.remove("open");
  } catch (err) {
    document.getElementById("cliModalError").textContent = err.message;
  }
});
document.getElementById("cliModalResetUsageBtn").addEventListener("click", async () => {
  if (!editingCliSeatId) return;
  try {
    await configureCliSeatApi({ seat_id: editingCliSeatId, reset_usage: true, clear_cooldown: true });
    delete stationStates[editingCliSeatId];
    document.getElementById("cliSeatModal").classList.remove("open");
  } catch (err) {
    document.getElementById("cliModalError").textContent = err.message;
  }
});
document.getElementById("cliSeatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  document.getElementById("cliModalError").textContent = "";
  try {
    await configureCliSeatApi({
      seat_id: document.getElementById("cliModalSeatId").value,
      enabled: document.getElementById("cliModalEnabled").checked,
      window_limit: parseInt(document.getElementById("cliModalLimit").value, 10),
      window_hours: parseFloat(document.getElementById("cliModalHours").value),
      binary_override: document.getElementById("cliModalBinOverride").value.trim(),
    });
    document.getElementById("cliSeatModal").classList.remove("open");
  } catch (err) {
    document.getElementById("cliModalError").textContent = err.message;
  }
});
