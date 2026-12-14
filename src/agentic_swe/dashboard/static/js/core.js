// Cockpit front end: Shared helpers: auth token on fetch, brand icons, view navigation.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// Automatically attach per-session local X-Cockpit-Token on mutating requests (CSRF/Auth guard)
(() => {
  const meta = document.querySelector('meta[name="cockpit-token"]');
  const token = meta ? meta.getAttribute("content") : "";
  if (!token || typeof window.fetch !== "function") return;
  const origFetch = window.fetch.bind(window);
  window.fetch = (input, init = {}) => {
    const method = String((init && init.method) || "GET").toUpperCase();
    if (method !== "GET" && method !== "HEAD") {
      const headers = new Headers((init && init.headers) || {});
      if (!headers.has("X-Cockpit-Token")) headers.set("X-Cockpit-Token", token);
      return origFetch(input, { ...init, headers });
    }
    return origFetch(input, init);
  };
})();

let currentBilling = null;
let currentRoster = null;
let currentCliWorkers = null;
let currentGlobalSettings = null;
let currentStatus = null;
let externalRepairChoice = "";
let routingMode = "cli_first"; // "cli_first" | "api_first"
let activeWorkspace = "";
let stationStates = {}; // role/station_id/seat_id -> { state: idle|working|done|alert|cooldown, text: string }
let agentTraces = {}; // role/station_id/seat_id -> live thinking, allocation, output & step history
let studioEditMode = false;
let inspectedTarget = null; // { kind: 'station'|'vip_cli', role, stationId, seatId }
let demoTimer = null;
let demoStepIdx = 0;
let editingRole = null;
let editingStationId = null;
let editingCliSeatId = null;

const BRAND_COLORS = {
  claude: "#e07a5f",
  gpt: "#f1f5f9",
  gemini: "#60a5fa",
  deepseek: "#38bdf8",
  local: "#a78bfa",
  custom: "#f472b6",
};

const STATUS_LABELS = {
  healthy: "余额充足", warning: "余额偏低", critical: "余额预警",
  uncalibrated: "未校准", free: "本地免费",
};

const PIPELINE_STATUS_LABELS = {
  idle: "空闲",
  planning: "方案规划中",
  running: "运行中",
  replanning: "重新规划中",
  waiting_for_approval: "待人工审批",
  paused: "已暂停",
  completed: "已完成",
  escalated: "异常中断",
  aborted: "已中止",
  pending: "等待执行",
  in_progress: "执行中",
  failed: "失败",
};
function fmtPipelineStatus(st) {
  return PIPELINE_STATUS_LABELS[st] || st || "空闲";
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

// Safe Markdown-lite rich text formatter with clean line breaks (strictly HTML-escaped first!)
function formatChatRichText(raw) {
  const normalized = String(raw ?? "").replace(/\r\n/g, "\n");
  const segments = normalized.split(/(```[\s\S]*?```)/g);
  return segments.map((seg) => {
    if (seg.startsWith("```") && seg.endsWith("```") && seg.length >= 6) {
      const inner = seg.slice(3, -3).replace(/^[A-Za-z0-9_+-]*\n/, "");
      return `<pre class="md-pre">${escapeHtml(inner)}</pre>`;
    }
    const lines = seg.split("\n");
    return lines.map((line) => {
      const trimmed = line.trim();
      const renderInline = (txt) => escapeHtml(txt)
        .replace(/`([^`\n]+)`/g, '<code class="md-code">$1</code>')
        .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      if (/^#{1,4}\s+/.test(trimmed)) {
        return `<span class="md-h">${renderInline(trimmed.replace(/^#{1,4}\s+/, ""))}</span>`;
      }
      if (/^【[^】]+】/.test(trimmed) || /^[一二三四五六七八九十]+、/.test(trimmed)) {
        return `<span class="md-h">${renderInline(trimmed)}</span>`;
      }
      if (/^([-*•]|\d+[.)、])\s+/.test(trimmed)) {
        return `<span class="md-li">${renderInline(trimmed)}</span>`;
      }
      return renderInline(line);
    }).join("\n");
  }).join("");
}
function safeHttpUrl(u) {
  if (!u) return null;
  const t = String(u).trim();
  return /^https?:\/\//i.test(t) ? t : null;
}
function fmtUsd(v, d = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  const n = Number(v);
  if (n >= 10) return "$" + n.toFixed(2);
  if (n >= 1) return "$" + n.toFixed(3);
  return "$" + n.toFixed(d);
}
function fmtCompact(n) {
  const v = Number(n || 0);
  if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return String(v);
}
function fmtTime(iso) { return iso ? String(iso).replace("T", " ").slice(0, 19) : "--"; }
function folderBasename(p) {
  if (!p) return "选择项目文件夹...";
  const parts = String(p).replace(/\\/g, "/").split("/").filter(Boolean);
  return parts[parts.length - 1] || p;
}

// Official OpenAI 6-petal interlocking blossom SVG path (24x24 viewBox)
const OPENAI_BLOSSOM_PATH = "M22.2819 9.8211a5.9847 5.9847 0 0 0-.5157-4.9108 6.0462 6.0462 0 0 0-6.5098-2.9A6.0651 6.0651 0 0 0 4.9807 4.1818a5.9847 5.9847 0 0 0-3.9977 2.9 6.0462 6.0462 0 0 0 .7427 7.0966 5.98 5.98 0 0 0 .511 4.9107 6.051 6.051 0 0 0 6.5146 2.9001A5.9847 5.9847 0 0 0 13.2599 24a6.0557 6.0557 0 0 0 5.7718-4.2058 5.9894 5.9894 0 0 0 3.9977-2.9001 6.0557 6.0557 0 0 0-.7475-7.0729zm-9.022 12.6081a4.4755 4.4755 0 0 1-2.8764-1.0408l.1419-.0804 4.7783-2.7582a.7948.7948 0 0 0 .3927-.6813v-6.7369l2.02 1.1686a.071.071 0 0 1 .038.052v5.5826a4.504 4.504 0 0 1-4.4945 4.4944zm-9.6607-4.1254a4.4708 4.4708 0 0 1-.5346-3.0137l.142.0852 4.783 2.7582a.7712.7712 0 0 0 .7806 0l5.8428-3.3685v2.3324a.0804.0804 0 0 1-.0332.0615L9.74 19.9502a4.4992 4.4992 0 0 1-6.1408-1.6464zM2.3408 7.8956a4.485 4.485 0 0 1 2.3655-1.9728V11.6a.7664.7664 0 0 0 .3879.6765l5.8144 3.3543-2.0201 1.1685a.0757.0757 0 0 1-.071 0l-4.8303-2.7865A4.504 4.504 0 0 1 2.3408 7.872zm16.5963 3.8558L13.1038 8.364 15.1192 7.2a.0757.0757 0 0 1 .071 0l4.8303 2.7913a4.4944 4.4944 0 0 1-.6765 8.1042v-5.6772a.79.79 0 0 0-.407-.667zm2.0107-3.0231l-.142-.0852-4.7735-2.7818a.7759.7759 0 0 0-.7854 0L9.409 9.2297V6.8974a.0662.0662 0 0 1 .0284-.0615l4.8303-2.7866a4.4992 4.4992 0 0 1 6.6802 4.66zM8.3065 12.863l-2.02-1.1638a.0804.0804 0 0 1-.038-.0567V6.0742a4.4992 4.4992 0 0 1 7.3757-3.4537l-.142.0805L8.704 5.459a.7948.7948 0 0 0-.3927.6813zm1.0976-2.3654l2.602-1.4998 2.6069 1.4998v2.9994l-2.5974 1.4997-2.6067-1.4997Z";
const OPENAI_BLOSSOM_PATH2D = typeof Path2D !== "undefined" ? new Path2D(OPENAI_BLOSSOM_PATH) : null;

// === Bespoke Crisp SVG Model Brand Icons (Claude / GPT / Gemini / Custom) ===
function renderBrandIcon(brand, size = 22) {
  if (brand === "claude") {
    // Anthropic Claude terracotta sunburst spark
    return `<svg class="ai-icon-svg spin-slow" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none">
      <g stroke="#e07a5f" stroke-width="2.1" stroke-linecap="round">
        <line x1="12" y1="2.5" x2="12" y2="21.5"/>
        <line x1="2.5" y1="12" x2="21.5" y2="12"/>
        <line x1="5.2" y1="5.2" x2="18.8" y2="18.8"/>
        <line x1="18.8" y1="5.2" x2="5.2" y2="18.8"/>
      </g>
      <circle cx="12" cy="12" r="3" fill="#0b101b" stroke="#f3a68e" stroke-width="1.5"/>
    </svg>`;
  }
  if (brand === "gpt") {
    // OpenAI GPT — Static High-Precision Official Monochrome Blossom Emblem
    return `<svg class="ai-icon-svg" width="${size}" height="${size}" viewBox="0 0 32 32" fill="none">
      <circle cx="16" cy="16" r="15" fill="#090b10" stroke="#475569" stroke-width="1.2"/>
      <g transform="translate(5.5 5.5) scale(0.875)">
        <path d="${OPENAI_BLOSSOM_PATH}" fill="#ffffff"/>
      </g>
    </svg>`;
  }
  if (brand === "gemini") {
    // Google Gemini 4-point star sparkle
    return `<svg class="ai-icon-svg bob" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none">
      <defs>
        <linearGradient id="gemG" x1="0" y1="0" x2="24" y2="24">
          <stop offset="0%" stop-color="#38bdf8"/>
          <stop offset="55%" stop-color="#60a5fa"/>
          <stop offset="100%" stop-color="#a78bfa"/>
        </linearGradient>
      </defs>
      <path d="M12 2C12.9 7.8 16.2 11.1 22 12C16.2 12.9 12.9 16.2 12 22C11.1 16.2 7.8 12.9 2 12C7.8 11.1 11.1 7.8 12 2Z" fill="url(#gemG)"/>
    </svg>`;
  }
  // DeepSeek / Local / Custom extensible AI chip icon
  const c = BRAND_COLORS[brand] || "#f472b6";
  return `<svg class="ai-icon-svg bob" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none">
    <rect x="6" y="6" width="12" height="12" rx="3" stroke="${c}" stroke-width="1.8"/>
    <circle cx="12" cy="12" r="2.5" fill="${c}"/>
    <path d="M12 2v3M12 19v3M2 12h3M19 12h3" stroke="${c}" stroke-width="1.8" stroke-linecap="round"/>
  </svg>`;
}

// === Navigation Views ===
function switchView(viewName) {
  if (!viewName) return;
  document.querySelectorAll(".nav-btn[data-view]").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  document.querySelectorAll(".main-pane").forEach((p) => {
    p.classList.toggle("active", p.id === "view-" + viewName);
  });
  document.getElementById("globalSettingsModal")?.classList.remove("open");
  if (viewName === "billing") fetchBilling();
  if (viewName === "knowledge") fetchKnowledge();
  if (viewName === "mcp") fetchMcpStatus();
}
document.querySelectorAll("[data-view]").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});
document.getElementById("brandHomeBtn")?.addEventListener("click", () => switchView("codex"));
document.getElementById("headerMcpBtn")?.addEventListener("click", () => switchView("mcp"));
