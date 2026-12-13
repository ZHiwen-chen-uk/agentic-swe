// Cockpit front end: Model options and the add/swap/remove AI seat modal.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Vendor-Grouped Model Options & Preset Chips ===
const PROVIDER_GROUP_LABELS = {
  anthropic: "Anthropic (Claude)",
  openai: "OpenAI (GPT / o-series)",
  gemini: "Google (Gemini)",
  openai_compatible: "OpenAI 兼容 (DeepSeek / Ollama / OpenRouter / 自定义)",
};

function buildVendorGroupedModelOptions(selectedAlias, includeNone = false) {
  const models = currentRoster?.models || [];
  const groups = {};
  for (const m of models) {
    const g = PROVIDER_GROUP_LABELS[m.provider] || m.provider;
    if (!groups[g]) groups[g] = [];
    groups[g].push(m);
  }
  let html = includeNone ? `<option value="">（不设降级备选）</option>` : "";
  for (const [label, list] of Object.entries(groups)) {
    html += `<optgroup label="${escapeHtml(label)}">`;
    for (const m of list) {
      const keyBadge = m.api_key_configured ? "✓" : "未设Key";
      html += `<option value="${escapeHtml(m.alias)}" ${m.alias === selectedAlias ? "selected" : ""}>${escapeHtml(m.alias)} · ${escapeHtml(m.model_id)} [${keyBadge}]</option>`;
    }
    html += "</optgroup>";
  }
  return html;
}

function renderModelPresetChips() {
  const box = document.getElementById("modelPresetChips");
  if (!box || !currentRoster) return;
  const presets = currentRoster.model_presets || [];
  box.innerHTML = presets.map((p, idx) => `
    <button type="button" class="preset-chip" data-preset-idx="${idx}">${escapeHtml(p.label)}</button>
  `).join("");
  box.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[Number(btn.dataset.presetIdx)];
      if (!p) return;
      document.getElementById("regAlias").value = p.alias;
      document.getElementById("regProvider").value = p.provider;
      document.getElementById("regModelId").value = p.model_id;
      document.getElementById("regBaseUrl").value = p.base_url || "";
      document.getElementById("regKeyEnv").value = p.api_key_env || "";
      document.getElementById("regStationTitle").value = p.label;
      document.getElementById("regBillingUrl").value = p.billing_url || "";
    });
  });
}

// === Extensible AI Modal (Click Desk to Swap/Remove OR Click ＋AI to Add Plural Seat / New Model) ===
function openAddAiModal() {
  editingRole = null;
  editingStationId = null;
  renderModelPresetChips();
  document.getElementById("aiModalTitle").textContent = "＋ 新增复数并行工位 / 接入新厂商模型";
  document.getElementById("assignExistingSection").style.display = "none";
  document.getElementById("quickAddSeatSection").style.display = "block";
  document.getElementById("addSeatModelSelect").innerHTML = buildVendorGroupedModelOptions("gpt-4o", false);
  document.getElementById("aiModalError").textContent = "";
  document.getElementById("aiModal").classList.add("open");
}

function openStationModal(roleKey, stationId = null) {
  if (!currentRoster) return;
  renderModelPresetChips();
  const stations = currentRoster.stations || [];
  const st = (stationId ? stations.find((s) => s.station_id === stationId) : null)
    || stations.find((s) => s.role === roleKey);
  const isAssignable = (currentRoster.available_roles || []).includes(roleKey);
  editingRole = isAssignable ? roleKey : null;
  editingStationId = st ? st.station_id : stationId;
  document.getElementById("aiModalTitle").textContent = st
    ? `工位配置 · ${st.title}`
    : `工位配置 · ${roleKey}`;
  document.getElementById("aiModalError").textContent = "";
  document.getElementById("quickAddSeatSection").style.display = "none";

  const assignSec = document.getElementById("assignExistingSection");
  const rmBtn = document.getElementById("removeSeatBtn");
  if (isAssignable) {
    const sel = document.getElementById("assignModelSelect");
    sel.innerHTML = buildVendorGroupedModelOptions(st ? st.model_alias : "", false);
    assignSec.style.display = "block";
    rmBtn.style.display = (st && st.removable) ? "inline-flex" : "none";
    document.getElementById("regAssignRole").value = roleKey;
  } else {
    assignSec.style.display = "none";
    rmBtn.style.display = "none";
    document.getElementById("regAssignRole").value = "";
  }
  document.getElementById("aiModal").classList.add("open");
}

document.getElementById("openAddAiBtn").addEventListener("click", openAddAiModal);
document.getElementById("regProvider").addEventListener("change", () => {
  const p = document.getElementById("regProvider").value;
  const stdMap = { openai: "OPENAI_API_KEY", anthropic: "ANTHROPIC_API_KEY", gemini: "GEMINI_API_KEY" };
  const keyInput = document.getElementById("regKeyEnv");
  const cur = keyInput.value.trim();
  if (!cur || Object.values(stdMap).includes(cur)) {
    keyInput.value = stdMap[p] || "";
  }
});
document.getElementById("cancelAiBtn").addEventListener("click", () => {
  document.getElementById("aiModal").classList.remove("open");
});

document.getElementById("confirmAddSeatBtn").addEventListener("click", async () => {
  const role = document.getElementById("addSeatRoleSelect").value;
  const model_alias = document.getElementById("addSeatModelSelect").value;
  const resp = await fetch("/api/cockpit/roster/seat/add", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ role, model_alias }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("aiModalError").textContent = data.error || "追加复数工位失败";
    return;
  }
  currentRoster = data.roster;
  renderWorkstationFloor();
  document.getElementById("aiModal").classList.remove("open");
});

document.getElementById("removeSeatBtn").addEventListener("click", async () => {
  if (!editingStationId) return;
  const resp = await fetch("/api/cockpit/roster/seat/remove", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ station_id: editingStationId }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("aiModalError").textContent = data.error || "移除工位失败";
    return;
  }
  currentRoster = data.roster;
  delete stationStates[editingStationId];
  renderWorkstationFloor();
  document.getElementById("aiModal").classList.remove("open");
});

document.getElementById("confirmAssignBtn").addEventListener("click", async () => {
  if (!editingRole) return;
  const alias = document.getElementById("assignModelSelect").value;
  const persist = document.getElementById("regPersistYaml").checked;
  const resp = await fetch("/api/cockpit/roster/assign", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ role: editingRole, model_alias: alias, persist, station_id: editingStationId }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("aiModalError").textContent = data.error || "换座失败";
    return;
  }
  currentRoster = data.roster;
  renderWorkstationFloor();
  document.getElementById("aiModal").classList.remove("open");
});

document.getElementById("registerAiForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  document.getElementById("aiModalError").textContent = "";
  const payload = {
    alias: document.getElementById("regAlias").value.trim(),
    provider: document.getElementById("regProvider").value,
    model_id: document.getElementById("regModelId").value.trim(),
    base_url: document.getElementById("regBaseUrl").value.trim() || null,
    api_key_env: document.getElementById("regKeyEnv").value.trim(),
    assign_role: document.getElementById("regAssignRole").value || null,
    station_title: document.getElementById("regStationTitle").value.trim(),
    billing_url: document.getElementById("regBillingUrl").value.trim() || null,
    persist: document.getElementById("regPersistYaml").checked,
    append_seat: document.getElementById("regAppendSeat").checked,
  };
  const resp = await fetch("/api/cockpit/roster/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("aiModalError").textContent = data.error || "接入失败";
    return;
  }
  currentRoster = data.roster;
  if (!payload.assign_role) manualOpenCubicles.add("ext_" + payload.alias);
  renderWorkstationFloor();
  fetchBilling();
  document.getElementById("registerAiForm").reset();
  document.getElementById("regPersistYaml").checked = true;
  document.getElementById("regAppendSeat").checked = true;
  document.getElementById("aiModal").classList.remove("open");
});
