// Cockpit front end: Global settings modal.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Global Settings Modal (全局配置与工作站语言规则) ===
function syncGlobalSettingsForm(cfg) {
  if (!cfg) return;
  currentGlobalSettings = cfg;
  document.getElementById("gsEnforceZhUi").checked = cfg.enforce_chinese_ui_descriptions !== false;
  document.getElementById("gsAllowEnLlm").checked = cfg.allow_english_llm_reasoning !== false;
  document.getElementById("gsAllowEnErr").checked = cfg.allow_english_error_messages !== false;
  document.getElementById("gsCustomRules").value = cfg.custom_global_instructions || "";
  document.getElementById("gsPromptPreview").textContent =
    (cfg.prompt_addendum || "").trim() || "（当前未启用任何全局附加规则）";
  const badge = document.getElementById("gsSavedBadge");
  if (badge) {
    badge.textContent = cfg.updated_at ? `已保存 · ${fmtTime(cfg.updated_at).slice(11)}` : "默认规则生效";
  }
}

async function fetchGlobalSettings() {
  try {
    const resp = await fetch("/api/settings/global", { cache: "no-store" });
    if (resp.ok) {
      const data = await resp.json();
      syncGlobalSettingsForm(data);
    }
  } catch (err) {
    console.error("Failed to fetch global settings:", err);
  }
}

async function openGlobalSettingsModal() {
  document.getElementById("gsModalError").textContent = "";
  await fetchGlobalSettings();
  document.getElementById("globalSettingsModal").classList.add("open");
}

document.getElementById("openGlobalSettingsBtn")?.addEventListener("click", openGlobalSettingsModal);
document.getElementById("closeGlobalSettingsTopBtn")?.addEventListener("click", () => {
  document.getElementById("globalSettingsModal").classList.remove("open");
});
document.getElementById("cancelGlobalSettingsBtn")?.addEventListener("click", () => {
  document.getElementById("globalSettingsModal").classList.remove("open");
});
document.getElementById("globalSettingsModal")?.addEventListener("click", (e) => {
  if (e.target.id === "globalSettingsModal") {
    document.getElementById("globalSettingsModal").classList.remove("open");
  }
});
document.querySelectorAll("#gsRuleChips .gs-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const rule = chip.dataset.rule || "";
    if (!rule) return;
    const ta = document.getElementById("gsCustomRules");
    const cur = ta.value.trim();
    if (cur.includes(rule)) return;
    ta.value = cur ? `${cur}\n- ${rule}` : `- ${rule}`;
    ta.focus();
  });
});

document.getElementById("globalSettingsForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const errEl = document.getElementById("gsModalError");
  errEl.textContent = "";
  const payload = {
    ui_language: "zh-CN",
    enforce_chinese_ui_descriptions: document.getElementById("gsEnforceZhUi").checked,
    allow_english_llm_reasoning: document.getElementById("gsAllowEnLlm").checked,
    allow_english_error_messages: document.getElementById("gsAllowEnErr").checked,
    custom_global_instructions: document.getElementById("gsCustomRules").value.trim(),
  };
  try {
    const resp = await fetch("/api/settings/global", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      errEl.textContent = data.error || "保存全局配置失败";
      return;
    }
    if (data.settings) syncGlobalSettingsForm(data.settings);
    document.getElementById("globalSettingsModal").classList.remove("open");
    document.getElementById("composerHintLine").textContent = "✅ 全局配置已保存并持久化，将在后续全部任务中自动生效";
    const hudEl = document.getElementById("pixelHudSpeech");
    if (hudEl) hudEl.textContent = "⚙ 全局配置已更新 · 工作站规则已生效";
  } catch (err) {
    errEl.textContent = "网络请求失败: " + String(err);
  }
});

document.getElementById("resetGlobalSettingsBtn")?.addEventListener("click", async () => {
  const errEl = document.getElementById("gsModalError");
  errEl.textContent = "";
  try {
    const resp = await fetch("/api/settings/global", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reset: true }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      errEl.textContent = data.error || "恢复默认配置失败";
      return;
    }
    if (data.settings) syncGlobalSettingsForm(data.settings);
    document.getElementById("composerHintLine").textContent = "↺ 已恢复默认全局配置（界面中文描述 + 允许英文推理与英文报错）";
  } catch (err) {
    errEl.textContent = "恢复默认失败: " + String(err);
  }
});
