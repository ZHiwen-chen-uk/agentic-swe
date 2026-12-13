// Cockpit front end: Knowledge view.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Knowledge View ===
async function fetchKnowledge() {
  const qs = activeWorkspace ? "?workspace=" + encodeURIComponent(activeWorkspace) : "";
  const resp = await fetch("/api/knowledge/snapshot" + qs, { cache: "no-store" });
  if (!resp.ok) return;
  const data = await resp.json();
  if (data.repo_map) {
    document.getElementById("repoMapMeta").textContent = `${data.repo_map.backend} · ${data.repo_map.total_scanned_files} 文件`;
    document.getElementById("repoMapBox").textContent = data.repo_map.content;
  }
  const wiki = data.wiki || {};
  document.getElementById("wikiDirMeta").textContent = wiki.project_wiki_dir || "";
  document.getElementById("wikiFilesList").innerHTML = (wiki.files || []).map((f) => `
    <div class="dag-node-row ${f.is_stale ? "failed" : "completed"}">
      <div><strong class="mono">${escapeHtml(f.file_name)}</strong> · <span style="font-size:11px;color:var(--muted);">${escapeHtml((f.headings || []).join(", "))}</span></div>
      <span class="pill ${f.is_stale ? "warning" : "healthy"}">${f.is_stale ? "已过期" : "最新"}</span>
    </div>
  `).join("") || '<div class="empty">暂无项目 Wiki</div>';

  const wm = data.workspace_memory || {};
  document.getElementById("runHistoryMeta").textContent = `累计 ${wm.run_count || 0} 次任务记录`;
  document.getElementById("runHistoryList").innerHTML = (wm.run_records || []).map((r) => `
    <div class="dag-node-row ${escapeHtml(r.status || "")}">
      <div style="min-width:0;">
        <div><strong>${escapeHtml((r.goal || "").slice(0, 120))}</strong></div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">
          ${escapeHtml((r.updated_at || "").slice(0, 16).replace("T", " "))}
          ${r.commit_sha ? ` · SHA <code class="mono">${escapeHtml(r.commit_sha.slice(0, 8))}</code>` : ""}
          ${r.plan_summary ? ` · ${escapeHtml(r.plan_summary.slice(0, 100))}` : ""}
        </div>
      </div>
      <span class="pill ${escapeHtml(r.status || "")}">${escapeHtml(fmtPipelineStatus(r.status || "idle"))}</span>
    </div>
  `).join("") || '<div class="empty">该项目暂无历史任务演进记忆</div>';

  document.getElementById("ragPitfallsMeta").textContent = `共 ${wm.rag_count || 0} 条经验`;
  document.getElementById("ragPitfallsList").innerHTML = (wm.rag_recent || []).map((e) => `
    <div class="dag-node-row completed">
      <div style="min-width:0;">
        <div><strong class="mono">${escapeHtml(e.id)}</strong> · ${escapeHtml(e.title)}</div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">${escapeHtml((e.content || "").slice(0, 180))}</div>
      </div>
    </div>
  `).join("") || '<div class="empty">该项目暂无已沉淀的踩坑经验（开启 Librarian 蒸馏后自动积累）</div>';

  document.getElementById("proposalsList").innerHTML = (wiki.pending_proposals || []).map((p) => `
    <div class="dag-node-row">
      <div><strong>[${escapeHtml(p.category)}]</strong> ${escapeHtml(p.rule)}</div>
      <div style="display:flex;gap:6px;">
        <button class="success" style="padding:4px 8px;" onclick="resolvePref('${escapeHtml(p.proposal_id)}', true)">确认</button>
        <button class="danger" style="padding:4px 8px;" onclick="resolvePref('${escapeHtml(p.proposal_id)}', false)">忽略</button>
      </div>
    </div>
  `).join("") || '<div class="empty">暂无待确认提案</div>';
}
async function resolvePref(id, approved) {
  await fetch("/api/knowledge/preferences/resolve", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ proposal_id: id, approved }),
  });
  fetchKnowledge();
}
document.getElementById("refreshKnowledgeBtn").addEventListener("click", fetchKnowledge);
