// Cockpit front end: Bootstrap: initial fetches, event backlog, SSE and polling.
// Classic script; shares globals with the other js/*.js files (load order: index.html).

// === Bootstrap ===
(async () => {
  await Promise.all([fetchCockpitStatus(), fetchBilling(), fetchRoster(), fetchGlobalSettings()]);
  const evResp = await fetch("/api/events/recent?limit=50");
  if (evResp.ok) {
    const d = await evResp.json();
    (d.events || []).forEach((e) => { appendEventRow(e); applyEventToStations(e); });
  }
  connectSse();
  setInterval(() => { fetchCockpitStatus(); fetchBilling(); fetchCliWorkers(); }, 5000);
})();
