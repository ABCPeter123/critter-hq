/* Studio Gauge — Cozy Artistic System Monitor & Dev Tuning Panel */
window.CritterMonitorView = (() => {
  let activeOfficeId = null;
  let pollTimer = null;
  let saveTimer = null;

  function gaugeSvg(percent, color, centerText) {
    const pct = Math.max(0, Math.min(100, Number(percent) || 0));
    const r = 40;
    const circ = 2 * Math.PI * r;
    const dash = (pct / 100) * circ;
    return `
      <svg width="106" height="106" viewBox="0 0 106 106" aria-hidden="true">
        <circle cx="53" cy="53" r="${r}" fill="none" stroke="#efe4d4" stroke-width="10" />
        <circle cx="53" cy="53" r="${r}" fill="none" stroke="${color}" stroke-width="10"
          stroke-linecap="round" stroke-dasharray="${dash.toFixed(1)} ${circ.toFixed(1)}"
          transform="rotate(-90 53 53)" />
        <text x="53" y="57" text-anchor="middle" font-size="16" font-weight="700" fill="#3c2f24">${centerText}</text>
      </svg>`;
  }

  function renderTelemetry(data, doctor, settings) {
    const cpu = data.cpu || {};
    const ram = data.ram || {};
    const gpu = data.gpu || {};
    const qwen = data.qwen_server || {};
    const usage = (data.usage && data.usage.agents) || {};

    const cpuTemp = cpu.temp_c != null ? `${cpu.temp_c}°C` : "Temp: N/A (OS sensor)";
    const gpuTemp = gpu.temp_c != null ? `${gpu.temp_c}°C` : "Temp N/A";

    document.getElementById("gaugeRow").innerHTML = `
      <div class="gauge-card">
        ${gaugeSvg(cpu.percent, "#e69d3e", `${Math.round(cpu.percent || 0)}%`)}
        <h4>⚡ CPU Load</h4>
        <div class="gauge-sub">${cpu.cores || 1} cores · ${cpuTemp}</div>
      </div>
      <div class="gauge-card">
        ${gaugeSvg(ram.percent, "#5c916d", `${ram.percent || 0}%`)}
        <h4>🧠 System RAM</h4>
        <div class="gauge-sub">${ram.used_gb || 0} / ${ram.total_gb || 0} GB</div>
      </div>
      <div class="gauge-card">
        ${gaugeSvg(gpu.util_percent, "#4e9db3", gpu.available ? `${gpu.util_percent}%` : "N/A")}
        <h4>🎮 GPU Load</h4>
        <div class="gauge-sub">${gpu.available ? `${gpu.name} · ${gpuTemp}` : "No NVIDIA GPU"}</div>
      </div>
      <div class="gauge-card">
        ${gaugeSvg(gpu.vram_percent, "#de7a93", gpu.available ? `${Math.round(gpu.vram_percent)}%` : "N/A")}
        <h4>🎨 GPU VRAM</h4>
        <div class="gauge-sub">${gpu.available ? `${gpu.vram_used_mb} / ${gpu.vram_total_mb} MiB` : "N/A"}</div>
      </div>
    `;

    // Local Qwen Context Bar
    const pill = document.getElementById("qwenStatePill");
    const bar = document.getElementById("qwenCtxBar");
    const meta = document.getElementById("qwenCtxMeta");
    const modelMeta = document.getElementById("qwenModelMeta");
    if (qwen.reachable) {
      const safeLimit = Math.floor((qwen.n_ctx || 0) * 0.78);
      pill.textContent = qwen.is_processing ? "🔥 Generating..." : "🟢 Online · Idle";
      bar.style.width = `${Math.min(100, qwen.context_percent || 0)}%`;
      meta.textContent = `${(qwen.prompt_tokens || 0).toLocaleString()} / ${(qwen.n_ctx || 0).toLocaleString()} tokens (${qwen.context_percent || 0}%) · Safe Guard: ${safeLimit.toLocaleString()} tok (78%)`;
      modelMeta.textContent = `Model: ${qwen.model_file || qwen.model_alias} (${qwen.quant || "local"}) · Auto-checkpoints to SSD before overflow`;
    } else {
      pill.textContent = "⚪ Offline";
      bar.style.width = "0%";
      meta.textContent = "Local Qwen server at 127.0.0.1:8081 is not running.";
      modelMeta.textContent = "Start your shared Qwen launcher to enable free local Mochi runs.";
    }

    // Paid Subscription Quotas (5h + Weekly Remaining) & Agent Usage Cards
    const quotas = data.subscription_quotas || {};
    const providers = [
      { id: "qwen", title: "🐹 Mochi (Qwen)", tier: "Free Local GPU", color: "#f497a9", paid: false },
      { id: "codex", title: "🦊 Bolt (Codex)", tier: "Paid Subscription", color: "#6ec4db", paid: true },
      { id: "gemini", title: "🐰 Nova (Gemini)", tier: "Paid Subscription", color: "#b592e8", paid: true },
      { id: "claude", title: "🐱 Sage (Claude)", tier: "Paid (Antigravity)", color: "#e29568", paid: true },
    ];
    const provSettings = (settings && settings.providers) || {};

    function quotaBarHtml(label, win) {
      if (!win || win.remaining_percent == null) {
        return `<div class="quota-row"><div class="quota-head"><span>${label}</span><span>N/A</span></div></div>`;
      }
      const rem = Math.max(0, Math.min(100, Number(win.remaining_percent)));
      const barCol = rem >= 50 ? "#5c916d" : rem >= 20 ? "#e69d3e" : "#d95f76";
      const resetNote = win.resets_in || "";
      return `
        <div class="quota-row">
          <div class="quota-head">
            <span>${label}</span>
            <strong style="color:${barCol}">${rem.toFixed(rem % 1 === 0 ? 0 : 1)}% left</strong>
          </div>
          <div class="quota-track"><div class="quota-fill" style="width:${rem}%;background:${barCol}"></div></div>
          ${resetNote ? `<div class="quota-meta"><span>${win.window_reset ? "✨ Window refreshed" : "Rolling window"}</span><span>${resetNote}</span></div>` : ""}
        </div>`;
    }

    document.getElementById("usageGrid").innerHTML = providers.map((p) => {
      const u = usage[p.id] || {};
      const cfg = provSettings[p.id] || {};
      const q = quotas[p.id];
      const enabledLabel = cfg.enabled === false ? "⛔ Disabled" : `✅ ${cfg.model || "auto"} (${cfg.effort || "low"})`;
      let tierChip = p.tier;
      let quotaHtml = "";
      if (p.paid) {
        if (q && q.available) {
          tierChip = `${q.plan_type || "Paid"} · Live`;
          quotaHtml = `
            <div class="quota-block">
              ${quotaBarHtml("⏱️ 5-Hour Remaining", q.five_hour)}
              ${quotaBarHtml("📅 Weekly Remaining", q.weekly)}
            </div>`;
        } else if (q && q.loading) {
          tierChip = "Loading...";
          quotaHtml = `<div class="quota-block"><div class="helper-text">⏳ ${q.error || "Fetching live quota..."}</div></div>`;
        } else {
          quotaHtml = `<div class="quota-block"><div class="helper-text">Quota unavailable: ${(q && q.error) || "no telemetry yet"}</div></div>`;
        }
      }
      return `
        <div class="usage-card" style="border-top: 3px solid ${p.color}">
          <div class="usage-top"><span>${p.title}</span><span class="soft-chip">${tierChip}</span></div>
          <div class="helper-text">${enabledLabel}</div>
          ${quotaHtml}
          <div class="usage-stats">
            <div><strong>${u.runs_5h || 0}</strong>Runs (last 5h)</div>
            <div><strong>${(u.est_output_tokens_5h || 0).toLocaleString()}</strong>Est. out tok (5h)</div>
            <div><strong>${u.runs_total || 0}</strong>Total runs</div>
            <div><strong>${u.avg_duration_s || 0}s</strong>Avg duration</div>
          </div>
        </div>`;
    }).join("");

    if (doctor && doctor.clis) {
      const summary = Object.entries(doctor.clis).map(([k, v]) => `${k}: ${v.available ? "OK" : "Missing"}`).join(" · ");
      document.getElementById("doctorSummaryLine").textContent = `CLIs: ${summary}`;
    }

    // Sync tuning controls
    if (settings && settings.tuning) {
      const t = settings.tuning;
      const rngKg = document.getElementById("rngKgChars");
      const rngTo = document.getElementById("rngTimeout");
      const chkAd = document.getElementById("chkAdaptiveEffort");
      const chkHi = document.getElementById("chkHighCost");
      const chkGit = document.getElementById("chkAutoGitPush");
      if (document.activeElement !== rngKg) rngKg.value = t.kg_packet_chars;
      if (document.activeElement !== rngTo) rngTo.value = t.task_timeout_s;
      if (chkAd) chkAd.checked = t.adaptive_effort !== false;
      chkHi.checked = Boolean(t.allow_high_cost);
      if (chkGit) chkGit.checked = t.auto_git_push !== false;
      document.getElementById("lblKgChars").textContent = t.kg_packet_chars;
      document.getElementById("lblTimeout").textContent = t.task_timeout_s;
    }

    document.getElementById("monitorUpdatedChip").textContent = `Updated ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`;
  }

  async function refresh(forceQuota = false) {
    if (!activeOfficeId) return;
    const qSuffix = forceQuota ? "?refresh=1" : "";
    const [telRes, docRes, setRes, stateRes] = await Promise.all([
      fetch(`/api/offices/${activeOfficeId}/telemetry${qSuffix}`),
      fetch("/api/doctor"),
      fetch(`/api/offices/${activeOfficeId}/settings`),
      fetch(`/api/offices/${activeOfficeId}/state`),
    ]);
    const [tel, doc, set, st] = await Promise.all([telRes.json(), docRes.json(), setRes.json(), stateRes.json()]);
    if (tel.ok) renderTelemetry(tel, doc, set.settings);
    renderLogs(st.dispatches || []);
  }

  function renderLogs(dispatches) {
    const box = document.getElementById("diagLogList");
    const viewer = document.getElementById("diagLogViewer");
    if (!box) return;
    if (!dispatches.length) {
      box.innerHTML = `<div class="helper-text">No dispatches recorded yet in this office.</div>`;
      return;
    }
    box.innerHTML = dispatches.slice(0, 12).map((d) => {
      const fname = d.log_path ? d.log_path.split(/[\\/]/).pop() : "";
      const icon = d.status === "succeeded" ? "✅" : d.status === "running" ? "🟢" : "⚠️";
      const btn = fname
        ? `<button type="button" class="btn btn-soft btn-xs" data-log-file="${fname}">Inspect Log</button>`
        : `<span class="helper-text">${d.status}</span>`;
      return `<div class="diag-row">
        <div><strong>${icon} ${d.agent_id}</strong> (${d.model || "auto"} · ${d.effort}) — ${d.status} · ${d.duration_s || 0}s</div>
        ${btn}
      </div>`;
    }).join("");

    box.querySelectorAll("[data-log-file]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const res = await fetch(`/api/logs/${encodeURIComponent(btn.dataset.logFile)}`);
        const data = await res.json();
        viewer.classList.remove("hidden");
        viewer.textContent = data.ok ? JSON.stringify(data.log, null, 2) : (data.error || "Log unavailable");
      });
    });
  }

  function scheduleSaveTuning() {
    if (!activeOfficeId) return;
    clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      const payload = {
        tuning: {
          kg_packet_chars: Number(document.getElementById("rngKgChars").value),
          task_timeout_s: Number(document.getElementById("rngTimeout").value),
          allow_high_cost: document.getElementById("chkHighCost").checked,
          adaptive_effort: document.getElementById("chkAdaptiveEffort").checked,
          auto_git_push: document.getElementById("chkAutoGitPush").checked,
        },
      };
      await fetch(`/api/offices/${activeOfficeId}/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }, 220);
  }

  async function controlQwenServer(action) {
    const statusEl = document.getElementById("qwenCtrlStatus");
    const btns = ["btnQwenStart", "btnQwenRestart", "btnQwenStop"].map((id) => document.getElementById(id));
    btns.forEach((b) => { if (b) b.disabled = true; });
    if (statusEl) statusEl.textContent = action === "restart" ? "Restarting Qwen server..." : action === "start" ? "Starting Qwen server..." : "Stopping Qwen server...";
    try {
      const res = await fetch(`/api/qwen-server/${action}`, { method: "POST" });
      const data = await res.json();
      if (statusEl) {
        statusEl.textContent = data.ok
          ? (data.reachable ? `Online (PID ${(data.pids || []).join(", ") || "active"})` : "Stopped cleanly")
          : `Error: ${data.error || "failed"}`;
      }
      await refresh();
    } catch (err) {
      if (statusEl) statusEl.textContent = `Request failed: ${err}`;
    } finally {
      btns.forEach((b) => { if (b) b.disabled = false; });
    }
  }

  function init() {
    const rngKg = document.getElementById("rngKgChars");
    const rngTo = document.getElementById("rngTimeout");
    const chkAd = document.getElementById("chkAdaptiveEffort");
    const chkHi = document.getElementById("chkHighCost");
    const chkGit = document.getElementById("chkAutoGitPush");
    rngKg.addEventListener("input", () => { document.getElementById("lblKgChars").textContent = rngKg.value; scheduleSaveTuning(); });
    rngTo.addEventListener("input", () => { document.getElementById("lblTimeout").textContent = rngTo.value; scheduleSaveTuning(); });
    if (chkAd) chkAd.addEventListener("change", scheduleSaveTuning);
    chkHi.addEventListener("change", scheduleSaveTuning);
    if (chkGit) chkGit.addEventListener("change", scheduleSaveTuning);
    document.getElementById("btnRefreshMonitor").addEventListener("click", () => refresh(true));
    document.getElementById("btnQwenStart").addEventListener("click", () => controlQwenServer("start"));
    document.getElementById("btnQwenRestart").addEventListener("click", () => controlQwenServer("restart"));
    document.getElementById("btnQwenStop").addEventListener("click", () => controlQwenServer("stop"));
  }

  function open(officeId) {
    activeOfficeId = officeId;
    document.getElementById("monitorOverlay").classList.remove("hidden");
    refresh();
    clearInterval(pollTimer);
    pollTimer = setInterval(refresh, 3000);
  }

  function close() {
    document.getElementById("monitorOverlay").classList.add("hidden");
    clearInterval(pollTimer);
    pollTimer = null;
  }

  async function openLog(officeId, logFile) {
    open(officeId);
    if (!logFile) return;
    const viewer = document.getElementById("diagLogViewer");
    const res = await fetch(`/api/logs/${encodeURIComponent(logFile)}`);
    const data = await res.json();
    if (viewer) {
      viewer.classList.remove("hidden");
      viewer.textContent = data.ok ? JSON.stringify(data.log, null, 2) : (data.error || "Log unavailable");
      viewer.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  return { init, open, close, refresh, openLog };
})();
