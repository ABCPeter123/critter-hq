/* CritterHQ — Ultra-light animated Critter Office (zero frameworks, ~60fps Canvas, SSE live updates) */
(() => {
  const canvas = document.getElementById("officeCanvas");
  const ctx = canvas.getContext("2d");

  const officeSelect = document.getElementById("officeSelect");
  const officeNameEl = document.getElementById("officeName");
  const officePathEl = document.getElementById("officePath");
  const kgStatsPill = document.getElementById("kgStatsPill");
  const crewStrip = document.getElementById("crewStrip");
  const chatFeed = document.getElementById("chatFeed");
  const kgFileList = document.getElementById("kgFileList");
  const kgPacketBox = document.getElementById("kgPacketBox");
  const taskList = document.getElementById("taskList");
  const milestoneList = document.getElementById("milestoneList");
  const leaseList = document.getElementById("leaseList");

  let currentOfficeId = null;
  let sse = null;
  let officeState = null;

  // Cozy Office floorplan stations (normalized to 920x520 virtual stage)
  const STATIONS = {
    boss_desk:   { x: 460, y: 112, w: 150, h: 66, label: "🦉 Boss Desk (Pip)", tab: "chat" },
    cabinet:     { x: 145, y: 120, w: 150, h: 86, label: "🗄️ KG File Cabinets", tab: "kg" },
    whiteboard:  { x: 775, y: 118, w: 170, h: 86, label: "📋 Milestone Board", tab: "board" },
    desk_qwen:   { x: 190, y: 300, w: 145, h: 72, label: "🐹 Mochi's Desk (Qwen)", tab: "chat" },
    desk_codex:  { x: 460, y: 300, w: 145, h: 72, label: "🦊 Bolt's Desk (Codex)", tab: "chat" },
    desk_gemini: { x: 730, y: 300, w: 145, h: 72, label: "🐰 Nova's Desk (Gemini)", tab: "chat" },
    lounge:      { x: 255, y: 445, w: 230, h: 66, label: "💬 Groupchat Lounge", tab: "chat" },
    nap_zone:    { x: 675, y: 445, w: 260, h: 66, label: "🌙 Cozy Nap Cushions", tab: "chat" },
  };

  const NAP_OFFSETS = {
    orchestrator: { dx: 0, dy: 0 },
    qwen:         { dx: -72, dy: 2 },
    codex:        { dx: 0, dy: 2 },
    gemini:       { dx: 72, dy: 2 },
  };

  // Animated creature positions (smoothly interpolated on each frame)
  const sprites = {
    orchestrator: { x: 460, y: 112, tx: 460, ty: 112, state: "sleeping", bubble: "Ready for orders!", color: "#f4b942", accent: "#fff3d1", name: "Pip", species: "owl" },
    qwen:         { x: 603, y: 447, tx: 603, ty: 447, state: "sleeping", bubble: "Zzz...", color: "#ff8fab", accent: "#ffe5ec", name: "Mochi", species: "hamster" },
    codex:        { x: 675, y: 447, tx: 675, ty: 447, state: "sleeping", bubble: "Zzz...", color: "#56cfe1", accent: "#e0fbfc", name: "Bolt", species: "fox" },
    gemini:       { x: 747, y: 447, tx: 747, ty: 447, state: "sleeping", bubble: "Zzz...", color: "#b388eb", accent: "#f3e8ff", name: "Nova", species: "bunny" },
  };

  function setActiveTab(tabName) {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tabName}`));
  }

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });

  // Clickable office furniture -> jump straight to that backend inspector!
  canvas.addEventListener("click", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    for (const st of Object.values(STATIONS)) {
      if (x >= st.x - st.w / 2 && x <= st.x + st.w / 2 && y >= st.y - st.h / 2 && y <= st.y + st.h / 2) {
        setActiveTab(st.tab);
        return;
      }
    }
  });

  function updateTargetsFromPresence(presenceList) {
    for (const p of presenceList || []) {
      const sp = sprites[p.agent_id];
      if (!sp) continue;
      const st = STATIONS[p.station] || STATIONS.nap_zone;
      const off = p.station === "nap_zone" ? (NAP_OFFSETS[p.agent_id] || { dx: 0, dy: 0 }) : { dx: 0, dy: 8 };
      sp.tx = st.x + off.dx;
      sp.ty = st.y + off.dy;
      sp.state = p.state;
      sp.bubble = p.bubble || (p.state === "sleeping" ? "Zzz..." : "Working...");
    }
  }

  function escHtml(str) {
    return String(str || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function renderPanels(data) {
    officeState = data;
    officeNameEl.textContent = `${data.office.name} (${data.office.district})`;
    officePathEl.textContent = data.office.workspace_path;
    kgStatsPill.textContent = `KG: ${data.kg.total_files} files · ${data.kg.total_symbols} symbols · ${data.kg.total_edges} edges`;

    updateTargetsFromPresence(data.presence);

    // Crew status strip
    crewStrip.innerHTML = (data.presence || []).map((p) => {
      const prof = p.profile || { creature_name: p.agent_id, color: "#ccc" };
      const awake = p.state !== "sleeping";
      return `<div class="crew-badge">
        <span><strong style="color:${prof.color}">${escHtml(prof.creature_name)}</strong></span>
        <span class="crew-state ${awake ? "awake" : ""}">${escHtml(p.state)}</span>
      </div>`;
    }).join("");

    // Groupchat
    chatFeed.innerHTML = (data.messages || []).length
      ? data.messages.map((m) => `
        <div class="msg-card">
          <div class="msg-meta">
            <span class="msg-sender">${escHtml(m.sender)} → ${escHtml(m.recipient)}</span>
            <span>${escHtml(m.msg_type)}</span>
          </div>
          <div class="msg-body">${escHtml(m.body)}</div>
        </div>`).join("")
      : `<div class="msg-card"><div class="msg-body" style="color:#9aa4c0">Office is quiet. Send a directive to Pip to wake up the right critters!</div></div>`;
    chatFeed.scrollTop = chatFeed.scrollHeight;

    // KG File Cabinet
    kgFileList.innerHTML = (data.kg.top_files || []).map((f) => `
      <div class="item-card">
        <div class="msg-meta"><strong>${escHtml(f.rel_path)}</strong><span>${f.symbol_count} sym · ${f.inbound_refs} refs</span></div>
        <div style="font-size:11px;color:#9aa4c0">${escHtml(f.summary || f.language)} (${f.line_count} lines)</div>
      </div>`).join("");

    // Leases
    leaseList.innerHTML = (data.leases || []).length
      ? data.leases.map((l) => `<span class="chip">🔒 ${escHtml(l.path_key)} (${escHtml(l.holder_agent)})</span>`).join("")
      : `<span class="chip">No active write locks — shared read access open</span>`;

    // Tasks
    taskList.innerHTML = (data.tasks || []).length
      ? data.tasks.map((t) => `
        <div class="item-card">
          <div class="msg-meta"><strong>${escHtml(t.title)}</strong><span>${escHtml(t.assigned_agent)} · ${escHtml(t.status)}</span></div>
          ${t.result_summary ? `<div style="font-size:11px;color:#b8d4c8">${escHtml(t.result_summary.slice(0, 140))}</div>` : ""}
        </div>`).join("")
      : `<div class="item-card" style="color:#9aa4c0">No tasks yet.</div>`;

    // Milestones & Future Directions
    milestoneList.innerHTML = (data.milestones || []).map((m) => `
      <div class="item-card">
        <div class="msg-meta"><strong>${m.status === "done" ? "✅" : "🧭"} ${escHtml(m.title)}</strong><span>${escHtml(m.kind)}</span></div>
        ${m.details ? `<div style="font-size:11px;color:#9aa4c0">${escHtml(m.details)}</div>` : ""}
      </div>`).join("");
  }

  async function loadCity(selectId) {
    const res = await fetch("/api/city");
    const data = await res.json();
    officeSelect.innerHTML = (data.offices || []).map((o) =>
      `<option value="${o.office_id}">${escHtml(o.name)} (${o.kg_symbols} sym)</option>`
    ).join("");
    const target = selectId || currentOfficeId || (data.offices[0] && data.offices[0].office_id);
    if (target) {
      officeSelect.value = target;
      await selectOffice(target);
    }
  }

  async function selectOffice(officeId) {
    currentOfficeId = officeId;
    if (sse) { sse.close(); sse = null; }
    const res = await fetch(`/api/offices/${officeId}/state`);
    const data = await res.json();
    if (!data.ok) return;
    renderPanels(data);

    sse = new EventSource(`/api/offices/${officeId}/events?since=${data.latest_seq || 0}`);
    const refresh = async () => {
      if (currentOfficeId !== officeId) return;
      const r = await fetch(`/api/offices/${officeId}/state`);
      const fresh = await r.json();
      if (fresh.ok) renderPanels(fresh);
    };
    ["presence", "message", "task_created", "task_updated", "milestone", "kg_indexed", "run_updated"].forEach((ev) => {
      sse.addEventListener(ev, refresh);
    });
  }

  officeSelect.addEventListener("change", () => selectOffice(officeSelect.value));

  document.getElementById("btnReindex").addEventListener("click", async () => {
    if (!currentOfficeId) return;
    await fetch(`/api/offices/${currentOfficeId}/index`, { method: "POST" });
    await selectOffice(currentOfficeId);
  });

  document.getElementById("btnDoctor").addEventListener("click", async () => {
    const res = await fetch("/api/doctor");
    const doc = await res.json();
    const lines = [
      `Local Qwen server: ${doc.qwen_server?.reachable ? "ONLINE (" + doc.qwen_server.status + ")" : "OFFLINE"}`,
      `qwen CLI: ${doc.clis?.qwen?.available ? "OK" : "MISSING"}`,
      `codex CLI: ${doc.clis?.codex?.available ? "OK" : "MISSING"}`,
      `gemini (agy) CLI: ${doc.clis?.gemini?.available ? "OK" : "MISSING"}`,
    ];
    alert("CritterHQ Doctor\n\n" + lines.join("\n"));
  });

  document.getElementById("bossForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentOfficeId) return;
    const input = document.getElementById("promptInput");
    const objective = input.value.trim();
    if (!objective) return;
    input.value = "";
    const strategy = document.getElementById("strategySelect").value;
    const mode = document.getElementById("modeSelect").value;
    await fetch(`/api/offices/${currentOfficeId}/prompt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ objective, strategy, mode, effort: "low" }),
    });
  });

  document.getElementById("kgSearchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentOfficeId) return;
    const q = document.getElementById("kgSearchInput").value.trim();
    if (!q) return;
    const res = await fetch(`/api/offices/${currentOfficeId}/kg/search?q=${encodeURIComponent(q)}`);
    const data = await res.json();
    kgPacketBox.classList.remove("hidden");
    kgPacketBox.textContent = `${data.context_packet.packet}\n\n(~${data.context_packet.est_tokens} est. tokens · ${data.context_packet.matched_count} hits)`;
  });

  document.getElementById("milestoneForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentOfficeId) return;
    const input = document.getElementById("milestoneInput");
    const title = input.value.trim();
    if (!title) return;
    input.value = "";
    await fetch(`/api/offices/${currentOfficeId}/milestones`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, kind: "future", status: "planned" }),
    });
  });

  // Add Office modal
  const dlg = document.getElementById("addOfficeDialog");
  document.getElementById("btnAddOffice").addEventListener("click", () => dlg.showModal());
  document.getElementById("btnCancelOffice").addEventListener("click", () => dlg.close());
  document.getElementById("addOfficeForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = document.getElementById("newOfficeName").value.trim();
    const workspace_path = document.getElementById("newOfficePath").value.trim();
    const district = document.getElementById("newOfficeDistrict").value.trim() || "engineering";
    const res = await fetch("/api/offices", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, workspace_path, district }),
    });
    const data = await res.json();
    if (!data.ok) {
      alert(data.error || "Could not create office.");
      return;
    }
    dlg.close();
    await loadCity(data.office.office_id);
  });

  // --- Cozy Canvas Renderer ---
  function roundRect(x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.6; ctx.stroke(); }
  }

  function drawOfficeBackground(t) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Warm wooden floor planks
    roundRect(14, 14, canvas.width - 28, canvas.height - 28, 18, "#1e2233", "#333b56");
    ctx.strokeStyle = "rgba(255,255,255,0.03)";
    ctx.lineWidth = 1;
    for (let y = 50; y < canvas.height - 20; y += 36) {
      ctx.beginPath(); ctx.moveTo(20, y); ctx.lineTo(canvas.width - 20, y); ctx.stroke();
    }

    // Cozy rug under lounge & nap zone
    roundRect(130, 405, 250, 82, 16, "rgba(86, 207, 225, 0.08)", "rgba(86, 207, 225, 0.25)");
    roundRect(535, 405, 280, 82, 16, "rgba(179, 136, 235, 0.08)", "rgba(179, 136, 235, 0.25)");

    // Draw stations
    for (const [id, st] of Object.entries(STATIONS)) {
      const left = st.x - st.w / 2;
      const top = st.y - st.h / 2;
      const isDesk = id.startsWith("desk_") || id === "boss_desk";
      const fill = id === "cabinet" ? "#292738" : id === "whiteboard" ? "#25303f" : isDesk ? "#2b2a3c" : "#22273a";
      roundRect(left, top, st.w, st.h, 12, fill, "#3e4868");

      // Monitor glow if any agent is actively working at this desk
      if (isDesk) {
        const activeHere = Object.values(sprites).some(
          (sp) => Math.hypot(sp.x - st.x, sp.y - (st.y + 8)) < 35 && sp.state !== "sleeping"
        );
        const monFill = activeHere ? `rgba(110, 231, 183, ${0.55 + 0.25 * Math.sin(t * 6)})` : "#151823";
        roundRect(st.x - 24, top + 10, 48, 22, 4, monFill, "#505d85");
      }

      // Draw tiny cabinet drawers
      if (id === "cabinet") {
        for (let i = 0; i < 3; i++) {
          roundRect(left + 14 + i * 42, top + 16, 36, 44, 5, "#36334a", "#5d587d");
          ctx.fillStyle = "#f4b942";
          ctx.fillRect(left + 26 + i * 42, top + 34, 12, 3);
        }
      }

      // Draw tiny sticky notes on whiteboard
      if (id === "whiteboard") {
        const colors = ["#f4b942", "#6ee7b7", "#ff8fab", "#56cfe1"];
        colors.forEach((c, i) => {
          roundRect(left + 16 + i * 36, top + 18, 26, 22, 3, c, null);
        });
      }

      ctx.fillStyle = "#c8d0e8";
      ctx.font = "600 11.5px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(st.label, st.x, top + st.h - 8);
    }
  }

  function drawCreature(sp, t) {
    const moving = Math.hypot(sp.tx - sp.x, sp.ty - sp.y) > 2;
    const hop = moving ? Math.abs(Math.sin(t * 14)) * 7 : (sp.state === "sleeping" ? Math.sin(t * 2) * 1.2 : Math.sin(t * 5) * 2.5);
    const cx = sp.x;
    const cy = sp.y - hop;

    // Ground shadow
    ctx.fillStyle = "rgba(0,0,0,0.32)";
    ctx.beginPath();
    ctx.ellipse(sp.x, sp.y + 18, 18, 6, 0, 0, Math.PI * 2);
    ctx.fill();

    // Cute ears by species
    ctx.fillStyle = sp.color;
    if (sp.species === "bunny") {
      ctx.beginPath(); ctx.ellipse(cx - 8, cy - 22, 5, 13, -0.15, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(cx + 8, cy - 22, 5, 13, 0.15, 0, Math.PI * 2); ctx.fill();
    } else if (sp.species === "fox") {
      ctx.beginPath(); ctx.moveTo(cx - 15, cy - 8); ctx.lineTo(cx - 10, cy - 26); ctx.lineTo(cx - 2, cy - 12); ctx.fill();
      ctx.beginPath(); ctx.moveTo(cx + 15, cy - 8); ctx.lineTo(cx + 10, cy - 26); ctx.lineTo(cx + 2, cy - 12); ctx.fill();
    } else if (sp.species === "hamster") {
      ctx.beginPath(); ctx.arc(cx - 13, cy - 14, 7, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(cx + 13, cy - 14, 7, 0, Math.PI * 2); ctx.fill();
    } else {
      // Owl tufts
      ctx.beginPath(); ctx.moveTo(cx - 14, cy - 12); ctx.lineTo(cx - 18, cy - 24); ctx.lineTo(cx - 5, cy - 16); ctx.fill();
      ctx.beginPath(); ctx.moveTo(cx + 14, cy - 12); ctx.lineTo(cx + 18, cy - 24); ctx.lineTo(cx + 5, cy - 16); ctx.fill();
    }

    // Round body
    ctx.fillStyle = sp.color;
    ctx.beginPath();
    ctx.arc(cx, cy, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#171923";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Belly patch
    ctx.fillStyle = sp.accent;
    ctx.beginPath();
    ctx.ellipse(cx, cy + 6, 10, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    // Eyes (closed arc when sleeping, bright dots when awake!)
    ctx.strokeStyle = "#171923";
    ctx.fillStyle = "#171923";
    ctx.lineWidth = 2;
    if (sp.state === "sleeping") {
      ctx.beginPath(); ctx.arc(cx - 6, cy - 3, 3.2, 0.1 * Math.PI, 0.9 * Math.PI); ctx.stroke();
      ctx.beginPath(); ctx.arc(cx + 6, cy - 3, 3.2, 0.1 * Math.PI, 0.9 * Math.PI); ctx.stroke();
    } else {
      ctx.beginPath(); ctx.arc(cx - 6, cy - 3, 2.8, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(cx + 6, cy - 3, 2.8, 0, Math.PI * 2); ctx.fill();
      // Rosy cheeks
      ctx.fillStyle = "rgba(255,105,135,0.45)";
      ctx.beginPath(); ctx.arc(cx - 11, cy + 1, 2.5, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(cx + 11, cy + 1, 2.5, 0, Math.PI * 2); ctx.fill();
    }

    // Name tag
    ctx.fillStyle = "#eef1f8";
    ctx.font = "700 11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(sp.name, cx, cy + 31);

    // Floating subtitle / speech bubble
    const bubbleText = sp.bubble.length > 42 ? sp.bubble.slice(0, 41) + "…" : sp.bubble;
    ctx.font = "600 11px Segoe UI, sans-serif";
    const tw = Math.min(240, Math.max(46, ctx.measureText(bubbleText).width + 18));
    const bx = Math.max(18, Math.min(canvas.width - tw - 18, cx - tw / 2));
    const by = cy - 52;
    const isAwake = sp.state !== "sleeping";
    roundRect(bx, by, tw, 24, 10, isAwake ? "#f8fafc" : "rgba(32,36,51,0.92)", isAwake ? sp.color : "#465072");
    ctx.fillStyle = isAwake ? "#141824" : "#9aa4c0";
    ctx.textAlign = "center";
    ctx.fillText(bubbleText, bx + tw / 2, by + 16);
  }

  function loop(nowMs) {
    const t = nowMs / 1000;
    for (const sp of Object.values(sprites)) {
      sp.x += (sp.tx - sp.x) * 0.12;
      sp.y += (sp.ty - sp.y) * 0.12;
    }
    drawOfficeBackground(t);
    for (const sp of Object.values(sprites)) {
      drawCreature(sp, t);
    }
    requestAnimationFrame(loop);
  }

  requestAnimationFrame(loop);
  loadCity();
})();
