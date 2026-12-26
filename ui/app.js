/* CritterHQ — Cozy Illustrated Office Renderer, Dynamic Sub-Agent Critters & Live SSE Client */
(() => {
  const canvas = document.getElementById("officeCanvas");
  const ctx = canvas.getContext("2d");
  const hoverPill = document.getElementById("hoverPill");
  const officeSelect = document.getElementById("officeSelect");
  const officeSubtitle = document.getElementById("officeSubtitle");
  const kgStatsPill = document.getElementById("kgStatsPill");
  const orchBadge = document.getElementById("orchBadge");
  const awakeCount = document.getElementById("awakeCount");
  const crewStrip = document.getElementById("crewStrip");
  const chatFeed = document.getElementById("chatFeed");
  const taskList = document.getElementById("taskList");
  const milestoneList = document.getElementById("milestoneList");
  const leaseList = document.getElementById("leaseList");
  const doctorBox = document.getElementById("doctorBox");
  const kgOverlay = document.getElementById("kgOverlay");
  const kgPacketBox = document.getElementById("kgPacketBox");

  // Load bespoke cozy studio office illustration
  const bgImg = new Image();
  let bgReady = false;
  bgImg.onload = () => { bgReady = true; };
  bgImg.src = "/assets/office-bg.jpg";

  let currentOfficeId = null;
  let sse = null;
  let hoveredZone = null;

  // Normalized (0..1) furniture coordinates matched precisely to office-bg.jpg!
  const ZONES = {
    boss_desk:   { nx: 0.50, ny: 0.26, hit: [0.40, 0.19, 0.60, 0.42], label: "🦉 Boss Desk — Pip (Click for Orchestrator)", action: () => setActiveTab("orch") },
    cabinet:     { nx: 0.25, ny: 0.39, hit: [0.16, 0.16, 0.37, 0.40], label: "🗄️ KG File Cabinets — Click to explore Visual Knowledge Graph!", action: () => openVisualKG() },
    whiteboard:  { nx: 0.66, ny: 0.37, hit: [0.60, 0.11, 0.72, 0.29], label: "📋 Milestone Corkboard — Click for Task Board & Roadmap", action: () => setActiveTab("board") },
    desk_qwen:   { nx: 0.20, ny: 0.60, hit: [0.11, 0.40, 0.30, 0.66], label: "🐹 Coding Desk 1 (Local Qwen / Sub-agents)", action: () => setActiveTab("chat"), screen: [0.174, 0.417, 0.062, 0.064] },
    desk_codex:  { nx: 0.50, ny: 0.65, hit: [0.41, 0.45, 0.59, 0.71], label: "🦊 Coding Desk 2 (Codex / Sub-agents)", action: () => setActiveTab("chat"), screen: [0.468, 0.466, 0.064, 0.064] },
    desk_gemini: { nx: 0.80, ny: 0.60, hit: [0.70, 0.40, 0.89, 0.66], label: "🐰 Coding Desk 3 (Gemini / Sub-agents)", action: () => setActiveTab("chat"), screen: [0.761, 0.417, 0.064, 0.064] },
    lounge:      { nx: 0.23, ny: 0.78, hit: [0.10, 0.69, 0.36, 0.92], label: "💬 Groupchat Lounge — Click for Office Chat", action: () => setActiveTab("chat") },
    nap_zone:    { nx: 0.76, ny: 0.78, hit: [0.66, 0.70, 0.93, 0.92], label: "🌙 Cozy Nap Cushions (Sleeping Agents)", action: () => setActiveTab("chat") },
    door:        { nx: 0.50, ny: 0.93, hit: [0.43, 0.90, 0.57, 1.00], label: "🚪 Office Entrance (New sub-agents enter here!)", action: () => setActiveTab("chat") },
  };

  // Cushion spots on the fluffy cream rug (bottom-right)
  const NAP_SPOTS = [
    { nx: 0.73, ny: 0.755 }, // mint cushion
    { nx: 0.83, ny: 0.745 }, // pink cushion
    { nx: 0.725, ny: 0.845 }, // yellow cushion
    { nx: 0.835, ny: 0.845 }, // blanket corner
  ];

  const LOUNGE_SPOTS = [
    { nx: 0.145, ny: 0.81 },
    { nx: 0.32, ny: 0.815 },
    { nx: 0.23, ny: 0.74 },
  ];

  // Dynamic map of ALL critters in the current office (permanent crew + dynamically spawned sub-agents!)
  const sprites = new Map();

  function setActiveTab(name) {
    document.querySelectorAll(".seg-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${name}`));
    if (name === "orch") loadDoctor();
  }

  document.querySelectorAll(".seg-tab").forEach((b) => b.addEventListener("click", () => setActiveTab(b.dataset.tab)));

  function openVisualKG() {
    if (!currentOfficeId) return;
    kgOverlay.classList.remove("hidden");
    window.CritterKGView.loadGraph(currentOfficeId);
  }

  document.getElementById("btnVisualKG").addEventListener("click", openVisualKG);
  document.getElementById("btnCloseKG").addEventListener("click", () => kgOverlay.classList.add("hidden"));
  kgOverlay.addEventListener("click", (e) => { if (e.target === kgOverlay) kgOverlay.classList.add("hidden"); });

  function getNormalizedPoint(ev) {
    const rect = canvas.getBoundingClientRect();
    return {
      nx: (ev.clientX - rect.left) / rect.width,
      ny: (ev.clientY - rect.top) / rect.height,
    };
  }

  canvas.addEventListener("mousemove", (ev) => {
    const { nx, ny } = getNormalizedPoint(ev);
    let found = null;
    for (const [id, z] of Object.entries(ZONES)) {
      const [x1, y1, x2, y2] = z.hit;
      if (nx >= x1 && nx <= x2 && ny >= y1 && ny <= y2) {
        found = { id, ...z };
        break;
      }
    }
    hoveredZone = found;
    if (found) {
      hoverPill.textContent = found.label;
      hoverPill.classList.remove("hidden");
    } else {
      hoverPill.classList.add("hidden");
    }
  });

  canvas.addEventListener("mouseleave", () => {
    hoveredZone = null;
    hoverPill.classList.add("hidden");
  });

  canvas.addEventListener("click", () => {
    if (hoveredZone && hoveredZone.action) hoveredZone.action();
  });

  function escHtml(s) {
    return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function computeTargetCoords(p, stationPeersIndex) {
    if (p.station === "nap_zone") {
      const spot = NAP_SPOTS[stationPeersIndex % NAP_SPOTS.length];
      return { tx: spot.nx * canvas.width, ty: spot.ny * canvas.height };
    }
    if (p.station === "lounge") {
      const spot = LOUNGE_SPOTS[stationPeersIndex % LOUNGE_SPOTS.length];
      return { tx: spot.nx * canvas.width, ty: spot.ny * canvas.height };
    }
    const z = ZONES[p.station] || ZONES.desk_qwen;
    // Spread multiple sub-agents cleanly if sharing a station
    const jitterX = stationPeersIndex === 0 ? 0 : (stationPeersIndex % 2 === 1 ? -46 : 46);
    const jitterY = stationPeersIndex === 0 ? 0 : 18;
    return { tx: z.nx * canvas.width + jitterX, ty: z.ny * canvas.height + jitterY };
  }

  function syncSprites(presenceList) {
    const seen = new Set();
    const stationCounts = {};

    for (const p of presenceList || []) {
      seen.add(p.agent_id);
      const idx = stationCounts[p.station] || 0;
      stationCounts[p.station] = idx + 1;
      const { tx, ty } = computeTargetCoords(p, idx);
      const prof = p.profile || {};

      let sp = sprites.get(p.agent_id);
      if (!sp) {
        // Ephemeral sub-agents enter smoothly from the front doorway!
        const startX = prof.is_ephemeral ? ZONES.door.nx * canvas.width : tx;
        const startY = prof.is_ephemeral ? ZONES.door.ny * canvas.height : ty;
        sp = {
          id: p.agent_id,
          x: startX,
          y: startY,
          tx,
          ty,
          state: p.state,
          station: p.station,
          bubble: p.bubble || "Zzz...",
          name: prof.creature_name || p.agent_id,
          species: prof.species || "hamster",
          color: prof.color || "#f497a9",
          accent: prof.accent || "#fff0f3",
          accessory: prof.accessory || "",
          isEphemeral: Boolean(prof.is_ephemeral),
          spawnPulse: prof.is_ephemeral ? 1.0 : 0.0,
        };
        sprites.set(p.agent_id, sp);
      } else {
        sp.tx = tx;
        sp.ty = ty;
        sp.state = p.state;
        sp.station = p.station;
        sp.bubble = p.bubble || (p.state === "sleeping" ? "Zzz..." : "Working...");
        sp.name = prof.creature_name || sp.name;
      }
    }

    // Remove despawned sub-agents
    for (const id of Array.from(sprites.keys())) {
      if (!seen.has(id)) sprites.delete(id);
    }
  }

  const ORCH_LABELS = {
    deterministic: "🦉 Pip: Deterministic (0 tok)",
    "llm-qwen": "🦉 Pip: Local Qwen Planner",
    "llm-gemini": "🦉 Pip: Gemini Low Planner",
  };

  function renderPanels(data) {
    officeSubtitle.textContent = `${data.office.name} · ${data.office.workspace_path}`;
    kgStatsPill.textContent = `${data.kg.total_files} files · ${data.kg.total_symbols} symbols`;
    const orchMode = data.office.orchestrator_mode || "deterministic";
    orchBadge.textContent = ORCH_LABELS[orchMode] || ORCH_LABELS.deterministic;

    document.querySelectorAll(".mode-card").forEach((c) => {
      c.classList.toggle("active", c.dataset.mode === orchMode);
    });

    syncSprites(data.presence);

    const awake = (data.presence || []).filter((p) => p.state !== "sleeping").length;
    awakeCount.textContent = `${awake} awake · ${(data.presence || []).length} in office`;

    // Roster chips
    crewStrip.innerHTML = (data.presence || []).map((p) => {
      const prof = p.profile || {};
      const isAwake = p.state !== "sleeping";
      const subTag = prof.is_ephemeral ? " ✨sub" : "";
      return `<span class="crew-chip ${isAwake ? "awake" : ""}">
        <span class="crew-dot" style="background:${prof.color || "#ccc"}"></span>
        ${escHtml(prof.creature_name || p.agent_id)}${subTag}
        <span class="tag">${escHtml(p.state)}</span>
      </span>`;
    }).join("");

    // Chat Feed
    chatFeed.innerHTML = (data.messages || []).length
      ? data.messages.map((m) => `
        <div class="chat-bubble ${m.msg_type === "worker_done" ? "worker-done" : ""}">
          <div class="chat-head">
            <span class="chat-sender">${escHtml(m.sender)} → ${escHtml(m.recipient)}</span>
            <span>${escHtml(m.msg_type)}</span>
          </div>
          <div class="chat-body">${escHtml(m.body)}</div>
        </div>`).join("")
      : `<div class="chat-bubble"><div class="chat-body" style="color:#7c6b5a">The studio is peaceful and quiet. Send Pip a directive below, or click <b>✨ Demo Crew</b> to watch sub-agents walk in!</div></div>`;
    chatFeed.scrollTop = chatFeed.scrollHeight;

    // Leases
    leaseList.innerHTML = (data.leases || []).length
      ? data.leases.map((l) => `<span class="soft-chip">🔒 ${escHtml(l.path_key)} (${escHtml(l.holder_agent)})</span>`).join("")
      : `<span class="soft-chip">No active write locks</span>`;

    // Tasks
    taskList.innerHTML = (data.tasks || []).length
      ? data.tasks.map((t) => `
        <div class="mini-card">
          <div class="chat-head"><strong>${escHtml(t.title)}</strong><span>${escHtml(t.assigned_agent)} · ${escHtml(t.status)}</span></div>
          ${t.result_summary ? `<div style="font-size:11.5px;color:#4a6b54">${escHtml(t.result_summary.slice(0, 140))}</div>` : ""}
        </div>`).join("")
      : `<div class="helper-text">No tasks yet.</div>`;

    // Milestones
    milestoneList.innerHTML = (data.milestones || []).map((m) => `
      <div class="mini-card">
        <div class="chat-head"><strong>${m.status === "done" ? "✅" : "🧭"} ${escHtml(m.title)}</strong><span>${escHtml(m.kind)}</span></div>
        ${m.details ? `<div class="helper-text">${escHtml(m.details)}</div>` : ""}
      </div>`).join("");
  }

  async function loadDoctor() {
    const res = await fetch("/api/doctor");
    const doc = await res.json();
    const items = [
      ["Local Qwen API", Boolean(doc.qwen_server?.reachable)],
      ["qwen CLI", Boolean(doc.clis?.qwen?.available)],
      ["codex CLI", Boolean(doc.clis?.codex?.available)],
      ["gemini (agy) CLI", Boolean(doc.clis?.gemini?.available)],
    ];
    doctorBox.innerHTML = items.map(([label, ok]) =>
      `<div class="doc-item"><span>${label}</span><span class="${ok ? "doc-ok" : "doc-bad"}">${ok ? "Ready" : "Offline"}</span></div>`
    ).join("");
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
    sprites.clear();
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
    ["presence", "worker_spawned", "worker_despawned", "message", "task_created", "task_updated", "milestone", "kg_indexed", "run_updated", "orchestrator_mode"].forEach((ev) => {
      sse.addEventListener(ev, refresh);
    });
  }

  officeSelect.addEventListener("change", () => selectOffice(officeSelect.value));
  document.getElementById("btnReindex").addEventListener("click", async () => {
    if (!currentOfficeId) return;
    await fetch(`/api/offices/${currentOfficeId}/index`, { method: "POST" });
    await selectOffice(currentOfficeId);
  });
  document.getElementById("btnDemo").addEventListener("click", async () => {
    if (!currentOfficeId) return;
    await fetch(`/api/offices/${currentOfficeId}/demo`, { method: "POST" });
  });
  document.getElementById("btnRefreshDoctor").addEventListener("click", loadDoctor);

  document.querySelectorAll(".mode-card").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!currentOfficeId) return;
      await fetch(`/api/offices/${currentOfficeId}/orchestrator`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: btn.dataset.mode }),
      });
    });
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
    kgPacketBox.textContent = `${data.context_packet.packet}\n\n(~${data.context_packet.est_tokens} est. tokens · ${data.context_packet.matched_count} hits)`;
    window.CritterKGView.highlightFiles(data.context_packet.matched_files);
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
    if (!data.ok) { alert(data.error || "Could not create office."); return; }
    dlg.close();
    await loadCity(data.office.office_id);
  });

  // --- Cozy Illustrated Sprite Renderer ---
  function drawRoundBox(x, y, w, h, r, fill, stroke, lw = 1.6) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
  }

  function drawScene(t) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (bgReady) {
      ctx.drawImage(bgImg, 0, 0, canvas.width, canvas.height);
    } else {
      ctx.fillStyle = "#f4e8d6";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }

    // Soft glowing screen animation on desks where a critter is actively coding/reviewing
    for (const [zid, z] of Object.entries(ZONES)) {
      if (!z.screen) continue;
      const workingHere = Array.from(sprites.values()).some(
        (sp) => sp.station === zid && (sp.state === "coding" || sp.state === "reviewing")
      );
      if (workingHere) {
        const [sx, sy, sw, sh] = z.screen;
        const pulse = 0.45 + 0.25 * Math.sin(t * 5);
        drawRoundBox(
          sx * canvas.width, sy * canvas.height, sw * canvas.width, sh * canvas.height,
          4, `rgba(126, 224, 178, ${pulse})`, null
        );
      }
    }

    // Soft highlight ring when user hovers a clickable furniture zone
    if (hoveredZone) {
      const [x1, y1, x2, y2] = hoveredZone.hit;
      drawRoundBox(
        x1 * canvas.width, y1 * canvas.height,
        (x2 - x1) * canvas.width, (y2 - y1) * canvas.height,
        16, "rgba(255, 248, 226, 0.16)", "rgba(230, 157, 62, 0.72)", 2.2
      );
    }

    // Sort sprites top-to-bottom (painter's depth order!)
    const ordered = Array.from(sprites.values()).sort((a, b) => a.y - b.y);
    for (const sp of ordered) {
      drawCritter(sp, t);
    }
    // Draw speech bubbles on top layer so they are never hidden behind another critter
    for (const sp of ordered) {
      drawBubble(sp, t);
    }
  }

  function drawCritter(sp, t) {
    const dist = Math.hypot(sp.tx - sp.x, sp.ty - sp.y);
    const walking = dist > 3;
    const sleeping = sp.state === "sleeping";
    const bob = walking ? Math.abs(Math.sin(t * 13)) * 9 : sleeping ? Math.sin(t * 2.2) * 1.4 : Math.sin(t * 4.5) * 3;
    const cx = sp.x;
    const cy = sp.y - bob;
    const R = 24;

    // Sparkle entrance pulse for newly spawned sub-agents
    if (sp.spawnPulse > 0.02) {
      sp.spawnPulse *= 0.94;
      ctx.beginPath();
      ctx.arc(cx, cy, R + (1 - sp.spawnPulse) * 34, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(240, 182, 90, ${sp.spawnPulse})`;
      ctx.lineWidth = 3;
      ctx.stroke();
    }

    // Warm floor shadow
    ctx.fillStyle = "rgba(66, 46, 26, 0.22)";
    ctx.beginPath();
    ctx.ellipse(sp.x, sp.y + R - 2, R * 0.92, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    // Ears / Frills / Species silhouette
    ctx.fillStyle = sp.color;
    ctx.strokeStyle = "#4d392b";
    ctx.lineWidth = 2.2;
    if (sp.species === "bunny") {
      [-9, 9].forEach((dx, i) => {
        ctx.beginPath();
        ctx.ellipse(cx + dx, cy - R - 6, 6.5, 16, i === 0 ? -0.18 : 0.18, 0, Math.PI * 2);
        ctx.fill(); ctx.stroke();
      });
    } else if (sp.species === "fox" || sp.species === "shiba" || sp.species === "cat") {
      [-1, 1].forEach((dir) => {
        ctx.beginPath();
        ctx.moveTo(cx + dir * 18, cy - 10);
        ctx.lineTo(cx + dir * 13, cy - R - 11);
        ctx.lineTo(cx + dir * 3, cy - 17);
        ctx.closePath(); ctx.fill(); ctx.stroke();
      });
    } else if (sp.species === "frog") {
      [-11, 11].forEach((dx) => {
        ctx.beginPath(); ctx.arc(cx + dx, cy - R + 5, 9, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      });
    } else if (sp.species === "axolotl") {
      ctx.strokeStyle = "#de7a93"; ctx.lineWidth = 3.2;
      [-1, 1].forEach((dir) => {
        [-7, 0, 7].forEach((dy) => {
          ctx.beginPath(); ctx.moveTo(cx + dir * (R - 2), cy + dy); ctx.lineTo(cx + dir * (R + 10), cy + dy - 3); ctx.stroke();
        });
      });
      ctx.strokeStyle = "#4d392b"; ctx.lineWidth = 2.2;
    } else if (sp.species === "owl") {
      [-1, 1].forEach((dir) => {
        ctx.beginPath();
        ctx.moveTo(cx + dir * 16, cy - 14);
        ctx.lineTo(cx + dir * 22, cy - R - 6);
        ctx.lineTo(cx + dir * 6, cy - 19);
        ctx.closePath(); ctx.fill(); ctx.stroke();
      });
    } else {
      // Hamster / red panda / penguin round ears
      [-16, 16].forEach((dx) => {
        ctx.beginPath(); ctx.arc(cx + dx, cy - 17, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      });
    }

    // Chubby body
    ctx.fillStyle = sp.color;
    ctx.beginPath();
    ctx.ellipse(cx, cy, R, R * 0.92, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Soft cream tummy patch
    ctx.fillStyle = sp.accent;
    ctx.beginPath();
    ctx.ellipse(cx, cy + 7, R * 0.56, R * 0.44, 0, 0, Math.PI * 2);
    ctx.fill();

    // Cute tiny paws
    const pawLift = (sp.state === "coding" || sp.state === "reviewing") ? Math.sin(t * 18) * 3 : 0;
    ctx.fillStyle = sp.accent;
    ctx.beginPath(); ctx.arc(cx - 12, cy + 12 + pawLift, 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx + 12, cy + 12 - pawLift, 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

    // Eyes & expression
    ctx.strokeStyle = "#3c2f24";
    ctx.fillStyle = "#3c2f24";
    ctx.lineWidth = 2.1;
    const blink = !sleeping && Math.sin(t * 0.9 + cx) > 0.985;
    if (sleeping || blink) {
      [-8, 8].forEach((dx) => {
        ctx.beginPath();
        ctx.arc(cx + dx, cy - 4, 4, 0.1 * Math.PI, 0.9 * Math.PI);
        ctx.stroke();
      });
    } else {
      [-8, 8].forEach((dx) => {
        ctx.beginPath(); ctx.arc(cx + dx, cy - 4, 3.4, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.beginPath(); ctx.arc(cx + dx - 1.1, cy - 5.2, 1.2, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#3c2f24";
      });
    }

    // Rosy cheeks
    ctx.fillStyle = "rgba(235, 118, 140, 0.42)";
    ctx.beginPath(); ctx.ellipse(cx - 14, cy + 1, 4.2, 2.6, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(cx + 14, cy + 1, 4.2, 2.6, 0, 0, Math.PI * 2); ctx.fill();

    // Tiny beak / nose
    if (sp.species === "owl" || sp.species === "penguin") {
      ctx.fillStyle = "#e69d3e";
      ctx.beginPath(); ctx.moveTo(cx - 3.5, cy - 1); ctx.lineTo(cx + 3.5, cy - 1); ctx.lineTo(cx, cy + 4); ctx.closePath(); ctx.fill();
    } else {
      ctx.fillStyle = "#5c4333";
      ctx.beginPath(); ctx.ellipse(cx, cy, 2.4, 1.8, 0, 0, Math.PI * 2); ctx.fill();
    }

    // Accessory charm
    if (sp.accessory === "glasses") {
      ctx.strokeStyle = "#594433"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(cx - 8, cy - 4, 6, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.arc(cx + 8, cy - 4, 6, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx - 2, cy - 4); ctx.lineTo(cx + 2, cy - 4); ctx.stroke();
    } else if (sp.accessory === "leaf") {
      ctx.fillStyle = "#5c916d";
      ctx.beginPath(); ctx.ellipse(cx + 4, cy - R - 2, 7, 3.5, -0.5, 0, Math.PI * 2); ctx.fill();
    } else if (sp.accessory === "star") {
      ctx.fillStyle = "#f4c44e";
      ctx.beginPath(); ctx.arc(cx + 13, cy - 16, 4.5, 0, Math.PI * 2); ctx.fill();
    }

    // Drifting floating Zzz when sleeping
    if (sleeping) {
      const drift = (t * 14) % 18;
      ctx.fillStyle = `rgba(110, 92, 76, ${1 - drift / 18})`;
      ctx.font = "700 12px Segoe UI, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("z", cx + 18 + drift * 0.3, cy - 14 - drift);
    }

    // Floating tiny KG dots when reading file cabinets
    if (sp.state === "reading_kg") {
      ctx.fillStyle = "#5c916d";
      for (let i = 0; i < 3; i++) {
        const a = t * 3 + i * 2.1;
        ctx.beginPath();
        ctx.arc(cx + Math.cos(a) * 30, cy - 16 + Math.sin(a) * 8, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Crisp name pill cleanly beneath paws
    ctx.font = "700 11.5px Segoe UI, sans-serif";
    const nw = ctx.measureText(sp.name).width + 14;
    drawRoundBox(cx - nw / 2, sp.y + R + 3, nw, 19, 9, "rgba(255, 253, 249, 0.94)", "#d8c6b0", 1.2);
    ctx.fillStyle = "#3c2f24";
    ctx.textAlign = "center";
    ctx.fillText(sp.name, cx, sp.y + R + 16);
  }

  function drawBubble(sp, t) {
    if (sp.state === "sleeping" && !sp.isEphemeral && sp.id !== "orchestrator") return; // Keep nap zone peaceful & clean!
    const text = sp.bubble.length > 38 ? sp.bubble.slice(0, 37) + "…" : sp.bubble;
    ctx.font = "600 12px Segoe UI, sans-serif";
    const tw = Math.min(280, Math.max(64, ctx.measureText(text).width + 22));
    const bx = Math.max(18, Math.min(canvas.width - tw - 18, sp.x - tw / 2));
    const by = Math.max(12, sp.y - 68);

    const awake = sp.state !== "sleeping";
    drawRoundBox(bx, by, tw, 27, 13, awake ? "rgba(255, 253, 249, 0.97)" : "rgba(255, 251, 244, 0.88)", awake ? sp.color : "#d8c6b0", awake ? 2 : 1.3);
    ctx.fillStyle = "#3c2f24";
    ctx.textAlign = "center";
    ctx.fillText(text, bx + tw / 2, by + 18);
  }

  function loop(ms) {
    const t = ms / 1000;
    for (const sp of sprites.values()) {
      sp.x += (sp.tx - sp.x) * 0.1;
      sp.y += (sp.ty - sp.y) * 0.1;
    }
    drawScene(t);
    requestAnimationFrame(loop);
  }

  window.CritterKGView.init();
  requestAnimationFrame(loop);
  loadCity();
})();
