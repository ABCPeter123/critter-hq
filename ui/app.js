(() => {
  const byId = id => document.getElementById(id);
  const canvas = byId("officeCanvas");
  const ctx = canvas.getContext("2d");
  const hoverPill = byId("hoverPill");
  const officeSelect = byId("officeSelect");
  const officeSubtitle = byId("officeSubtitle");
  const kgStatsPill = byId("kgStatsPill");
  const orchBadge = byId("orchBadge");
  const awakeCount = byId("awakeCount");
  const crewStrip = byId("crewStrip");
  const chatFeed = byId("chatFeed");
  const typingRow = byId("typingRow");
  const taskList = byId("taskList");
  const milestoneList = byId("milestoneList");
  const leaseList = byId("leaseList");
  const providerRulesBox = byId("providerRulesBox");
  const taskRoutingBox = byId("taskRoutingBox");
  const kgOverlay = byId("kgOverlay");
  const kgPacketBox = byId("kgPacketBox");

  const bgImg = new Image();
  let bgReady = false;
  bgImg.onload = () => { bgReady = true; };
  bgImg.src = "/assets/office-bg.jpg";

  let currentOfficeId = null;
  let currentThreadId = "general";
  let currentThreads = [];
  let chatViewMode = "thread";
  let threadSearchQuery = "";
  let selectedNewEmoji = "🚀";
  let currentSettings = null;
  let lastOfficeState = null;
  let modelCatalog = null;
  let sse = null;
  let hoveredZone = null;
  const building = byId("building");
  const expandedNotes = new Set();

  const rooms = byId("rooms");
  const elevator = byId("elevator");
  const floors = new Map();
  const MAX_OFFICES_PER_FLOOR = 4;
  let currentFloorKey = 0;
  let elevatorTimer = null;
  let elevatorRideCursor = null;
  let doorHoverProgress = 0;


  const chatInboxView = byId("chatInboxView");
  const chatThreadView = byId("chatThreadView");
  const igOfficeHandle = byId("igOfficeHandle");
  const igThreadSearch = byId("igThreadSearch");
  const igNotesStrip = byId("igNotesStrip");
  const igThreadCount = byId("igThreadCount");
  const igThreadList = byId("igThreadList");
  const activeThreadAvatar = byId("activeThreadAvatar");
  const activeThreadTitle = byId("activeThreadTitle");
  const activeThreadSub = byId("activeThreadSub");

  function scrollChatToBottom() {
    if (!chatFeed) return;
    const apply = () => {
      chatFeed.scrollTop = chatFeed.scrollHeight;
    };
    apply();
    requestAnimationFrame(apply);
  }

  function setChatView(mode) {
    chatViewMode = mode === "inbox" ? "inbox" : "thread";
    chatInboxView.classList.toggle("hidden", chatViewMode !== "inbox");
    chatThreadView.classList.toggle("hidden", chatViewMode === "inbox");
    if (chatViewMode === "thread") {
      if (lastOfficeState?.office?.office_id === currentOfficeId) rememberVisibleReports(lastOfficeState);
      scrollChatToBottom();
    } else {
      updateUnreadIndicators();
    }
  }

  function formatAgo(iso) {
    if (!iso) return "";
    const diff = Math.max(0, Math.floor((Date.now() - Date.parse(iso)) / 1000));
    if (!Number.isFinite(diff)) return "";
    if (diff < 60) return "now";
    if (diff < 3600) return `${Math.floor(diff / 60)}m`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h`;
    return `${Math.floor(diff / 86400)}d`;
  }

  function smartPreview(str, max = 120) {
    const s = String(str || "").trim();
    if (s.length <= max) return s;
    const cut = s.slice(0, max - 1);
    const sp = cut.lastIndexOf(" ");
    return (sp > max * 0.6 ? cut.slice(0, sp) : cut) + "…";
  }

  function renderBossMessage(raw) {
    const tokens = [];
    const cleaned = String(raw || "").replace(/\n?\[Attached image:[^\]]+\]/gi, "").trim();
    const withImgs = cleaned.replace(/!\[([^\]]*)\]\((\/api\/offices\/[^)\s]+\/uploads\/[^)\s]+)\)/g, (_, alt, url) => {
      tokens.push(`<a class="chat-upload-link" href="${escHtml(url)}" target="_blank" rel="noopener"><img class="chat-upload-img" src="${escHtml(url)}" alt="${escHtml(alt || "Uploaded image")}" /></a>`);
      return `\u0000I${tokens.length - 1}\u0000`;
    });
    return escHtml(withImgs).replace(/\u0000I(\d+)\u0000/g, (_, i) => tokens[Number(i)]);
  }

  function renderInlineMd(raw) {
    const tokens = [];
    let s = escHtml(raw).replace(/`([^`\n]+)`/g, (_, code) => {
      tokens.push(`<code class="md-code">${code}</code>`);
      return `\u0000T${tokens.length - 1}\u0000`;
    });
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a class="md-link" href="$2" target="_blank" rel="noopener">$1</a>');
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    return s.replace(/\u0000T(\d+)\u0000/g, (_, i) => tokens[Number(i)]);
  }

  function renderMarkdown(raw) {
    const src = String(raw || "").replace(/\r\n/g, "\n").trim();
    if (!src) return "";
    const blocks = [];
    const fenced = src.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const lbl = (lang || "code").toLowerCase();
      const body = code.replace(/\n$/, "");
      blocks.push(
        `<div class="md-pre"><div class="md-pre-head"><span class="md-lang">${escHtml(lbl)}</span>` +
        `<button type="button" class="md-copy-btn" data-copy="1">Copy</button></div>` +
        `<pre><code>${escHtml(body)}</code></pre></div>`
      );
      return `\n\u0001B${blocks.length - 1}\u0001\n`;
    });

    const out = [];
    let listTag = null;
    const closeList = () => { if (listTag) { out.push(`</${listTag}>`); listTag = null; } };
    for (const line of fenced.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) { closeList(); continue; }
      const bMatch = trimmed.match(/^\u0001B(\d+)\u0001$/);
      if (bMatch) { closeList(); out.push(blocks[Number(bMatch[1])]); continue; }
      const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        closeList();
        const lvl = Math.min(3, hMatch[1].length);
        out.push(`<div class="md-h${lvl}">${renderInlineMd(hMatch[2])}</div>`);
        continue;
      }
      if (/^---+$/.test(trimmed)) { closeList(); out.push('<hr class="md-hr"/>'); continue; }
      const qMatch = trimmed.match(/^>\s?(.*)$/);
      if (qMatch) { closeList(); out.push(`<div class="md-quote">${renderInlineMd(qMatch[1])}</div>`); continue; }
      const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        if (listTag !== "ul") { closeList(); listTag = "ul"; out.push('<ul class="md-list">'); }
        out.push(`<li>${renderInlineMd(ulMatch[1])}</li>`);
        continue;
      }
      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        if (listTag !== "ol") { closeList(); listTag = "ol"; out.push('<ol class="md-list">'); }
        out.push(`<li>${renderInlineMd(olMatch[1])}</li>`);
        continue;
      }
      closeList();
      out.push(`<p class="md-p">${renderInlineMd(trimmed)}</p>`);
    }
    closeList();
    return `<div class="md-body">${out.join("")}</div>`;
  }

  function formatAssignee(raw) {
    const parts = String(raw || "").split("|");
    const names = { qwen: "🐹 Mochi", codex: "🦊 Bolt", gemini: "🐰 Nova", claude: "🐱 Sage", orchestrator: "🦉 Pip" };
    const who = names[parts[0]] || parts[0] || "Agent";
    const mod = parts[1] ? ` · ${parts[1]}` : "";
    const eff = parts[2] && parts[2] !== "local" ? ` (${parts[2]})` : "";
    return `${who}${mod}${eff}`;
  }

  // Furniture coordinates mapped to office-bg.jpg
  const ZONES = {
    boss_desk:   { nx: 0.50, ny: 0.26, hit: [0.40, 0.19, 0.60, 0.42], label: "🦉 Boss Desk — Pip (Click to tune Crew & Routing)", action: () => setActiveTab("orch") },
    cabinet:     { nx: 0.25, ny: 0.39, hit: [0.16, 0.16, 0.37, 0.40], label: "🗄️ KG File Cabinets — Click to open Visual Knowledge Graph!", action: () => openVisualKG() },
    whiteboard:  { nx: 0.66, ny: 0.37, hit: [0.60, 0.11, 0.72, 0.29], label: "📋 Milestone Corkboard — Click for Tasks & Roadmap", action: () => setActiveTab("board") },
    desk_qwen:   { nx: 0.20, ny: 0.60, hit: [0.11, 0.40, 0.30, 0.66], label: "🐹 Coding Desk 1 (Local Qwen / Workers)", action: () => setActiveTab("chat"), screen: [0.174, 0.417, 0.062, 0.064] },
    desk_codex:  { nx: 0.50, ny: 0.65, hit: [0.41, 0.45, 0.59, 0.71], label: "🦊 Coding Desk 2 (Codex / Workers)", action: () => setActiveTab("chat"), screen: [0.468, 0.466, 0.064, 0.064] },
    desk_gemini: { nx: 0.80, ny: 0.60, hit: [0.70, 0.40, 0.89, 0.66], label: "🐰 Coding Desk 3 (Gemini / Workers)", action: () => setActiveTab("chat"), screen: [0.761, 0.417, 0.064, 0.064] },
    lounge:      { nx: 0.23, ny: 0.78, hit: [0.10, 0.69, 0.36, 0.92], label: "💬 Groupchat Lounge — Click for Lounge Chat", action: () => setActiveTab("chat") },
    nap_zone:    { nx: 0.76, ny: 0.78, hit: [0.66, 0.70, 0.93, 0.92], label: "🌙 Cozy Nap Cushions (Sleeping Crew)", action: () => setActiveTab("chat") },
    door: { nx: 0.5, ny: 0.93, hit: [0.435, 0.85, 0.565, 1.0], label: "🚪 Exit Door — Step out to Floor Hallway", action: () => openFloorView() },
  };

  const OVERFLOW_LAPTOP_SPOTS = [
    { nx: 0.355, ny: 0.54 },
    { nx: 0.645, ny: 0.54 },
    { nx: 0.41,  ny: 0.81 },
    { nx: 0.59,  ny: 0.81 },
  ];

  const NAP_SPOTS = [
    { nx: 0.73, ny: 0.755 },
    { nx: 0.83, ny: 0.745 },
    { nx: 0.725, ny: 0.845 },
    { nx: 0.835, ny: 0.845 },
  ];

  const LOUNGE_SPOTS = [
    { nx: 0.145, ny: 0.81 },
    { nx: 0.32, ny: 0.815 },
    { nx: 0.23, ny: 0.74 },
  ];

  const sprites = new Map();

  function setActiveTab(name) {
    document.querySelectorAll(".seg-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${name}`));
    if (name === "chat" && chatViewMode === "thread") {
      if (lastOfficeState?.office?.office_id === currentOfficeId) rememberVisibleReports(lastOfficeState);
      scrollChatToBottom();
    }
  }
  document.querySelectorAll(".seg-tab").forEach((b) => b.addEventListener("click", () => setActiveTab(b.dataset.tab)));

  function openVisualKG() {
    if (!currentOfficeId) return;
    kgOverlay.classList.remove("hidden");
    window.CritterKGView.loadGraph(currentOfficeId);
  }
  byId("btnVisualKG").addEventListener("click", openVisualKG);
  byId("btnCloseKG").addEventListener("click", () => kgOverlay.classList.add("hidden"));
  kgOverlay.addEventListener("click", (e) => { if (e.target === kgOverlay) kgOverlay.classList.add("hidden"); });

  byId("btnMonitor").addEventListener("click", () => {
    if (currentOfficeId) window.CritterMonitorView.open(currentOfficeId);
  });
  byId("btnCloseMonitor").addEventListener("click", () => window.CritterMonitorView.close());
  byId("monitorOverlay").addEventListener("click", (e) => {
    if (e.target.id === "monitorOverlay") window.CritterMonitorView.close();
  });

  byId("btnTerminal").addEventListener("click", () => {
    if (currentOfficeId) window.CritterTerminalView.open(currentOfficeId);
  });
  byId("btnCloseTerminal").addEventListener("click", () => window.CritterTerminalView.close());
  byId("terminalOverlay").addEventListener("click", (e) => {
    if (e.target.id === "terminalOverlay") window.CritterTerminalView.close();
  });

  function getNormalizedPoint(ev) {
    const rect = canvas.getBoundingClientRect();
    return { nx: (ev.clientX - rect.left) / rect.width, ny: (ev.clientY - rect.top) / rect.height };
  }
  canvas.addEventListener("mousemove", (ev) => {
    const { nx, ny } = getNormalizedPoint(ev);
    let found = null;
    for (const [id, z] of Object.entries(ZONES)) {
      const [x1, y1, x2, y2] = z.hit;
      if (nx >= x1 && nx <= x2 && ny >= y1 && ny <= y2) { found = { id, ...z }; break; }
    }
    hoveredZone = found;
    canvas.style.cursor = found ? "pointer" : "default";
    if (found) { hoverPill.textContent = found.label; hoverPill.classList.remove("hidden"); }
    else hoverPill.classList.add("hidden");
  });
  canvas.addEventListener("mouseleave", () => { hoveredZone = null; canvas.style.cursor = "default"; hoverPill.classList.add("hidden"); });
  canvas.addEventListener("click", () => { if (hoveredZone && hoveredZone.action) hoveredZone.action(); });

  function escHtml(s) {
    return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function avatarSvg(senderName) {
    const lower = String(senderName || "").toLowerCase();
    let color = "#f0b65a", accent = "#fff5df", ears = "owl";
    if (lower.includes("boss") || lower === "you") { color = "#e69d3e"; accent = "#fff5e4"; ears = "crown"; }
    else if (lower.includes("mochi") || lower.includes("qwen") || lower.includes("waffle")) { color = "#f497a9"; accent = "#fff0f3"; ears = "round"; }
    else if (lower.includes("bolt") || lower.includes("codex") || lower.includes("biscuit") || lower.includes("clover")) { color = "#6ec4db"; accent = "#eaf9fd"; ears = "pointy"; }
    else if (lower.includes("nova") || lower.includes("gemini")) { color = "#b592e8"; accent = "#f5edff"; ears = "bunny"; }
    else if (lower.includes("sage") || lower.includes("claude")) { color = "#e29568"; accent = "#fff2e8"; ears = "pointy"; }
    else if (lower.includes("pebble") || lower.includes("sprout")) { color = "#8bd3a8"; accent = "#ebf9f0"; ears = "frog"; }
    else if (lower.includes("yuzu") || lower.includes("boba")) { color = "#ee9b7a"; accent = "#fff1ea"; ears = "round"; }

    const pair = shape => shape + `<g transform="translate(32) scale(-1 1)">${shape}</g>`;
    const ear = {
      bunny: '<ellipse cx="11" cy="6" rx="2.5" ry="6"/>',
      pointy: '<polygon points="7,12 9,3 14,10"/>',
      crown: '<polygon points="10,9 12,4 16,7 20,4 22,9" fill="#f7d060"/>',
    };
    return `<svg width="32" height="32" viewBox="0 0 32 32">
      <g fill="${color}" stroke="#4d392b" stroke-width="1.2">
        ${ears === "crown" ? ear.crown : pair(ear[ears] || '<circle cx="9" cy="9" r="3.8"/>')}
        <circle cx="16" cy="18" r="10"/>
      </g>
      <ellipse cx="16" cy="21" rx="5.5" ry="4" fill="${accent}"/>
      ${pair('<circle cx="12.5" cy="16" r="1.5" fill="#3c2f24"/><circle cx="10" cy="18.5" r="1.6" fill="#eb768c" opacity=".45"/>')}
    </svg>`;
  }

  function syncSprites(presenceList) {
    const seen = new Set();
    const deskUsed = { desk_qwen: false, desk_codex: false, desk_gemini: false };
    let overflowIdx = 0;
    const stationCounts = {};

    for (const p of presenceList || []) {
      seen.add(p.agent_id);
      const prof = p.profile || {};
      let tx, ty;
      let popupLaptop = false;

      if (p.station === "nap_zone") {
        const idx = stationCounts.nap_zone || 0;
        stationCounts.nap_zone = idx + 1;
        const spot = NAP_SPOTS[idx % NAP_SPOTS.length];
        tx = spot.nx * canvas.width;
        ty = spot.ny * canvas.height;
      } else if (p.station === "lounge") {
        const idx = stationCounts.lounge || 0;
        stationCounts.lounge = idx + 1;
        const spot = LOUNGE_SPOTS[idx % LOUNGE_SPOTS.length];
        tx = spot.nx * canvas.width;
        ty = spot.ny * canvas.height;
      } else if (p.station.startsWith("desk_")) {
        // Assign the preferred desk if free; else assign any open desk; else spawn a cozy folding laptop!
        let chosenDesk = null;
        if (!deskUsed[p.station]) {
          chosenDesk = p.station;
        } else {
          for (const d of ["desk_qwen", "desk_codex", "desk_gemini"]) {
            if (!deskUsed[d]) { chosenDesk = d; break; }
          }
        }
        if (chosenDesk) {
          deskUsed[chosenDesk] = true;
          tx = ZONES[chosenDesk].nx * canvas.width;
          ty = ZONES[chosenDesk].ny * canvas.height;
        } else {
          const spot = OVERFLOW_LAPTOP_SPOTS[overflowIdx % OVERFLOW_LAPTOP_SPOTS.length];
          overflowIdx += 1;
          tx = spot.nx * canvas.width;
          ty = spot.ny * canvas.height;
          popupLaptop = true;
        }
      } else {
        const idx = stationCounts[p.station] || 0;
        stationCounts[p.station] = idx + 1;
        const z = ZONES[p.station] || ZONES.boss_desk;
        const jitterX = idx === 0 ? 0 : (idx % 2 === 1 ? -46 : 46);
        tx = z.nx * canvas.width + jitterX;
        ty = z.ny * canvas.height + (idx === 0 ? 0 : 14);
      }

      let sp = sprites.get(p.agent_id);
      const isWorking = ["coding", "reading_kg", "reviewing", "waking"].includes(p.state);
      const updatedMs = p.updated_at ? Date.parse(p.updated_at) : Date.now();
      if (!sp) {
        const startX = prof.is_ephemeral ? ZONES.door.nx * canvas.width : tx;
        const startY = prof.is_ephemeral ? ZONES.door.ny * canvas.height : ty;
        sp = {
          id: p.agent_id, x: startX, y: startY, tx, ty,
          state: p.state, station: p.station, bubble: p.bubble || "Zzz...",
          name: prof.creature_name || p.agent_id,
          species: prof.species || "hamster",
          color: prof.color || "#f497a9",
          accent: prof.accent || "#fff0f3",
          accessory: prof.accessory || "",
          isEphemeral: Boolean(prof.is_ephemeral),
          popupLaptop,
          workStartMs: isWorking ? (Number.isFinite(updatedMs) ? updatedMs : Date.now()) : 0,
          activeTaskId: p.active_task_id || null,
          spawnPulse: prof.is_ephemeral ? 1.0 : 0.0,
        };
        sprites.set(p.agent_id, sp);
      } else {
        const wasWorking = ["coding", "reading_kg", "reviewing", "waking"].includes(sp.state);
        if (isWorking && (!wasWorking || (p.active_task_id && p.active_task_id !== sp.activeTaskId))) {
          sp.workStartMs = Date.now();
        } else if (!isWorking) {
          sp.workStartMs = 0;
        }
        sp.activeTaskId = p.active_task_id || null;
        sp.tx = tx; sp.ty = ty; sp.state = p.state; sp.station = p.station;
        sp.bubble = p.bubble || (p.state === "sleeping" ? "Zzz..." : "Working...");
        sp.name = prof.creature_name || sp.name;
        sp.popupLaptop = popupLaptop;
      }
    }
    for (const id of Array.from(sprites.keys())) {
      if (!seen.has(id)) sprites.delete(id);
    }
  }

  async function saveSettingsPatch(patch) {
    if (!currentOfficeId) return;
    const res = await fetch(`/api/offices/${currentOfficeId}/settings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const data = await res.json();
    if (data.ok) {
      currentSettings = data.settings;
      renderPipControls();
    }
  }

  function renderPipControls() {
    if (!currentSettings || !modelCatalog) return;
    const adaptiveOn = currentSettings.tuning?.adaptive_effort !== false;
    const enhanceOn = currentSettings.tuning?.enhance_prompts !== false;
    const provMeta = [
      { id: "gemini", emoji: "🐰", name: "Nova · Gemini", role: "Primary Editor & Mapper" },
      { id: "codex", emoji: "🦊", name: "Bolt · Codex", role: "Independent Reviewer & Fixer" },
      { id: "qwen", emoji: "🐹", name: "Mochi · Qwen", role: "Free Local Fallback" },
      { id: "claude", emoji: "🐱", name: "Sage · Claude", role: "Scarce Reserve Escalation" },
    ];

    const adaptiveBar = `
      <div class="rule-row" style="background:#fff7ea;border-color:#ebd6b5">
        <div class="rule-top">
          <strong>⚡ Auto-Adaptive Model &amp; Effort</strong>
          <label class="switch">
            <input type="checkbox" id="pipAdaptiveToggle" ${adaptiveOn ? "checked" : ""} />
            <span>${adaptiveOn ? "ON (Auto)" : "OFF (Manual)"}</span>
          </label>
        </div>
        <div class="helper-text">${adaptiveOn
          ? "Live: Simple → <b>hydro/terra (med)</b> · Mod/Complex → <b>helium/sol (med/high)</b> · Rare Rescue → <b>neon</b>."
          : "Manual mode: locked to exact models & effort dropdowns below."
        }</div>
      </div>
      <div class="rule-row" style="background:#f3f8ff;border-color:#cdddf4">
        <div class="rule-top">
          <strong>✨ Prompt Enhancer (Auto-Translate)</strong>
          <label class="switch">
            <input type="checkbox" id="pipEnhanceToggle" ${enhanceOn ? "checked" : ""} />
            <span>${enhanceOn ? "ON (Auto)" : "OFF (Raw)"}</span>
          </label>
        </div>
        <div class="helper-text">${enhanceOn
          ? "Translates casual prompts into detailed, repo-aware engineering briefs before delegating (~3–5s)."
          : "Off: sends your exact raw prompt directly to the crew without translation."
        }</div>
      </div>`;

    providerRulesBox.innerHTML = adaptiveBar + provMeta.map((pm) => {
      const cfg = currentSettings.providers[pm.id];
      const cat = modelCatalog[pm.id];
      const modelOpts = (cat.models || []).map((m) => `<option value="${m}" ${cfg.model === m ? "selected" : ""}>${m}</option>`).join("");
      const autoEffLabel = pm.id === "qwen"
        ? "local (0 API tok)"
        : pm.id === "gemini"
        ? "Auto: hydro → helium → neon"
        : pm.id === "codex"
        ? "Auto: terra/sol (astra rare)"
        : "Auto: low / med (reserve)";
      const effortCtrl = (adaptiveOn || pm.id === "qwen")
        ? `<span class="soft-chip" style="justify-self:stretch;text-align:center;font-weight:700" title="${adaptiveOn ? "Controlled by Auto-Adaptive Effort" : "Local GPU"}">${autoEffLabel}</span>`
        : `<select data-prov-effort="${pm.id}">${(cat.efforts || []).map((ef) => `<option value="${ef}" ${cfg.effort === ef ? "selected" : ""}>Effort: ${ef}</option>`).join("")}</select>`;
      return `
        <div class="rule-row ${cfg.enabled ? "" : "disabled"}">
          <div class="rule-top">
            <div><strong>${pm.emoji} ${pm.name}</strong> <span class="helper-text">· ${pm.role}</span></div>
            <label class="switch">
              <input type="checkbox" data-prov-toggle="${pm.id}" ${cfg.enabled ? "checked" : ""} />
              <span>${cfg.enabled ? "Allowed" : "Blocked"}</span>
            </label>
          </div>
          <div class="rule-controls">
            <select data-prov-model="${pm.id}">${modelOpts}</select>
            ${effortCtrl}
          </div>
        </div>`;
    }).join("");

    const adaptEl = byId("pipAdaptiveToggle");
    if (adaptEl) {
      adaptEl.addEventListener("change", () => saveSettingsPatch({ tuning: { adaptive_effort: adaptEl.checked } }));
    }
    const enhanceEl = byId("pipEnhanceToggle");
    if (enhanceEl) {
      enhanceEl.addEventListener("change", () => saveSettingsPatch({ tuning: { enhance_prompts: enhanceEl.checked } }));
    }
    providerRulesBox.querySelectorAll("[data-prov-toggle]").forEach((el) => {
      el.addEventListener("change", () => saveSettingsPatch({ providers: { [el.dataset.provToggle]: { enabled: el.checked } } }));
    });
    providerRulesBox.querySelectorAll("[data-prov-model]").forEach((el) => {
      el.addEventListener("change", () => saveSettingsPatch({ providers: { [el.dataset.provModel]: { model: el.value } } }));
    });
    providerRulesBox.querySelectorAll("[data-prov-effort]").forEach((el) => {
      el.addEventListener("change", () => saveSettingsPatch({ providers: { [el.dataset.provEffort]: { effort: el.value } } }));
    });

    // Compute EXACT live runtime routing matching engine.py & policy.py!
    const P = currentSettings.providers;
    const isOn = (id) => Boolean(P[id] && P[id].enabled);
    const labelOf = (id, stage) => {
      const names = { qwen: "🐹 Mochi", gemini: "🐰 Nova", codex: "🦊 Bolt", claude: "🐱 Sage" };
      const baseMod = P[id]?.model || "";
      const mod = !adaptiveOn
        ? baseMod
        : id === "gemini" && stage === "edit"
        ? `${baseMod} → helium (complex)`
        : id === "codex" && stage === "review"
        ? `${baseMod} (terra on simple)`
        : id === "codex" && stage === "edit"
        ? `${baseMod} (astra rare rescue)`
        : baseMod;
      const eff = id === "qwen"
        ? "local"
        : adaptiveOn
        ? (stage === "review" ? "low→med" : id === "claude" ? "low→med" : "low/med/high")
        : (P[id]?.effort || "medium");
      return `${names[id] || id} · ${mod} (${eff})`;
    };
    const editOrder = ["gemini", "codex", "claude", "qwen"].filter(isOn);
    const primaryEdit = editOrder[0] || null;
    const reviewOrder = ["codex", "gemini", "claude", "qwen"].filter((p) => isOn(p) && p !== primaryEdit);
    const primaryReview = reviewOrder[0] || primaryEdit;
    const qaOrder = ["qwen", "gemini", "codex", "claude"].filter(isOn);
    const primaryQa = qaOrder[0] || null;
    const escChain = editOrder.slice(1).map((p) => ({ gemini: "Nova", codex: "Bolt", claude: "Sage", qwen: "Mochi" }[p])).join(" → ") || "None";

    const liveRows = [
      { title: "💬 Pure Questions (Auto Read-Only)", val: primaryQa ? labelOf(primaryQa, "qa") : "⚠️ All agents blocked" },
      { title: "✏️ Stage 1 · Edit / Implement", val: primaryEdit ? labelOf(primaryEdit, "edit") : "⚠️ All agents blocked", sub: `Escalation chain: ${escChain}` },
      { title: "🧪 Stage 2 · Automated Tests", val: "🦉 Pip Deterministic CI (0 LLM tokens)" },
      { title: "🔍 Stage 3 · Independent Review", val: primaryReview ? labelOf(primaryReview, "review") : "⚠️ All agents blocked" },
      { title: "🔋 Quota Exhaustion Guard", val: "Auto-reroutes across all 8 paid-out combos → Mochi anchor" },
    ];
    taskRoutingBox.innerHTML = liveRows.map((row) => `
      <div class="rule-row">
        <div class="rule-top"><strong>${row.title}</strong></div>
        <div style="font-size:12px;color:var(--ink);font-weight:600">${escHtml(row.val)}</div>
        ${row.sub ? `<div class="helper-text">${escHtml(row.sub)}</div>` : ""}
      </div>`).join("");

    const foldersEl = byId("extraFoldersList");
    if (foldersEl) {
      const folders = currentSettings.extra_folders || [];
      foldersEl.innerHTML = folders.length
        ? folders.map((f, idx) => `
            <div class="rule-row" style="padding:6px 9px">
              <div class="rule-top">
                <span style="font-size:11.5px;font-family:monospace;word-break:break-all">📁 ${escHtml(f)}</span>
                <button type="button" class="btn btn-soft btn-xs" data-rm-folder="${idx}" title="Remove folder access">✕</button>
              </div>
            </div>`).join("")
        : `<div class="helper-text">No extra folders added — agents currently access only this office's workspace.</div>`;
      foldersEl.querySelectorAll("[data-rm-folder]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const i = Number(btn.dataset.rmFolder);
          const next = (currentSettings.extra_folders || []).filter((_, idx) => idx !== i);
          saveSettingsPatch({ extra_folders: next });
        });
      });
    }
  }

  const ORCH_LABELS = {
    deterministic: "🦉 Pip: Advisor-led",
    "llm-qwen": "🦉 Pip: Local Qwen Advisor",
    "llm-gemini": "🦉 Pip: Gemini Advisor",
    "llm-terra": "🦉 Pip: Terra Advisor",
    "llm-luna": "🦉 Pip: Luna Advisor",
  };

  function formatTime(iso) {
    if (!iso) return "";
    try { return new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }); }
    catch { return ""; }
  }

  const liveRunChip = byId("liveRunChip");
  const liveRunText = byId("liveRunText");
  const btnStopRun = byId("btnStopRun");
  const btnPreviewApp = byId("btnPreviewApp");
  const btnStopPreview = byId("btnStopPreview");
  let activeDispatches = [];
  let previewState = { running: false, url: "", port: 0 };

  function renderPreviewButtons() {
    if (!btnPreviewApp || !btnStopPreview) return;
    if (previewState.running && previewState.url) {
      btnPreviewApp.textContent = `🌐 Open :${previewState.port}`;
      btnPreviewApp.title = `Open live app at ${previewState.url}`;
      btnStopPreview.classList.remove("hidden");
    } else {
      btnPreviewApp.textContent = "🚀 Launch App";
      btnPreviewApp.title = "Build & launch this office's app locally";
      btnStopPreview.classList.add("hidden");
    }
  }

  async function refreshPreviewStatus(officeId) {
    if (!officeId) return;
    try {
      const r = await fetch(`/api/offices/${officeId}/preview`);
      const d = await r.json();
      if (currentOfficeId === officeId && d.ok) {
        previewState = d;
        renderPreviewButtons();
      }
    } catch {}
  }

  if (btnPreviewApp) {
    btnPreviewApp.addEventListener("click", async () => {
      if (!currentOfficeId) return;
      if (previewState.running && previewState.url) {
        window.open(previewState.url, "_blank", "noopener");
        return;
      }
      btnPreviewApp.disabled = true;
      btnPreviewApp.textContent = "⏳ Launching...";
      try {
        const r = await fetch(`/api/offices/${currentOfficeId}/preview/start`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rebuild: false, run_qa: true }),
        });
        const d = await r.json();
        if (d.ok && d.url) {
          previewState = d;
          renderPreviewButtons();
          window.open(d.url, "_blank", "noopener");
        } else {
          alert(d.error || "Could not launch local app preview.");
          renderPreviewButtons();
        }
      } catch (err) {
        alert(`Launch failed: ${err?.message || err}`);
        renderPreviewButtons();
      } finally {
        btnPreviewApp.disabled = false;
      }
    });
  }
  if (btnStopPreview) {
    btnStopPreview.addEventListener("click", async () => {
      if (!currentOfficeId) return;
      await fetch(`/api/offices/${currentOfficeId}/preview/stop`, { method: "POST" });
      previewState = { running: false, url: "", port: 0 };
      renderPreviewButtons();
    });
  }

  btnStopRun.addEventListener("click", async () => {
    if (!currentOfficeId) return;
    await fetch(`/api/offices/${currentOfficeId}/stop`, { method: "POST" });
  });

  setInterval(() => {
    const running = activeDispatches.filter((d) => d.status === "running");
    if (!running.length) {
      liveRunChip.classList.add("hidden");
      return;
    }
    const oldest = running[0];
    const startMs = Date.parse(oldest.started_at || "") || Date.now();
    const sec = Math.max(0, Math.floor((Date.now() - startMs) / 1000));
    const mm = Math.floor(sec / 60);
    const ss = String(sec % 60).padStart(2, "0");
    liveRunText.textContent = `LIVE · ${oldest.agent_id} (${oldest.model || "auto"}) · ${mm}:${ss}`;
    liveRunChip.classList.remove("hidden");
  }, 500);

  // Safety sync: if SSE ever drops or finishes out-of-order while a dispatch/agent looks active, resync every 3s.
  setInterval(() => {
    if (!currentOfficeId) return;
    const hasRunning = activeDispatches.some((d) => d.status === "running");
    const hasAwake = Array.from(sprites.values()).some((s) => s.state !== "sleeping");
    if (hasRunning || hasAwake) refreshOfficeState(currentOfficeId).catch(() => {});
  }, 3000);

  function renderPanels(data) {
    currentSettings = data.office.settings;
    activeDispatches = data.dispatches || [];
    modelCatalog = data.model_catalog || modelCatalog;
    officeSubtitle.textContent = `${data.office.name} · ${data.office.workspace_path}`;
    kgStatsPill.textContent = `${data.kg.total_files} files · ${data.kg.total_symbols} symbols`;
    const orchMode = data.office.orchestrator_mode || "deterministic";
    orchBadge.textContent = ORCH_LABELS[orchMode] || ORCH_LABELS.deterministic;

    document.querySelectorAll(".mode-pill").forEach((c) => c.classList.toggle("active", c.dataset.mode === orchMode));
    renderPipControls();
    syncSprites(data.presence);

    const awakeList = (data.presence || []).filter((p) => p.state !== "sleeping");
    awakeCount.textContent = `${awakeList.length} awake · ${(data.presence || []).length} in office`;

    if (awakeList.length) {
      const names = awakeList.map((p) => p.profile?.creature_name || p.agent_id).slice(0, 3).join(", ");
      typingRow.textContent = `✍️ ${names} ${awakeList.length > 1 ? "are" : "is"} working in the studio...`;
      typingRow.classList.remove("hidden");
    } else {
      typingRow.classList.add("hidden");
    }

    crewStrip.innerHTML = (data.presence || []).map((p) => {
      const prof = p.profile || {};
      const isAwake = p.state !== "sleeping";
      const subTag = prof.is_ephemeral ? " ✨" : "";
      return `<span class="crew-chip ${isAwake ? "awake" : ""}">
        <span class="crew-dot" style="background:${prof.color || "#ccc"}"></span>
        ${escHtml(prof.creature_name || p.agent_id)}${subTag}
        <span class="tag">${escHtml(p.state)}</span>
      </span>`;
    }).join("");

    currentThreads = data.threads || [];
    if (data.active_thread_id) currentThreadId = data.active_thread_id;
    if (reply && (reply.office !== currentOfficeId || reply.thread !== currentThreadId)) followUp.onclick();
    const activeThread = currentThreads.find((t) => t.thread_id === currentThreadId) || currentThreads[0] || {
      thread_id: "general", title: "General Lounge", topic: "Main project group chat", avatar_emoji: "☕", message_count: 0,
    };
    const handle = "@" + String(data.office.name || "office").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
    igOfficeHandle.textContent = handle;
    activeThreadAvatar.textContent = activeThread.avatar_emoji || "☕";
    activeThreadTitle.textContent = activeThread.title || "General Lounge";
    const ctxNote = activeThread.message_count > 0
      ? `🧠 Memory active (${activeThread.message_count} msgs)`
      : (activeThread.topic || "🧠 Lightweight chat memory ready");
    activeThreadSub.textContent = activeThread.topic && activeThread.message_count > 0
      ? `${activeThread.topic} · ${ctxNote}`
      : ctxNote;
    const pInp = byId("promptInput");
    if (pInp) pInp.placeholder = `Message #${activeThread.title || "General Lounge"}...`;

    igNotesStrip.innerHTML = (data.presence || []).slice(0, 6).map((p) => {
      const prof = p.profile || {};
      const isAwake = p.state !== "sleeping";
      const note = isAwake ? smartPreview(p.bubble || p.state, 18) : "Zzz...";
      return `<div class="ig-note-item" title="${escHtml(prof.creature_name || p.agent_id)}: ${escHtml(p.bubble || p.state)}">
        <div class="ig-note-bubble">${escHtml(note)}</div>
        <div class="ig-note-ring ${isAwake ? "" : "idle"}">
          <div class="ig-note-inner">${avatarSvg(prof.creature_name || p.agent_id)}</div>
          ${isAwake ? '<span class="ig-online-dot"></span>' : ""}
        </div>
        <span class="ig-note-name">${escHtml((prof.creature_name || p.agent_id).split(" ")[0])}</span>
      </div>`;
    }).join("");

    renderInstagramThreadList();

    const visibleMessages = (data.messages || []).filter((m) => m.msg_type !== "bubble");
    chatFeed.innerHTML = visibleMessages.length
      ? visibleMessages.map((m) => {
          const isBoss = m.sender.toLowerCase() === "boss";
          const isReport = m.msg_type === "final_report";
          const cls = isReport ? "report" : m.msg_type === "worker_done" ? "done" : m.msg_type === "escalation" ? "alert" : "";
          const toLabel = m.recipient && m.recipient !== "all" ? ` → ${escHtml(m.recipient)}` : "";
          const badge = isReport ? `<span class="report-badge">✨ Final Report</span>` : "";
          const bodyHtml = isBoss ? renderBossMessage(m.body) : renderMarkdown(m.body);
          return `
            <div class="msg-row ${isBoss ? "from-boss" : ""} ${isReport ? "is-report" : ""}">
              <div class="msg-avatar">${avatarSvg(m.sender)}</div>
              <div class="msg-col">
                <div class="msg-meta"><strong>${escHtml(isBoss ? "You (Boss)" : m.sender)}</strong>${toLabel}${badge} · ${formatTime(m.created_at)}
                  ${isBoss && m.run_id ? `<button type="button" class="btn btn-cream btn-xs" data-follow="${escHtml(m.run_id)}" title="Queue a follow-up on this message">↩ Reply</button>` : ""}
                </div>
                <div class="bubble-box ${cls}">${bodyHtml}</div>
              </div>
            </div>`;
        }).join("")
      : `<div class="msg-row">
          <div class="msg-avatar">${avatarSvg("Pip")}</div>
          <div class="msg-col">
            <div class="msg-meta"><strong>Pip</strong> · #${escHtml(activeThread.title)}</div>
            <div class="bubble-box">Welcome to <b>${escHtml(activeThread.title)}</b>! ${escHtml(activeThread.avatar_emoji || "☕")} Every message here builds lightweight context just for this group chat. Click <b>‹</b> above anytime to switch group chats!</div>
          </div>
        </div>`;
    scrollChatToBottom();

    leaseList.innerHTML = (data.leases || []).length
      ? data.leases.map((l) => `<span class="soft-chip">🔒 ${escHtml(l.path_key)} (${escHtml(l.holder_agent)})</span>`).join("")
      : `<span class="soft-chip">All files unlocked — ready for edits</span>`;

    lastOfficeState = data;
    const dispByTask = {};
    (data.dispatches || []).forEach((d) => { if (!dispByTask[d.task_id]) dispByTask[d.task_id] = d; });

    taskList.innerHTML = (data.tasks || []).length
      ? data.tasks.map((t) => {
          const open = expandedNotes.has(t.task_id);
          const disp = dispByTask[t.task_id];
          const dur = disp && disp.duration_s != null ? ` · ${disp.duration_s}s` : "";
          const logFile = disp && disp.log_path ? disp.log_path.split(/[\\/]/).pop() : "";
          const preview = !open
            ? (t.result_summary
                ? `<div class="sticky-preview ok">${escHtml(smartPreview(t.result_summary, 130))}</div>`
                : t.error_message
                ? `<div class="sticky-preview err">⚠️ ${escHtml(smartPreview(t.error_message.split("\n").pop(), 130))}</div>`
                : t.prompt && t.prompt !== t.title
                ? `<div class="sticky-preview">${escHtml(smartPreview(t.prompt, 110))}</div>`
                : "")
            : "";
          const details = open ? `
            <div class="sticky-details">
              <div class="sticky-sec-lbl">Full Prompt</div>
              <div class="sticky-box">${escHtml(t.prompt || t.title)}</div>
              ${t.result_summary ? `<div class="sticky-sec-lbl">Result Output</div><div class="sticky-box">${renderMarkdown(t.result_summary)}</div>` : ""}
              ${t.error_message ? `<div class="sticky-sec-lbl">Error Details</div><div class="sticky-box err">${escHtml(t.error_message)}</div>` : ""}
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px">
                <span class="helper-text">Mode: <b>${escHtml(t.mode)}</b> · Attempts: ${t.attempts} · ${formatTime(t.updated_at || t.created_at)}</span>
                ${logFile ? `<button type="button" class="btn btn-soft btn-xs" data-open-log="${escHtml(logFile)}">📜 View Log</button>` : ""}
              </div>
            </div>` : "";
          return `
            <div class="sticky-note expandable ${escHtml(t.status)}" data-note-id="${escHtml(t.task_id)}">
              <div class="sticky-head">
                <strong>📌 ${escHtml(open ? (t.prompt && t.prompt.length <= 160 ? t.prompt : t.title) : smartPreview(t.title, 78))}</strong>
                <span class="sticky-badges">
                  <span class="status-pill">${escHtml(t.status)}</span>
                  <span class="status-pill">${open ? "▴ Hide" : "▾ Details"}</span>
                </span>
              </div>
              <div class="sticky-sub">${escHtml(formatAssignee(t.assigned_agent))} · ${escHtml(t.mode)}${escHtml(dur)}</div>
              ${preview}
              ${details}
            </div>`;
        }).join("")
      : `<div class="helper-text">No sticky notes yet — send a task to Pip!</div>`;

    milestoneList.innerHTML = (data.milestones || []).map((m) => {
      const mKey = `ms_${m.milestone_id}`;
      const open = expandedNotes.has(mKey);
      const hasMore = (m.details && m.details.length > 90) || (m.title && m.title.length > 70);
      return `
        <div class="sticky-note ${hasMore ? "expandable" : ""} ${m.status === "done" ? "completed" : ""}" ${hasMore ? `data-note-id="${escHtml(mKey)}"` : ""}>
          <div class="sticky-head">
            <strong>${m.status === "done" ? "🏆" : "🧭"} ${escHtml(open ? m.title : smartPreview(m.title, 72))}</strong>
            <span class="sticky-badges">
              <span class="status-pill">${escHtml(m.kind)}</span>
              ${hasMore ? `<span class="status-pill">${open ? "▴" : "▾"}</span>` : ""}
            </span>
          </div>
          ${m.details ? (open ? `<div class="sticky-details"><div class="sticky-box">${escHtml(m.details)}</div><span class="helper-text">${formatTime(m.created_at)}</span></div>` : `<div class="sticky-preview">${escHtml(smartPreview(m.details, 95))}</div>`) : ""}
        </div>`;
    }).join("");
  }

  function strollingCrittersHtml() {
    return ["Pip", "Mochi", "Bolt", "Nova", "Sage"].map((name, i) =>
      `<span style="--x:${40 + i * 5}%;--y:${i % 2 === 0 ? 76 : 83}%;--delay:-${i * 1.4}s">${avatarSvg(name)}</span>`
    ).join("");
  }

  // Read markers are local to this browser and only advance when the thread chat is visible.
  const reportReads = (() => {
    try { return JSON.parse(localStorage.getItem("critter-report-reads") || "{}"); }
    catch (_) { return {}; }
  })();
  function saveReportReads() {
    try { localStorage.setItem("critter-report-reads", JSON.stringify(reportReads)); } catch (_) {}
  }
  function isThreadReportUnread(officeId, threadId, reportId) {
    return Boolean(officeId && threadId && reportId && reportReads[`${officeId}:${threadId}`] !== reportId);
  }
  function unreadThreadIdsForOffice(office) {
    if (!office) return [];
    return Object.entries(office.reports || {})
      .filter(([threadId, reportId]) => isThreadReportUnread(office.office_id, threadId, reportId))
      .map(([threadId]) => threadId);
  }
  function isChatThreadVisible() {
    const chatPanel = byId("panel-chat");
    return Boolean(
      building.classList.contains("hidden") &&
      !document.hidden &&
      chatPanel &&
      chatPanel.classList.contains("active") &&
      chatViewMode === "thread"
    );
  }
  function updateUnreadIndicators() {
    const chatTab = document.querySelector('.seg-tab[data-tab="chat"]');
    const backBtn = byId("btnBackInbox");
    const hasAnyUnread = currentOfficeId && currentThreads.some((t) =>
      isThreadReportUnread(currentOfficeId, t.thread_id, t.latest_report_id)
    );
    const hasOtherUnread = currentOfficeId && currentThreads.some((t) =>
      t.thread_id !== currentThreadId && isThreadReportUnread(currentOfficeId, t.thread_id, t.latest_report_id)
    );
    if (chatTab) {
      chatTab.classList.toggle("has-unread", Boolean(hasAnyUnread));
      chatTab.title = hasAnyUnread ? "Unread final report in Lounge Chat" : "";
    }
    if (backBtn) {
      backBtn.classList.toggle("has-unread", Boolean(hasOtherUnread));
      backBtn.title = hasOtherUnread
        ? "Unread final report in another group chat — click to switch"
        : "Switch group chats (Instagram DM Inbox)";
    }
  }
  function syncFloorOfficeFromState(data) {
    if (!data?.office?.office_id) return;
    const oid = data.office.office_id;
    const reports = {};
    for (const t of data.threads || []) {
      if (t.latest_report_id) reports[t.thread_id] = t.latest_report_id;
    }
    const presence = data.presence || [];
    const working = (data.dispatches || []).some((d) => d.status === "running") ||
      presence.some((p) => ["coding", "reading_kg", "reviewing", "waking"].includes(p.state));
    for (const floor of floors.values()) {
      floor.offices = floor.offices.map((o) =>
        o.office_id === oid ? { ...o, presence, working, reports } : o
      );
    }
  }
  function rememberVisibleReports(data) {
    if (!data?.office?.office_id || !isChatThreadVisible()) {
      updateUnreadIndicators();
      return false;
    }
    const thread = (data.threads || []).find((t) => t.thread_id === data.active_thread_id);
    const latestReportId = thread?.latest_report_id;
    let changed = false;
    if (latestReportId && isThreadReportUnread(data.office.office_id, data.active_thread_id, latestReportId)) {
      reportReads[`${data.office.office_id}:${data.active_thread_id}`] = latestReportId;
      saveReportReads();
      changed = true;
    }
    updateUnreadIndicators();
    if (changed) renderInstagramThreadList();
    return changed;
  }
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && lastOfficeState?.office?.office_id === currentOfficeId) {
      rememberVisibleReports(lastOfficeState);
    }
  });
  function officeStatus(o) {
    const unreadIds = unreadThreadIdsForOffice(o);
    const unread = unreadIds.length > 0;
    const badge = unreadIds.length > 1 ? `New report (${unreadIds.length})` : "New report!";
    const label = unread
      ? (o.working ? "Working - report unread" : "Report unread")
      : o.working ? "Working" : "Napping";
    return { unread, unreadIds, badge, working: !!o.working, label };
  }
  const HALLWAY_NAP_SPOTS = [
    [73.0, 74.0], // green cushion
    [83.0, 73.5], // pink cushion
    [72.5, 84.5], // yellow cushion
    [84.5, 83.0], // beige blanket
    [14.5, 80.5], // terracotta lounge pouf
    [32.5, 81.5], // cream lounge pouf
  ];
  const HALLWAY_WORK_SPOTS = {
    boss_desk:   [50.0, 27.0],
    desk_qwen:   [20.0, 58.0],
    desk_codex:  [50.0, 63.0],
    desk_gemini: [80.0, 58.0],
  };
  const HALLWAY_LOUNGE_SPOTS = [
    [14.5, 80.5], // terracotta pouf
    [32.5, 81.5], // cream pouf
  ];
  function hallwayWorkSpot(p, deskUsed, loungeIdx) {
    const id = String(p.agent_id || "").toLowerCase();
    const st = String(p.station || "");
    if (st === "boss_desk" || id === "orchestrator") return HALLWAY_WORK_SPOTS.boss_desk;
    const pref = st.startsWith("desk_")
      ? st
      : id === "qwen" ? "desk_qwen"
      : id === "codex" ? "desk_codex"
      : id === "gemini" ? "desk_gemini"
      : "";
    if (pref && HALLWAY_WORK_SPOTS[pref] && !deskUsed.has(pref)) {
      deskUsed.add(pref);
      return HALLWAY_WORK_SPOTS[pref];
    }
    for (const d of ["desk_qwen", "desk_codex", "desk_gemini"]) {
      if (!deskUsed.has(d)) {
        deskUsed.add(d);
        return HALLWAY_WORK_SPOTS[d];
      }
    }
    const spot = HALLWAY_LOUNGE_SPOTS[loungeIdx.n % HALLWAY_LOUNGE_SPOTS.length];
    loungeIdx.n += 1;
    return spot;
  }
  function officeActors(o, working) {
    const crew = (o.presence || []).slice(0, 5);
    if (!crew.length) {
      const [x, y] = working ? HALLWAY_WORK_SPOTS.boss_desk : HALLWAY_NAP_SPOTS[0];
      return `<span class="room-critter ${working ? "is-awake" : "is-asleep"}" style="--x:${x}%;--y:${y}%;--delay:0s">${avatarSvg("Pip")}${working ? "" : "<i>z</i>"}</span>`;
    }
    const deskUsed = new Set();
    const loungeIdx = { n: 0 };
    let napIdx = 0;
    return crew.map((p, i) => {
      const isAwake = working && (
        ["coding", "reading_kg", "reviewing", "waking"].includes(p.state) ||
        (p.agent_id === "orchestrator" && p.state === "chatting")
      );
      const [x, y] = isAwake
        ? hallwayWorkSpot(p, deskUsed, loungeIdx)
        : HALLWAY_NAP_SPOTS[napIdx++ % HALLWAY_NAP_SPOTS.length];
      return `<span class="room-critter ${isAwake ? "is-awake" : "is-asleep"}" style="--x:${x}%;--y:${y}%;--delay:-${i * 0.45}s">${avatarSvg(p.profile?.creature_name || p.agent_id)}${isAwake ? "" : "<i>z</i>"}</span>`;
    }).join("");
  }
  let floorRefreshBusy = false;
  async function refreshFloorStatus() {
    if (building.classList.contains("hidden") || floorRefreshBusy) return;
    floorRefreshBusy = true;
    try {
      const response = await fetch("/api/city");
      const data = await response.json();
      if (!data.ok || building.classList.contains("hidden")) return;
      const updates = new Map((data.offices || []).map(o => [o.office_id, o]));
      let changed = false;
      for (const floor of floors.values()) floor.offices = floor.offices.map(o => {
        const next = updates.get(o.office_id) || o;
        if (JSON.stringify([o.working, o.presence, o.reports]) !== JSON.stringify([next.working, next.presence, next.reports])) changed = true;
        return next;
      });
      if (changed) showFloor(currentFloorKey);
    } catch (_) { /* Keep the last known state until the next refresh. */ }
    finally { floorRefreshBusy = false; }
  }
  setInterval(refreshFloorStatus, 5000);

  function updateElevatorPeek(key) {
    const floor = floors.get(key);
    if (!floor) return;
    const count = floor.offices.length;
    const cards = floor.offices.map(o => {
      const status = officeStatus(o);
      return `<button type="button" class="elevator-peek-card${status.unread ? " is-unread" : ""}" data-peek-office="${escHtml(o.office_id)}">` +
        `<strong>${escHtml(o.name)}</strong><span>${status.unread ? "✨ " : ""}${status.label}</span></button>`;
    }).join("");
    const addCard = count < MAX_OFFICES_PER_FLOOR
      ? `<button type="button" class="elevator-peek-card is-add" data-peek-add="${escHtml(floor.district)}">+ Open Office</button>`
      : "";
    byId("elevatorPeek").innerHTML =
      `<div class="elevator-peek-head">` +
        `<strong>Floor ${key + 1} · ${escHtml(floor.district)}</strong>` +
        `<span>${count}/${MAX_OFFICES_PER_FLOOR} offices open</span>` +
      `</div>` +
      `<div class="elevator-peek-stage"><div class="room-scene">${strollingCrittersHtml()}</div></div>` +
      `<div class="elevator-peek-offices">${cards}${addCard}</div>`;
  }

  function showFloor(key) {
    if (!floors.has(key)) return;
    currentFloorKey = key;
    const { district, offices } = floors.get(key);
    const keys = [...floors.keys()];
    byId("floorSlider").value = key + 1;
    byId("floorSliderValue").textContent = key + 1;
    byId("floorSlider").setAttribute("aria-valuetext", `Floor ${key + 1}, ${district}`);
    byId("floorBadge").textContent = `Floor ${key + 1} · ${district} (${offices.length}/${MAX_OFFICES_PER_FLOOR})`;
    rooms.innerHTML = offices.map(o => {
      const status = officeStatus(o);
      return `<button data-office-id="${escHtml(o.office_id)}" class="${status.unread ? "has-unread" : ""}" aria-label="${escHtml(o.name)}: ${status.label}">
        <div class="room-stage">
          <div class="room-scene">${officeActors(o, status.working)}</div>
          ${status.unread ? `<b class="room-report">${escHtml(status.badge)}</b>` : ""}
        </div>
        <div class="room-label">${escHtml(o.name)} · ${status.label}</div>
      </button>`;
    }).join("");
    refreshFloorStatus();
    for (let i = offices.length; i < MAX_OFFICES_PER_FLOOR; i++) {
      rooms.insertAdjacentHTML("beforeend", `<button data-add-slot="${escHtml(district)}">+ Open Office</button>`);
    }
    building.classList.remove("hidden");
    byId("elevatorDir").textContent = "◆";
    byId("elevatorDisplay").textContent = `Floor ${key + 1} · ${district}`;
    updateElevatorPeek(key);
    byId("elevatorFloors").innerHTML = keys.map(k => {
      const f = floors.get(k);
      return `<button type="button" class="elev-floor-btn" data-floor="${k}" ${k === key ? 'aria-current="true"' : ""}>` +
        `<span class="elev-num">${k + 1}</span>` +
        `<span class="elev-meta"><strong>${escHtml(f.district)}</strong><span>${f.offices.length}/${MAX_OFFICES_PER_FLOOR} offices</span></span>` +
        `</button>`;
    }).join("");
  }

  function openFloorView() {
    for (const [key, floor] of floors) {
      if (floor.offices.some((o) => o.office_id === currentOfficeId)) return showFloor(key);
    }
    const firstKey = floors.keys().next().value;
    if (firstKey !== undefined) showFloor(firstKey);
  }

  async function loadCity(selectId) {
    const res = await fetch("/api/city");
    const data = await res.json();
    modelCatalog = data.model_catalog;
    const offices = data.offices || [];
    floors.clear();
    const pages = new Map();
    for (const o of offices) {
      const dist = o.district || "engineering";
      let floor = pages.get(dist);
      if (!floor || floor.offices.length === MAX_OFFICES_PER_FLOOR) {
        floor = { district: dist, offices: [] };
        pages.set(dist, floor);
        floors.set(floors.size, floor);
      }
      floor.offices.push(o);
    }
    byId("floorSlider").max = Math.max(1, floors.size);
    byId("floorSlider").disabled = floors.size < 2;
    officeSelect.innerHTML = offices.map(o =>
      `<option value="${o.office_id}">${escHtml(o.name)} (${o.kg_symbols} sym)</option>`
    ).join("");
    if (currentOfficeId) officeSelect.value = currentOfficeId;
    const target = selectId || currentOfficeId || offices[0]?.office_id;
    if (target) {
      await selectOffice(target);
    }
  }


  function renderInstagramThreadList() {
    const q = threadSearchQuery.trim().toLowerCase();
    const list = currentThreads.filter((t) =>
      !q || (t.title || "").toLowerCase().includes(q) || (t.topic || "").toLowerCase().includes(q) || (t.last_message_preview || "").toLowerCase().includes(q)
    );
    igThreadCount.textContent = `${list.length} ${list.length === 1 ? "chat" : "chats"}`;
    igThreadList.innerHTML = list.length
      ? list.map((t) => {
          const isActive = t.thread_id === currentThreadId;
          const who = t.last_message_sender ? `${t.last_message_sender === "Boss" ? "You" : t.last_message_sender}: ` : "";
          const ago = t.last_message_at ? ` · ${formatAgo(t.last_message_at)}` : "";
          const prev = t.last_message_preview ? `${who}${t.last_message_preview}${ago}` : (t.topic || "Tap to start chatting...");
          const isUnread = isThreadReportUnread(currentOfficeId, t.thread_id, t.latest_report_id);
          const delBtn = t.thread_id !== "general"
            ? `<button type="button" class="ig-del-btn" data-del-thread="${escHtml(t.thread_id)}" title="Delete group chat">✕</button>`
            : "";
          return `<div class="ig-thread-row ${isActive ? "active" : ""} ${isUnread ? "is-unread" : ""}" data-thread-id="${escHtml(t.thread_id)}">
            <div class="ig-avatar-ring"><div class="ig-avatar-inner">${escHtml(t.avatar_emoji || "💬")}</div></div>
            <div class="ig-row-mid">
              <div class="ig-row-top"><strong>${escHtml(t.title)}</strong>${isUnread ? '<span class="ig-report-pill">New report</span>' : ""}</div>
              <div class="ig-row-preview">${escHtml(prev)}</div>
            </div>
            <div class="ig-row-right">
              ${t.message_count > 0 ? `<span class="ig-ctx-pill" title="Lightweight memory messages">🧠 ${t.message_count}</span>` : ""}
              ${isActive ? '<span class="ig-active-dot" title="Active chat"></span>' : ""}
              ${delBtn}
            </div>
          </div>`;
        }).join("")
      : `<div class="helper-text" style="text-align:center;padding:18px">No matching group chats. Click <b>✎</b> to create one!</div>`;
  }

  let stateReqSeq = 0;
  let lastAppliedSeq = 0;
  let refreshTimer = null;

  async function refreshOfficeState(officeId) {
    const myReq = ++stateReqSeq;
    const res = await fetch(`/api/offices/${officeId}/state?thread_id=${encodeURIComponent(currentThreadId)}`);
    const data = await res.json();
    if (!data.ok || currentOfficeId !== officeId) return data;
    const serverSeq = Number(data.latest_seq || 0);
    // Drop stale out-of-order responses so an older "running" snapshot can never revert a finished UI!
    if (myReq < stateReqSeq && serverSeq < lastAppliedSeq) return data;
    lastAppliedSeq = Math.max(lastAppliedSeq, serverSeq);
    syncFloorOfficeFromState(data);
    renderPanels(data);
    rememberVisibleReports(data);
    return data;
  }

  function scheduleRefresh(officeId) {
    if (refreshTimer) return;
    refreshTimer = setTimeout(() => {
      refreshTimer = null;
      if (currentOfficeId === officeId) refreshOfficeState(officeId).catch(() => {});
    }, 80);
  }

  async function selectOffice(officeId, opts = {}) {
    currentOfficeId = officeId;
    lastOfficeState = null;
    let targetOffice = null;
    for (const [key, floor] of floors) {
      const found = floor.offices.find(o => o.office_id === officeId);
      if (found) {
        targetOffice = found;
        byId("floorSlider").value = key + 1;
        byId("floorSliderValue").textContent = key + 1;
        byId("floorSlider").setAttribute("aria-valuetext", `Floor ${key + 1}, ${floor.district}`);
        break;
      }
    }
    const unreadIds = opts.preferUnread ? unreadThreadIdsForOffice(targetOffice) : [];
    const nextThread = unreadIds.length
      ? (unreadIds.includes("general") ? "general" : unreadIds[0])
      : "general";
    if (unreadIds.length) {
      setActiveTab("chat");
      setChatView("thread");
    }
    showOffice();
    officeSelect.value = officeId;
    currentThreadId = nextThread;
    stateReqSeq = 0;
    lastAppliedSeq = 0;
    if (refreshTimer) { clearTimeout(refreshTimer); refreshTimer = null; }
    sprites.clear();
    if (sse) { sse.close(); sse = null; }
    const data = await refreshOfficeState(officeId);
    refreshPreviewStatus(officeId);
    if (!data.ok) return;

    sse = new EventSource(`/api/offices/${officeId}/events?since=${data.latest_seq || 0}`);
    const refresh = () => {
      if (currentOfficeId !== officeId) return;
      scheduleRefresh(officeId);
    };
    sse.addEventListener("open", refresh);
    ["presence", "dispatch_updated", "worker_spawned", "worker_despawned", "message", "messages_cleared", "thread_created", "thread_deleted", "checkpoint_saved", "task_created", "task_updated", "milestone", "kg_indexed", "run_updated", "orchestrator_mode", "settings_updated"].forEach((ev) => {
      sse.addEventListener(ev, refresh);
    });
  }

  [chatFeed, taskList].forEach((el) => {
    el.addEventListener("click", async (e) => {
      const btn = e.target.closest(".md-copy-btn");
      if (!btn) return;
      e.stopPropagation();
      const codeEl = btn.closest(".md-pre")?.querySelector("code");
      if (!codeEl) return;
      try {
        await navigator.clipboard.writeText(codeEl.textContent || "");
        btn.textContent = "Copied ✓";
        setTimeout(() => { btn.textContent = "Copy"; }, 1400);
      } catch {
        btn.textContent = "Copy";
      }
    });
  });

  [taskList, milestoneList].forEach((container) => {
    container.addEventListener("click", (e) => {
      const logBtn = e.target.closest("[data-open-log]");
      if (logBtn) {
        e.stopPropagation();
        window.CritterMonitorView.openLog(currentOfficeId, logBtn.dataset.openLog);
        return;
      }
      if (e.target.closest(".sticky-details")) return;
      const card = e.target.closest("[data-note-id]");
      if (!card) return;
      const id = card.dataset.noteId;
      if (expandedNotes.has(id)) expandedNotes.delete(id);
      else expandedNotes.add(id);
      if (lastOfficeState) renderPanels(lastOfficeState);
    });
  });

  byId("btnClearChat").addEventListener("click", async () => {
    if (!currentOfficeId) return;
    await fetch(`/api/offices/${currentOfficeId}/clear-chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: currentThreadId }),
    });
  });

  byId("btnBackInbox").addEventListener("click", () => setChatView("inbox"));
  byId("activeThreadHeaderClick").addEventListener("click", () => setChatView("inbox"));
  igThreadSearch.addEventListener("input", () => {
    threadSearchQuery = igThreadSearch.value || "";
    renderInstagramThreadList();
  });
  igThreadList.addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-del-thread]");
    if (delBtn && currentOfficeId) {
      e.stopPropagation();
      const delId = delBtn.dataset.delThread;
      if (!confirm("Delete this group chat and its messages?")) return;
      await fetch(`/api/offices/${currentOfficeId}/threads/${encodeURIComponent(delId)}/delete`, { method: "POST" });
      if (currentThreadId === delId) currentThreadId = "general";
      await refreshOfficeState(currentOfficeId);
      return;
    }
    const row = e.target.closest("[data-thread-id]");
    if (!row || !currentOfficeId) return;
    currentThreadId = row.dataset.threadId;
    setChatView("thread");
    await refreshOfficeState(currentOfficeId);
  });

  const newThreadDlg = byId("newThreadDialog");
  const openNewThreadDlg = () => {
    byId("newThreadTitle").value = "";
    byId("newThreadTopic").value = "";
    newThreadDlg.showModal();
  };
  byId("btnNewThread").addEventListener("click", openNewThreadDlg);
  byId("btnQuickNewThread").addEventListener("click", openNewThreadDlg);
  byId("btnCancelThread").addEventListener("click", () => newThreadDlg.close());
  byId("igEmojiPicker").addEventListener("click", (e) => {
    const btn = e.target.closest(".ig-emoji-opt");
    if (!btn) return;
    selectedNewEmoji = btn.dataset.emoji || "💬";
    document.querySelectorAll(".ig-emoji-opt").forEach((b) => b.classList.toggle("active", b === btn));
  });
  byId("newThreadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentOfficeId) return;
    const title = byId("newThreadTitle").value.trim();
    const topic = byId("newThreadTopic").value.trim();
    if (!title) return;
    const res = await fetch(`/api/offices/${currentOfficeId}/threads`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, topic, avatar_emoji: selectedNewEmoji }),
    });
    const out = await res.json();
    if (!out.ok) { alert(out.error || "Could not create group chat."); return; }
    newThreadDlg.close();
    currentThreadId = out.thread.thread_id;
    setChatView("thread");
    await refreshOfficeState(currentOfficeId);
  });

  let elevatorAudioCtx = null;

  function playElevatorDing() {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      if (!elevatorAudioCtx) elevatorAudioCtx = new AudioCtx();
      if (elevatorAudioCtx.state === "suspended") elevatorAudioCtx.resume();
      const now = elevatorAudioCtx.currentTime;
      [[783.99, 0], [1046.5, 0.14]].forEach(([freq, offset]) => {
        const osc = elevatorAudioCtx.createOscillator();
        const gain = elevatorAudioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + offset);
        gain.gain.setValueAtTime(0.001, now + offset);
        gain.gain.exponentialRampToValueAtTime(0.16, now + offset + 0.015);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.55);
        osc.connect(gain);
        gain.connect(elevatorAudioCtx.destination);
        osc.start(now + offset);
        osc.stop(now + offset + 0.58);
      });
    } catch { /* ignore audio errors in restricted environments */ }
  }

  function cancelElevatorRide() {
    if (elevatorTimer) {
      clearTimeout(elevatorTimer);
      clearInterval(elevatorTimer);
      elevatorTimer = null;
    }
    const cabin = byId("elevatorCabin");
    if (cabin) cabin.classList.remove("is-traveling", "doors-open");
    if (elevatorRideCursor !== null) {
      const stoppedAt = elevatorRideCursor;
      elevatorRideCursor = null;
      showFloor(stoppedAt);
    }
    byId("elevatorFloors").querySelectorAll(".is-target").forEach(b => b.classList.remove("is-target"));
  }

  function exitElevator() {
    cancelElevatorRide();
    elevator.classList.add("hidden");
    byId("btnOpenElevator").focus();
  }

  officeSelect.addEventListener("change", () => selectOffice(officeSelect.value));
  byId("btnBackToRoom").onclick = showOffice;
  byId("floorSlider").addEventListener("input", e => { cancelElevatorRide(); elevator.classList.add("hidden"); showFloor(Number(e.target.value) - 1); });
  byId("btnOpenElevator").onclick = () => {
    cancelElevatorRide();
    updateElevatorPeek(currentFloorKey);
    elevator.classList.remove("hidden");
    const activeBtn = byId("elevatorFloors").querySelector('button[aria-current="true"]');
    (activeBtn || byId("btnExitElevator")).focus();
  };
  byId("btnExitElevator").onclick = exitElevator;
  byId("btnElevatorBell").onclick = () => {
    const floor = floors.get(currentFloorKey);
    const label = floor ? `Floor ${currentFloorKey + 1} · ${floor.district}` : "";
    playElevatorDing();
    byId("elevatorDisplay").textContent = `🔔 Ding! · ${label}`;
  };
  byId("elevatorPeek").onclick = e => {
    const card = e.target.closest("button[data-peek-office]");
    if (card) { selectOffice(card.dataset.peekOffice, { preferUnread: true }); return; }
    const addBtn = e.target.closest("button[data-peek-add]");
    if (addBtn) {
      exitElevator();
      byId("btnCreateOffice").disabled = false;
      byId("officeCreateStatus").textContent = "";
      byId("newOfficeDistrict").value = addBtn.dataset.peekAdd || "engineering";
      dlg.showModal();
    }
  };
  byId("elevatorFloors").onclick = e => {
    const button = e.target.closest("button[data-floor]");
    if (!button) return;
    const target = Number(button.dataset.floor);
    if (!floors.has(target)) return;
    cancelElevatorRide();
    const cabin = byId("elevatorCabin");
    const dirEl = byId("elevatorDir");
    const dispEl = byId("elevatorDisplay");
    if (target === currentFloorKey) {
      const f = floors.get(target);
      cabin.classList.add("doors-open");
      playElevatorDing();
      dispEl.textContent = `🔔 Ding! · Floor ${target + 1}${f ? ` · ${f.district}` : ""}`;
      return;
    }
    byId("elevatorFloors").querySelectorAll(".is-target").forEach(b => b.classList.remove("is-target"));
    button.classList.add("is-target");
    cabin.classList.add("is-traveling");
    const step = target > currentFloorKey ? 1 : -1;
    dirEl.textContent = step > 0 ? "▲" : "▼";
    let cursor = currentFloorKey;
    elevatorRideCursor = cursor;
    const steps = Math.abs(target - currentFloorKey);
    const stepMs = Math.min(160, Math.max(80, Math.floor(480 / steps)));
    elevatorTimer = setInterval(() => {
      cursor += step;
      elevatorRideCursor = cursor;
      currentFloorKey = cursor;
      const f = floors.get(cursor);
      if (f) dispEl.textContent = `Floor ${cursor + 1} · ${f.district}`;
      if (cursor === target) {
        clearInterval(elevatorTimer);
        elevatorTimer = null;
        elevatorRideCursor = null;
        cabin.classList.remove("is-traveling");
        showFloor(target);
        cabin.classList.add("doors-open");
        playElevatorDing();
        dispEl.textContent = `🔔 Ding! · Floor ${target + 1}${f ? ` · ${f.district}` : ""}`;
      }
    }, stepMs);
  };
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && !elevator.classList.contains("hidden")) exitElevator();
  });
  rooms.onclick = (e) => {
    const card = e.target.closest("button[data-office-id]");
    if (card) { selectOffice(card.dataset.officeId, { preferUnread: true }); return; }
    const emptySlot = e.target.closest("button[data-add-slot]");
    if (emptySlot) {
      byId("btnCreateOffice").disabled = false;
      byId("officeCreateStatus").textContent = "";
      byId("newOfficeDistrict").value = emptySlot.dataset.addSlot || "engineering";
      dlg.showModal();
    }
  };

  byId("btnReindex").addEventListener("click", async () => {
    if (!currentOfficeId) return;
    await fetch(`/api/offices/${currentOfficeId}/index`, { method: "POST" });
    await selectOffice(currentOfficeId);
  });
  byId("btnDemo").addEventListener("click", async () => {
    if (!currentOfficeId) return;
    await fetch(`/api/offices/${currentOfficeId}/demo`, { method: "POST" });
  });
  byId("btnPowerOff").addEventListener("click", async () => {
    if (!confirm("Stop all CritterHQ tasks, close the local Qwen model, and shut down CritterHQ?")) return;
    try {
      await fetch("/api/system/shutdown", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ stop_qwen: true }) });
    } catch {}
    if (sse) { sse.close(); sse = null; }
    officeSubtitle.textContent = "CritterHQ & Qwen stopped cleanly — restart with start_critter_hq.ps1";
    awakeCount.textContent = "Powered off";
  });

  document.querySelectorAll(".mode-pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!currentOfficeId) return;
      await fetch(`/api/offices/${currentOfficeId}/orchestrator`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: btn.dataset.mode }),
      });
    });
  });

  let pendingImage = null;
  const imageUploadInput = byId("imageUploadInput");
  let pendingFile = null;
  const fileUploadInput = byId("fileUploadInput");
  const btnAttachFile = byId("btnAttachFile");
  const btnAttachImage = byId("btnAttachImage");
  const imagePreviewChip = byId("imagePreviewChip");
  const bossForm = byId("bossForm");
  const promptInputEl = byId("promptInput");
  const followUp = byId("followUp");
  let reply = null;
  followUp.onclick = () => {
    reply = null;
    followUp.classList.add("hidden");
  };
  chatFeed.addEventListener("click", e => {
    const button = e.target.closest("[data-follow]");
    if (!button) return;
    reply = { office: currentOfficeId, thread: currentThreadId, run: button.dataset.follow };
    const body = button.closest(".msg-col").querySelector(".bubble-box").textContent.trim();
    followUp.textContent = "Following up on “" + smartPreview(body, 48) + "” ×";
    followUp.classList.remove("hidden");
    promptInputEl.focus();
  });
  const btnExpandPrompt = byId("btnExpandPrompt");

  function syncPromptHeight() {
    if (!promptInputEl) return;
    if (bossForm?.classList.contains("expanded")) {
      promptInputEl.style.height = "";
      return;
    }
    const maxH = Math.min(200, Math.round(window.innerHeight * 0.32));
    promptInputEl.style.height = "auto";
    const nextH = Math.min(promptInputEl.scrollHeight, maxH);
    promptInputEl.style.height = `${nextH}px`;
    promptInputEl.style.overflowY = promptInputEl.scrollHeight > maxH ? "auto" : "hidden";
  }

  function setPromptExpanded(expanded) {
    if (!bossForm || !btnExpandPrompt) return;
    bossForm.classList.toggle("expanded", expanded);
    btnExpandPrompt.textContent = expanded ? "⤡" : "⤢";
    btnExpandPrompt.title = expanded ? "Collapse message box" : "Expand message box";
    btnExpandPrompt.setAttribute("aria-label", btnExpandPrompt.title);
    btnExpandPrompt.setAttribute("aria-pressed", String(expanded));
    if (expanded && promptInputEl) {
      promptInputEl.style.overflowY = "auto";
      promptInputEl.style.height = "";
      promptInputEl.focus();
    } else {
      syncPromptHeight();
    }
  }

  btnExpandPrompt?.addEventListener("click", () => {
    setPromptExpanded(!bossForm?.classList.contains("expanded"));
  });
  promptInputEl?.addEventListener("input", syncPromptHeight);
  promptInputEl?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      bossForm.requestSubmit();
    }
  });

  function clearPendingImage() {
    pendingImage = null;
    if (imageUploadInput) imageUploadInput.value = "";
    if (imagePreviewChip) {
      imagePreviewChip.innerHTML = "";
      imagePreviewChip.classList.add("hidden");
    }
  }

  function setPendingImage(file) {
    if (!file || !file.type || !file.type.startsWith("image/")) return;
    if (file.size > 8 * 1024 * 1024) {
      alert("Image must be 8 MB or smaller.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || "");
      if (!dataUrl.startsWith("data:image/")) return;
      pendingImage = { name: file.name || "image.png", dataUrl };
      imagePreviewChip.innerHTML = `<img src="${escHtml(dataUrl)}" alt="preview" /><span>${escHtml(pendingImage.name)}</span><button type="button" id="btnRemoveImage" title="Remove image">✕</button>`;
      imagePreviewChip.classList.remove("hidden");
      byId("btnRemoveImage")?.addEventListener("click", clearPendingImage);
    };
    reader.readAsDataURL(file);
  }

  btnAttachImage?.addEventListener("click", () => imageUploadInput?.click());
  imageUploadInput?.addEventListener("change", () => {
    const file = imageUploadInput.files && imageUploadInput.files[0];
    if (file) setPendingImage(file);
  });
  btnAttachFile?.addEventListener("click", () => fileUploadInput?.click());
  fileUploadInput?.addEventListener("change", () => {
    const file = fileUploadInput.files && fileUploadInput.files[0];
    if (!file) return;
    if (file.size > 8 * 1024 * 1024) { alert("File must be 8 MB or smaller."); fileUploadInput.value = ""; return; }
    pendingFile = file;
    imagePreviewChip.innerHTML = `<span>📎 ${escHtml(file.name)}</span><button type="button" id="btnRemoveImage" title="Remove file">✕</button>`;
    imagePreviewChip.classList.remove("hidden");
    byId("btnRemoveImage")?.addEventListener("click", () => {
      pendingFile = null; fileUploadInput.value = ""; imagePreviewChip.innerHTML = ""; imagePreviewChip.classList.add("hidden");
    });
  });
  document.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) { setPendingImage(file); break; }
      }
    }
  });
  [bossForm, chatFeed].forEach((zone) => {
    zone?.addEventListener("dragover", (e) => { e.preventDefault(); bossForm?.classList.add("drag-over"); });
    zone?.addEventListener("dragleave", () => bossForm?.classList.remove("drag-over"));
    zone?.addEventListener("drop", (e) => {
      e.preventDefault();
      bossForm?.classList.remove("drag-over");
      const file = e.dataTransfer?.files && e.dataTransfer.files[0];
      if (file) setPendingImage(file);
    });
  });

  let isSubmittingPrompt = false;
  bossForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentOfficeId || isSubmittingPrompt) return;
    const originalInput = promptInputEl.value;
    const target = reply;
    const office = currentOfficeId;
    const thread = currentThreadId;
    if (target && (target.office !== office || target.thread !== thread)) {
      followUp.onclick();
      alert("The chat changed. Select the prompt again before sending.");
      return;
    }
    let objective = originalInput.trim();
    if (!objective && !pendingImage && !pendingFile) return;
    isSubmittingPrompt = true;
    const submitBtn = bossForm.querySelector('button[type="submit"]');
    if (submitBtn) submitBtn.disabled = true;
    try {
      const imgToUpload = pendingImage;
      const fileToUpload = pendingFile;
      if (imgToUpload) {
        try {
          const upRes = await fetch(`/api/offices/${office}/uploads`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: imgToUpload.name, data_url: imgToUpload.dataUrl }),
          });
          const up = await upRes.json().catch(() => ({ ok: false, error: `HTTP ${upRes.status}` }));
          if (!upRes.ok || !up.ok) { alert(up.error || "Image upload failed."); return; }
          const baseText = objective || "Analyze the attached image.";
          objective = `${baseText}\n[Attached image: ${up.path}]\n![${up.filename}](${up.url})`;
        } catch (err) {
          alert(`Image upload failed: ${err?.message || err}`);
          return;
        }
      }
      if (fileToUpload) {
        try {
          const dataUrl = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result || ""));
            reader.onerror = () => reject(new Error("Could not read file."));
            reader.readAsDataURL(fileToUpload);
          });
          const upRes = await fetch(`/api/offices/${office}/uploads`, {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: fileToUpload.name, data_url: dataUrl }),
          });
          const up = await upRes.json().catch(() => ({ ok: false, error: `HTTP ${upRes.status}` }));
          if (!upRes.ok || !up.ok) { alert(up.error || "File upload failed."); return; }
          objective = `${objective || "Please inspect the attached file."}\n[Attached file: ${up.path}]`;
        } catch (err) { alert(`File upload failed: ${err?.message || err}`); return; }
      }
      const res = await fetch(`/api/offices/${office}/prompt`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          objective,
          strategy: "smart",
          mode: byId("modeSelect").value,
          thread_id: thread,
          follow_up_to: target?.run,
          model: null,
          effort: null,
        }),
      });
      const out = await res.json();
      if (!res.ok || !out.ok) { alert(out.error || "Pip could not start this request."); return; }
      if (promptInputEl.value === originalInput) promptInputEl.value = "";
      if (reply === target) followUp.onclick();
      if (imgToUpload && pendingImage === imgToUpload) clearPendingImage();
      if (fileToUpload && pendingFile === fileToUpload) {
        pendingFile = null; fileUploadInput.value = "";
        if (!pendingImage) { imagePreviewChip.innerHTML = ""; imagePreviewChip.classList.add("hidden"); }
      }
      setPromptExpanded(false);
      setChatView("thread");
    } catch (_) {
      alert("Could not reach CritterHQ. Your request is still in the text box; reconnect and try again.");
    } finally {
      isSubmittingPrompt = false;
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  const extraFolderForm = byId("extraFolderForm");
  extraFolderForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentOfficeId) return;
    const inp = byId("extraFolderInput");
    const pathVal = (inp?.value || "").trim();
    if (!pathVal) return;
    const next = [...(currentSettings?.extra_folders || []), pathVal];
    const res = await fetch(`/api/offices/${currentOfficeId}/settings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ extra_folders: next }),
    });
    const out = await res.json().catch(() => ({ ok: false, error: "Save failed" }));
    if (!res.ok || !out.ok) { alert(out.error || "Could not add folder."); return; }
    currentSettings = out.settings;
    inp.value = "";
    renderPipControls();
  });

  byId("kgSearchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentOfficeId) return;
    const q = byId("kgSearchInput").value.trim();
    if (!q) return;
    const res = await fetch(`/api/offices/${currentOfficeId}/kg/search?q=${encodeURIComponent(q)}`);
    const data = await res.json();
    kgPacketBox.textContent = `${data.context_packet.packet}\n\n(~${data.context_packet.est_tokens} est. tokens · ${data.context_packet.matched_count} hits)`;
    window.CritterKGView.highlightFiles(data.context_packet.matched_files);
  });

  byId("milestoneForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentOfficeId) return;
    const input = byId("milestoneInput");
    const title = input.value.trim();
    if (!title) return;
    input.value = "";
    await fetch(`/api/offices/${currentOfficeId}/milestones`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, kind: "future", status: "planned" }),
    });
  });

  const dlg = byId("addOfficeDialog");
  let creatingOffice = false;
  dlg.addEventListener("cancel", e => { if (creatingOffice) e.preventDefault(); });
  byId("btnAddOffice").addEventListener("click", () => {
    byId("btnCreateOffice").disabled = false;
    byId("officeCreateStatus").textContent = "";
    byId("newOfficeDistrict").value = "engineering";
    dlg.showModal();
  });
  byId("btnCancelOffice").addEventListener("click", () => dlg.close());
  byId("addOfficeForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (creatingOffice) return;
    const name = byId("newOfficeName").value.trim();
    const workspace_path = byId("newOfficePath").value.trim();
    const district = byId("newOfficeDistrict").value.trim() || "engineering";
    creatingOffice = true;
    byId("btnCreateOffice").disabled = true;
    byId("btnCancelOffice").disabled = true;
    byId("btnCreateOffice").textContent = "Creating…";
    byId("officeCreateStatus").textContent = "Creating and indexing your office. Please wait…";
    let created = false;
    try {
      const res = await fetch("/api/offices", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, workspace_path, district }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || "Could not create office.");
      created = true;
      byId("officeCreateStatus").textContent = "Office created. Loading your room…";
      await loadCity(data.office.office_id);
      dlg.close();
      byId("officeCreateStatus").textContent = "";
    } catch (err) {
      byId("officeCreateStatus").textContent = created ? "Office created, but it could not be loaded. Refresh the page to open it." : `Could not confirm creation: ${err.message}. Check the office list before trying again.`;
    } finally {
      creatingOffice = false;
      byId("btnCreateOffice").disabled = created;
      byId("btnCancelOffice").disabled = false;
      byId("btnCreateOffice").textContent = "Create & Index";
    }
  });

  function drawRoundBox(x, y, w, h, r, fill, stroke, lw = 1.6) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
  }

  function drawPopupLaptop(sp, t) {
    const lx = sp.tx;
    const ly = sp.ty - 32;
    ctx.fillStyle = sp.accent;
    ctx.strokeStyle = "#8a6d52";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.ellipse(sp.tx, sp.ty + 10, 30, 14, 0, 0, Math.PI * 2);
    ctx.fill(); ctx.stroke();

    drawRoundBox(lx - 34, ly - 6, 68, 26, 7, "#dfb888", "#6d4f33", 1.8);
    const glow = 0.65 + 0.25 * Math.sin(t * 6);
    drawRoundBox(lx - 18, ly - 24, 36, 22, 4, "#f4eee4", "#594433", 1.6);
    drawRoundBox(lx - 15, ly - 21, 30, 16, 2, `rgba(126, 224, 178, ${glow})`, null);
    drawRoundBox(lx - 20, ly - 2, 40, 8, 2, "#e8dfd2", "#594433", 1.2);
  }


  function drawDoor() {
    const x = ZONES.door.nx * canvas.width;
    const y = canvas.height;
    const width = 104 - 80 * doorHoverProgress;
    drawRoundBox(x-74, y-34, 148, 30, 9, "#e6c391", "#8c613b");
    drawRoundBox(x-63, y-104, 126, 115, 18, "#edc28a", "#80532f", 4);
    drawRoundBox(x-52, y-94, 104, 104, 10, "#fff2c4", "#80532f");
    drawRoundBox(x-52, y-94, width, 104, 9, "#bc7646", "#78452b", 3);
    drawRoundBox(x-46, y-85, width-12, 56, 6, "#d8955b", "#985832");
    drawRoundBox(x+width-68, y-48, 10, 10, 5, "#ffda72", "#80532f");
  }

  function drawScene(t) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (bgReady) ctx.drawImage(bgImg, 0, 0, canvas.width, canvas.height);
    else { ctx.fillStyle = "#f4e8d6"; ctx.fillRect(0, 0, canvas.width, canvas.height); }

    for (const [zid, z] of Object.entries(ZONES)) {
      if (!z.screen) continue;
      const workingHere = Array.from(sprites.values()).some(
        (sp) => !sp.popupLaptop && Math.hypot(sp.x - z.nx * canvas.width, sp.y - z.ny * canvas.height) < 55 && (sp.state === "coding" || sp.state === "reviewing")
      );
      if (workingHere) {
        const [sx, sy, sw, sh] = z.screen;
        const pulse = 0.45 + 0.25 * Math.sin(t * 5);
        drawRoundBox(sx * canvas.width, sy * canvas.height, sw * canvas.width, sh * canvas.height, 4, `rgba(126, 224, 178, ${pulse})`, null);
      }
    }

    drawDoor();

    if (hoveredZone && hoveredZone.id !== "door") {
      const [x1, y1, x2, y2] = hoveredZone.hit;
      drawRoundBox(x1 * canvas.width, y1 * canvas.height, (x2 - x1) * canvas.width, (y2 - y1) * canvas.height, 16, "rgba(255, 248, 226, 0.16)", "rgba(230, 157, 62, 0.72)", 2.2);
    }



    const ordered = Array.from(sprites.values()).sort((a, b) => a.y - b.y);
    for (const sp of ordered) {
      if (sp.popupLaptop) drawPopupLaptop(sp, t);
    }
    for (const sp of ordered) drawCritter(sp, t);
    for (const sp of ordered) drawBubble(sp, t);
  }

  function oval(x, y, rx, ry, outline) {
    ctx.beginPath();
    ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    if (outline) ctx.stroke();
  }

  function circle(x, y, radius, outline) {
    oval(x, y, radius, radius, outline);
  }

  function drawCritter(sp, t) {
    const dist = Math.hypot(sp.tx - sp.x, sp.ty - sp.y);
    const walking = dist > 3;
    const sleeping = sp.state === "sleeping";
    const bob = walking ? Math.abs(Math.sin(t * 13)) * 9 : sleeping ? Math.sin(t * 2.2) * 1.4 : Math.sin(t * 4.5) * 3;
    const cx = sp.x;
    const cy = sp.y - bob;
    const R = 24;

    if (sp.spawnPulse > 0.02) {
      sp.spawnPulse *= 0.94;
      ctx.beginPath();
      ctx.arc(cx, cy, R + (1 - sp.spawnPulse) * 34, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(240, 182, 90, ${sp.spawnPulse})`;
      ctx.lineWidth = 3;
      ctx.stroke();
    }

    ctx.fillStyle = "rgba(66, 46, 26, 0.22)";
    ctx.beginPath();
    ctx.ellipse(sp.x, sp.y + R - 2, R * 0.92, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = sp.color;
    ctx.strokeStyle = "#4d392b";
    ctx.lineWidth = 2.2;
    if (sp.species === "bunny") {
      [-9, 9].forEach((dx, i) => {
        ctx.beginPath(); ctx.ellipse(cx + dx, cy - R - 6, 6.5, 16, i === 0 ? -0.18 : 0.18, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      });
    } else if (sp.species === "fox" || sp.species === "shiba" || sp.species === "cat") {
      [-1, 1].forEach((dir) => {
        ctx.beginPath(); ctx.moveTo(cx + dir * 18, cy - 10); ctx.lineTo(cx + dir * 13, cy - R - 11); ctx.lineTo(cx + dir * 3, cy - 17); ctx.closePath(); ctx.fill(); ctx.stroke();
      });
    } else if (sp.species === "frog") {
      [-11, 11].forEach((dx) => { circle(cx + dx, cy - R + 5, 9, true); });
    } else if (sp.species === "owl") {
      [-1, 1].forEach((dir) => {
        ctx.beginPath(); ctx.moveTo(cx + dir * 16, cy - 14); ctx.lineTo(cx + dir * 22, cy - R - 6); ctx.lineTo(cx + dir * 6, cy - 19); ctx.closePath(); ctx.fill(); ctx.stroke();
      });
    } else {
      [-16, 16].forEach((dx) => { circle(cx + dx, cy - 17, 8, true); });
    }

    ctx.fillStyle = sp.color;
    oval(cx, cy, R, R * 0.92, true);

    ctx.fillStyle = sp.accent;
    oval(cx, cy + 7, R * 0.56, R * 0.44);

    const pawLift = (sp.state === "coding" || sp.state === "reviewing") ? Math.sin(t * 18) * 3 : 0;
    ctx.fillStyle = sp.accent;
    circle(cx - 12, cy + 12 + pawLift, 5, true);
    circle(cx + 12, cy + 12 - pawLift, 5, true);

    ctx.strokeStyle = "#3c2f24"; ctx.fillStyle = "#3c2f24"; ctx.lineWidth = 2.1;
    const blink = !sleeping && Math.sin(t * 0.9 + cx) > 0.985;
    if (sleeping || blink) {
      [-8, 8].forEach((dx) => { ctx.beginPath(); ctx.arc(cx + dx, cy - 4, 4, 0.1 * Math.PI, 0.9 * Math.PI); ctx.stroke(); });
    } else {
      [-8, 8].forEach((dx) => {
        circle(cx + dx, cy - 4, 3.4);
        ctx.fillStyle = "#ffffff"; circle(cx + dx - 1.1, cy - 5.2, 1.2);
        ctx.fillStyle = "#3c2f24";
      });
    }

    ctx.fillStyle = "rgba(235, 118, 140, 0.42)";
    oval(cx - 14, cy + 1, 4.2, 2.6);
    oval(cx + 14, cy + 1, 4.2, 2.6);

    if (sp.species === "owl" || sp.species === "penguin") {
      ctx.fillStyle = "#e69d3e";
      ctx.beginPath(); ctx.moveTo(cx - 3.5, cy - 1); ctx.lineTo(cx + 3.5, cy - 1); ctx.lineTo(cx, cy + 4); ctx.closePath(); ctx.fill();
    } else {
      ctx.fillStyle = "#5c4333";
      oval(cx, cy, 2.4, 1.8);
    }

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
      circle(cx + 13, cy - 16, 4.5);
    }

    if (sleeping) {
      const drift = (t * 14) % 18;
      ctx.fillStyle = `rgba(110, 92, 76, ${1 - drift / 18})`;
      ctx.font = "700 12px Segoe UI, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("z", cx + 18 + drift * 0.3, cy - 14 - drift);
    }

    ctx.font = "700 11.5px Segoe UI, sans-serif";
    const nw = ctx.measureText(sp.name).width + 14;
    drawRoundBox(cx - nw / 2, sp.y + R + 3, nw, 19, 9, "rgba(255, 253, 249, 0.94)", "#d8c6b0", 1.2);
    ctx.fillStyle = "#3c2f24";
    ctx.textAlign = "center";
    ctx.fillText(sp.name, cx, sp.y + R + 16);
  }

  function drawBubble(sp) {
    if (sp.state === "sleeping" && !sp.isEphemeral && sp.id !== "orchestrator") return;
    let baseText = sp.bubble.length > 34 ? sp.bubble.slice(0, 33) + "…" : sp.bubble;
    if (sp.workStartMs && ["coding", "reading_kg", "reviewing", "waking"].includes(sp.state)) {
      const sec = Math.max(0, Math.floor((Date.now() - sp.workStartMs) / 1000));
      const mm = Math.floor(sec / 60);
      const ss = String(sec % 60).padStart(2, "0");
      baseText = `${baseText} · ${mm}:${ss}`;
    }
    ctx.font = "600 12px Segoe UI, sans-serif";
    const tw = Math.min(310, Math.max(64, ctx.measureText(baseText).width + 22));
    const bx = Math.max(18, Math.min(canvas.width - tw - 18, sp.x - tw / 2));
    const by = Math.max(12, sp.y - (sp.popupLaptop ? 82 : 68));
    const awake = sp.state !== "sleeping";
    drawRoundBox(bx, by, tw, 27, 13, awake ? "rgba(255, 253, 249, 0.97)" : "rgba(255, 251, 244, 0.88)", awake ? sp.color : "#d8c6b0", awake ? 2 : 1.3);
    ctx.fillStyle = "#3c2f24";
    ctx.textAlign = "center";
    ctx.fillText(baseText, bx + tw / 2, by + 18);
  }

  let frame = requestAnimationFrame(loop);

  function showOffice() {
    cancelElevatorRide();
    building.classList.add("hidden");
    elevator.classList.add("hidden");
    if (lastOfficeState?.office?.office_id === currentOfficeId) rememberVisibleReports(lastOfficeState);
    if (frame === null) frame = requestAnimationFrame(loop);
  }

  function loop(ms) {
    if (!building.classList.contains("hidden")) {
      frame = null;
      return;
    }
    const t = ms / 1000;
    const targetDoor = hoveredZone?.id === "door" ? 1 : 0;
    doorHoverProgress += (targetDoor - doorHoverProgress) * 0.18;
    for (const sp of sprites.values()) {
      sp.x += (sp.tx - sp.x) * 0.1;
      sp.y += (sp.ty - sp.y) * 0.1;
    }
    drawScene(t);
    frame = requestAnimationFrame(loop);
  }

  window.CritterKGView.init();
  window.CritterMonitorView.init();
  window.CritterTerminalView.init();
  loadCity();
})();
