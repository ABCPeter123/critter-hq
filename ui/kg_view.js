/* Interactive Visual Knowledge Graph Explorer (Force-Directed Canvas + Blast Radius Highlight) */
window.CritterKGView = (() => {
  const PALETTE = ["#5c916d", "#e69d3e", "#4e9db3", "#de7a93", "#8c6ec9", "#c97b54", "#6e88b8", "#b3944c"];
  let canvas, ctx, legendEl, detailEl;
  let nodes = [];
  let edges = [];
  let groupColors = {};
  let selectedId = null;
  let blastIds = new Set();
  let searchHighlightIds = new Set();
  let dragNode = null;
  let rafId = null;
  let activeOfficeId = null;

  function init() {
    canvas = document.getElementById("kgCanvas");
    ctx = canvas.getContext("2d");
    legendEl = document.getElementById("kgLegend");
    detailEl = document.getElementById("kgNodeDetail");

    canvas.addEventListener("mousedown", onDown);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  function resize() {
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = Math.max(500, Math.floor(rect.width));
    canvas.height = Math.max(400, Math.floor(rect.height));
  }

  function colorForGroup(group) {
    if (!groupColors[group]) {
      const idx = Object.keys(groupColors).length % PALETTE.length;
      groupColors[group] = PALETTE[idx];
    }
    return groupColors[group];
  }

  async function loadGraph(officeId) {
    activeOfficeId = officeId;
    resize();
    const res = await fetch(`/api/offices/${officeId}/kg/graph?max_nodes=75`);
    const data = await res.json();
    if (!data.ok) return;

    groupColors = {};
    selectedId = null;
    blastIds = new Set();
    searchHighlightIds = new Set();

    const cx = canvas.width / 2;
    const cy = canvas.height / 2;
    const radius = Math.min(cx, cy) * 0.68;

    nodes = (data.nodes || []).map((n, i) => {
      const angle = (i / Math.max(1, data.nodes.length)) * Math.PI * 2;
      const spread = 0.55 + (i % 3) * 0.2;
      return {
        ...n,
        color: colorForGroup(n.group),
        r: Math.min(22, Math.max(9, 8 + Math.sqrt(n.symbol_count || 1) * 1.9 + (n.inbound_refs || 0) * 0.9)),
        x: cx + Math.cos(angle) * radius * spread,
        y: cy + Math.sin(angle) * radius * spread,
        vx: 0,
        vy: 0,
      };
    });

    const nodeMap = new Map(nodes.map((n) => [n.id, n]));
    edges = (data.edges || [])
      .map((e) => ({ source: nodeMap.get(e.source), target: nodeMap.get(e.target), kind: e.kind }))
      .filter((e) => e.source && e.target);

    // Warm up force layout for 90 ticks so graph opens nicely spread out
    for (let k = 0; k < 90; k++) stepPhysics();

    legendEl.innerHTML = Object.entries(groupColors).slice(0, 8).map(([g, col]) =>
      `<span class="legend-chip"><span class="crew-dot" style="background:${col}"></span>${g}</span>`
    ).join("");

    document.getElementById("kgModalSub").textContent =
      `Showing top ${data.node_count} connected files & ${data.edge_count} import edges (SQLite WAL on SSD)`;

    if (!rafId) loop();
  }

  function highlightFiles(fileList) {
    searchHighlightIds = new Set(fileList || []);
  }

  function stepPhysics() {
    const cx = canvas.width / 2;
    const cy = canvas.height / 2;
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      if (a === dragNode) continue;
      // Gentle pull toward center
      a.vx += (cx - a.x) * 0.0016;
      a.vy += (cy - a.y) * 0.0016;
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        const minDist = (a.r + b.r) * 2.7;
        if (dist < minDist * 2.2) {
          const rep = (minDist * minDist) / (dist * dist) * 0.28;
          const fx = (dx / dist) * rep;
          const fy = (dy / dist) * rep;
          a.vx -= fx; a.vy -= fy;
          if (b !== dragNode) { b.vx += fx; b.vy += fy; }
        }
      }
    }
    for (const e of edges) {
      const dx = e.target.x - e.source.x;
      const dy = e.target.y - e.source.y;
      const dist = Math.hypot(dx, dy) || 1;
      const targetLen = 105;
      const pull = (dist - targetLen) * 0.006;
      const fx = (dx / dist) * pull;
      const fy = (dy / dist) * pull;
      if (e.source !== dragNode) { e.source.vx += fx; e.source.vy += fy; }
      if (e.target !== dragNode) { e.target.vx -= fx; e.target.vy -= fy; }
    }
    for (const n of nodes) {
      if (n === dragNode) continue;
      n.vx *= 0.84;
      n.vy *= 0.84;
      n.x = Math.max(36, Math.min(canvas.width - 36, n.x + n.vx));
      n.y = Math.max(46, Math.min(canvas.height - 46, n.y + n.vy));
    }
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw edges
    for (const e of edges) {
      const isHot = selectedId && (e.source.id === selectedId || e.target.id === selectedId || blastIds.has(e.source.id));
      ctx.beginPath();
      ctx.moveTo(e.source.x, e.source.y);
      ctx.lineTo(e.target.x, e.target.y);
      ctx.strokeStyle = isHot ? "rgba(222, 122, 147, 0.8)" : "rgba(124, 107, 90, 0.25)";
      ctx.lineWidth = isHot ? 2.2 : 1.1;
      ctx.stroke();
    }

    // Draw nodes
    for (const n of nodes) {
      const isSel = n.id === selectedId;
      const isBlast = blastIds.has(n.id);
      const isHit = searchHighlightIds.has(n.id);

      if (isSel || isBlast || isHit) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r + 6, 0, Math.PI * 2);
        ctx.fillStyle = isSel ? "rgba(230, 157, 62, 0.35)" : isBlast ? "rgba(222, 122, 147, 0.32)" : "rgba(92, 145, 109, 0.32)";
        ctx.fill();
      }

      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = isBlast ? "#de7a93" : n.color;
      ctx.fill();
      ctx.strokeStyle = isSel ? "#3c2f24" : "#fffdf9";
      ctx.lineWidth = isSel ? 2.8 : 2;
      ctx.stroke();

      // Label for bigger/highlighted nodes
      if (n.r >= 11 || isSel || isBlast || isHit || nodes.length <= 30) {
        ctx.font = `${isSel ? "700" : "600"} 11px Segoe UI, sans-serif`;
        ctx.textAlign = "center";
        ctx.fillStyle = "#3c2f24";
        ctx.fillText(n.label, n.x, n.y + n.r + 13);
      }
    }
  }

  function loop() {
    const overlay = document.getElementById("kgOverlay");
    if (overlay && !overlay.classList.contains("hidden")) {
      stepPhysics();
      draw();
    }
    rafId = requestAnimationFrame(loop);
  }

  function pickNode(ev) {
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      if (Math.hypot(n.x - x, n.y - y) <= n.r + 5) return n;
    }
    return null;
  }

  function onDown(ev) {
    const hit = pickNode(ev);
    if (hit) {
      dragNode = hit;
      selectNode(hit);
    }
  }

  function onMove(ev) {
    if (!dragNode) return;
    const rect = canvas.getBoundingClientRect();
    dragNode.x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    dragNode.y = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    dragNode.vx = 0; dragNode.vy = 0;
  }

  function onUp() { dragNode = null; }

  async function selectNode(n) {
    selectedId = n.id;
    blastIds = new Set();
    let blastHtml = "";
    if (activeOfficeId) {
      const r = await fetch(`/api/offices/${activeOfficeId}/kg/blast?path=${encodeURIComponent(n.id)}`);
      const b = await r.json();
      if (b.ok && b.dependents.length) {
        blastIds = new Set(b.dependents.map((d) => d.path));
        blastHtml = `<div class="block-title" style="margin-top:8px;color:#b84c68">Blast Radius (${b.dependents.length} dependent files)</div>
          <div class="chip-wrap" style="margin-top:4px">${b.dependents.map((d) => `<span class="soft-chip">d${d.depth}: ${d.path}</span>`).join("")}</div>`;
      } else {
        blastHtml = `<div class="helper-text" style="margin-top:6px">No reverse-import dependents detected.</div>`;
      }
    }

    const symHtml = (n.symbols || []).length
      ? `<div class="sym-list">${n.symbols.map((s) => `<div class="sym-item">L${s.start_line} · <b>${s.name}</b> (${s.kind})</div>`).join("")}</div>`
      : `<div class="helper-text">No extracted symbols.</div>`;

    detailEl.innerHTML = `
      <h3>📄 ${n.id}</h3>
      <div class="helper-text">${n.language} · ${n.line_count} lines · ${n.symbol_count} symbols · ${n.inbound_refs} inbound refs</div>
      ${n.summary ? `<p class="helper-text" style="margin-top:4px;color:#3c2f24">${n.summary}</p>` : ""}
      ${blastHtml}
      <div class="block-title" style="margin-top:10px">Extracted Symbols</div>
      ${symHtml}
    `;
  }

  return { init, loadGraph, highlightFiles };
})();
