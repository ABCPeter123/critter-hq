/* Cozy PowerShell Studio Workbench with Smart AI-Assisted Coding */
window.CritterTerminalView = (() => {
  let activeOfficeId = null;
  let cmdHistory = [];
  let histIdx = -1;
  let lastFailed = null;
  let running = false;

  function escHtml(s) {
    return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function renderHistory(cwd, history) {
    document.getElementById("shellCwdLabel").textContent = `PS ${cwd}>`;
    const feed = document.getElementById("shellOutputFeed");
    if (!history || !history.length) {
      feed.innerHTML = `<div class="term-welcome">☕ Welcome to the Cozy PowerShell Workbench!<br><span>Run commands directly in <b>${escHtml(cwd)}</b>, or ask Mochi on the right to write &amp; fix PowerShell commands with Knowledge Graph awareness.</span></div>`;
      return;
    }
    cmdHistory = history.map((h) => h.command);
    histIdx = cmdHistory.length;

    feed.innerHTML = history.map((h, idx) => {
      const okBadge = h.ok
        ? `<span class="term-badge ok">✓ 0 · ${h.duration_s}s</span>`
        : `<span class="term-badge err">✕ ${h.exit_code} · ${h.duration_s}s</span>`;
      const fixBtn = !h.ok
        ? `<button type="button" class="term-fix-btn" data-fix-idx="${idx}">🩹 Fix with AI</button>`
        : "";
      return `
        <div class="term-entry">
          <div class="term-cmd-line">
            <span class="term-prompt">PS ${escHtml(h.cwd)}&gt;</span>
            <code>${escHtml(h.command)}</code>
            <span class="term-right">${fixBtn}${okBadge}</span>
          </div>
          ${h.stdout ? `<pre class="term-out">${escHtml(h.stdout)}</pre>` : ""}
          ${h.stderr ? `<pre class="term-err">${escHtml(h.stderr)}</pre>` : ""}
        </div>`;
    }).join("");
    feed.scrollTop = feed.scrollHeight;

    feed.querySelectorAll("[data-fix-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const entry = history[Number(btn.dataset.fixIdx)];
        if (!entry) return;
        lastFailed = entry;
        requestAssist(`Fix why this PowerShell command failed and give me the corrected command`, entry.command, entry.stderr || entry.stdout);
      });
    });
  }

  async function refresh() {
    if (!activeOfficeId) return;
    const res = await fetch(`/api/offices/${activeOfficeId}/shell`);
    const data = await res.json();
    if (data.ok) renderHistory(data.cwd, data.history);
  }

  async function runCommand(cmdText) {
    if (!activeOfficeId || !cmdText.trim() || running) return;
    running = true;
    const runBtn = document.getElementById("btnShellRun");
    const stopBtn = document.getElementById("btnShellStop");
    runBtn.disabled = true;
    runBtn.textContent = "Running...";
    stopBtn.classList.remove("hidden");

    try {
      const res = await fetch(`/api/offices/${activeOfficeId}/shell/exec`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command: cmdText.trim(), timeout_s: 90 }),
      });
      const out = await res.json();
      if (!out.ok) lastFailed = out;
      await refresh();
    } finally {
      running = false;
      runBtn.disabled = false;
      runBtn.textContent = "Run ↵";
      stopBtn.classList.add("hidden");
    }
  }

  async function requestAssist(intent, lastCmd = "", lastErr = "") {
    if (!activeOfficeId || !intent.trim()) return;
    const card = document.getElementById("aiSuggestCard");
    const btn = document.getElementById("btnAiShellAsk");
    btn.disabled = true;
    btn.textContent = "Thinking...";
    card.classList.remove("hidden");
    card.innerHTML = `<div class="helper-text">🐹 Mochi is checking the Knowledge Graph and crafting your PowerShell command...</div>`;

    try {
      const res = await fetch(`/api/offices/${activeOfficeId}/shell/assist`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ intent: intent.trim(), last_command: lastCmd, last_error: lastErr }),
      });
      const data = await res.json();
      if (!data.ok) {
        card.innerHTML = `<div class="helper-text" style="color:#a83b4e">⚠️ ${escHtml(data.error || "AI assist failed")}</div>`;
        return;
      }
      const riskTag = data.risk === "write"
        ? `<span class="soft-chip" style="background:#fdf0f2;color:#9c2b3d">✏️ Modifies files</span>`
        : `<span class="soft-chip" style="background:#e6f2ea;color:#2f5b3f">✅ Safe / Read-only</span>`;
      card.innerHTML = `
        <div class="block-head">
          <strong>✨ Suggested PowerShell</strong>
          <span class="helper-text">${escHtml(data.model)} · ${data.duration_s}s</span>
        </div>
        <div style="margin:4px 0">${riskTag}</div>
        <textarea id="aiSuggestedCmd" class="ai-cmd-edit" rows="3">${escHtml(data.command)}</textarea>
        <p class="helper-text" style="margin-top:4px;color:#3c2f24">${escHtml(data.explanation)}</p>
        <div class="ai-cmd-actions">
          <button type="button" id="btnRunSuggested" class="btn btn-warm btn-xs">▶ Run Command</button>
          <button type="button" id="btnCopySuggested" class="btn btn-soft btn-xs">↓ Put in Input</button>
          <button type="button" id="btnHandOffPip" class="btn btn-sage btn-xs">🦉 Ask Pip to Edit</button>
        </div>
      `;
      document.getElementById("btnRunSuggested").addEventListener("click", () => {
        runCommand(document.getElementById("aiSuggestedCmd").value);
      });
      document.getElementById("btnCopySuggested").addEventListener("click", () => {
        const inp = document.getElementById("shellCmdInput");
        inp.value = document.getElementById("aiSuggestedCmd").value.trim();
        inp.focus();
      });
      document.getElementById("btnHandOffPip").addEventListener("click", async () => {
        const taskPrompt = `${intent}. Context command: ${document.getElementById("aiSuggestedCmd").value.trim()}`;
        await fetch(`/api/offices/${activeOfficeId}/prompt`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ objective: taskPrompt, strategy: "auto", mode: "edit" }),
        });
        close();
      });
    } finally {
      btn.disabled = false;
      btn.textContent = "✨ Generate";
    }
  }

  function init() {
    const form = document.getElementById("shellForm");
    const input = document.getElementById("shellCmdInput");
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const cmd = input.value.trim();
      if (!cmd) return;
      input.value = "";
      runCommand(cmd);
    });

    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowUp" && cmdHistory.length) {
        e.preventDefault();
        histIdx = Math.max(0, histIdx - 1);
        input.value = cmdHistory[histIdx] || "";
      } else if (e.key === "ArrowDown" && cmdHistory.length) {
        e.preventDefault();
        histIdx = Math.min(cmdHistory.length, histIdx + 1);
        input.value = cmdHistory[histIdx] || "";
      }
    });

    document.getElementById("btnShellStop").addEventListener("click", async () => {
      if (!activeOfficeId) return;
      await fetch(`/api/offices/${activeOfficeId}/shell/stop`, { method: "POST" });
    });

    document.getElementById("btnShellClear").addEventListener("click", async () => {
      if (!activeOfficeId) return;
      await fetch(`/api/offices/${activeOfficeId}/shell/clear`, { method: "POST" });
      await refresh();
    });

    document.querySelectorAll("[data-quick-cmd]").forEach((btn) => {
      btn.addEventListener("click", () => runCommand(btn.dataset.quickCmd));
    });

    document.getElementById("aiShellForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = document.getElementById("aiShellInput");
      const intent = inp.value.trim();
      if (!intent) return;
      requestAssist(intent);
    });
  }

  function open(officeId) {
    activeOfficeId = officeId;
    document.getElementById("terminalOverlay").classList.remove("hidden");
    refresh();
    setTimeout(() => document.getElementById("shellCmdInput").focus(), 60);
  }

  function close() {
    document.getElementById("terminalOverlay").classList.add("hidden");
  }

  return { init, open, close, refresh };
})();
