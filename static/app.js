(() => {
  const root = getComputedStyle(document.documentElement);
  const palette = {
    muted: root.getPropertyValue("--muted").trim(),
    line: root.getPropertyValue("--line").trim(),
    green: "#557c5e",
    gold: "#b6813c",
  };
  let data = {};
  try {
    data = JSON.parse(document.getElementById("chart-data")?.textContent || "{}");
  } catch {
    data = {};
  }

  function prepareCanvas(canvas) {
    const ratio = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, rect.width * ratio);
    canvas.height = Math.max(1, rect.height * ratio);
    const context = canvas.getContext("2d");
    context.scale(ratio, ratio);
    return { context, width: rect.width, height: rect.height };
  }

  function drawChart(canvas, records, field, color, suffix) {
    if (!canvas || !records?.length) return false;
    const valid = records.filter(row => Number.isFinite(row[field]));
    if (!valid.length) return false;
    const view = prepareCanvas(canvas);
    const ctx = view.context;
    const width = view.width;
    const height = view.height;
    const margin = { left: 43, right: 13, top: 12, bottom: 27 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const min = Math.min(0, ...valid.map(row => Number(row[field])));
    let max = Math.max(...valid.map(row => Number(row[field])));
    if (max === min) max = min + 1;
    ctx.font = "10px DM Sans, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.strokeStyle = palette.line;
    ctx.fillStyle = palette.muted;
    for (let i = 0; i <= 4; i += 1) {
      const value = min + (max - min) * i / 4;
      const y = margin.top + plotHeight * (1 - i / 4);
      ctx.beginPath();
      ctx.moveTo(margin.left, y);
      ctx.lineTo(width - margin.right, y);
      ctx.stroke();
      ctx.fillText(Math.round(value) + suffix, margin.left - 8, y);
    }
    const points = records.map((row, i) => ({
      measured: Number.isFinite(row[field]),
      x: margin.left + (records.length === 1 ? plotWidth / 2 : plotWidth * i / (records.length - 1)),
      y: margin.top + plotHeight * (1 - (Number(row[field]) - min) / (max - min)),
      label: row.date || row.month,
    }));
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    points.forEach((point, i) => {
      if (!point.measured) return;
      if (i === 0 || !points[i - 1].measured) ctx.moveTo(point.x, point.y);
      else ctx.lineTo(point.x, point.y);
    });
    ctx.stroke();
    ctx.fillStyle = color;
    for (const point of points) {
      if (!point.measured) continue;
      ctx.beginPath();
      ctx.arc(point.x, point.y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillStyle = palette.muted;
    ctx.fillText(points[0].label, margin.left, height - 17);
    ctx.textAlign = "right";
    ctx.fillText(points[points.length - 1].label, width - margin.right, height - 17);
    return true;
  }

  const historyCanvas = document.getElementById("history-chart");
  if (!drawChart(historyCanvas, data.history, "value", palette.green, "")) {
    const emptyState = document.getElementById("history-empty");
    if (emptyState) emptyState.hidden = false;
    if (historyCanvas) historyCanvas.hidden = true;
  }
  drawChart(document.getElementById("error-chart"), data.monthly, "mae", palette.gold, "");

  const form = document.getElementById("chat-form");
  const stationSelect = document.getElementById("station-select");
  const input = document.getElementById("question");
  const log = document.getElementById("chat-log");
  const button = document.getElementById("send-button");
  const status = document.getElementById("chat-status");

  const history = [];
  const compare = document.getElementById("compare-streets");
  compare?.addEventListener("click", () => {
    input.value = "Compare forecast accuracy for all three streets using their held-out test results.";
    form.requestSubmit();
  });

  function addMessage(text, role) {
    const bubble = document.createElement("div");
    bubble.className = "message " + role + "-message";
    bubble.textContent = text;
    log.appendChild(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
  }

  form?.addEventListener("submit", async event => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question) return;
    addMessage(question, "user");
    input.value = "";
    input.disabled = true;
    button.disabled = true;
    if (compare) compare.disabled = true;
    status.textContent = "Checking the verified results…";
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, station_id: form.dataset.stationId, history }),
      });
      if (response.status === 429) throw new Error("Gemma is busy. Please try again in a moment.");
      const result = await response.json();
      if (!response.ok && !result.answer) throw new Error(result.error || "The assistant could not answer.");
      if (response.ok) {
        history.push({ role: "user", content: question }, { role: "assistant", content: result.answer.slice(0, 1200) });
        if (history.length > 8) history.splice(0, history.length - 8);
      }
      const bubble = addMessage(result.answer, "assistant");
      if (result.reference) {
        const link = document.createElement("a");
        link.href = result.reference;
        link.textContent = "U.S. EPA · Health effects of particle pollution";
        bubble.append(document.createElement("br"), link);
        log.scrollTop = log.scrollHeight;
      }
      status.textContent = result.source === "ollama"
        ? "Gemma explanation checked against station data"
        : result.source === "dashboard" ? "Answer from verified facts"
        : result.source === "scope" ? "General information only" : "Explanation service unavailable";
    } catch (error) {
      addMessage(error.message || "The assistant is unavailable.", "assistant");
      status.textContent = "Try again when the service is available";
    } finally {
      input.disabled = false;
      button.disabled = false;
      if (compare) compare.disabled = false;
      input.focus();
    }
  });

  fetch("/health").then(response => response.json()).then(result => {
    const label = document.getElementById("system-status");
    if (label) {
      const modelStatus = result.ollama_available ? "Gemma ready" : "Gemma offline";
      const apiStatus = result.openaq_key_configured ? "OpenAQ API" : "OpenAQ archive";
      label.textContent = `${modelStatus} · ${apiStatus}`;
    }
  }).catch(() => {});

  // Keep a presentation tab current without resetting chat, focus or station selection.
  async function refreshDashboard() {
    if (document.hidden || !form) return;
    try {
      const response = await fetch(location.href, { cache: "no-store" });
      if (!response.ok) return;
      const page = new DOMParser().parseFromString(await response.text(), "text/html");
      if (page.getElementById("chat-form")?.dataset.stationId !== form.dataset.stationId) return;
      const chart = JSON.parse(page.getElementById("chart-data").textContent);
      for (const selector of [".station-meta", ".live-feed-panel", ".forecast-section"]) {
        const fresh = page.querySelector(selector);
        if (fresh) document.querySelector(selector)?.replaceWith(fresh);
      }
      data.history = chart.history;
      historyCanvas.hidden = false;
      const drawn = drawChart(historyCanvas, data.history, "value", palette.green, "");
      historyCanvas.hidden = !drawn;
      document.getElementById("history-empty").hidden = drawn;
    } catch {
      // Leave the existing timestamp and readings intact during an interruption.
    }
  }
  window.setInterval(refreshDashboard, 300000);
  document.addEventListener("visibilitychange", refreshDashboard);

  stationSelect?.addEventListener("change", () => {
    const url = new URL(window.location.href);
    url.searchParams.set("station", stationSelect.value);
    window.location.assign(url);
  });
})();

  const themeToggle = document.getElementById("theme-toggle");
  const themeIcon = themeToggle?.querySelector(".theme-icon");
  const themeLabel = themeToggle?.querySelector(".theme-label");

  function applyTheme(theme) {
    document.body.dataset.theme = theme;
    const dark = theme === "dark";
    themeToggle?.setAttribute("aria-pressed", String(dark));
    themeToggle?.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
    if (themeIcon) themeIcon.textContent = dark ? "☼" : "◐";
    if (themeLabel) themeLabel.textContent = dark ? "Light" : "Dark";
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", dark ? "#101815" : "#f6f7f5");
    localStorage.setItem("airscope-theme", theme);
  }

  const savedTheme = localStorage.getItem("airscope-theme");
  applyTheme(savedTheme === "dark" ? "dark" : "light");
  themeToggle?.addEventListener("click", () => {
    applyTheme(document.body.dataset.theme === "dark" ? "light" : "dark");
  });
