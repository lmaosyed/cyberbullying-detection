const state = {
  comments: [],
  predictions: [],
  threshold: 0.5,
  manualThreshold: 0.5,
  manualResult: null,
  visibleHistory: 10,
};

const $ = (selector) => document.querySelector(selector);

function pct(value) {
  return `${Math.round((Number(value) || 0) * 100)}%`;
}

function escapeHtml(value) {
  return String(value || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function api(path, options = {}) {
  const headers = options.body instanceof FormData ? {} : { "Content-Type": "application/json" };
  const response = await fetch(path, {
    headers,
    ...options,
  });
  if (!response.ok) throw new Error(`Request failed: ${response.status}`);
  return response.json();
}

function highlightText(text, words = []) {
  let output = escapeHtml(text);
  words.forEach((word) => {
    if (!word) return;
    const pattern = new RegExp(`\\b(${word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})\\b`, "gi");
    output = output.replace(pattern, '<span class="flag">$1</span>');
  });
  return output;
}

function renderSummary(summary) {
  const el = $("#summary");
  if (!el || !summary) return;
  el.innerHTML = [
    ["Total", summary.total ?? 0],
    ["Toxic", summary.toxic ?? 0],
    ["Safe", summary.safe ?? 0],
    ["Toxic ratio", pct(summary.toxic_ratio)],
  ]
    .map(([label, value]) => `<article class="stat"><span>${label}</span><strong>${value}</strong></article>`)
    .join("");
}

function sortedPredictions() {
  const mode = $("#sortMode")?.value || "default";
  const items = [...state.predictions];
  if (mode === "highest") return items.sort((a, b) => b.confidence - a.confidence);
  if (mode === "lowest") return items.sort((a, b) => a.confidence - b.confidence);
  return items;
}

function commentMarkup(item) {
  const prediction = item.label
    ? `<span class="badge ${item.severity}">${item.label} · ${pct(item.confidence)}</span>`
    : `<span class="badge pending">pending</span>`;
  const explanation = item.label
    ? `<div class="explain">
        <strong>Preprocessing</strong>
        <span>Original: ${escapeHtml(item.text)}</span>
        <span>Processed: ${escapeHtml(item.processed || "")}</span>
        <span>Top terms: ${(item.top_terms || []).map((term) => escapeHtml(term.term)).join(", ") || "none"}</span>
      </div>`
    : "";
  return `<article class="comment" data-id="${escapeHtml(item.id)}">
    <div class="comment-head">
      <strong>@${escapeHtml(item.username || "tester")}</strong>
      ${prediction}
    </div>
    <div class="comment-meta">
      <span>${item.timestamp ? new Date(item.timestamp).toLocaleString() : "now"}</span>
      ${item.severity ? `<span>${escapeHtml(item.severity)} severity</span>` : ""}
    </div>
    <p>${highlightText(item.text, item.flagged_words)}</p>
    ${explanation}
    <div class="comment-actions">
      <button class="secondary" data-action="flag">Flag user</button>
      <button class="danger" data-action="remove">Remove comment</button>
    </div>
  </article>`;
}

function renderFeed() {
  const feed = $("#feed");
  if (!feed) return;
  const items = state.predictions.length ? sortedPredictions() : state.comments;
  feed.innerHTML = items.map(commentMarkup).join("");
}

function renderManualResult(item) {
  const el = $("#manualResult");
  if (!el) return;
  el.innerHTML = item ? commentMarkup(item) : "";
}

function renderScanReport(report) {
  const panel = $("#scanReport");
  if (!panel) return;
  if (!report) {
    panel.classList.add("hidden");
    panel.innerHTML = "";
    return;
  }
  const evaluation = report.evaluation;
  const cards = [
    ["Rows scanned", report.summary?.dataset_rows ?? 0],
    ["Toxic", report.summary?.toxic ?? 0],
    ["Safe", report.summary?.safe ?? 0],
    ["Users to flag", report.summary?.users_to_flag ?? 0],
    ["Toxic ratio", pct(report.summary?.toxic_ratio)],
  ];
  panel.classList.remove("hidden");
  panel.innerHTML = `
    <div class="scan-top">
      <div>
        <h2>${escapeHtml(report.dataset_name || "Dataset scan")}</h2>
        <p>Threshold ${Number(report.threshold || state.manualThreshold).toFixed(2)}</p>
      </div>
      <a class="scan-link" href="/dashboard">Open dashboard</a>
    </div>
    <section class="summary-grid compact-grid">
      ${cards.map(([label, value]) => `<article class="stat"><span>${label}</span><strong>${value}</strong></article>`).join("")}
    </section>
    <div class="scan-grid">
      <article class="panel">
        <h2>Evaluation Metrics</h2>
        ${
          evaluation
            ? `<table class="matrix">
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Accuracy</td><td>${pct(evaluation.accuracy)}</td></tr>
                <tr><td>Precision</td><td>${pct(evaluation.precision)}</td></tr>
                <tr><td>Recall</td><td>${pct(evaluation.recall)}</td></tr>
                <tr><td>F1 Score</td><td>${pct(evaluation.f1)}</td></tr>
              </table>`
            : "<p>No labels found in this dataset, so evaluation metrics are not available.</p>"
        }
      </article>
      <article class="panel">
        <h2>Severity Distribution</h2>
        <div class="mini-bars">${miniBars(report.summary?.severity_distribution || {})}</div>
      </article>
    </div>
    <article class="panel">
      <h2>Most Risky Comments</h2>
      <div class="feed">${(report.high_risk_examples || []).slice(0, 6).map(commentMarkup).join("")}</div>
    </article>
  `;
}

function setUploadLoading(active) {
  const overlay = $("#loadingOverlay");
  if (!overlay) return;
  overlay.classList.toggle("hidden", !active);
  document.body.classList.toggle("busy", active);
}

async function loadComments() {
  const data = await api("/get_comments?count=30");
  state.comments = data.comments;
  state.predictions = [];
  renderSummary({ total: state.comments.length, toxic: 0, safe: state.comments.length, toxic_ratio: 0 });
  renderFeed();
}

async function analyzeBatch() {
  const source = state.predictions.length ? state.predictions : state.comments;
  const data = await api("/analyze_batch", {
    method: "POST",
    body: JSON.stringify({ comments: source, threshold: state.threshold }),
  });
  state.predictions = data.predictions;
  renderSummary(data.summary);
  renderFeed();
}

async function analyzeManual() {
  const text = $("#manualText").value.trim();
  if (!text) return;
  const result = await api("/predict", {
    method: "POST",
    body: JSON.stringify({ text, threshold: state.manualThreshold }),
  });
  state.manualResult = { ...result, id: `manual-${Date.now()}`, username: "tester", timestamp: new Date().toISOString() };
  renderManualResult(state.manualResult);
}

async function analyzeUploadedDataset() {
  const input = $("#datasetUpload");
  if (!input?.files?.length) return;
  const form = new FormData();
  form.append("file", input.files[0]);
  form.append("threshold", String(state.manualThreshold));
  setUploadLoading(true);
  try {
    const report = await api("/analyze_uploaded_dataset", {
      method: "POST",
      body: form,
    });
    renderScanReport(report);
  } finally {
    setUploadLoading(false);
  }
}

async function scanEntireDataset() {
  const report = await api("/scan_full_dataset", {
    method: "POST",
    body: JSON.stringify({ threshold: state.manualThreshold }),
  });
  renderScanReport(report);
}

function setMode(mode) {
  const manual = mode === "manual";
  $("#datasetMode")?.classList.toggle("hidden", manual);
  $("#datasetControls")?.classList.toggle("hidden", manual);
  $("#manualPanel")?.classList.toggle("hidden", !manual);
}

function currentItemFromElement(comment) {
  const id = comment.dataset.id;
  return (
    state.predictions.find((item) => item.id === id) ||
    state.comments.find((item) => item.id === id) ||
    (state.manualResult?.id === id ? state.manualResult : null) ||
    {
      id,
      username: comment.querySelector(".comment-head strong")?.textContent.replace("@", "") || "tester",
      text: comment.querySelector("p")?.textContent || "",
    }
  );
}

async function sendModerationAction(comment, action) {
  const item = currentItemFromElement(comment);
  await api("/moderation_actions", {
    method: "POST",
    body: JSON.stringify({ ...item, action }),
  });
}

function removeFromState(id) {
  state.comments = state.comments.filter((item) => item.id !== id);
  state.predictions = state.predictions.filter((item) => item.id !== id);
}

function bindModeration(containerSelector) {
  const container = $(containerSelector);
  if (!container) return;
  container.addEventListener("click", async (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    const comment = button.closest(".comment");
    if (!comment) return;
    const action = button.dataset.action;
    if (action === "flag") {
      button.textContent = "User flagged";
      button.disabled = true;
      await sendModerationAction(comment, "flagged");
    }
    if (action === "remove") {
      await sendModerationAction(comment, "removed");
      removeFromState(comment.dataset.id);
      comment.remove();
    }
  });
}

function bindFeedPage() {
  if (!$("#feed")) return;
  $("#threshold").addEventListener("input", (event) => {
    state.threshold = Number(event.target.value);
    $("#thresholdValue").textContent = state.threshold.toFixed(2);
  });
  $("#manualThreshold").addEventListener("input", (event) => {
    state.manualThreshold = Number(event.target.value);
    $("#manualThresholdValue").textContent = state.manualThreshold.toFixed(2);
  });
  $("#manualMode").addEventListener("click", () => setMode("manual"));
  $("#datasetModeButton").addEventListener("click", () => setMode("dataset"));
  $("#loadComments").addEventListener("click", loadComments);
  $("#analyze").addEventListener("click", analyzeBatch);
  $("#testAnalyze").addEventListener("click", analyzeManual);
  $("#analyzeUpload").addEventListener("click", analyzeUploadedDataset);
  $("#scanEntireDataset").addEventListener("click", scanEntireDataset);
  $("#sortMode").addEventListener("change", renderFeed);
  bindModeration("#feed");
  bindModeration("#manualResult");
  bindModeration("#scanReport");
  loadComments().catch(console.error);
}

function metricRows(metrics) {
  return `<table class="matrix">
    <tr><th>Metric</th><th>Value</th></tr>
    <tr><td>Accuracy</td><td>${pct(metrics.accuracy)}</td></tr>
    <tr><td>Precision</td><td>${pct(metrics.precision)}</td></tr>
    <tr><td>Recall</td><td>${pct(metrics.recall)}</td></tr>
    <tr><td>F1 Score</td><td>${pct(metrics.f1)}</td></tr>
    <tr><td>Training rows</td><td>${Number(metrics.training_rows || 0).toLocaleString()}</td></tr>
  </table>`;
}

function comparisonTable(comparison = {}) {
  const entries = Object.entries(comparison);
  if (!entries.length) return "<p>Retrain the model to generate comparison metrics.</p>";
  return `<table class="matrix comparison-table">
    <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
    ${entries
      .map(([name, values]) => `<tr>
        <th>${escapeHtml(name)}</th>
        <td>${pct(values.accuracy)}</td>
        <td>${pct(values.precision)}</td>
        <td>${pct(values.recall)}</td>
        <td>${pct(values.f1)}</td>
      </tr>`)
      .join("")}
  </table>`;
}

function metricChart(metrics) {
  return [
    ["Accuracy", metrics.accuracy, "teal"],
    ["Precision", metrics.precision, "coral"],
    ["Recall", metrics.recall, "green"],
    ["F1 Score", metrics.f1, "gold"],
  ]
    .map(([label, value, color]) => `<div class="metric-row">
      <div><strong>${label}</strong><span>${pct(value)}</span></div>
      <div class="bar-track"><span class="${color}" style="width: ${Math.round((Number(value) || 0) * 100)}%"></span></div>
    </div>`)
    .join("");
}

function maxValue(values) {
  return Math.max(1, ...values.map((value) => Number(value) || 0));
}

function miniBars(data, formatter = (value) => value) {
  const entries = Object.entries(data || {});
  const max = maxValue(entries.map(([, value]) => value));
  if (!entries.length) return "<p>No data yet.</p>";
  return entries
    .map(([label, value]) => `<div class="mini-bar">
      <div><strong>${escapeHtml(label)}</strong><span>${formatter(value)}</span></div>
      <div class="bar-track"><span class="teal" style="width: ${Math.max(5, Math.round((Number(value) / max) * 100))}%"></span></div>
    </div>`)
    .join("");
}

function renderTerms(terms) {
  if (!terms || !terms.length) return "<p>Analyze comments to collect toxic term trends.</p>";
  return terms
    .map(([term, count]) => `<span class="term-chip">${escapeHtml(term)} <strong>${count}</strong></span>`)
    .join("");
}

function renderHistory(history) {
  const filter = $("#historyFilter")?.value || "all";
  const sort = $("#historySort")?.value || "newest";
  let items = [...history];
  if (filter !== "all") items = items.filter((item) => item.prediction === filter);
  if (sort === "highest") items.sort((a, b) => b.confidence - a.confidence);
  if (sort === "lowest") items.sort((a, b) => a.confidence - b.confidence);
  if (sort === "newest") items.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));

  const visible = items.slice(0, state.visibleHistory);
  $("#historyLog").innerHTML =
    visible
      .map((item) => `<div class="history-item">
        <strong>${escapeHtml(item.prediction)} · ${pct(item.confidence)}</strong>
        <span>${escapeHtml(item.text)}</span>
        <span class="muted">${new Date(item.timestamp).toLocaleString()} · ${escapeHtml(item.severity)} · @${escapeHtml(item.username || "tester")}</span>
      </div>`)
      .join("") || "<p>No history yet.</p>";

  const more = $("#loadMoreHistory");
  if (more) {
    more.classList.toggle("hidden", state.visibleHistory >= items.length);
    more.textContent = state.visibleHistory >= items.length ? "All history loaded" : `Load more (${items.length - state.visibleHistory} left)`;
  }
}

function renderModerationActions(actions) {
  const el = $("#moderationActions");
  if (!el) return;
  if (!actions.length) {
    el.innerHTML = "<p>No moderation actions yet.</p>";
    return;
  }
  el.innerHTML = actions
    .slice()
    .sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp))
    .slice(0, 12)
    .map((item) => `<div class="action-item ${escapeHtml(item.action)}" data-action-id="${escapeHtml(item.action_id || "")}">
      <div class="action-head">
        <strong>${escapeHtml(item.action)} · @${escapeHtml(item.username)}</strong>
        <button class="secondary small-button" data-delete-action="${escapeHtml(item.action_id || "")}">Delete</button>
      </div>
      <span>${escapeHtml(item.text)}</span>
      <span class="muted">${new Date(item.timestamp).toLocaleString()} · ${escapeHtml(item.prediction || "not analyzed")} ${item.confidence ? `· ${pct(item.confidence)}` : ""}</span>
    </div>`)
    .join("");
}

function bindActionDeletes() {
  const container = $("#moderationActions");
  if (!container) return;
  container.onclick = async (event) => {
    const button = event.target.closest("[data-delete-action]");
    if (!button) return;
    const actionId = button.dataset.deleteAction;
    if (!actionId) return;
    await api("/moderation_actions", {
      method: "DELETE",
      body: JSON.stringify({ action_id: actionId }),
    });
    await loadDashboard();
  };
}

async function loadDashboard() {
  if (!$("#analyticsCards")) return;
  const [metrics, historyData, actionData, analytics] = await Promise.all([api("/metrics"), api("/history"), api("/moderation_actions"), api("/analytics")]);
  const history = historyData.history || [];
  const actions = actionData.actions || [];
  const flagged = analytics.action_counts?.flagged || 0;
  const removed = analytics.action_counts?.removed || 0;
  $("#analyticsCards").innerHTML = [
    ["Analyzed", analytics.total_analyzed || 0],
    ["Toxic", analytics.toxic || 0],
    ["Flagged", flagged],
    ["Removed", removed],
    ["Avg confidence", pct(analytics.average_confidence)],
    ["Toxic ratio", pct(analytics.toxic_ratio)],
  ].map(([label, value]) => `<article class="stat colorful"><span>${label}</span><strong>${value}</strong></article>`).join("");
  $("#metricChart").innerHTML = metricChart(metrics);
  $("#metricsTable").innerHTML = metricRows(metrics);
  $("#modelComparison").innerHTML = comparisonTable(metrics.model_comparison || {});
  const cm = metrics.confusion_matrix || [[0, 0], [0, 0]];
  $("#confusionMatrix").innerHTML = `<table class="matrix">
    <tr><th></th><th>Predicted safe</th><th>Predicted toxic</th></tr>
    <tr><th>Actual safe</th><td>${cm[0][0].toLocaleString()}</td><td>${cm[0][1].toLocaleString()}</td></tr>
    <tr><th>Actual toxic</th><td>${cm[1][0].toLocaleString()}</td><td>${cm[1][1].toLocaleString()}</td></tr>
  </table>`;
  $("#errorAnalysis").textContent = `False positives: ${(metrics.false_positives || 0).toLocaleString()}. False negatives: ${(metrics.false_negatives || 0).toLocaleString()}.`;
  $("#severityChart").innerHTML = miniBars(analytics.severity_distribution || {});
  $("#confidenceBands").innerHTML = miniBars(analytics.confidence_bands || {});
  $("#thresholdImpact").innerHTML = miniBars(analytics.threshold_impact || {}, (value) => `${value} toxic`);
  $("#toxicTerms").innerHTML = renderTerms(analytics.top_toxic_words || []);
  renderModerationActions(actions);
  bindActionDeletes();
  renderHistory(history);
  $("#historyFilter").onchange = () => {
    state.visibleHistory = 10;
    renderHistory(history);
  };
  $("#historySort").onchange = () => {
    state.visibleHistory = 10;
    renderHistory(history);
  };
  $("#loadMoreHistory").onclick = () => {
    state.visibleHistory += 10;
    renderHistory(history);
  };
}

function bindDashboardPage() {
  if (!$("#analyticsCards")) return;
  $("#refreshDashboard").addEventListener("click", loadDashboard);
  loadDashboard().catch(console.error);
}

bindFeedPage();
bindDashboardPage();
