/* global echarts */
import {
  PALETTE,
  exportChartPng,
  exportCurvesCsv,
  formatCompact,
  formatMetric,
  renderCurvesChart,
  renderParetoChart,
  renderProfileChart,
} from "/static/charts.js";

const state = {
  activeView: "curves",
  status: null,
  metricsCatalog: [],
  runs: [],
  results: [],
  suites: [],
  presets: [],
  jobs: [],
  selectedJobId: null,
  selectedEvalId: null,
  // Curves selections
  curveMetricKey: null,
  curveComposite: new Set(),
  curveRuns: new Set(),
  curveBaselines: new Set(),
  lastCurveData: null,
  // Leaderboard selections
  lbData: null,
  lbProfileIds: new Set(),
  // Launch state
  launchMode: "single",
  lastProbe: null,
  discoveredCheckpoints: [],
  // ECharts instances
  charts: {
    curves: null,
    pareto: null,
    profile: null,
  },
};

const $ = (id) => document.getElementById(id);

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove("show"), 3200);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json();
}

function ensureCharts() {
  if (!state.charts.curves && $("chart-curves")) {
    state.charts.curves = echarts.init($("chart-curves"));
  }
  if (!state.charts.pareto && $("chart-pareto")) {
    state.charts.pareto = echarts.init($("chart-pareto"));
  }
  if (!state.charts.profile && $("chart-profile")) {
    state.charts.profile = echarts.init($("chart-profile"));
  }
}

window.addEventListener("resize", () => {
  Object.values(state.charts).forEach((c) => c && c.resize());
});

// =========================================================================
// Navigation & Theme
// =========================================================================
function switchView(viewName) {
  state.activeView = viewName;
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });
  ensureCharts();
  setTimeout(() => Object.values(state.charts).forEach((c) => c && c.resize()), 30);

  if (viewName === "curves") loadCurves();
  if (viewName === "leaderboard") loadLeaderboard();
  if (viewName === "explorer") renderExplorer();
}

function inspectEvalFromAnywhere(evalId) {
  switchView("explorer");
  loadEvalDetail(evalId);
}

function initTheme() {
  const saved = localStorage.getItem("pretrain-eval-theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  $("btn-theme").textContent = saved === "dark" ? "Light" : "Dark";
  $("btn-theme").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("pretrain-eval-theme", next);
    $("btn-theme").textContent = next === "dark" ? "Light" : "Dark";
    if (state.lastCurveData && state.charts.curves) drawCurrentCurves();
    if (state.lbData && state.charts.pareto) drawLeaderboardCharts();
  });
}

// =========================================================================
// Data Bootstrap & Refresh
// =========================================================================
async function bootstrap(forceRefresh = false) {
  if (forceRefresh) {
    await api("/api/refresh", { method: "POST" });
  }
  const [status, metrics, runs, results, suites, presets, jobs] = await Promise.all([
    api("/api/status"),
    api("/api/metrics"),
    api("/api/runs"),
    api("/api/results"),
    api("/api/suites"),
    api("/api/backends/presets"),
    api("/api/jobs"),
  ]);

  state.status = status;
  state.metricsCatalog = metrics;
  state.runs = runs;
  state.results = results;
  state.suites = suites;
  state.presets = presets;
  state.jobs = jobs;

  renderHeaderStatus();
  renderCurveControls();
  renderLeaderboardControls();
  renderLaunchControls();
  renderJobsPanel();
  renderExplorer();

  if (state.activeView === "curves") await loadCurves();
  if (state.activeView === "leaderboard") await loadLeaderboard();
}

function renderHeaderStatus() {
  const s = state.status;
  if (!s) return;
  const st = s.store;
  const fmts = Object.entries(st.formats || {})
    .map(([k, v]) => `${v} ${k}`)
    .join(" · ");
  $("repo-pill").textContent = `${st.total_evals} evals${fmts ? ` (${fmts})` : ""}`;

  // Validation warnings banner
  const banner = $("validation-banner");
  const issues = st.validation_issues || [];
  if (issues.length > 0) {
    banner.style.display = "flex";
    banner.innerHTML = `<div><strong>${issues.length} validation warning(s) in repo files:</strong><br/>${issues
      .slice(0, 4)
      .map((i) => `<code>${escapeHtml(i.path)}</code>: ${escapeHtml(i.error)}`)
      .join("<br/>")}</div>`;
  } else {
    banner.style.display = "none";
  }

  // Runtime status badges on Launch view
  const rt = s.runtime || {};
  const torchBadge = rt.torch?.installed
    ? rt.torch.cuda_available
      ? `<span class="badge badge-green">CUDA ×${rt.torch.gpu_count}</span>`
      : `<span class="badge badge-amber">PyTorch CPU</span>`
    : `<span class="badge badge-muted">No PyTorch</span>`;
  const lmBadge = rt.lm_eval?.installed
    ? `<span class="badge badge-green">lm-eval ${escapeHtml(rt.lm_eval.version)}</span>`
    : `<span class="badge badge-muted">No lm-eval</span>`;
  $("runtime-badges").innerHTML = `${torchBadge} ${lmBadge}`;

  updateLiveJobBadge();
}

function updateLiveJobBadge() {
  const active = state.jobs.filter((j) => j.status === "queued" || j.status === "running").length;
  $("jobs-nav-badge").textContent = String(state.jobs.length);
  $("live-status-dot").className = active > 0 ? "status-dot busy" : "status-dot";
  $("live-status-text").textContent = active > 0 ? `${active} running` : "Idle";
}

// =========================================================================
// VIEW 1: TRAINING CURVES
// =========================================================================
function renderCurveControls() {
  const sel = $("curve-metric");
  const prev = state.curveMetricKey;
  sel.innerHTML = "";
  if (state.metricsCatalog.length === 0) {
    sel.innerHTML = `<option value="">No metrics yet</option>`;
    $("curve-composite-chips").innerHTML = `<span class="small muted">—</span>`;
    $("curve-run-chips").innerHTML = `<span class="small muted">No pretraining runs yet</span>`;
    $("curve-baseline-chips").innerHTML = `<span class="small muted">No pretrained baselines yet</span>`;
    return;
  }

  // Prefer BPB or acc_norm as default first metric
  const defaultEntry =
    state.metricsCatalog.find((m) => m.key === prev) ||
    state.metricsCatalog.find((m) => m.metric === "bpb" && m.checkpoint_count > 0) ||
    state.metricsCatalog.find((m) => m.metric === "acc_norm" && m.checkpoint_count > 0) ||
    state.metricsCatalog[0];
  state.curveMetricKey = defaultEntry.key;

  for (const m of state.metricsCatalog) {
    const opt = document.createElement("option");
    opt.value = m.key;
    const arrow = m.higher_is_better ? "↑" : "↓";
    opt.textContent = `${m.task} · ${m.metric} (${arrow})`;
    if (m.key === state.curveMetricKey) opt.selected = true;
    sel.appendChild(opt);
  }

  // Composite average chips (for higher-is-better primary metrics)
  const compEl = $("curve-composite-chips");
  compEl.innerHTML = "";
  const compCandidates = state.metricsCatalog.filter(
    (m) => m.higher_is_better && ["acc_norm", "acc", "exact_match"].includes(m.metric)
  );
  if (compCandidates.length === 0) {
    compEl.innerHTML = `<span class="small muted">Add accuracy tasks for composite average</span>`;
  } else {
    for (const m of compCandidates.slice(0, 10)) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `chip ${state.curveComposite.has(m.key) ? "selected" : ""}`;
      chip.textContent = m.task;
      chip.addEventListener("click", () => {
        if (state.curveComposite.has(m.key)) state.curveComposite.delete(m.key);
        else state.curveComposite.add(m.key);
        renderCurveControls();
        loadCurves();
      });
      compEl.appendChild(chip);
    }
  }

  // Runs multi-select
  const runEl = $("curve-run-chips");
  runEl.innerHTML = "";
  if (state.runs.length === 0) {
    runEl.innerHTML = `<span class="small muted">No pretraining runs yet</span>`;
  } else {
    if (state.curveRuns.size === 0) {
      state.runs.forEach((r) => state.curveRuns.add(r.run_id));
    }
    state.runs.forEach((r, idx) => {
      const chip = document.createElement("button");
      chip.type = "button";
      const on = state.curveRuns.has(r.run_id);
      chip.className = `chip ${on ? "selected" : ""}`;
      chip.innerHTML = `<span class="chip-dot" style="background:${PALETTE[idx % PALETTE.length]};"></span>${escapeHtml(r.run_id)}`;
      chip.addEventListener("click", () => {
        if (state.curveRuns.has(r.run_id)) state.curveRuns.delete(r.run_id);
        else state.curveRuns.add(r.run_id);
        renderCurveControls();
        loadCurves();
      });
      runEl.appendChild(chip);
    });
  }

  // Pretrained Baselines pinning
  const baseEl = $("curve-baseline-chips");
  baseEl.innerHTML = "";
  const baselines = state.results.filter((r) => r.subject.kind === "pretrained");
  if (baselines.length === 0) {
    baseEl.innerHTML = `<span class="small muted">No pretrained baselines yet</span>`;
  } else {
    if (state.curveBaselines.size === 0 && !state._baselinesInitialized) {
      baselines.slice(0, 3).forEach((b) => state.curveBaselines.add(b.eval_id));
      state._baselinesInitialized = true;
    }
    for (const b of baselines) {
      const chip = document.createElement("button");
      chip.type = "button";
      const on = state.curveBaselines.has(b.eval_id);
      chip.className = `chip ${on ? "selected" : ""}`;
      chip.textContent = b.subject.name;
      chip.addEventListener("click", () => {
        if (state.curveBaselines.has(b.eval_id)) state.curveBaselines.delete(b.eval_id);
        else state.curveBaselines.add(b.eval_id);
        renderCurveControls();
        loadCurves();
      });
      baseEl.appendChild(chip);
    }
  }
}

async function loadCurves() {
  ensureCharts();
  const keys =
    state.curveComposite.size > 0
      ? Array.from(state.curveComposite)
      : state.curveMetricKey
        ? [state.curveMetricKey]
        : [];

  if (keys.length === 0) {
    $("curves-empty").style.display = "block";
    $("chart-curves").style.display = "none";
    $("curve-summary-body").innerHTML = "";
    return;
  }

  $("curves-empty").style.display = "none";
  $("chart-curves").style.display = "block";

  const xAxis = $("curve-xaxis").value;
  const params = new URLSearchParams({
    metrics: keys.join(","),
    x_axis: xAxis,
  });
  if (state.runs.length > 0) {
    params.set("run_ids", Array.from(state.curveRuns).join(",") || "__none__");
  }
  const allBaselines = state.results.filter((r) => r.subject.kind === "pretrained");
  if (allBaselines.length > 0) {
    params.set("baseline_ids", Array.from(state.curveBaselines).join(",") || "__none__");
  }

  const data = await api(`/api/curves?${params.toString()}`);
  state.lastCurveData = data;
  drawCurrentCurves();
}

function drawCurrentCurves() {
  const data = state.lastCurveData;
  if (!data || !state.charts.curves) return;

  const title =
    data.metric_keys.length === 1
      ? data.metric_keys[0].replace("::", " · ")
      : `Composite Average (${data.metric_keys.map((k) => k.split("::")[0]).join(" + ")})`;
  $("curve-chart-title").textContent = title;
  $("curve-direction-hint").textContent = data.higher_is_better
    ? "Higher is better ↑"
    : "Lower is better ↓";

  renderCurvesChart(state.charts.curves, data, {
    logX: $("curve-log-x").checked,
    logY: $("curve-log-y").checked,
    showStderr: $("curve-stderr").checked,
    emaAlpha: Number($("curve-ema").value),
    onPointClick: inspectEvalFromAnywhere,
  });

  // Render summary table underneath
  const tbody = $("curve-summary-body");
  tbody.innerHTML = "";
  const hib = data.higher_is_better;

  for (const s of data.series || []) {
    const pts = s.points || [];
    if (!pts.length) continue;
    const latest = pts[pts.length - 1];
    const best = pts.reduce((a, b) => ((hib ? b.y > a.y : b.y < a.y) ? b : a), pts[0]);
    const maxStep = Math.max(...pts.map((p) => p.step ?? 0));
    const maxTok = Math.max(...pts.map((p) => p.tokens_seen ?? 0));
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${escapeHtml(s.run_id)}</strong></td>
      <td><span class="badge badge-json">Pretraining Run</span></td>
      <td class="num">${pts.length}</td>
      <td class="num">${formatMetric(latest.y)}</td>
      <td class="num best-cell">${formatMetric(best.y)}</td>
      <td class="num">${maxStep ? formatCompact(maxStep) : "—"}</td>
      <td class="num">${maxTok ? formatCompact(maxTok) : "—"}</td>
    `;
    tbody.appendChild(tr);
  }

  for (const b of data.baselines || []) {
    const tr = document.createElement("tr");
    tr.style.cursor = "pointer";
    tr.innerHTML = `
      <td>${escapeHtml(b.name)}</td>
      <td><span class="badge badge-amber">Pretrained Base</span></td>
      <td class="num">1</td>
      <td class="num">${formatMetric(b.value)}</td>
      <td class="num">${formatMetric(b.value)}</td>
      <td class="num">—</td>
      <td class="num">${b.num_params ? `${formatCompact(b.num_params)} params` : "—"}</td>
    `;
    tr.addEventListener("click", () => inspectEvalFromAnywhere(b.eval_id));
    tbody.appendChild(tr);
  }
}

// =========================================================================
// VIEW 2: LEADERBOARD & PARETO
// =========================================================================
function renderLeaderboardControls() {
  const sel = $("lb-sort-metric");
  const prev = sel.value;
  sel.innerHTML = `<option value="avg_score">Composite Average (↑)</option>`;
  for (const m of state.metricsCatalog) {
    const opt = document.createElement("option");
    opt.value = m.key;
    opt.textContent = `${m.task} · ${m.metric} (${m.higher_is_better ? "↑" : "↓"})`;
    sel.appendChild(opt);
  }
  if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

async function loadLeaderboard() {
  ensureCharts();
  const params = new URLSearchParams({
    run_mode: $("lb-run-mode").value,
    pareto_x: $("lb-pareto-x").value,
  });
  const sortBy = $("lb-sort-metric").value;
  if (sortBy) params.set("sort_by", sortBy);

  const data = await api(`/api/leaderboard?${params.toString()}`);
  state.lbData = data;

  // Auto-select top 4 models for Multi-Benchmark Profile if none chosen yet
  const validIds = new Set((data.rows || []).map((r) => r.eval_id));
  for (const id of Array.from(state.lbProfileIds)) {
    if (!validIds.has(id)) state.lbProfileIds.delete(id);
  }
  if (state.lbProfileIds.size === 0) {
    (data.rows || []).slice(0, 4).forEach((r) => state.lbProfileIds.add(r.eval_id));
  }

  renderLeaderboardTable();
  drawLeaderboardCharts();
}

function drawLeaderboardCharts() {
  if (!state.lbData) return;
  if (state.charts.pareto) {
    renderParetoChart(state.charts.pareto, state.lbData, inspectEvalFromAnywhere);
  }
  if (state.charts.profile) {
    const selectedRows = (state.lbData.rows || []).filter((r) => state.lbProfileIds.has(r.eval_id));
    renderProfileChart(state.charts.profile, selectedRows, state.lbData.metric_keys || []);
  }
}

function renderLeaderboardTable() {
  const data = state.lbData;
  if (!data) return;
  const rows = data.rows || [];
  const cols = data.metric_keys || [];
  const dirs = data.key_directions || {};

  $("lb-count-label").textContent = `${rows.length} model(s) · ${cols.length} benchmark column(s)`;

  // Best value per column for highlighting
  const bestPerCol = {};
  for (const c of cols) {
    const hib = dirs[c] !== false;
    let best = null;
    for (const r of rows) {
      const v = r.scores?.[c]?.value;
      if (v === undefined || v === null) continue;
      if (best === null || (hib ? v > best : v < best)) best = v;
    }
    bestPerCol[c] = best;
  }

  const head = $("lb-head");
  head.innerHTML = `<tr>
    <th style="width:32px;">Plot</th>
    <th>Model / Checkpoint</th>
    <th>Kind</th>
    <th class="num">Params</th>
    <th class="num">Avg ↑</th>
    ${cols
      .map((c) => {
        const [task, m] = c.split("::");
        const arrow = dirs[c] !== false ? "↑" : "↓";
        return `<th class="num" data-sort="${escapeHtml(c)}" title="Sort by ${escapeHtml(c)}">${escapeHtml(task)}<br/><span style="font-weight:400;opacity:0.7;">${escapeHtml(m)} ${arrow}</span></th>`;
      })
      .join("")}
  </tr>`;

  head.querySelectorAll("th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      $("lb-sort-metric").value = th.dataset.sort;
      loadLeaderboard();
    });
  });

  const body = $("lb-body");
  body.innerHTML = "";
  for (const row of rows) {
    const tr = document.createElement("tr");
    const checked = state.lbProfileIds.has(row.eval_id) ? "checked" : "";
    const paretoBadge = row.is_pareto ? `<span class="badge badge-green" title="Pareto optimal">★</span>` : "";
    const kindBadge =
      row.kind === "pretrained"
        ? `<span class="badge badge-amber">Base</span>`
        : `<span class="badge badge-json">Ckpt</span>`;

    tr.innerHTML = `
      <td><input type="checkbox" class="lb-pick" data-id="${escapeHtml(row.eval_id)}" ${checked} /></td>
      <td>
        <a href="#" class="inspect-link" data-id="${escapeHtml(row.eval_id)}" style="color:var(--text);text-decoration:none;font-weight:600;">
          ${escapeHtml(row.name)}
        </a>
        ${paretoBadge}
      </td>
      <td>${kindBadge}</td>
      <td class="num">${row.num_params ? formatCompact(row.num_params) : "—"}</td>
      <td class="num"><strong>${row.avg_score !== null ? formatMetric(row.avg_score) : "—"}</strong></td>
      ${cols
        .map((c) => {
          const s = row.scores?.[c];
          if (!s) return `<td class="num muted">—</td>`;
          const isBest = bestPerCol[c] !== null && Math.abs(s.value - bestPerCol[c]) < 1e-9;
          const se = s.stderr !== null && s.stderr !== undefined ? `<span class="stderr">±${s.stderr.toFixed(3)}</span>` : "";
          return `<td class="num ${isBest ? "best-cell" : ""}">${formatMetric(s.value)}${se}</td>`;
        })
        .join("")}
    `;
    body.appendChild(tr);
  }

  body.querySelectorAll(".lb-pick").forEach((cb) => {
    cb.addEventListener("change", (e) => {
      const id = e.target.dataset.id;
      if (e.target.checked) {
        if (state.lbProfileIds.size >= 5) {
          e.target.checked = false;
          toast("Select up to 5 models for the profile chart.");
          return;
        }
        state.lbProfileIds.add(id);
      } else {
        state.lbProfileIds.delete(id);
      }
      drawLeaderboardCharts();
    });
  });

  body.querySelectorAll(".inspect-link").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      inspectEvalFromAnywhere(a.dataset.id);
    });
  });
}

// =========================================================================
// VIEW 3: RUN NEW EVAL, SWEEP & LIVE SSE QUEUE
// =========================================================================
function renderLaunchControls() {
  // Preset chips
  const presetEl = $("preset-chips");
  presetEl.innerHTML = "";
  for (const p of state.presets) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.title = p.description;
    chip.textContent = p.label;
    chip.addEventListener("click", () => applyBackendPreset(p));
    presetEl.appendChild(chip);
  }

  // Suite dropdown
  const suiteSel = $("f-suite");
  const prev = suiteSel.value;
  suiteSel.innerHTML = "";
  for (const s of state.suites) {
    const opt = document.createElement("option");
    opt.value = s.name;
    opt.textContent = `${s.title} (${s.name})`;
    suiteSel.appendChild(opt);
  }
  if (prev && state.suites.some((s) => s.name === prev)) {
    suiteSel.value = prev;
  }
  renderSuitePreview();
  syncBackendFormVisibility();
}

function applyBackendPreset(preset) {
  $("f-backend-type").value = preset.type;
  if (preset.default_model_ref) $("f-model-ref").value = preset.default_model_ref;
  $("f-base-url").value = preset.base_url || "";
  $("f-api-key-env").value = preset.api_key_env || "";
  $("f-api-mode").value = preset.api_mode || "auto";
  if (preset.dtype) $("f-dtype").value = preset.dtype;
  state.lastProbe = null;
  $("probe-result").textContent = "";
  syncBackendFormVisibility();
  renderSuitePreview();
  toast(`Applied preset: ${preset.label}`);
}

function syncBackendFormVisibility() {
  const btype = $("f-backend-type").value;
  $("api-fields").style.display = btype === "openai_compat" ? "grid" : "none";
  $("local-fields").style.display = btype === "hf_local" || btype === "custom_ckpt" ? "grid" : "none";
  $("custom-ckpt-fields").style.display = btype === "custom_ckpt" ? "flex" : "none";

  const kind = $("f-kind").value;
  $("checkpoint-meta-fields").style.display = kind === "checkpoint" ? "grid" : "none";

  $("single-subject-fields").style.display = state.launchMode === "single" ? "flex" : "none";
  $("sweep-fields").style.display = state.launchMode === "sweep" ? "flex" : "none";
  $("btn-submit-eval").textContent =
    state.launchMode === "sweep" ? "Queue Checkpoint Sweep" : "Launch Evaluation";
}

function renderSuitePreview() {
  const suiteName = $("f-suite").value;
  const suite = state.suites.find((s) => s.name === suiteName);
  const el = $("suite-tasks-preview");
  el.innerHTML = "";
  if (!suite) return;

  const probe = state.lastProbe;
  const lacksPromptLp = probe && probe.ok && !probe.capabilities.supports_prompt_logprobs;

  for (const t of suite.tasks) {
    const warn = lacksPromptLp && t.requires_prompt_logprobs;
    const badge = document.createElement("span");
    badge.className = `badge ${warn ? "badge-red" : t.engine === "native_bpb" ? "badge-green" : "badge-json"}`;
    badge.title = warn
      ? "Warning: Probed endpoint does not support prompt logprobs required by this task."
      : `${t.engine} task`;
    badge.textContent = `${t.name}${warn ? " (needs logprobs!)" : ""}`;
    el.appendChild(badge);
  }
}

function readBackendConfigFromForm() {
  const btype = $("f-backend-type").value;
  return {
    type: btype,
    model_ref: $("f-model-ref").value.trim() || (btype === "mock" ? "mock-base-1b" : ""),
    base_url: btype === "openai_compat" ? $("f-base-url").value.trim() || null : null,
    api_key_env: btype === "openai_compat" ? $("f-api-key-env").value.trim() || null : null,
    api_mode: btype === "openai_compat" ? $("f-api-mode").value : "auto",
    dtype: btype === "hf_local" ? $("f-dtype").value : null,
    device: btype === "hf_local" ? $("f-device").value.trim() || null : null,
    loader_hook: btype === "custom_ckpt" ? $("f-loader-hook").value.trim() || null : null,
  };
}

async function handleProbeBackend() {
  const out = $("probe-result");
  out.textContent = "Probing...";
  try {
    const resp = await api("/api/backends/probe", {
      method: "POST",
      body: JSON.stringify({
        backend: readBackendConfigFromForm(),
        ephemeral_api_key: $("f-ephemeral-key").value.trim() || null,
      }),
    });
    state.lastProbe = resp;
    // Populate model datalist if server returned available models
    const dl = $("probed-models-list");
    dl.innerHTML = "";
    for (const m of resp.capabilities.available_models || []) {
      const opt = document.createElement("option");
      opt.value = m;
      dl.appendChild(opt);
    }
    if (resp.capabilities.available_models?.length && !$("f-model-ref").value.trim()) {
      $("f-model-ref").value = resp.capabilities.available_models[0];
    }

    if (resp.ok) {
      const lpBadge = resp.capabilities.supports_prompt_logprobs
        ? `<span class="badge badge-green">Prompt Logprobs OK (BPB + MC)</span>`
        : `<span class="badge badge-amber">Gen Only (No Prompt Logprobs)</span>`;
      out.innerHTML = `<span class="badge badge-green">OK ${resp.latency_ms ?? 0}ms</span> ${lpBadge} <span class="muted">${escapeHtml(resp.capabilities.notes)}</span>`;
    } else {
      out.innerHTML = `<span class="badge badge-red">Failed</span> <span class="muted">${escapeHtml(resp.error || "Unreachable")}</span>`;
    }
    renderSuitePreview();
  } catch (err) {
    out.innerHTML = `<span class="badge badge-red">Error</span> ${escapeHtml(err.message)}`;
  }
}

async function handleScanCheckpoints() {
  const dir = $("s-dir").value.trim();
  if (!dir) {
    toast("Enter a checkpoints directory path first.");
    return;
  }
  try {
    const cands = await api("/api/checkpoints/discover", {
      method: "POST",
      body: JSON.stringify({
        directory: dir,
        glob_pattern: $("s-glob").value.trim() || "step_*",
        run_id: $("s-run-id").value.trim() || null,
        suite: $("f-suite").value || null,
        tokens_per_step: $("s-tokens-per-step").value ? Number($("s-tokens-per-step").value) : null,
      }),
    });
    state.discoveredCheckpoints = cands;
    const box = $("sweep-candidates");
    box.style.display = "block";
    if (!cands.length) {
      box.innerHTML = `<div class="small muted">No matching checkpoints found.</div>`;
      return;
    }
    box.innerHTML = `<table>
      <thead><tr><th>Checkpoint</th><th class="num">Step</th><th class="num">Tokens</th><th>Status</th></tr></thead>
      <tbody>${cands
        .map(
          (c) => `<tr>
          <td class="mono">${escapeHtml(c.name)}</td>
          <td class="num">${c.step ?? "—"}</td>
          <td class="num">${c.tokens_seen ? formatCompact(c.tokens_seen) : "—"}</td>
          <td>${c.already_evaluated ? `<span class="badge badge-green">Evaluated</span>` : `<span class="badge badge-amber">Pending</span>`}</td>
        </tr>`
        )
        .join("")}</tbody></table>`;
  } catch (err) {
    toast(`Scan failed: ${err.message}`);
  }
}

async function handleSubmitEval() {
  const backend = readBackendConfigFromForm();
  const suite = $("f-suite").value || null;
  const limit = $("f-limit").value ? Number($("f-limit").value) : null;
  const numFewshot = $("f-fewshot").value !== "" ? Number($("f-fewshot").value) : null;
  const numParams = $("f-params").value ? Number($("f-params").value) : null;
  const tags = $("f-tags")
    .value.split(",")
    .map((x) => x.trim())
    .filter(Boolean);
  const notes = $("f-notes").value.trim();
  const fmt = $("f-format").value;
  const cudaVisible = $("f-cuda-visible").value.trim() || null;
  const ephemeralKey = $("f-ephemeral-key").value.trim() || null;

  try {
    if (state.launchMode === "sweep") {
      const dir = $("s-dir").value.trim();
      const runId = $("s-run-id").value.trim();
      if (!dir || !runId) {
        toast("Directory and Run ID are required for a checkpoint sweep.");
        return;
      }
      const res = await api("/api/jobs/sweep", {
        method: "POST",
        body: JSON.stringify({
          directory: dir,
          glob_pattern: $("s-glob").value.trim() || "step_*",
          run_id: runId,
          family: $("f-family").value.trim() || null,
          num_params: numParams,
          tokens_per_step: $("s-tokens-per-step").value ? Number($("s-tokens-per-step").value) : null,
          backend_template: { ...backend, model_ref: backend.model_ref || dir },
          suite,
          limit,
          num_fewshot: numFewshot,
          output_format: fmt,
          cuda_visible_devices: cudaVisible,
          skip_existing: $("s-skip-existing").checked,
          tags,
          notes,
          ephemeral_api_key: ephemeralKey,
        }),
      });
      toast(`Queued ${res.submitted.length} checkpoint job(s) (skipped ${res.skipped.length}).`);
      if (res.submitted.length) {
        state.selectedJobId = res.submitted[0].job_id;
      }
      state.jobs = await api("/api/jobs");
      renderJobsPanel();
      return;
    }

    if (!backend.model_ref) {
      toast("Enter a model ref / checkpoint path / API model ID.");
      return;
    }
    const kind = $("f-kind").value;
    const runId = kind === "checkpoint" ? $("f-run-id").value.trim() || null : null;
    const step = kind === "checkpoint" && $("f-step").value !== "" ? Number($("f-step").value) : null;
    const tokensSeen = kind === "checkpoint" && $("f-tokens").value !== "" ? Number($("f-tokens").value) : null;
    const name =
      $("f-name").value.trim() ||
      (kind === "checkpoint" && runId && step !== null ? `${runId}@step-${step}` : backend.model_ref.split("/").pop());

    const job = await api("/api/jobs", {
      method: "POST",
      body: JSON.stringify({
        subject: {
          kind,
          name,
          family: $("f-family").value.trim() || null,
          run_id: runId,
          step,
          tokens_seen: tokensSeen,
          num_params: numParams,
          checkpoint_path: kind === "checkpoint" ? backend.model_ref : null,
        },
        backend,
        suite,
        limit,
        num_fewshot: numFewshot,
        output_format: fmt,
        cuda_visible_devices: cudaVisible,
        tags,
        notes,
        ephemeral_api_key: ephemeralKey,
      }),
    });
    state.selectedJobId = job.job_id;
    upsertJob(job);
    renderJobsPanel();
    toast(`Queued job: ${job.subject.name}`);
  } catch (err) {
    toast(`Launch error: ${err.message}`);
  }
}

function upsertJob(job) {
  const idx = state.jobs.findIndex((j) => j.job_id === job.job_id);
  if (idx >= 0) state.jobs[idx] = job;
  else state.jobs.unshift(job);
  updateLiveJobBadge();
}

function renderJobsPanel() {
  const listEl = $("jobs-list");
  if (!state.jobs.length) {
    listEl.innerHTML = `<div class="empty-state" style="padding:24px;">No jobs submitted in this server session yet.</div>`;
    return;
  }
  if (!state.selectedJobId) state.selectedJobId = state.jobs[0].job_id;

  listEl.innerHTML = "";
  for (const job of state.jobs) {
    const card = document.createElement("div");
    card.className = `job-card ${job.job_id === state.selectedJobId ? "selected" : ""}`;
    const badgeClass =
      job.status === "completed"
        ? "badge-green"
        : job.status === "failed"
          ? "badge-red"
          : job.status === "running"
            ? "badge-amber"
            : "badge-muted";
    const pct = Math.round((job.progress || 0) * 100);
    card.innerHTML = `
      <div class="row" style="justify-content:space-between;">
        <strong>${escapeHtml(job.subject.name)}</strong>
        <span class="badge ${badgeClass}">${escapeHtml(job.status)}</span>
      </div>
      <div class="small muted mono" style="margin-top:2px;">
        ${escapeHtml(job.backend.type)} · ${escapeHtml(job.suite || job.task_names.join(","))}
      </div>
      <div class="progress-track">
        <div class="progress-fill ${job.status === "failed" ? "failed" : ""}" style="width:${pct}%"></div>
      </div>
      <div class="row" style="justify-content:space-between;">
        <span class="small muted">${escapeHtml(job.current_task ? `${job.current_task}: ` : "")}${escapeHtml(job.current_detail || "")}</span>
        <span class="small mono muted">${pct}%</span>
      </div>
    `;
    card.addEventListener("click", () => {
      state.selectedJobId = job.job_id;
      renderJobsPanel();
      renderSelectedJobLog();
    });
    listEl.appendChild(card);
  }
  renderSelectedJobLog();
}

function renderSelectedJobLog() {
  const job = state.jobs.find((j) => j.job_id === state.selectedJobId);
  const actions = $("job-log-actions");
  if (!job) return;
  $("job-log-title").textContent = `Worker Log — ${job.subject.name}`;
  $("job-log-meta").textContent = `${job.job_id} · format=.${job.output_format}${job.result_path ? ` · saved to ${job.result_path}` : ""}`;

  actions.innerHTML = "";
  if (job.status === "queued" || job.status === "running") {
    const cancelBtn = document.createElement("button");
    cancelBtn.className = "btn btn-sm btn-danger";
    cancelBtn.textContent = "Cancel Job";
    cancelBtn.addEventListener("click", async () => {
      await api(`/api/jobs/${job.job_id}/cancel`, { method: "POST" });
      toast("Cancellation requested.");
    });
    actions.appendChild(cancelBtn);
  }
  if (job.result_eval_id) {
    const viewBtn = document.createElement("button");
    viewBtn.className = "btn btn-sm btn-primary";
    viewBtn.textContent = "Inspect Result";
    viewBtn.addEventListener("click", () => inspectEvalFromAnywhere(job.result_eval_id));
    actions.appendChild(viewBtn);
  }

  const term = $("job-terminal");
  term.textContent = (job.log_tail || []).join("\n") || "Waiting for worker output...";
  term.scrollTop = term.scrollHeight;
}

function initSse() {
  const es = new EventSource("/api/events");
  es.onmessage = async (msg) => {
    try {
      const ev = JSON.parse(msg.data);
      if (ev.type === "job_update" && ev.job) {
        const prev = state.jobs.find((j) => j.job_id === ev.job.job_id);
        upsertJob(ev.job);
        renderJobsPanel();
        if (ev.job.status === "completed" && prev?.status !== "completed") {
          toast(`Eval completed: ${ev.job.subject.name}`);
          await bootstrap(false);
        }
      } else if (ev.type === "log" && ev.job_id) {
        const job = state.jobs.find((j) => j.job_id === ev.job_id);
        if (job) {
          job.log_tail = job.log_tail || [];
          job.log_tail.push(ev.line);
          if (job.log_tail.length > 250) job.log_tail.shift();
          if (state.selectedJobId === ev.job_id) {
            const term = $("job-terminal");
            term.textContent = job.log_tail.join("\n");
            term.scrollTop = term.scrollHeight;
          }
        }
      }
    } catch {
      // ignore keepalives / malformed frames
    }
  };
}

// =========================================================================
// VIEW 4: EXPLORER & A/B DIFF
// =========================================================================
function renderExplorer() {
  const q = $("exp-search").value.toLowerCase().trim();
  const kind = $("exp-kind").value;

  const filtered = state.results.filter((r) => {
    if (kind && r.subject.kind !== kind) return false;
    if (!q) return true;
    return [
      r.subject.name,
      r.subject.run_id,
      r.subject.family,
      r.eval_config.suite,
      r.source_path,
      ...(r.tags || []),
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase()
      .includes(q);
  });

  const listEl = $("explorer-list");
  listEl.innerHTML = "";
  if (!filtered.length) {
    listEl.innerHTML = `<div class="small muted" style="padding:12px;">No matching eval results.</div>`;
  } else {
    for (const r of filtered) {
      const item = document.createElement("div");
      item.className = `eval-item ${r.eval_id === state.selectedEvalId ? "selected" : ""}`;
      const fmtClass = `badge-${r.source_format}`;
      item.innerHTML = `
        <div class="row" style="justify-content:space-between;">
          <strong>${escapeHtml(r.subject.name)}</strong>
          <span class="badge ${fmtClass}">${escapeHtml(r.source_format)}</span>
        </div>
        <div class="small muted mono" style="margin-top:3px;word-break:break-all;">${escapeHtml(r.source_path)}</div>
        <div class="row" style="margin-top:5px;gap:5px;">
          <span class="badge badge-muted">${escapeHtml(r.eval_config.suite || "custom")}</span>
          ${r.subject.step !== null && r.subject.step !== undefined ? `<span class="badge badge-muted">step ${formatCompact(r.subject.step)}</span>` : ""}
        </div>
      `;
      item.addEventListener("click", () => loadEvalDetail(r.eval_id));
      listEl.appendChild(item);
    }
  }

  // Populate A/B diff dropdowns
  const selA = $("diff-a");
  const selB = $("diff-b");
  const prevA = selA.value;
  const prevB = selB.value;
  selA.innerHTML = "";
  selB.innerHTML = "";
  for (const r of state.results) {
    const label = `${r.subject.name} [${r.eval_config.suite || "custom"}] (${r.source_format})`;
    selA.add(new Option(label, r.eval_id));
    selB.add(new Option(label, r.eval_id));
  }
  if (state.results.length >= 2) {
    selA.value = state.results.some((r) => r.eval_id === prevA) ? prevA : state.results[1].eval_id;
    selB.value = state.results.some((r) => r.eval_id === prevB) ? prevB : state.results[0].eval_id;
    loadDiff();
  } else {
    $("diff-body").innerHTML = `<tr><td colspan="7" class="muted">Need at least 2 evaluation files to compute an A/B diff.</td></tr>`;
  }
}

async function loadDiff() {
  const a = $("diff-a").value;
  const b = $("diff-b").value;
  if (!a || !b) return;
  const data = await api(`/api/diff?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
  const tbody = $("diff-body");
  tbody.innerHTML = "";
  for (const row of data.rows || []) {
    const tr = document.createElement("tr");
    const deltaCls =
      row.improved === true ? "delta-pos" : row.improved === false ? "delta-neg" : "muted";
    const sign = row.delta !== null && row.delta > 0 ? "+" : "";
    const sig = row.significant ? ` <span class="badge badge-green" title="|z| >= 1.96">sig</span>` : "";
    tr.innerHTML = `
      <td><strong>${escapeHtml(row.task)}</strong></td>
      <td class="mono">${escapeHtml(row.metric)} ${row.higher_is_better ? "↑" : "↓"}</td>
      <td class="num">${formatMetric(row.a_value)}</td>
      <td class="num">${formatMetric(row.b_value)}</td>
      <td class="num ${deltaCls}">${row.delta !== null ? `${sign}${row.delta.toFixed(4)}` : "—"}</td>
      <td class="num ${deltaCls}">${row.rel_pct !== null ? `${sign}${row.rel_pct.toFixed(2)}%` : "—"}</td>
      <td class="num">${row.z_score !== null ? `${row.z_score.toFixed(2)}${sig}` : "—"}</td>
    `;
    tbody.appendChild(tr);
  }
}

async function loadEvalDetail(evalId) {
  state.selectedEvalId = evalId;
  renderExplorer();
  const data = await api(`/api/results/${encodeURIComponent(evalId)}`);
  const r = data.result;
  $("inspector-title").textContent = r.subject.name;
  $("inspector-path").textContent = data.source_path;
  $("inspector-badges").innerHTML = `
    <span class="badge badge-${escapeHtml(data.source_format)}">${escapeHtml(data.source_format)}</span>
    <span class="badge badge-muted">${escapeHtml(r.backend.type)}</span>
  `;

  const chips = [
    r.subject.run_id ? `run: ${r.subject.run_id}` : null,
    r.subject.step !== null && r.subject.step !== undefined ? `step: ${formatCompact(r.subject.step)}` : null,
    r.subject.tokens_seen ? `tokens: ${formatCompact(r.subject.tokens_seen)}` : null,
    r.subject.num_params ? `params: ${formatCompact(r.subject.num_params)}` : null,
    r.eval_config.duration_seconds ? `duration: ${r.eval_config.duration_seconds}s` : null,
    r.eval_config.git_commit ? `git: ${r.eval_config.git_commit}` : null,
    ...(r.tags || []).map((t) => `#${t}`),
  ].filter(Boolean);

  $("inspector-meta").innerHTML = chips.map((c) => `<span class="badge badge-muted">${escapeHtml(c)}</span>`).join("");
  $("inspector-raw").textContent = data.raw_text || JSON.stringify(r, null, 2);
}

// =========================================================================
// Event Wiring
// =========================================================================
function wireEvents() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  $("btn-refresh").addEventListener("click", async () => {
    await bootstrap(true);
    toast("Re-scanned results/ and configs/ from disk.");
  });

  // Curves controls
  $("curve-metric").addEventListener("change", (e) => {
    state.curveMetricKey = e.target.value;
    state.curveComposite.clear();
    renderCurveControls();
    loadCurves();
  });
  $("curve-xaxis").addEventListener("change", loadCurves);
  $("curve-log-x").addEventListener("change", drawCurrentCurves);
  $("curve-log-y").addEventListener("change", drawCurrentCurves);
  $("curve-stderr").addEventListener("change", drawCurrentCurves);
  $("curve-ema").addEventListener("input", (e) => {
    $("curve-ema-val").textContent = Number(e.target.value).toFixed(2);
    drawCurrentCurves();
  });
  $("btn-export-png").addEventListener("click", () => {
    if (state.charts.curves) exportChartPng(state.charts.curves);
  });
  $("btn-export-csv").addEventListener("click", () => {
    if (state.lastCurveData) exportCurvesCsv(state.lastCurveData);
  });

  // Leaderboard controls
  $("lb-run-mode").addEventListener("change", loadLeaderboard);
  $("lb-sort-metric").addEventListener("change", loadLeaderboard);
  $("lb-pareto-x").addEventListener("change", loadLeaderboard);

  // Launch controls
  $("launch-mode-toggle").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.launchMode = btn.dataset.mode;
      $("launch-mode-toggle").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
      syncBackendFormVisibility();
    });
  });
  $("f-backend-type").addEventListener("change", () => {
    state.lastProbe = null;
    $("probe-result").textContent = "";
    syncBackendFormVisibility();
    renderSuitePreview();
  });
  $("f-kind").addEventListener("change", syncBackendFormVisibility);
  $("f-suite").addEventListener("change", renderSuitePreview);
  $("btn-probe").addEventListener("click", handleProbeBackend);
  $("btn-scan-ckpts").addEventListener("click", handleScanCheckpoints);
  $("btn-submit-eval").addEventListener("click", handleSubmitEval);

  // Explorer controls
  $("exp-search").addEventListener("input", renderExplorer);
  $("exp-kind").addEventListener("change", renderExplorer);
  $("diff-a").addEventListener("change", loadDiff);
  $("diff-b").addEventListener("change", loadDiff);
}

initTheme();
wireEvents();
ensureCharts();
initSse();
bootstrap(false).catch((err) => toast(`Init error: ${err.message}`));
