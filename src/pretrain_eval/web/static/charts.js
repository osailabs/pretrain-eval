/* global echarts */

export const PALETTE = [
  "#3b82f6",
  "#10b981",
  "#f59e0b",
  "#a78bfa",
  "#f43f5e",
  "#06b6d4",
  "#ec4899",
  "#84cc16",
];

const BASELINE_COLORS = [
  "#94a3b8",
  "#fbbf24",
  "#34d399",
  "#c084fc",
  "#fb7185",
  "#38bdf8",
];

export function formatCompact(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const abs = Math.abs(val);
  if (abs >= 1e18) return `${(val / 1e18).toFixed(2)}e18`;
  if (abs >= 1e15) return `${(val / 1e15).toFixed(2)}e15`;
  if (abs >= 1e12) return `${(val / 1e12).toFixed(2)}T`;
  if (abs >= 1e9) return `${(val / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${(val / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${(val / 1e3).toFixed(1)}k`;
  if (Number.isInteger(val)) return String(val);
  return val.toFixed(4);
}

export function formatSci(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  if (Math.abs(val) >= 1e15) return val.toExponential(2);
  return formatCompact(val);
}

export function formatMetric(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return Number(val).toFixed(digits);
}

function getThemeTokens() {
  const light = document.documentElement.getAttribute("data-theme") === "light";
  return {
    text: light ? "#0f172a" : "#e6edf7",
    muted: light ? "#475569" : "#93a4bd",
    grid: light ? "#e2e8f0" : "#1e293b",
    axis: light ? "#cbd5e1" : "#334155",
    tooltipBg: light ? "#ffffff" : "#0f172a",
    tooltipBorder: light ? "#cbd5e1" : "#334155",
  };
}

function applyEma(points, alpha) {
  if (!alpha || alpha <= 0 || points.length <= 1) return points;
  let smoothed = points[0].y;
  return points.map((p, idx) => {
    if (idx === 0) return { ...p, ySmooth: p.y };
    smoothed = alpha * smoothed + (1 - alpha) * p.y;
    return { ...p, ySmooth: smoothed };
  });
}

function xAxisLabel(xAxis) {
  switch (xAxis) {
    case "step": return "Training Step";
    case "tokens_seen": return "Tokens Seen";
    case "flops": return "Training FLOPs (6ND)";
    case "created_at": return "Date";
    default: return xAxis;
  }
}

export function renderCurvesChart(
  chart,
  data,
  { logX, logY, showStderr, emaAlpha, onPointClick }
) {
  const t = getThemeTokens();
  const isTime = data.x_axis === "created_at";
  const series = [];

  const markLines = (data.baselines || []).map((b, idx) => ({
    name: b.name,
    yAxis: b.value,
    lineStyle: {
      color: BASELINE_COLORS[idx % BASELINE_COLORS.length],
      type: "dashed",
      width: 1.6,
    },
    label: {
      formatter: `${b.name} (${formatMetric(b.value)})`,
      position: "insideEndTop",
      color: BASELINE_COLORS[idx % BASELINE_COLORS.length],
      fontSize: 11,
      fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
    },
  }));

  (data.series || []).forEach((s, idx) => {
    const color = PALETTE[idx % PALETTE.length];
    let pts = applyEma(s.points || [], emaAlpha);
    if (logX && !isTime) pts = pts.filter((p) => Number(p.x) > 0);
    if (logY) pts = pts.filter((p) => (p.ySmooth ?? p.y) > 0);

    const lineData = pts.map((p) => ({
      value: [p.x, Number((p.ySmooth ?? p.y).toFixed(6))],
      raw: p,
    }));

    // Optional ±1 stderr error whiskers rendered via custom series
    if (showStderr && !logY && pts.some((p) => p.stderr !== null && p.stderr !== undefined)) {
      const errData = pts
        .filter((p) => p.stderr !== null && p.stderr !== undefined)
        .map((p) => [p.x, (p.ySmooth ?? p.y) - p.stderr, (p.ySmooth ?? p.y) + p.stderr]);
      series.push({
        name: `${s.run_id} ±1σ`,
        type: "custom",
        silent: true,
        z: 1,
        tooltip: { show: false },
        renderItem(params, api) {
          const xVal = api.value(0);
          const low = api.coord([xVal, api.value(1)]);
          const high = api.coord([xVal, api.value(2)]);
          const halfCap = 4;
          return {
            type: "group",
            children: [
              {
                type: "line",
                shape: { x1: low[0], y1: low[1], x2: high[0], y2: high[1] },
                style: { stroke: color, lineWidth: 1.3, opacity: 0.55 },
              },
              {
                type: "line",
                shape: { x1: low[0] - halfCap, y1: low[1], x2: low[0] + halfCap, y2: low[1] },
                style: { stroke: color, lineWidth: 1.3, opacity: 0.55 },
              },
              {
                type: "line",
                shape: { x1: high[0] - halfCap, y1: high[1], x2: high[0] + halfCap, y2: high[1] },
                style: { stroke: color, lineWidth: 1.3, opacity: 0.55 },
              },
            ],
          };
        },
        data: errData,
      });
    }

    series.push({
      name: s.run_id,
      type: "line",
      smooth: emaAlpha > 0 ? 0.15 : false,
      symbol: "circle",
      symbolSize: 7,
      showSymbol: true,
      itemStyle: { color },
      lineStyle: { color, width: 2.4 },
      emphasis: { focus: "series" },
      data: lineData,
      markLine: idx === 0 && markLines.length ? { symbol: ["none", "none"], silent: true, data: markLines } : undefined,
    });
  });

  // If there are baselines only (no pretraining runs yet), draw baselines cleanly on a dummy series
  if (series.length === 0 && markLines.length > 0) {
    series.push({
      name: "Baselines",
      type: "line",
      data: [],
      markLine: { symbol: ["none", "none"], silent: true, data: markLines },
    });
  }

  const metricLabel =
    data.metric_keys.length === 1
      ? data.metric_keys[0].replace("::", " · ")
      : `Composite (${data.metric_keys.length} metrics)`;

  const option = {
    animationDuration: 320,
    backgroundColor: "transparent",
    textStyle: { color: t.text },
    tooltip: {
      trigger: "item",
      backgroundColor: t.tooltipBg,
      borderColor: t.tooltipBorder,
      textStyle: { color: t.text, fontSize: 12 },
      formatter(params) {
        const raw = params.data?.raw;
        if (!raw) return `${params.seriesName}: ${params.value}`;
        const se = raw.stderr !== null && raw.stderr !== undefined ? ` ± ${formatMetric(raw.stderr)}` : "";
        return [
          `<div style="font-weight:700;margin-bottom:4px;">${raw.name}</div>`,
          `<div><strong>${metricLabel}:</strong> ${formatMetric(raw.y)}${se}</div>`,
          raw.step !== null && raw.step !== undefined ? `<div>Step: ${formatCompact(raw.step)}</div>` : "",
          raw.tokens_seen ? `<div>Tokens: ${formatCompact(raw.tokens_seen)}</div>` : "",
          raw.flops ? `<div>FLOPs: ${formatSci(raw.flops)}</div>` : "",
          raw.suite ? `<div style="opacity:0.75;">Suite: ${raw.suite}</div>` : "",
          `<div style="opacity:0.6;font-size:11px;margin-top:3px;">Click point to inspect file</div>`,
        ].join("");
      },
    },
    legend: {
      top: 4,
      type: "scroll",
      textStyle: { color: t.muted, fontSize: 12 },
      data: (data.series || []).map((s) => s.run_id),
    },
    grid: { left: 66, right: 32, top: 44, bottom: 68 },
    dataZoom: [
      { type: "inside", xAxisIndex: 0 },
      {
        type: "slider",
        xAxisIndex: 0,
        height: 18,
        bottom: 10,
        borderColor: t.axis,
        textStyle: { color: t.muted },
      },
    ],
    xAxis: {
      type: isTime ? "time" : logX ? "log" : "value",
      name: xAxisLabel(data.x_axis),
      nameLocation: "middle",
      nameGap: 28,
      nameTextStyle: { color: t.muted, fontSize: 12 },
      axisLine: { lineStyle: { color: t.axis } },
      axisLabel: {
        color: t.muted,
        formatter: isTime ? undefined : (v) => (data.x_axis === "flops" ? formatSci(v) : formatCompact(v)),
      },
      splitLine: { lineStyle: { color: t.grid } },
    },
    yAxis: {
      type: logY ? "log" : "value",
      scale: true,
      name: metricLabel,
      nameTextStyle: { color: t.muted, fontSize: 11.5 },
      axisLine: { lineStyle: { color: t.axis } },
      axisLabel: { color: t.muted, formatter: (v) => Number(v).toFixed(3) },
      splitLine: { lineStyle: { color: t.grid } },
    },
    series,
  };

  chart.clear();
  chart.setOption(option, true);
  chart.off("click");
  if (onPointClick) {
    chart.on("click", (params) => {
      const evalId = params.data?.raw?.eval_id;
      if (evalId) onPointClick(evalId);
    });
  }
}

export function renderParetoChart(chart, lbData, onPointClick) {
  const t = getThemeTokens();
  const xField = lbData.pareto_x;
  const sortBy = lbData.sort_by;

  const getY = (row) => {
    if (sortBy === "avg_score") return row.avg_score;
    return row.scores?.[sortBy]?.value ?? null;
  };

  const pretrainedPts = [];
  const checkpointPts = [];
  const frontierPts = [];

  for (const row of lbData.rows || []) {
    const x = row[xField];
    const y = getY(row);
    if (x === null || x === undefined || x <= 0 || y === null || y === undefined) continue;
    const item = { value: [x, Number(y.toFixed(6))], row };
    if (row.kind === "pretrained") pretrainedPts.push(item);
    else checkpointPts.push(item);
    if (row.is_pareto) frontierPts.push([x, Number(y.toFixed(6))]);
  }
  frontierPts.sort((a, b) => a[0] - b[0]);

  const xLabelMap = {
    num_params: "Total Parameters (log)",
    active_params: "Active Parameters (log)",
    tokens_seen: "Tokens Seen (log)",
    flops: "Training FLOPs (log)",
  };

  const yLabel = sortBy === "avg_score" ? "Composite Average" : sortBy.replace("::", " · ");

  chart.clear();
  chart.setOption(
    {
      animationDuration: 280,
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        backgroundColor: t.tooltipBg,
        borderColor: t.tooltipBorder,
        textStyle: { color: t.text, fontSize: 12 },
        formatter(params) {
          const row = params.data?.row;
          if (!row) return "";
          return [
            `<div style="font-weight:700;">${row.name} ${row.is_pareto ? '<span style="color:#10b981;">★ Pareto</span>' : ""}</div>`,
            `<div>${yLabel}: <strong>${formatMetric(params.data.value[1])}</strong></div>`,
            `<div>${xLabelMap[xField]}: ${xField === "flops" ? formatSci(row[xField]) : formatCompact(row[xField])}</div>`,
            `<div style="opacity:0.7;">Kind: ${row.kind}${row.suite ? ` · Suite: ${row.suite}` : ""}</div>`,
          ].join("");
        },
      },
      legend: {
        top: 4,
        textStyle: { color: t.muted, fontSize: 12 },
      },
      grid: { left: 60, right: 24, top: 40, bottom: 48 },
      xAxis: {
        type: "log",
        name: xLabelMap[xField] || xField,
        nameLocation: "middle",
        nameGap: 28,
        nameTextStyle: { color: t.muted, fontSize: 11.5 },
        axisLine: { lineStyle: { color: t.axis } },
        axisLabel: { color: t.muted, formatter: (v) => (xField === "flops" ? formatSci(v) : formatCompact(v)) },
        splitLine: { lineStyle: { color: t.grid } },
      },
      yAxis: {
        type: "value",
        scale: true,
        name: yLabel,
        nameTextStyle: { color: t.muted, fontSize: 11.5 },
        axisLine: { lineStyle: { color: t.axis } },
        axisLabel: { color: t.muted, formatter: (v) => Number(v).toFixed(3) },
        splitLine: { lineStyle: { color: t.grid } },
      },
      series: [
        {
          name: "Pareto Frontier",
          type: "line",
          data: frontierPts,
          symbol: "none",
          silent: true,
          lineStyle: { color: "#10b981", width: 2, type: "dashed" },
          z: 1,
        },
        {
          name: "Pretrained Base",
          type: "scatter",
          symbol: "diamond",
          symbolSize: 13,
          itemStyle: { color: "#f59e0b" },
          label: {
            show: true,
            position: "top",
            formatter: (p) => p.data.row.name,
            color: t.muted,
            fontSize: 10.5,
          },
          data: pretrainedPts,
          z: 3,
        },
        {
          name: "Pretraining Run",
          type: "scatter",
          symbol: "circle",
          symbolSize: 12,
          itemStyle: { color: "#3b82f6" },
          label: {
            show: true,
            position: "bottom",
            formatter: (p) => p.data.row.name,
            color: t.muted,
            fontSize: 10.5,
          },
          data: checkpointPts,
          z: 3,
        },
      ],
    },
    true
  );

  chart.off("click");
  if (onPointClick) {
    chart.on("click", (params) => {
      const evalId = params.data?.row?.eval_id;
      if (evalId) onPointClick(evalId);
    });
  }
}

export function renderProfileChart(chart, rows, metricKeys) {
  const t = getThemeTokens();
  // Focus on higher-is-better accuracy/exact_match benchmarks (or all if only BPB exists)
  const hibKeys = metricKeys.filter((k) => rows.some((r) => r.scores?.[k]?.higher_is_better !== false));
  const keys = (hibKeys.length ? hibKeys : metricKeys).slice(0, 8);
  const labels = keys.map((k) => k.split("::")[0]);

  const series = rows.slice(0, 5).map((row, idx) => ({
    name: row.name,
    type: "bar",
    barMaxWidth: 26,
    itemStyle: { color: PALETTE[idx % PALETTE.length], borderRadius: [4, 4, 0, 0] },
    data: keys.map((k) => {
      const v = row.scores?.[k]?.value;
      return v !== undefined && v !== null ? Number(v.toFixed(4)) : null;
    }),
  }));

  chart.clear();
  chart.setOption(
    {
      animationDuration: 260,
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: t.tooltipBg,
        borderColor: t.tooltipBorder,
        textStyle: { color: t.text, fontSize: 12 },
      },
      legend: {
        top: 4,
        type: "scroll",
        textStyle: { color: t.muted, fontSize: 11.5 },
      },
      grid: { left: 48, right: 16, top: 42, bottom: 52 },
      xAxis: {
        type: "category",
        data: labels,
        axisLine: { lineStyle: { color: t.axis } },
        axisLabel: { color: t.muted, rotate: labels.length > 5 ? 24 : 0, fontSize: 11 },
      },
      yAxis: {
        type: "value",
        scale: true,
        axisLine: { lineStyle: { color: t.axis } },
        axisLabel: { color: t.muted },
        splitLine: { lineStyle: { color: t.grid } },
      },
      series,
    },
    true
  );
}

export function exportChartPng(chart, filename = "pretrain-eval-chart.png") {
  const url = chart.getDataURL({ type: "png", pixelRatio: 2, backgroundColor: "#0b0f17" });
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
}

export function exportCurvesCsv(data, filename = "pretrain-eval-curves.csv") {
  const lines = ["kind,series_or_model,x_axis,x_value,y_value,stderr,step,tokens_seen,flops,eval_id"];
  for (const s of data.series || []) {
    for (const p of s.points || []) {
      lines.push(
        [
          "checkpoint",
          JSON.stringify(s.run_id),
          data.x_axis,
          p.x,
          p.y,
          p.stderr ?? "",
          p.step ?? "",
          p.tokens_seen ?? "",
          p.flops ?? "",
          p.eval_id,
        ].join(",")
      );
    }
  }
  for (const b of data.baselines || []) {
    lines.push(
      ["pretrained", JSON.stringify(b.name), data.x_axis, "", b.value, b.stderr ?? "", "", "", "", b.eval_id].join(",")
    );
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
