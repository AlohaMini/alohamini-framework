import { $, api, btn, describe, el, explain, fmt, fmtPct, gapDescription, lang, modal, onThemeChange, opt, t } from "./ui.js";
import { paletteColor, Plot } from "./plot.js";

const valid = Number.isFinite;

function cssVar(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

const HPARAM_FIELDS = [
  ["lr", "colLr"],
  ["effective_batch_size", "colBatch"],
  ["weight_decay", "colWeightDecay"],
  ["grad_clip_norm", "colClip"],
  ["warmup_steps", "colWarmup"],
  ["seed", "colSeed"],
];

const OUTCOME_FIELDS = [
  ["val_loss_best", "colBestVal"],
  ["train_loss_mean", "colTrainMean"],
  ["generalization_gap", "colGap"],
  ["offline_mae", "colMae"],
  ["samples_per_s", "colSpeed"],
  ["elapsed_s", "elapsed_s"],
];

function getVal(row, key) {
  if (key in row) return row[key];
  return row.hparams?.[key];
}

function runLabel(r) {
  return r.name + (r.attempt ? " #" + r.ordinal : "");
}

function scatterAxis(values, start, end) {
  let low = Infinity, high = -Infinity;
  for (const value of values) {
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  if (low === high) return { ticks: [low], position: () => (start + end) / 2 };
  const span = high - low;
  return {
    ticks: Array.from({ length: 5 }, (_, i) => low + (span * i) / 4),
    position: (v) => start + (end - start) * (0.08 + 0.84 * ((v - low) / span)),
  };
}

function drawScatter(canvas, tip, points, xKey, yKey, onSelect) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  const w = rect.width, h = rect.height;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const pad = { left: 58, right: 32, top: 26, bottom: 42 };
  const muted = cssVar("--muted", "#5a6270");
  const ink = cssVar("--ink", "#1f242d");
  const panel = cssVar("--panel", "#fff");
  const xLabel = t(HPARAM_FIELDS.find(([k]) => k === xKey)[1]);
  const yLabel = t(OUTCOME_FIELDS.find(([k]) => k === yKey)[1]);
  tip.hidden = true;
  canvas.onclick = canvas.onpointermove = canvas.onpointerleave = null;
  canvas.style.cursor = "";
  ctx.font = '400 11px "Inter", "Ubuntu Sans", sans-serif';
  ctx.fillStyle = muted;
  if (!points.length) {
    ctx.textAlign = "center";
    ctx.fillText(t("noData"), w / 2, h / 2);
    return;
  }
  const xAxis = scatterAxis(points.map((p) => p.x), pad.left, w - pad.right);
  const yAxis = scatterAxis(points.map((p) => p.y), h - pad.bottom, pad.top);
  ctx.strokeStyle = cssVar("--grid", "#e8ebf0");
  ctx.setLineDash([3, 3]);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of yAxis.ticks) {
    const y = yAxis.position(v);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    ctx.fillText(fmt(v, true), pad.left - 6, y);
  }
  ctx.setLineDash([]);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of xAxis.ticks) ctx.fillText(fmt(v, true), xAxis.position(v), h - pad.bottom + 6);
  ctx.fillText(xLabel, (pad.left + w - pad.right) / 2, h - 15);
  ctx.textAlign = "left";
  ctx.fillText(yLabel, pad.left, 2);

  const groups = new Map();
  for (const point of points) {
    const key = point.x + "/" + point.y;
    if (!groups.has(key))
      groups.set(key, { cx: xAxis.position(point.x), cy: yAxis.position(point.y), members: [] });
    groups.get(key).members.push(point);
  }
  ctx.textBaseline = "middle";
  for (const { cx, cy, members } of groups.values()) {
    const p = members[0], count = members.length;
    const radius = count > 1 ? Math.max(9, 3 + ctx.measureText(String(count)).width / 2) : 5.5;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
    ctx.fillStyle = count > 1 ? ink : paletteColor(p.i);
    ctx.fill();
    ctx.strokeStyle = panel;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (count > 1) {
      ctx.textAlign = "center";
      ctx.fillStyle = panel;
      ctx.fillText(String(count), cx, cy);
    } else if (points.length <= 8) {
      const left = cx > w * 0.62;
      const label = runLabel(p.row);
      ctx.fillStyle = ink;
      ctx.textAlign = left ? "right" : "left";
      ctx.fillText(label.length > 26 ? label.slice(0, 24) + "…" : label, cx + (left ? -9 : 9), cy);
    }
  }
  function hits(e) {
    const bounds = canvas.getBoundingClientRect();
    const x = e.clientX - bounds.left, y = e.clientY - bounds.top;
    const near = [];
    for (const g of groups.values())
      if (Math.hypot(g.cx - x, g.cy - y) <= 12) {
        for (const member of g.members) near.push(member);
      }
    return near;
  }
  const label = (p) => `${runLabel(p.row)} · ${xLabel} ${fmt(p.x)} · ${yLabel} ${fmt(p.y)}`;
  canvas.onpointermove = (e) => {
    const near = hits(e);
    canvas.style.cursor = near.length ? "pointer" : "";
    tip.hidden = !near.length;
    if (!near.length) return;
    tip.textContent = near.slice(0, 6).map(label).join("\n") + (near.length > 6 ? " …" : "");
    const bounds = canvas.getBoundingClientRect();
    tip.style.left = Math.max(0, Math.min(e.clientX - bounds.left + 12, w - tip.offsetWidth)) + "px";
    tip.style.top = Math.max(0, Math.min(e.clientY - bounds.top + 12, h - tip.offsetHeight)) + "px";
  };
  canvas.onpointerleave = () => { tip.hidden = true; };
  canvas.onclick = (e) => {
    const near = hits(e);
    if (!near.length) return;
    if (near.length === 1) return onSelect(near[0].row.id);
    const body = modal(t("scatterShared"));
    for (const p of near) body.append(btn(label(p), () => {
      $("dialog").close();
      onSelect(p.row.id);
    }, "scatter-choice"));
  };
}

function drawParallel(canvas, rows, outcomeKey) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = rect.width,
    h = rect.height;
  const muted = cssVar("--muted", "#5a6270");
  const line = cssVar("--line", "#dfe2e8");

  const axes = [
    ...HPARAM_FIELDS.filter(([k]) => rows.some((r) => valid(getVal(r, k)))),
    [outcomeKey, OUTCOME_FIELDS.find(([k]) => k === outcomeKey)?.[1] || outcomeKey],
  ];
  const active = axes.filter(([k]) => rows.some((r) => valid(getVal(r, k))));
  ctx.font = '400 11px "Inter", "Ubuntu Sans", sans-serif';
  if (active.length < 2 || rows.length < 1) {
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.fillText(t("noData"), w / 2, h / 2);
    return;
  }

  const pad = { left: 48, right: 48, top: 34, bottom: 26 };
  const pw = w - pad.left - pad.right,
    ph = h - pad.top - pad.bottom;
  const ranges = active.map(([k]) => {
    const vals = rows.map((r) => getVal(r, k)).filter(valid);
    let lo = Math.min(...vals),
      hi = Math.max(...vals);
    if (lo === hi) {
      lo -= 1;
      hi += 1;
    }
    return [lo, hi];
  });

  // Draw vertical axes
  active.forEach(([, labelKey], idx) => {
    const x = pad.left + (pw * idx) / (active.length - 1);
    ctx.strokeStyle = line;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, h - pad.bottom);
    ctx.stroke();
    ctx.fillStyle = muted;
    ctx.font = '500 11px "Inter", "Ubuntu Sans", "Noto Sans CJK SC", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(t(labelKey), x, pad.top - 15);
    ctx.font = '400 10.5px "Inter", "Ubuntu Sans", sans-serif';
    ctx.textBaseline = "bottom";
    ctx.fillText(fmt(ranges[idx][1], true), x, pad.top - 3);
    ctx.textBaseline = "top";
    ctx.fillText(fmt(ranges[idx][0], true), x, h - pad.bottom + 5);
  });

  // Draw each run polyline
  rows.forEach((r, rowIdx) => {
    ctx.beginPath();
    ctx.strokeStyle = paletteColor(rowIdx);
    ctx.lineWidth = 2;
    let move = true;
    active.forEach(([k], idx) => {
      const v = getVal(r, k);
      if (!valid(v)) {
        move = true;
        return;
      }
      const x = pad.left + (pw * idx) / (active.length - 1);
      const [lo, hi] = ranges[idx];
      const y = pad.top + ((hi - v) * ph) / (hi - lo);
      if (move) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      move = false;
    });
    ctx.stroke();
  });
}

function aggregateSeedBand(seriesList) {
  // Interpolate multiple seed runs onto a shared grid and compute Mean ± 1 SD
  const validSeries = seriesList.filter((pts) => pts && pts.length >= 2);
  if (validSeries.length < 2) return null;
  const lo = Math.max(...validSeries.map((pts) => pts[0][0]));
  const hi = Math.min(...validSeries.map((pts) => pts[pts.length - 1][0]));
  if (!(hi > lo)) return null;
  const steps = 160;
  const meanPts = [];
  const bandPts = [];
  for (let i = 0; i <= steps; i++) {
    const x = lo + ((hi - lo) * i) / steps;
    const ys = [];
    for (const pts of validSeries) {
      // Binary search interpolation
      let l = 0,
        r = pts.length - 1;
      while (l < r) {
        const m = (l + r) >>> 1;
        if (pts[m][0] < x) l = m + 1;
        else r = m;
      }
      const p1 = pts[l],
        p0 = l > 0 ? pts[l - 1] : p1;
      if (p0[1] == null || p1[1] == null) continue;
      const denom = p1[0] - p0[0];
      const y = denom > 0 ? p0[1] + ((x - p0[0]) / denom) * (p1[1] - p0[1]) : p1[1];
      if (valid(y)) ys.push(y);
    }
    if (ys.length >= 2) {
      const mean = ys.reduce((a, b) => a + b, 0) / ys.length;
      const sd = Math.sqrt(ys.reduce((a, b) => a + (b - mean) ** 2, 0) / ys.length);
      meanPts.push([x, mean]);
      bandPts.push([x, mean - sd, mean + sd]);
    }
  }
  return meanPts.length ? { meanPts, bandPts } : null;
}

export class CompareView {
  constructor({ onSelectRun, onToggleCompare, refresh }) {
    this.onSelectRun = onSelectRun;
    this.onToggleCompare = onToggleCompare;
    this.refresh = refresh;
    this.sortCol = "val_loss_best";
    this.sortAsc = true;
    this.xParam = "lr";
    this.yOutcome = "val_loss_best";
    this.key = "";
    this.bandPlots = [];
    this.unsubTheme = onThemeChange(() => {
      if (this.scatterCanvas?.isConnected) this.updateComparison();
    });
    this.resize = new ResizeObserver(() => this.redrawCanvases());
    this.resize.observe($("compare-content"));
  }

  clearPlots() {
    for (const p of this.bandPlots) p.destroy();
    this.bandPlots = [];
    this.key = "";
  }

  redrawCanvases() {
    if (this.scatterCanvas && this.points && !this.scatterWrap.hidden) {
      drawScatter(this.scatterCanvas, this.scatterTip, this.points, this.xParam, this.yOutcome, this.onSelectRun);
    }
    if (this.parallelCanvas && this.lastRows) {
      drawParallel(this.parallelCanvas, this.lastRows, this.yOutcome);
    }
  }

  updateComparison() {
    const xLabel = t(HPARAM_FIELDS.find(([k]) => k === this.xParam)[1]);
    const yLabel = t(OUTCOME_FIELDS.find(([k]) => k === this.yOutcome)[1]);
    const points = this.lastRows
      .map((row, i) => ({ row, i, x: getVal(row, this.xParam), y: getVal(row, this.yOutcome) }))
      .filter((p) => valid(p.x) && valid(p.y));
    this.points = points;
    const missing = this.lastRows.length - points.length;
    this.scatterCaption.textContent = `${t("scatterCount")} ${points.length} / ${this.lastRows.length}` +
      (missing ? ` · ${t("scatterMissing")} ${missing}` : "") +
      (points.length ? " · " + t("outcome_" + this.yOutcome) : "");
    const sameX = points.length > 0 && points.every((p) => p.x === points[0].x);
    this.scatterWrap.hidden = sameX;
    this.runValues.hidden = !sameX;
    this.runValues.replaceChildren();
    this.insight.textContent = "";
    if (points.length) {
      const ordered = [...points].sort((a, b) => a.y - b.y);
      const min = ordered[0].y, max = ordered[ordered.length - 1].y;
      const highFirst = this.yOutcome === "samples_per_s";
      if (highFirst) ordered.reverse();
      if (sameX) {
        const outcome = min === max ? `${yLabel} = ${fmt(min)}`
          : `${yLabel} ${t("scatterSpread")} ${fmt(max - min, true)}`;
        this.insight.textContent = `${xLabel} = ${fmt(points[0].x)} · ${outcome}`;
        const start = Math.min(min, 0), end = Math.max(max, 0);
        for (const p of ordered) {
          const button = btn("", () => this.onSelectRun(p.row.id), "scatter-result");
          const track = el("span", "scatter-track"), dot = el("i");
          dot.style.left = (start === end ? 0 : 100 * (p.y - start) / (end - start)) + "%";
          dot.style.background = paletteColor(p.i);
          track.append(dot);
          button.append(el("span", "scatter-name", runLabel(p.row)), track, el("b", "number", fmt(p.y)));
          button.setAttribute("aria-label", `${runLabel(p.row)} · ${yLabel} ${fmt(p.y)}`);
          this.runValues.append(button);
        }
        if (start < end) {
          const axis = el("div", "scatter-scale"), ticks = el("span");
          ticks.append(el("span", null, fmt(start, true)), el("span", null, fmt(end, true)));
          axis.append(ticks);
          this.runValues.append(axis);
        }
      } else if (min === max || ["generalization_gap", "elapsed_s"].includes(this.yOutcome)) {
        this.insight.textContent = min === max ? `${yLabel} = ${fmt(min)}` : `${yLabel} ${fmt(min)} – ${fmt(max)}`;
      } else {
        const best = ordered[0];
        const tied = points.filter((p) => p.y === best.y).length;
        this.insight.textContent = `${yLabel} · ${t(highFirst ? "scatterHigh" : "scatterLow")} ${fmt(best.y)} · ` +
          (tied > 1 ? `${tied} ${t("scatterTied")}` : `${xLabel} = ${fmt(best.x)} · ${runLabel(best.row)}`);
      }
    }
    this.redrawCanvases();
  }

  async render(selectedIds, signal, { stitch = true, runs }) {
    const showAll = $("compare-all-attempts").checked;
    const showBand = $("compare-seed-band").checked;
    const key = JSON.stringify([
      lang, selectedIds, stitch, showAll, showBand, this.sortCol, this.sortAsc,
      runs.map((r) => [r.id, r.version]),
    ]);
    if (key === this.key) return;
    const data = await api("compare", {}, signal);
    if (signal.aborted) return;

    let rows = (data.runs || []).filter((r) => showAll || r.is_latest_in_group);
    rows.sort((a, b) => {
      const va = getVal(a, this.sortCol),
        vb = getVal(b, this.sortCol);
      const aOk = va != null && va !== "",
        bOk = vb != null && vb !== "";
      if (aOk !== bOk) return aOk ? -1 : 1;
      if (!aOk) return 0;
      const cmp = typeof va === "number" && typeof vb === "number" ? va - vb : String(va).localeCompare(String(vb));
      return this.sortAsc ? cmp : -cmp;
    });
    this.lastRows = rows;

    const root = $("compare-content");
    this.clearPlots();
    root.replaceChildren();

    // 1. Multi-seed Mean ± Std Aggregation Panel (when toggled)
    if (showBand) {
      const bandPanel = el("section", "diag-panel");
      bandPanel.style.marginBottom = "12px";
      const bh = el("h3", null, t("seedBand"));
      describe(bh, explain("seedBand"));
      bandPanel.append(bh);
      if (selectedIds.length < 2) {
        bandPanel.append(el("p", "detail", t("seedBandHint")));
      } else {
        const seriesResp = await Promise.all(
          selectedIds.map((id) =>
            api(
              "runs/" + id + "/series",
              { metric: "loss", axis: "step", smooth: "0.4", stitch: stitch ? "1" : "0", points: "400" },
              signal,
            ),
          ),
        );
        if (signal.aborted) return;
        const trainAgg = aggregateSeedBand(
          seriesResp.map((r) => r.train?.smoothed?.loss?.points || r.train?.series?.loss?.points),
        );
        const valAgg = aggregateSeedBand(seriesResp.map((r) => r.validation?.series?.loss?.points));
        if (!trainAgg && !valAgg) {
          bandPanel.append(el("p", "detail", t("noData")));
        } else {
          const p = new Plot(bandPanel);
          this.bandPlots.push(p);
          const lines = [],
            bands = [];
          if (trainAgg) {
            const c = paletteColor(0);
            lines.push({
              id: "train-mean",
              label: `${t("train")} Mean (n=${selectedIds.length})`,
              color: c,
              trend: true,
              count: trainAgg.meanPts.length,
              points: trainAgg.meanPts,
            });
            bands.push({ color: c, points: trainAgg.bandPts });
          }
          if (valAgg) {
            const c = paletteColor(2);
            lines.push({
              id: "val-mean",
              label: `${t("validation")} Mean (n=${selectedIds.length})`,
              color: c,
              dash: true,
              count: valAgg.meanPts.length,
              points: valAgg.meanPts,
            });
            bands.push({ color: c, points: valAgg.bandPts });
          }
          p.update({
            title: `${t("loss")} · Mean ± 1 SD`,
            description: explain("loss"),
            axis: "step",
            lines,
            bands,
            accent: paletteColor(0),
          });
        }
      }
      root.append(bandPanel);
    }

    // 2. Sortable HParams Experiment Matrix Table
    const wrap = el("div", "table-wrap");
    const tbl = el("table", "compare-table");
    const columns = [
      ["", ""],
      ["name", "colRun"],
      ["policy", "colPolicy"],
      ["status", "colStatus"],
      ["progress", "colProgress"],
      ["val_loss_best", "colBestVal"],
      ["train_loss_mean", "colTrainMean"],
      ["generalization_gap", "colGap"],
      ["lr", "colLr"],
      ["effective_batch_size", "colBatch"],
      ["grad_clip_norm", "colClip"],
      ["seed", "colSeed"],
      ["samples_per_s", "colSpeed"],
      ["offline_mae", "colMae"],
    ];
    const colHelp = {
      val_loss_best: "colBestVal",
      train_loss_mean: "colTrainMean",
      generalization_gap: "derived/generalization_gap",
      lr: "optimizer.lr",
      effective_batch_size: "effective_batch_size",
      grad_clip_norm: "optimizer.grad_clip_norm",
      seed: "seed",
      samples_per_s: "derived/samples_per_s",
      offline_mae: "colMae",
    };
    const headRow = tbl.createTHead().insertRow();
    for (const [col, labelKey] of columns) {
      const th = el("th", col ? "sortable" : null, labelKey ? t(labelKey) : "");
      if (col) {
        if (colHelp[col]) describe(th, explain(colHelp[col]));
        if (this.sortCol === col) th.textContent += this.sortAsc ? " ↑" : " ↓";
        th.onclick = () => {
          if (this.sortCol === col) this.sortAsc = !this.sortAsc;
          else {
            this.sortCol = col;
            this.sortAsc = col !== "samples_per_s" && col !== "progress";
          }
          this.refresh();
        };
      }
      headRow.append(th);
    }
    const body = tbl.createTBody();
    for (const [idx, r] of rows.entries()) {
      const tr = body.insertRow();
      tr.className = "clickable";
      const selIdx = selectedIds.indexOf(r.id);

      const checkCell = tr.insertCell();
      const box = el("input");
      box.type = "checkbox";
      box.checked = selIdx >= 0;
      box.onclick = (e) => {
        e.stopPropagation();
        this.onToggleCompare(r.id);
      };
      checkCell.append(box);

      const nameCell = tr.insertCell();
      nameCell.className = "run-col";
      const dot = el("i", "plot-tip-dot");
      dot.style.background = paletteColor(idx);
      dot.style.display = "inline-block";
      dot.style.marginRight = "6px";
      const strong = el("strong");
      for (const part of String(r.name || "").split(/([_-])/)) {
        strong.append(document.createTextNode(part));
        if (part === "_" || part === "-") strong.append(document.createElement("wbr"));
      }
      nameCell.append(dot, strong);
      if (r.attempt) nameCell.append(" ", el("span", "detail", `#${r.ordinal}`));
      tr.onclick = () => this.onSelectRun(r.id);

      tr.insertCell().textContent = r.policy || "—";
      const stCell = tr.insertCell();
      const stClass = r.status === "running" ? "ok" : r.status === "completed" ? "info" : "";
      stCell.append(
        el(
          "span",
          "tag " + stClass,
          t(r.status === "running" ? "statusRunning" : r.status === "completed" ? "statusCompleted" : "statusIdle"),
        ),
      );

      const progCell = tr.insertCell();
      if (valid(r.progress)) {
        const bar = el("span", "inline-bar");
        const fill = el("i");
        fill.style.width = `${Math.min(100, r.progress * 100)}%`;
        bar.append(fill);
        progCell.append(bar, el("span", "number", `${fmt(r.latest_step, true)}/${fmt(r.steps, true)}`));
      } else {
        progCell.textContent = valid(r.latest_step) ? fmt(r.latest_step) : "—";
      }

      const bestValCell = tr.insertCell();
      bestValCell.className = "number";
      bestValCell.textContent = valid(r.val_loss_best)
        ? `${fmt(r.val_loss_best, true)} @${fmt(r.val_best_step, true)}`
        : "—";

      const trainCell = tr.insertCell();
      trainCell.className = "number";
      trainCell.textContent = fmt(r.train_loss_mean, true);
      const gapCell = tr.insertCell();
      gapCell.className = "number";
      gapCell.textContent = (r.generalization_gap > 0 ? "+" : "") + fmt(r.generalization_gap, true);
      if (valid(r.generalization_gap))
        describe(gapCell, gapDescription(r.gap_source, r.val_loss_latest,
          r.gap_source === "latest_mean" ? r.train_loss_mean : undefined));
      const cells = [
        valid(r.hparams?.lr) ? fmt(r.hparams.lr, true) : "—",
        valid(r.hparams?.effective_batch_size) ? fmt(r.hparams.effective_batch_size) : "—",
        valid(r.hparams?.grad_clip_norm) ? fmt(r.hparams.grad_clip_norm, true) : "—",
        valid(r.hparams?.seed) ? String(r.hparams.seed) : "—",
        valid(r.samples_per_s) ? fmt(r.samples_per_s, true) : "—",
        valid(r.offline_mae) ? fmt(r.offline_mae, true) : "—",
      ];
      for (const txt of cells) {
        const td = tr.insertCell();
        td.className = "number";
        td.textContent = txt;
      }
    }
    wrap.append(tbl);
    root.append(wrap);

    // 3. Scatter + Parallel Coordinates Grid
    const grid = el("div", "compare-grid");
    const scCard = el("section", "diag-panel");
    const scHead = el("div", "diag-section-heading");
    const scTitle = el("h3", null, t("scatterTitle"));
    describe(scTitle, t("scatterHelp"));
    scHead.append(scTitle);
    const scControls = el("div", "controls");
    const xSel = el("select");
    HPARAM_FIELDS.forEach(([k, lbl]) => xSel.add(opt(k, t(lbl))));
    xSel.value = this.xParam;
    const xField = el("label", null, t("scatterParam"));
    xField.append(xSel);
    const ySel = el("select");
    OUTCOME_FIELDS.forEach(([k, lbl]) => ySel.add(opt(k, t(lbl))));
    ySel.value = this.yOutcome;
    const yField = el("label", null, t("scatterOutcome"));
    yField.append(ySel);
    scControls.append(xField, yField);
    scHead.append(scControls);
    this.scatterWrap = el("div", "compare-canvas-wrap");
    this.scatterCanvas = el("canvas");
    this.scatterCaption = el("p", "detail scatter-caption");
    this.insight = el("p", "scatter-insight");
    this.runValues = el("div", "scatter-results");
    this.scatterTip = el("div", "plot-tip scatter-tip");
    this.scatterTip.hidden = true;
    this.scatterWrap.append(this.scatterCanvas, this.scatterTip);
    scCard.append(scHead, this.insight, this.runValues, this.scatterWrap, this.scatterCaption);

    const pcCard = el("section", "diag-panel");
    pcCard.append(el("h3", null, t("parallelTitle")));
    const pcWrap = el("div", "compare-canvas-wrap");
    this.parallelCanvas = el("canvas");
    pcWrap.append(this.parallelCanvas);
    pcCard.append(pcWrap);

    grid.append(scCard, pcCard);
    root.append(grid);

    xSel.onchange = () => {
      this.xParam = xSel.value;
      this.updateComparison();
    };
    ySel.onchange = () => {
      this.yOutcome = ySel.value;
      this.updateComparison();
    };
    this.key = key;
    this.updateComparison();
  }
}
