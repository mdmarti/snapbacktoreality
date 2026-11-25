"""Make an interactive HTML page of the metrics logged by a run.

  python scripts/plot_metrics_html.py LOGDIR [LOGDIR ...] [--out metrics.html]

Each LOGDIR holds the jsonl output of a run (metrics.jsonl, or scores.jsonl if
there is no metrics.jsonl), e.g. the logdir of dreamerv3/ppo_finetune.py. Every
metric gets its own chart against the env step, grouped by prefix (episode/,
train/ppo/, ppo/, ...). Pass several logdirs to overlay runs, up to 8.

The output is one self-contained file (no network needed). In the page: smooth
with the slider, filter metrics by name, drag on a chart to zoom every chart,
hover for values, and switch to the summary table.
"""

import argparse
import json
import math
import pathlib

MAX_POINTS = 20000  # per metric and run; longer series are strided
FILES = ('metrics.jsonl', 'scores.jsonl')
# Counters and constants that only grow with the step or never change.
SKIP = {'ppo/iteration', 'train/opt/param_count', 'train/opt/updates'}


def load_run(logdir):
  logdir = pathlib.Path(logdir)
  for name in FILES:
    path = logdir / name
    if path.exists():
      break
  else:
    raise FileNotFoundError(f'No {" or ".join(FILES)} in {logdir}')
  series = {}
  with path.open() as f:
    for line in f:
      if not line.strip():
        continue
      row = json.loads(line)
      step = row.get('step')
      if not isinstance(step, (int, float)) or not math.isfinite(step):
        continue
      for key, value in row.items():
        if key == 'step' or key in SKIP or isinstance(value, bool):
          continue
        if not isinstance(value, (int, float)) or not math.isfinite(value):
          continue
        xs, ys = series.setdefault(key, ([], []))
        xs.append(step)
        ys.append(value)
  out = {}
  for key, (xs, ys) in series.items():
    stride = max(1, math.ceil(len(xs) / MAX_POINTS))
    out[key] = {'x': xs[::stride], 'y': ys[::stride], 'n': len(xs)}
  return out


def run_names(logdirs):
  paths = [pathlib.Path(d).resolve() for d in logdirs]
  names = [p.name for p in paths]
  if len(set(names)) < len(names):
    names = [f'{p.parent.name}/{p.name}' for p in paths]
  return names


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('logdirs', nargs='+')
  parser.add_argument('--out', default=None,
                      help='output html (default: LOGDIR/metrics.html)')
  args = parser.parse_args()
  if len(args.logdirs) > 8:
    parser.error('at most 8 runs can be overlaid')

  runs = [{'name': n, 'metrics': load_run(d)}
          for n, d in zip(run_names(args.logdirs), args.logdirs)]
  out = pathlib.Path(args.out or pathlib.Path(args.logdirs[0]) / 'metrics.html')
  data = json.dumps({'runs': runs}, separators=(',', ':')).replace('</', '<\\/')
  title = ' vs '.join(r['name'] for r in runs)
  html = TEMPLATE.replace('__DATA__', data).replace(
      '__TITLE__', title.replace('&', '&amp;').replace('<', '&lt;'))
  out.write_text(html)
  total = sum(len(r['metrics']) for r in runs)
  print(f'Wrote {out} ({len(runs)} run(s), {total} metric series)')


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Run metrics: __TITLE__</title>
<style>
:root {
  color-scheme: light;
  --surface: #fcfcfb; --card: #ffffff; --text: #0b0b0b; --text2: #52514e;
  --muted: #7b7a75; --grid: #e8e7e3; --axis: #c9c8c2; --accent: #2a78d6;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100;
  --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface: #1a1a19; --card: #222221; --text: #f0efec; --text2: #c3c2b7;
    --muted: #96958c; --grid: #333331; --axis: #4a4a47; --accent: #3987e5;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
    --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #1a1a19; --card: #222221; --text: #f0efec; --text2: #c3c2b7;
  --muted: #96958c; --grid: #333331; --axis: #4a4a47; --accent: #3987e5;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
  --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 20px 16px 48px; background: var(--surface);
  color: var(--text); font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif;
}
main { max-width: 1400px; margin: 0 auto; }
h1 { font-size: 20px; margin: 0 0 2px; font-weight: 600; }
.sub { color: var(--text2); margin: 0 0 16px; }
.controls {
  display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: center;
  margin-bottom: 14px;
}
.controls label { color: var(--text2); display: flex; align-items: center; gap: 8px; }
input[type=search] {
  background: var(--card); color: var(--text); border: 1px solid var(--axis);
  border-radius: 6px; padding: 6px 10px; min-width: 200px; font: inherit;
}
input[type=range] { width: 160px; accent-color: var(--accent); }
button {
  background: var(--card); color: var(--text); border: 1px solid var(--axis);
  border-radius: 6px; padding: 6px 12px; font: inherit; cursor: pointer;
}
button:hover { border-color: var(--accent); }
button[aria-pressed=true] { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
button:disabled { opacity: .45; cursor: default; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; margin-bottom: 14px; color: var(--text2); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.key { width: 16px; height: 0; border-top: 2px solid; border-radius: 1px; }
h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .05em; color: var(--text2); margin: 22px 0 8px; font-weight: 600; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 12px; }
.card { background: var(--card); border: 1px solid var(--grid); border-radius: 8px; padding: 10px 10px 4px; min-width: 0; }
.card h3 { margin: 0; font-size: 13px; font-weight: 600; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.card p { margin: 1px 0 4px; font-size: 12px; color: var(--muted); min-height: 16px; }
svg { display: block; width: 100%; touch-action: pan-y; user-select: none; }
svg text { fill: var(--muted); font-size: 11px; }
.gridline { stroke: var(--grid); stroke-width: 1; }
.axisline { stroke: var(--axis); stroke-width: 1; }
.line { fill: none; stroke-linejoin: round; stroke-linecap: round; }
.ring { stroke: var(--card); stroke-width: 2; }
.hair { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 3 3; }
.brush { fill: var(--accent); fill-opacity: .15; stroke: var(--accent); stroke-width: 1; }
#tip {
  position: fixed; z-index: 10; pointer-events: none; display: none;
  background: var(--card); color: var(--text); border: 1px solid var(--axis);
  border-radius: 6px; padding: 7px 10px; box-shadow: 0 2px 8px rgba(0,0,0,.18);
  font-size: 12px; max-width: 320px;
}
#tip .x { color: var(--text2); margin-bottom: 3px; }
#tip .row { display: flex; align-items: center; gap: 8px; white-space: nowrap; }
#tip .v { font-weight: 600; font-variant-numeric: tabular-nums; }
#tip .raw { color: var(--muted); }
#tip .n { color: var(--text2); overflow: hidden; text-overflow: ellipsis; }
table { border-collapse: collapse; width: 100%; background: var(--card); border: 1px solid var(--grid); border-radius: 8px; }
th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
th { color: var(--text2); font-weight: 600; font-size: 12px; }
td:first-child { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.empty { color: var(--muted); padding: 24px 0; }
.tablewrap { overflow-x: auto; }
</style>
</head>
<body>
<main>
  <h1>Run metrics</h1>
  <p class="sub" id="sub"></p>
  <div class="controls">
    <input type="search" id="filter" placeholder="Filter metrics (e.g. ppo, kl)" aria-label="Filter metrics">
    <label>Smoothing <input type="range" id="smooth" min="1" max="100" value="1" aria-label="Smoothing window">
      <span id="smoothval">off</span></label>
    <button id="reset" disabled>Reset zoom</button>
    <button id="view" aria-pressed="false">Table view</button>
    <button id="theme">Toggle theme</button>
  </div>
  <div class="legend" id="legend"></div>
  <div id="charts"></div>
  <div id="table" class="tablewrap" hidden></div>
</main>
<div id="tip" role="status"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById('data').textContent);
const NS = 'http://www.w3.org/2000/svg';
const HELP = {
  'episode/score': 'Summed reward of each finished episode.',
  'episode/length': 'Steps in each finished episode.',
  'train/ppo/ratio': 'Mean importance ratio new/old policy. Near 1 means small updates.',
  'train/ppo/clipfrac': 'Fraction of samples outside the clip range.',
  'train/ppo/approx_kl': 'Approximate KL from the rollout policy.',
  'train/ppo/entropy': 'Policy entropy. Collapse means the policy turned deterministic.',
  'train/opt/loss': 'Optimizer total loss.',
  'ppo/return_mean': 'Mean GAE return over valid rollout steps.',
  'ppo/value_mean': 'Mean prediction of the frozen value head.',
  'ppo/explained_var': 'How much return variance the frozen value baseline explains.',
  'ppo/adv_raw_std': 'Std of advantages before normalization.',
};
const GROUPS = [
  ['Episode', k => k.startsWith('episode/')],
  ['PPO update (averaged over minibatches)', k => k.startsWith('train/ppo/')],
  ['PPO rollout (per iteration)', k => k.startsWith('ppo/')],
  ['Training', k => k.startsWith('train/')],
  ['Other', () => true],
];
const state = {window: 1, filter: '', xdomain: null, table: false};
const runs = DATA.runs;

// ---- data prep ----
const keys = [...new Set(runs.flatMap(r => Object.keys(r.metrics)))];
const groupOf = k => GROUPS.findIndex(g => g[1](k));
keys.sort((a, b) => groupOf(a) - groupOf(b) || a.localeCompare(b));
let XMIN = Infinity, XMAX = -Infinity;
for (const r of runs) for (const m of Object.values(r.metrics)) {
  XMIN = Math.min(XMIN, m.x[0]); XMAX = Math.max(XMAX, m.x[m.x.length - 1]);
}
if (!(XMAX > XMIN)) XMAX = XMIN + 1;

function smoothed(m, w) {
  m.cache = m.cache || {};
  if (m.cache[w]) return m.cache[w];
  const y = m.y, out = new Array(y.length), cs = [0];
  for (let i = 0; i < y.length; i++) cs.push(cs[i] + y[i]);
  for (let i = 0; i < y.length; i++) {
    const lo = Math.max(0, i - w + 1);
    out[i] = (cs[i + 1] - cs[lo]) / (i + 1 - lo);
  }
  return (m.cache[w] = out);
}
function lowerBound(a, v) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; }
  return lo;
}
function fmt(v) {
  if (v === 0 || !isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a >= 1e6) return +(v / 1e6).toPrecision(3) + 'M';
  if (a >= 1e4) return +(v / 1e3).toPrecision(3) + 'k';
  if (a < 1e-3) return v.toExponential(2);
  return String(+v.toPrecision(4));
}
function niceTicks(lo, hi, n) {
  const span = hi - lo, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map(f => f * mag).find(s => s >= raw) || mag * 10;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) out.push(+t.toPrecision(12));
  return out;
}
function el(name, attrs, parent) {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
const tip = document.getElementById('tip');
const slot = i => `var(--s${i + 1})`;

// ---- chart ----
function drawChart(card) {
  const {key, svg} = card;
  const W = svg.parentNode.clientWidth - 20, H = 210;
  const M = {l: 52, r: 10, t: 8, b: 24};
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('height', H);
  svg.replaceChildren();
  const [x0, x1] = state.xdomain || [XMIN, XMAX];
  const series = [];
  let ymin = Infinity, ymax = -Infinity;
  runs.forEach((r, ri) => {
    const m = r.metrics[key];
    if (!m) return;
    const lo = Math.max(0, lowerBound(m.x, x0) - 1);
    const hi = Math.min(m.x.length, lowerBound(m.x, x1) + 1);
    if (hi <= lo) return;
    for (let i = lo; i < hi; i++) {
      if (m.x[i] < x0 || m.x[i] > x1) continue;
      ymin = Math.min(ymin, m.y[i]); ymax = Math.max(ymax, m.y[i]);
    }
    series.push({ri, m, lo, hi, ys: smoothed(m, state.window)});
  });
  if (!series.length || ymin === Infinity) {
    el('text', {x: W / 2, y: H / 2, 'text-anchor': 'middle'}, svg).textContent = 'no data in range';
    card.view = null;
    return;
  }
  if (ymax === ymin) { ymin -= 1; ymax += 1; }
  const pad = (ymax - ymin) * 0.06; ymin -= pad; ymax += pad;
  const sx = v => M.l + (v - x0) / (x1 - x0 || 1) * (W - M.l - M.r);
  const sy = v => M.t + (1 - (v - ymin) / (ymax - ymin)) * (H - M.t - M.b);

  for (const t of niceTicks(ymin, ymax, 4)) {
    el('line', {class: 'gridline', x1: M.l, x2: W - M.r, y1: sy(t), y2: sy(t)}, svg);
    el('text', {x: M.l - 6, y: sy(t) + 4, 'text-anchor': 'end'}, svg).textContent = fmt(t);
  }
  el('line', {class: 'axisline', x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b}, svg);
  for (const t of niceTicks(x0, x1, Math.max(2, Math.floor((W - M.l) / 90)))) {
    el('text', {x: sx(t), y: H - 7, 'text-anchor': 'middle'}, svg).textContent = fmt(t);
  }
  const smooth = state.window > 1;
  for (const s of series) {
    const pts = (ys, w) => {
      let d = '';
      for (let i = s.lo; i < s.hi; i++) d += (d ? 'L' : 'M') + sx(s.m.x[i]).toFixed(1) + ' ' + sy(ys[i]).toFixed(1);
      return d;
    };
    const color = slot(s.ri);
    if (smooth) el('path', {class: 'line', d: pts(s.m.y), stroke: color, 'stroke-width': 1, opacity: .25}, svg);
    el('path', {class: 'line', d: pts(s.ys), stroke: color, 'stroke-width': 2}, svg);
    if (s.hi - s.lo <= 40) for (let i = s.lo; i < s.hi; i++) {
      el('circle', {class: 'ring', cx: sx(s.m.x[i]), cy: sy(s.ys[i]), r: 4, fill: color}, svg);
    }
  }
  const hair = el('line', {class: 'hair', y1: M.t, y2: H - M.b, display: 'none'}, svg);
  const dots = series.map(s => el('circle', {class: 'ring', r: 4.5, fill: slot(s.ri), display: 'none'}, svg));
  const brush = el('rect', {class: 'brush', y: M.t, height: H - M.t - M.b, display: 'none'}, svg);
  const hit = el('rect', {x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, fill: 'transparent', style: 'cursor:crosshair'}, svg);
  card.view = {series, x0, x1, sx};

  const px = e => {
    const r = svg.getBoundingClientRect();
    return (e.clientX - r.left) * (W / r.width);
  };
  let drag = null;
  const hide = () => { tip.style.display = 'none'; hair.setAttribute('display', 'none'); dots.forEach(d => d.setAttribute('display', 'none')); };
  hit.addEventListener('pointerleave', () => { if (!drag) hide(); });
  hit.addEventListener('pointerdown', e => { hit.setPointerCapture(e.pointerId); drag = {a: px(e), b: px(e)}; hide(); });
  hit.addEventListener('pointermove', e => {
    const p = Math.max(M.l, Math.min(W - M.r, px(e)));
    if (drag) {
      drag.b = p;
      brush.setAttribute('display', 'block');
      brush.setAttribute('x', Math.min(drag.a, drag.b));
      brush.setAttribute('width', Math.abs(drag.b - drag.a));
      return;
    }
    const xv = x0 + (p - M.l) / (W - M.l - M.r) * (x1 - x0);
    let best = null;
    const rows = series.map((s, i) => {
      let j = lowerBound(s.m.x, xv);
      if (j > 0 && (j === s.m.x.length || xv - s.m.x[j - 1] < s.m.x[j] - xv)) j--;
      dots[i].setAttribute('cx', sx(s.m.x[j])); dots[i].setAttribute('cy', sy(s.ys[j]));
      dots[i].setAttribute('display', 'block');
      if (!best || Math.abs(s.m.x[j] - xv) < Math.abs(best - xv)) best = s.m.x[j];
      return {s, j};
    });
    hair.setAttribute('x1', sx(best)); hair.setAttribute('x2', sx(best)); hair.setAttribute('display', 'block');
    tip.replaceChildren();
    const hd = document.createElement('div'); hd.className = 'x'; hd.textContent = 'step ' + fmt(best);
    tip.appendChild(hd);
    for (const {s, j} of rows) {
      const row = document.createElement('div'); row.className = 'row';
      const k = document.createElement('span'); k.className = 'key'; k.style.borderColor = slot(s.ri);
      const v = document.createElement('span'); v.className = 'v'; v.textContent = fmt(s.ys[j]);
      row.append(k, v);
      if (smooth) { const r = document.createElement('span'); r.className = 'raw'; r.textContent = 'raw ' + fmt(s.m.y[j]); row.appendChild(r); }
      if (runs.length > 1) { const n = document.createElement('span'); n.className = 'n'; n.textContent = runs[s.ri].name; row.appendChild(n); }
      tip.appendChild(row);
    }
    tip.style.display = 'block';
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tw - 8) + 'px';
    tip.style.top = Math.max(8, Math.min(e.clientY - th - 10, innerHeight - th - 8)) + 'px';
  });
  hit.addEventListener('pointerup', e => {
    if (!drag) return;
    const d = drag; drag = null; brush.setAttribute('display', 'none');
    if (Math.abs(d.b - d.a) < 6) return;
    const inv = p => x0 + (p - M.l) / (W - M.l - M.r) * (x1 - x0);
    state.xdomain = [inv(Math.min(d.a, d.b)), inv(Math.max(d.a, d.b))];
    document.getElementById('reset').disabled = false;
    drawAll();
  });
  hit.addEventListener('dblclick', resetZoom);
}

// ---- page ----
const chartsEl = document.getElementById('charts');
const cards = [];
function build() {
  let last = -1, grid = null;
  keys.forEach(key => {
    const g = groupOf(key);
    if (g !== last) {
      last = g;
      const h = document.createElement('h2'); h.textContent = GROUPS[g][0];
      chartsEl.appendChild(h);
      grid = document.createElement('div'); grid.className = 'grid'; chartsEl.appendChild(grid);
    }
    const div = document.createElement('div'); div.className = 'card';
    const h3 = document.createElement('h3'); h3.textContent = key;
    const p = document.createElement('p'); p.textContent = HELP[key] || '';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', key + ' over env steps; see table view for values');
    div.append(h3, p, svg); grid.appendChild(div);
    cards.push({key, div, svg, h2: grid.previousSibling, grid});
  });
}
function matches(key) {
  const f = state.filter.trim().toLowerCase();
  return !f || f.split(/\s+/).every(t => key.toLowerCase().includes(t));
}
function drawAll() {
  let any = false;
  for (const c of cards) {
    const show = matches(c.key);
    c.div.hidden = !show;
    any = any || show;
    if (show && !state.table) drawChart(c);
  }
  for (const h of chartsEl.querySelectorAll('h2')) {
    h.hidden = ![...h.nextSibling.children].some(d => !d.hidden);
  }
  let none = document.getElementById('none');
  if (!any && !none) {
    none = document.createElement('div'); none.id = 'none'; none.className = 'empty';
    none.textContent = 'No metrics match the filter.'; chartsEl.appendChild(none);
  } else if (any && none) none.remove();
  if (state.table) drawTable();
}
function drawTable() {
  const wrap = document.getElementById('table');
  const tbl = document.createElement('table');
  const head = tbl.createTHead().insertRow();
  for (const h of ['Metric', 'Run', 'Points', 'First', 'Last', 'Mean', 'Min', 'Max']) {
    const th = document.createElement('th'); th.textContent = h; head.appendChild(th);
  }
  const body = tbl.createTBody();
  for (const key of keys.filter(matches)) runs.forEach((r, ri) => {
    const m = r.metrics[key]; if (!m) return;
    const y = m.y, mean = y.reduce((a, b) => a + b, 0) / y.length;
    const row = body.insertRow();
    const cells = [key, r.name, m.n, y[0], y[y.length - 1], mean, Math.min(...y), Math.max(...y)];
    cells.forEach((c, i) => {
      const td = row.insertCell(); td.textContent = i < 2 ? c : fmt(c);
      if (i === 1 && runs.length > 1) td.style.borderLeft = `4px solid ${slot(ri)}`;
    });
  });
  wrap.replaceChildren(tbl);
}
function resetZoom() {
  state.xdomain = null;
  document.getElementById('reset').disabled = true;
  drawAll();
}

document.getElementById('sub').textContent =
  runs.map(r => r.name).join(', ') + ' — ' + keys.length + ' metrics, steps ' + fmt(XMIN) + ' to ' + fmt(XMAX) +
  '. Drag on a chart to zoom, double-click to reset.';
const legend = document.getElementById('legend');
if (runs.length > 1) runs.forEach((r, i) => {
  const s = document.createElement('span'), k = document.createElement('span');
  k.className = 'key'; k.style.borderColor = slot(i);
  s.append(k, document.createTextNode(r.name)); legend.appendChild(s);
});
document.getElementById('filter').addEventListener('input', e => { state.filter = e.target.value; drawAll(); });
document.getElementById('smooth').addEventListener('input', e => {
  state.window = +e.target.value;
  document.getElementById('smoothval').textContent = state.window > 1 ? state.window + ' pts' : 'off';
  drawAll();
});
document.getElementById('reset').addEventListener('click', resetZoom);
document.getElementById('view').addEventListener('click', e => {
  state.table = !state.table;
  e.target.setAttribute('aria-pressed', state.table);
  e.target.textContent = state.table ? 'Chart view' : 'Table view';
  chartsEl.hidden = state.table; document.getElementById('table').hidden = !state.table;
  drawAll();
});
document.getElementById('theme').addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
});
let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(drawAll, 100); });
build(); drawAll();
</script>
</body>
</html>
"""

if __name__ == '__main__':
  main()
