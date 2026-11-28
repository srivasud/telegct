/*
 * GPU Lens micro-frontend: framework-free Web Components.
 *
 * Embed in any host page (React, Angular, plain HTML, a portal shell):
 *   <script type="module" src="https://<api-host>/ui/gpulens-elements.js"></script>
 *   <gpu-lens-app api="https://<api-host>"></gpu-lens-app>
 *
 * Elements: <gpu-lens-app>, <gpu-lens-heatmap>, <gpu-lens-findings>, <gpu-lens-process>.
 * Each can be used alone; they talk through DOM CustomEvents ("gl-drill", "gl-open-process").
 * Theming: the host can override any --gl-* CSS custom property.
 */

const STYLE = `
:host { all: initial; display: block; font: 13px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  color: var(--gl-text-primary); background: var(--gl-surface-1);
  --gl-surface-1: #fcfcfb; --gl-surface-2: #f3f2ef; --gl-border: #e3e2dd; --gl-empty: #eceae5;
  --gl-text-primary: #0b0b0b; --gl-text-secondary: #52514e; --gl-text-muted: #7a7974;
  --gl-series-1: #2a78d6; --gl-series-2: #eb6834; --gl-series-3: #1baf7a;
  --gl-critical: #d03b3b; --gl-warning: #fab219; --gl-good: #0ca30c; --gl-accent: #2a78d6; }
@media (prefers-color-scheme: dark) {
  :host(:not([theme="light"])) { --gl-surface-1: #1a1a19; --gl-surface-2: #242423; --gl-border: #383835; --gl-empty: #2c2c2a;
    --gl-text-primary: #f0efec; --gl-text-secondary: #c3c2b7; --gl-text-muted: #94938c;
    --gl-series-1: #3987e5; --gl-series-2: #d95926; --gl-series-3: #199e70; --gl-accent: #6da7ec; }
}
:host([theme="dark"]) { --gl-surface-1: #1a1a19; --gl-surface-2: #242423; --gl-border: #383835; --gl-empty: #2c2c2a;
  --gl-text-primary: #f0efec; --gl-text-secondary: #c3c2b7; --gl-text-muted: #94938c;
  --gl-series-1: #3987e5; --gl-series-2: #d95926; --gl-series-3: #199e70; --gl-accent: #6da7ec; }
* { box-sizing: border-box; }
h2 { font-size: 15px; margin: 0 0 8px; font-weight: 600; }
h3 { font-size: 12px; margin: 14px 0 6px; font-weight: 600; color: var(--gl-text-secondary); text-transform: uppercase; letter-spacing: .04em; }
button, select { font: inherit; color: inherit; background: var(--gl-surface-2); border: 1px solid var(--gl-border);
  border-radius: 6px; padding: 4px 10px; cursor: pointer; }
button:hover, select:hover { border-color: var(--gl-text-muted); }
.muted { color: var(--gl-text-muted); }
.secondary { color: var(--gl-text-secondary); }
.card { background: var(--gl-surface-1); border: 1px solid var(--gl-border); border-radius: 10px; padding: 14px 16px; }
.tip { position: fixed; pointer-events: none; z-index: 10; background: var(--gl-text-primary); color: var(--gl-surface-1);
  padding: 6px 9px; border-radius: 6px; font-size: 12px; white-space: nowrap; display: none; box-shadow: 0 2px 8px rgba(0,0,0,.2); }
table { border-collapse: collapse; width: 100%; font-size: 12px; }
th, td { text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--gl-border); vertical-align: top; }
th { color: var(--gl-text-secondary); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
code { font: 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; }
.link { color: var(--gl-accent); cursor: pointer; text-decoration: none; }
.link:hover { text-decoration: underline; }
`;

// Sequential blue ramp (100 -> 700), from the validated reference palette.
const RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
              "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
const rampColor = (v) => (v == null ? null : RAMP[Math.max(0, Math.min(RAMP.length - 1, Math.round(v * (RAMP.length - 1))))]);
const pct = (v) => (v == null ? "-" : `${(v * 100).toFixed(1)}%`);
const gib = (b) => (b == null ? "-" : `${(b / 1073741824).toFixed(1)} GiB`);
const hhmm = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const METRIC_LABEL = { pressure: "Driver-reported use", demand: "Memory in real use", idle: "Reserved but idle" };
const METRIC_HELP = {
  pressure: "Used ÷ total, as the GPU driver reports it. Pre-allocating engines (vLLM) always look full here.",
  demand: "Memory actually doing work: driver use minus allocator cache and empty KV-cache pool.",
  idle: "Held but unused: allocator cache plus empty vLLM KV pool. This is the right-sizing opportunity.",
};

class Base extends HTMLElement {
  constructor() { super(); this.root = this.attachShadow({ mode: "open" }); }
  get api() { return (this.getAttribute("api") || "").replace(/\/$/, ""); }
  async get(path, params = {}) {
    const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v != null && v !== ""));
    const r = await fetch(`${this.api}/api/v1${path}${q.toString() ? "?" + q : ""}`);
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return r.json();
  }
  emit(name, detail) { this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true, composed: true })); }
  tipEl() { return this.root.querySelector(".tip"); }
  showTip(e, html) { const t = this.tipEl(); t.innerHTML = html; t.style.display = "block";
    const x = Math.min(e.clientX + 14, window.innerWidth - t.offsetWidth - 8); t.style.left = x + "px"; t.style.top = (e.clientY + 14) + "px"; }
  hideTip() { this.tipEl().style.display = "none"; }
}

/* ------------------------------------------------------------------ heatmap */
class GpuLensHeatmap extends Base {
  set data(d) { this._d = d; this.render(); }
  render() {
    const d = this._d;
    if (!d) return;
    const W = Math.max(520, this.clientWidth || 900), labelW = 210, valW = 64, rowH = d.rows.length > 24 ? 18 : 26;
    const cellW = (W - labelW - valW) / d.buckets, H = d.rows.length * rowH + 26;
    const cells = [];
    d.rows.forEach((r, i) => r.values.forEach((v, j) => {
      const fill = rampColor(v) || "var(--gl-empty)";
      cells.push(`<rect x="${labelW + j * cellW + 1}" y="${i * rowH + 1}" width="${Math.max(cellW - 2, 1)}" height="${rowH - 2}"
        rx="2" fill="${fill}" data-i="${i}" data-j="${j}"/>`);
    }));
    const labels = d.rows.map((r, i) => `<text x="${labelW - 10}" y="${i * rowH + rowH / 2 + 4}" text-anchor="end"
        class="rowlabel" data-i="${i}">${esc(r.label)}${r.meta.workload ? ` · ${esc(r.meta.workload)}` : ""}</text>
      <text x="${W - 4}" y="${i * rowH + rowH / 2 + 4}" text-anchor="end" class="val">${pct(r.last)}</text>`).join("");
    const ticks = [];
    const every = Math.max(1, Math.round(d.buckets / 6));
    for (let j = 0; j < d.buckets; j += every)
      ticks.push(`<text x="${labelW + j * cellW}" y="${H - 6}" class="tick">${hhmm(d.start + j * d.bucket_seconds)}</text>`);
    this.root.innerHTML = `<style>${STYLE}
      svg { display: block; width: 100%; height: auto; }
      .rowlabel { fill: var(--gl-text-primary); font-size: 12px; cursor: pointer; }
      .rowlabel:hover { fill: var(--gl-accent); text-decoration: underline; }
      .val, .tick { fill: var(--gl-text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }
      rect { cursor: pointer; } rect:hover { stroke: var(--gl-text-primary); stroke-width: 1.5; }
      .legend { display: flex; align-items: center; gap: 8px; margin-top: 8px; font-size: 11px; color: var(--gl-text-secondary); }
      .bar { width: 160px; height: 8px; border-radius: 4px; background: linear-gradient(90deg, ${RAMP.join(",")}); }
      .sw { width: 12px; height: 8px; border-radius: 2px; background: var(--gl-empty); display: inline-block; }
      .empty { padding: 30px; text-align: center; }</style>
      ${d.rows.length ? `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(METRIC_LABEL[d.metric])} heat map">
        ${cells.join("")}${labels}${ticks.join("")}
        <text x="${W - 4}" y="${H - 6}" text-anchor="end" class="tick">latest</text></svg>
      <div class="legend"><span>0%</span><span class="bar"></span><span>100%</span>
        <span style="margin-left:14px" class="sw"></span><span>no data</span></div>`
      : `<div class="empty muted">No data in this window.</div>`}
      <div class="tip"></div>`;
    const svg = this.root.querySelector("svg");
    if (!svg) return;
    svg.addEventListener("mousemove", (e) => {
      const el = e.target;
      if (el.tagName !== "rect") return this.hideTip();
      const r = d.rows[+el.dataset.i], j = +el.dataset.j, t0 = d.start + j * d.bucket_seconds;
      this.showTip(e, `<b>${esc(r.label)}</b><br>${hhmm(t0)}–${hhmm(t0 + d.bucket_seconds)}<br>${METRIC_LABEL[d.metric]}: <b>${pct(r.values[j])}</b>`);
    });
    svg.addEventListener("mouseleave", () => this.hideTip());
    svg.addEventListener("click", (e) => {
      const i = e.target.dataset?.i;
      if (i != null) this.emit("gl-drill", { level: d.level, row: d.rows[+i] });
    });
  }
}

/* ------------------------------------------------------------------ process timeline */
class GpuLensProcess extends Base {
  async load(host, pid, gpu_uuid, start, end) {
    this._ctx = { host, pid, gpu_uuid };
    this.root.innerHTML = `<style>${STYLE}</style><div class="muted">Loading ${esc(host)}:${pid}…</div>`;
    const [tl, snaps] = await Promise.all([
      this.get(`/process/${encodeURIComponent(host)}/${pid}/timeline`, { start, end, gpu_uuid }),
      this.get("/snapshots", { host, pid }),
    ]);
    this._tl = tl.points; this._snaps = snaps.snapshots;
    this.render();
  }
  series() {
    const p = this._tl;
    const isVllm = p.some((x) => x.kv_usage_frac != null);
    const s = [{ name: "Driver-reported", key: (x) => x.proc_used_bytes, color: "var(--gl-series-1)" }];
    if (p.some((x) => x.alloc_reserved_bytes != null)) {
      s.push({ name: "Allocator reserved", key: (x) => x.alloc_reserved_bytes, color: "var(--gl-series-2)" });
      s.push({ name: "Allocated to tensors", key: (x) => x.alloc_allocated_bytes, color: "var(--gl-series-3)" });
    }
    if (isVllm) s.push({ name: "KV cache in use", key: (x) => x.kv_pool_bytes != null ? x.kv_usage_frac * x.kv_pool_bytes : null, color: "var(--gl-series-3)" });
    return s;
  }
  render() {
    const p = this._tl, { host, pid } = this._ctx;
    if (!p.length) { this.root.innerHTML = `<style>${STYLE}</style><div class="muted">No samples.</div>`; return; }
    const S = this.series(), W = Math.max(520, this.clientWidth || 860), H = 240, L = 58, R = 12, T = 10, B = 26;
    const t0 = p[0].ts, t1 = p[p.length - 1].ts || t0 + 1;
    const ymax = Math.max(...p.map((x) => x.gpu_total_bytes)) || 1;
    const X = (t) => L + (t - t0) / Math.max(t1 - t0, 1) * (W - L - R), Y = (v) => T + (1 - v / ymax) * (H - T - B);
    const paths = S.map((s) => {
      let d = "", pen = false;
      for (const x of p) { const v = s.key(x); if (v == null) { pen = false; continue; }
        d += `${pen ? "L" : "M"}${X(x.ts).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; }
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`;
    }).join("");
    const grid = [0, .25, .5, .75, 1].map((f) => `<line x1="${L}" x2="${W - R}" y1="${Y(f * ymax)}" y2="${Y(f * ymax)}" class="grid"/>
      <text x="${L - 6}" y="${Y(f * ymax) + 4}" text-anchor="end" class="tick">${(f * ymax / 1073741824).toFixed(0)} GiB</text>`).join("");
    const xt = [0, .25, .5, .75, 1].map((f) => `<text x="${X(t0 + f * (t1 - t0))}" y="${H - 6}" text-anchor="middle" class="tick">${hhmm(t0 + f * (t1 - t0))}</text>`).join("");
    const last = p[p.length - 1];
    const snaps = this._snaps.map((s) => `<tr><td>${new Date(s.ts * 1000).toLocaleString()}</td><td>${esc(s.reason)}</td>
      <td class="num">${gib(s.allocated_bytes)}</td><td class="num">${s.n_sites}</td>
      <td><span class="link" data-key="${esc(s.object_key)}">Open</span></td></tr>`).join("");
    this.root.innerHTML = `<style>${STYLE}
      svg { display:block; width:100%; height:auto; } .grid { stroke: var(--gl-border); stroke-width: 1; }
      .tick { fill: var(--gl-text-secondary); font-size: 11px; }
      .legend { display:flex; gap:14px; flex-wrap:wrap; font-size:12px; color: var(--gl-text-secondary); margin: 4px 0 6px; }
      .legend i { display:inline-block; width:14px; height:3px; border-radius:2px; vertical-align:middle; margin-right:5px; }
      .xh { stroke: var(--gl-text-muted); stroke-dasharray: 3 3; } .stats { display:flex; gap:22px; margin: 4px 0 10px; }
      .stats b { display:block; font-size:18px; font-variant-numeric: tabular-nums; } .stats span { font-size: 11px; }
      .snap { margin-top: 10px; } .stack { color: var(--gl-text-secondary); }</style>
      <h2>${esc(host)} · pid ${pid}</h2>
      <div class="stats">
        <div><b>${gib(last.proc_used_bytes)}</b><span class="muted">driver-reported now</span></div>
        <div><b>${gib(last.idle_bytes)}</b><span class="muted">held but idle now</span></div>
        <div><b>${pct(last.gpu_used_bytes / last.gpu_total_bytes)}</b><span class="muted">GPU used (all processes)</span></div>
      </div>
      <div class="legend">${S.map((s) => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join("")}</div>
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Memory over time for pid ${pid}">${grid}${xt}${paths}
        <line class="xh" y1="${T}" y2="${H - B}" x1="-10" x2="-10"/><rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent" class="hit"/></svg>
      <h3>Allocation-map snapshots (${this._snaps.length})</h3>
      ${this._snaps.length ? `<table><thead><tr><th>Captured</th><th>Trigger</th><th class="num">Allocated</th><th class="num">Sites</th><th></th></tr></thead><tbody>${snaps}</tbody></table>
        ${this._snaps.length > 1 ? `<p><button id="diff">Compare oldest → newest snapshot</button></p>` : ""}`
        : `<p class="muted">None yet. Trigger one with <code>gpulens snapshot --pid ${pid}</code> or <code>kill -USR2 ${pid}</code>.</p>`}
      <div class="snap"></div><div class="tip"></div>`;
    const svg = this.root.querySelector("svg"), xh = this.root.querySelector(".xh");
    svg.addEventListener("mousemove", (e) => {
      const bb = svg.getBoundingClientRect(), sx = (e.clientX - bb.left) * (W / bb.width);
      if (sx < L) return;
      const t = t0 + (sx - L) / (W - L - R) * (t1 - t0);
      let best = p[0]; for (const x of p) if (Math.abs(x.ts - t) < Math.abs(best.ts - t)) best = x;
      xh.setAttribute("x1", X(best.ts)); xh.setAttribute("x2", X(best.ts));
      this.showTip(e, `<b>${hhmm(best.ts)}</b><br>` + S.map((s) => `${s.name}: <b>${gib(s.key(best))}</b>`).join("<br>"));
    });
    svg.addEventListener("mouseleave", () => { this.hideTip(); xh.setAttribute("x1", -10); xh.setAttribute("x2", -10); });
    this.root.querySelectorAll("[data-key]").forEach((el) => el.addEventListener("click", () => this.openSnapshot(el.dataset.key)));
    const diff = this.root.querySelector("#diff");
    if (diff) diff.addEventListener("click", () => this.diff());
  }
  async openSnapshot(key) {
    const s = await this.get("/snapshot", { key }), box = this.root.querySelector(".snap");
    const seg = (s.segments || []).map((g) => `GPU ${g.device}: ${g.segments} segments, reserved ${gib(g.reserved_bytes)}, allocated ${gib(g.allocated_bytes)}, fragmentation ${pct(g.fragmentation)}`).join("<br>");
    box.innerHTML = `<div class="card"><h2>Snapshot · ${esc(s.reason)} · ${new Date(s.ts * 1000).toLocaleString()}</h2>
      <div class="secondary">${esc((s.cmdline || []).join(" "))}</div>
      <p class="secondary">${seg || "No allocator data (device-level snapshot)."}</p>
      <h3>Top allocation sites (live bytes)</h3>
      <table><thead><tr><th>Allocated from</th><th class="num">Bytes</th><th class="num">Blocks</th></tr></thead><tbody>
      ${(s.top_sites || []).map((t) => `<tr><td><code>${esc(t.stack[0])}</code><div class="stack"><code>${t.stack.slice(1).map(esc).join(" ← ")}</code></div></td>
        <td class="num">${gib(t.bytes)}</td><td class="num">${t.blocks}</td></tr>`).join("")}</tbody></table>
      <h3>Threads (${(s.threads || []).length})</h3>
      ${(s.threads || []).map((t) => `<div><b>${esc(t.name)}</b> <code class="muted">${(t.stack || []).slice(0, 3).map(esc).join(" ← ")}</code></div>`).join("")}
      ${(s.notes || []).length ? `<p class="muted">${s.notes.map(esc).join("<br>")}</p>` : ""}</div>`;
  }
  async diff() {
    const a = this._snaps[this._snaps.length - 1].object_key, b = this._snaps[0].object_key;
    const d = await this.get("/snapshot/diff", { a, b }), box = this.root.querySelector(".snap");
    box.innerHTML = `<div class="card"><h2>What grew between the oldest and newest snapshot</h2>
      <table><thead><tr><th>Allocated from</th><th class="num">Before</th><th class="num">After</th><th class="num">Change</th></tr></thead><tbody>
      ${d.sites.map((t) => `<tr><td><code>${esc(t.stack[0])}</code></td><td class="num">${gib(t.before)}</td><td class="num">${gib(t.after)}</td>
        <td class="num"><b>${t.delta >= 0 ? "+" : ""}${gib(t.delta)}</b></td></tr>`).join("")}</tbody></table></div>`;
  }
}

/* ------------------------------------------------------------------ findings */
class GpuLensFindings extends Base {
  set data(f) { this._f = f; this.render(); }
  render() {
    const f = this._f; if (!f) return;
    const totalRec = f.vllm_rightsizing.reduce((a, x) => a + (x.recoverable_gib || 0), 0);
    const icon = (c) => `<span class="dot" style="background:${c}"></span>`;
    this.root.innerHTML = `<style>${STYLE}
      .hero b { font-size: 28px; font-variant-numeric: tabular-nums; display:block; line-height:1.1; }
      .item { padding: 7px 0; border-bottom: 1px solid var(--gl-border); cursor: pointer; } .item:hover .t { color: var(--gl-accent); }
      .t { font-weight: 600; } .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
      .s { font-size: 12px; color: var(--gl-text-secondary); }</style>
      <div class="hero"><b>${totalRec.toFixed(0)} GiB</b><span class="secondary">could be released by right-sizing ${f.vllm_rightsizing.length} vLLM instance(s)</span></div>
      <h3>Leak suspects (${f.leaks.length})</h3>
      ${f.leaks.map((l, i) => `<div class="item" data-k="leak" data-i="${i}">
        <div class="t">${icon(l.severity === "high" ? "var(--gl-critical)" : "var(--gl-warning)")}${l.severity === "high" ? "Critical" : "Warning"} · ${esc(l.proc_name)} (pid ${l.pid})</div>
        <div class="s">${esc(l.rack)} / ${esc(l.tray)} / ${esc(l.slot)} · +${l.growth_gib_per_hour} GiB/h (r² ${l.r2})
        ${l.hours_to_oom != null ? ` · GPU full in ~${l.hours_to_oom} h` : ""}</div></div>`).join("") || `<div class="s">None in this window.</div>`}
      <h3>Hot GPUs (${f.hot_gpus.length})</h3>
      ${f.hot_gpus.map((g, i) => `<div class="item" data-k="hot" data-i="${i}"><div class="t">${icon("var(--gl-warning)")}${esc(g.label)}</div>
        <div class="s">${esc(g.rack)} / ${esc(g.tray)} · ${pct(g.pressure)} driver-reported use</div></div>`).join("") || `<div class="s">None.</div>`}
      <h3>vLLM right-sizing (top 8)</h3>
      ${f.vllm_rightsizing.slice(0, 8).map((v, i) => `<div class="item" data-k="vllm" data-i="${i}">
        <div class="t">${esc(v.proc_name)} · ${esc(v.rack)} / ${esc(v.tray)} / ${esc(v.slot)}</div>
        <div class="s">KV peak ${pct(v.kv_peak)} · <code>--gpu-memory-utilization ${v.gpu_memory_utilization} → ${v.suggested_gpu_memory_utilization ?? "?"}</code>
        ${v.recoverable_gib != null ? ` · frees ${v.recoverable_gib} GiB` : ""}</div></div>`).join("") || `<div class="s">Nothing to right-size.</div>`}`;
    this.root.querySelectorAll(".item").forEach((el) => el.addEventListener("click", () => {
      const k = el.dataset.k, x = (k === "leak" ? f.leaks : k === "hot" ? f.hot_gpus : f.vllm_rightsizing)[+el.dataset.i];
      this.emit("gl-open-process", { kind: k, ...x });
    }));
  }
}

/* ------------------------------------------------------------------ app shell */
class GpuLensApp extends Base {
  connectedCallback() {
    this.state = { metric: this.getAttribute("metric") || "demand", windowH: 6, path: [] };
    this.root.innerHTML = `<style>${STYLE}
      .wrap { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 16px; padding: 16px; }
      @media (max-width: 1100px) { .wrap { grid-template-columns: 1fr; } }
      header { display:flex; align-items:center; gap: 10px; padding: 14px 16px 0; flex-wrap: wrap; }
      header .brand { font-weight: 700; font-size: 16px; margin-right: 8px; }
      .crumbs { margin: 0 0 8px; font-size: 13px; } .crumbs span.sep { color: var(--gl-text-muted); margin: 0 6px; }
      .help { font-size: 12px; margin: -2px 0 10px; } .err { color: var(--gl-critical); padding: 16px; }</style>
      <header><span class="brand">GPU Lens</span>
        <label class="secondary">Metric <select id="metric">${Object.entries(METRIC_LABEL).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></label>
        <label class="secondary">Window <select id="win"><option value="1">1 h</option><option value="6" selected>6 h</option><option value="24">24 h</option><option value="168">7 d</option></select></label>
        <button id="refresh">Refresh</button><span class="muted" id="range"></span></header>
      <div class="wrap">
        <div class="card"><div class="crumbs"></div><div class="help muted"></div>
          <gpu-lens-heatmap api="${esc(this.api)}"></gpu-lens-heatmap>
          <gpu-lens-process api="${esc(this.api)}" style="display:none;margin-top:16px"></gpu-lens-process></div>
        <div class="card"><h2>Findings</h2><gpu-lens-findings api="${esc(this.api)}"></gpu-lens-findings></div>
      </div>`;
    const $ = (s) => this.root.querySelector(s);
    $("#metric").value = this.state.metric;
    $("#metric").onchange = (e) => { this.state.metric = e.target.value; this.refresh(); };
    $("#win").onchange = (e) => { this.state.windowH = +e.target.value; this.refresh(true); };
    $("#refresh").onclick = () => this.refresh(true);
    this.root.addEventListener("gl-drill", (e) => this.drill(e.detail));
    this.root.addEventListener("gl-open-process", (e) => this.jump(e.detail));
    this.refresh(true);
  }
  level() { return ["rack", "tray", "gpu", "process"][Math.min(this.state.path.length, 3)]; }
  filters() {
    const [rack, tray, gpu] = this.state.path;
    return { rack: rack?.id, tray: tray?.id, gpu_uuid: gpu?.id };
  }
  async window() {
    const r = await this.get("/range");
    const end = (r.max || Date.now() / 1000) + 1;
    return { start: Math.max(r.min || 0, end - this.state.windowH * 3600), end };
  }
  async refresh(full = false) {
    try {
      this.win = await this.window();
      this.root.querySelector("#range").textContent = `${new Date(this.win.start * 1000).toLocaleString()} → ${new Date(this.win.end * 1000).toLocaleTimeString()}`;
      const hm = await this.get("/heatmap", { level: this.level(), metric: this.state.metric, buckets: 48, ...this.win, ...this.filters() });
      this.root.querySelector("gpu-lens-heatmap").data = hm;
      this.renderCrumbs();
      if (full) this.root.querySelector("gpu-lens-findings").data = await this.get("/findings", this.win);
      if (this.state.proc) this.openProcess(this.state.proc);
    } catch (err) {
      this.root.querySelector(".crumbs").innerHTML = `<span class="err">${esc(err.message)}</span>`;
    }
  }
  renderCrumbs() {
    const names = ["Fleet", ...this.state.path.map((p) => p.label)];
    if (this.state.proc) names.push(`pid ${this.state.proc.pid}`);
    this.root.querySelector(".crumbs").innerHTML = names.map((n, i) =>
      i < names.length - 1 ? `<span class="link" data-d="${i}">${esc(n)}</span><span class="sep">›</span>` : `<b>${esc(n)}</b>`).join("");
    this.root.querySelectorAll(".crumbs [data-d]").forEach((el) => el.onclick = () => {
      this.state.path = this.state.path.slice(0, +el.dataset.d); this.state.proc = null;
      this.root.querySelector("gpu-lens-process").style.display = "none"; this.refresh();
    });
    this.root.querySelector(".help").textContent = `${METRIC_LABEL[this.state.metric]} by ${this.level()} - ${METRIC_HELP[this.state.metric]} Click a row to drill down.`;
  }
  drill({ level, row }) {
    if (level === "process") { this.state.proc = { host: row.meta.host, pid: row.meta.pid, gpu_uuid: row.meta.gpu_uuid }; this.renderCrumbs(); this.openProcess(this.state.proc); return; }
    this.state.path.push({ id: row.id, label: row.label }); this.state.proc = null; this.refresh();
  }
  jump(x) {
    // From a finding: rebuild the path rack > tray > gpu (> process)
    this.state.path = [{ id: x.rack, label: x.rack }, { id: x.tray, label: x.tray }];
    if (x.gpu_uuid) this.state.path.push({ id: x.gpu_uuid, label: x.label || `${x.host} / ${x.slot}` });
    this.state.proc = x.pid ? { host: x.host, pid: x.pid, gpu_uuid: x.gpu_uuid } : null;
    if (!x.pid) this.root.querySelector("gpu-lens-process").style.display = "none";
    this.refresh();
  }
  openProcess(p) {
    const el = this.root.querySelector("gpu-lens-process");
    el.style.display = "block";
    el.load(p.host, p.pid, p.gpu_uuid, this.win.start, this.win.end).catch((e) => el.textContent = e.message);
  }
}

customElements.define("gpu-lens-heatmap", GpuLensHeatmap);
customElements.define("gpu-lens-process", GpuLensProcess);
customElements.define("gpu-lens-findings", GpuLensFindings);
customElements.define("gpu-lens-app", GpuLensApp);
