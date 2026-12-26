"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const LANG = document.documentElement.lang;
const nf = d => new Intl.NumberFormat(LANG, { minimumFractionDigits: d, maximumFractionDigits: d });
const num = (x, d = 2) => nf(d).format(+x.toFixed(d) || 0), pct = (x, d = 1) => num(100 * x, d) + "%";
const ratio = (v, d = 1) => v >= 0.995 ? num(v, d) : "1/" + num(1 / v, d);
const color = i => i < 8 ? `var(--s${i})` : "var(--other)";
const RAMP = ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"];
const rampAt = (k, n) => RAMP[n < 2 ? 0 : Math.round(k * (RAMP.length - 1) / (n - 1))];

// Names come from user data: always text nodes, never markup.
function h(tag, props = {}, ...kids) {
  const svg = ["svg", "line", "path", "circle", "rect", "text", "g", "clipPath"].includes(tag);
  const el = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k.startsWith("on") ? el.addEventListener(k.slice(2), v) : el.setAttribute(k, v);
  el.append(...kids.flat().filter(x => x != null));
  return el;
}
const key = (c, cls = "") => h("span", { class: "key " + cls, style: `background:${c}` });
const tipBox = document.getElementById("tip");
function showTip(x, y, head, rows) {
  tipBox.replaceChildren(h("div", { class: "head" }, head), ...rows.map(([c, v, n]) => h("div", {}, c ? key(c, "line") : null, h("strong", { class: "num" }, v), " " + n)));
  tipBox.style.display = "block";
  const r = tipBox.getBoundingClientRect();
  tipBox.style.left = Math.max(4, Math.min(x + 14, innerWidth - r.width - 8)) + "px";
  tipBox.style.top = Math.max(4, y + 14 + r.height > innerHeight ? y - r.height - 10 : y + 14) + "px";
}
const hideTip = () => { tipBox.style.display = "none"; };
function hover(el, head, rows) {
  const at = () => { const r = el.getBoundingClientRect(); showTip(r.left + r.width / 2, r.bottom - 8, head, rows); };
  el.setAttribute("tabindex", "0");
  el.setAttribute("role", "img");
  el.setAttribute("aria-label", head + ": " + rows.map(r => r[1] + " " + r[2]).join(", "));
  el.addEventListener("pointermove", e => showTip(e.clientX, e.clientY, head, rows));
  el.addEventListener("pointerleave", hideTip); el.addEventListener("focus", at); el.addEventListener("blur", hideTip);
  return el;
}
const table = (cols, rows) => h("div", { class: "scroll" }, h("table", {},
  h("thead", {}, h("tr", {}, cols.map(([c, r]) => h("th", r ? { class: "r" } : {}, c)))),
  h("tbody", {}, rows.map(row => h("tr", {}, row.map((c, i) => h("td", cols[i][1] ? { class: "r" } : {}, c)))))));
const section = (title, note, ...kids) => h("section", {}, h("h2", {}, title), h("p", { class: "note" }, note), ...kids);
const tile = (label, value, sub) => h("div", { class: "tile" }, h("div", { class: "label" }, label), h("div", { class: "value" }, value), sub ? h("div", { class: "note" }, sub) : null);
const argmax = v => v.indexOf(Math.max(...v));
const app = document.getElementById("app");

// Set item k to v and rescale the others in proportion, so the total stays 1.
function reweight(w, base, k, v) {
  const rest = w.reduce((s, x, i) => i === k ? s : s + x, 0), src = rest > 1e-9 ? w : base;
  const total = src.reduce((s, x, i) => i === k ? s : s + x, 0);
  return src.map((x, i) => i === k ? v : x * (1 - v) / total);
}

function onResize(el, draw) {
  let seen = el.clientWidth;
  new ResizeObserver(() => { if (el.clientWidth !== seen) { seen = el.clientWidth; draw(); } }).observe(el);
}
function ticks(lo, hi, n = 5) {
  const raw = (hi - lo) / n || 1, mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
  const step = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag, out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k++) out.push(k * step);
  return out;
}

// Format axis marks with only the decimals their spacing needs.
const tickFmt = ts => { const d = ts.length > 1 ? Math.max(0, -Math.floor(Math.log10(ts[1] - ts[0]) + 1e-9)) : 0; return v => num(v, d); };

// Lines (or steps) over a shared x, with a crosshair, arrow keys and a table.
function lineChart(host, o) {
  const W = Math.max(280, host.clientWidth || 1000), H = 340, Tp = 24, B = 44, R = 16;
  const all = o.series.flatMap(s => s.ys), yt0 = ticks(o.yMin ?? Math.min(...all), o.yMax ?? Math.max(...all));
  const step = yt0.length > 1 ? yt0[1] - yt0[0] : 1;
  const y0 = o.yMin ?? Math.floor(Math.min(...all) / step + 1e-9) * step, y1 = o.yMax ?? Math.ceil(Math.max(...all) / step - 1e-9) * step;
  const x0 = o.xs[0], x1 = o.xs[o.xs.length - 1], yt = ticks(y0, y1), fmtY = o.yTick || o.yFmt;
  const L = 16 + 7 * Math.max(...yt.map(v => fmtY(v).length));
  const X = v => L + (v - x0) / (x1 - x0 || 1) * (W - L - R), Y = v => H - B - (v - y0) / (y1 - y0 || 1) * (H - Tp - B);
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0", "aria-label": o.label });
  yt.forEach(v => svg.append(h("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: Math.abs(v) < step * 1e-6 ? "var(--axis)" : "var(--grid)" }), h("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, fmtY(v))));
  const xt = o.xTicks || ticks(x0, x1, W < 500 ? 3 : 5), fmtX = o.plain ? tickFmt(xt) : o.xFmt;
  xt.forEach(v => svg.append(h("text", { x: X(v), y: H - B + 18, "text-anchor": X(v) > W - R - 20 ? "end" : "middle" }, fmtX(v))));
  svg.append(h("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, o.xLabel));
  if (o.now != null) {
    const nx = X(o.now), right = nx > W * 0.75;
    svg.append(h("line", { x1: nx, x2: nx, y1: Tp - 6, y2: H - B, stroke: "var(--ink-2)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }),
      h("text", { x: nx + (right ? -6 : 6), y: Tp - 8, "text-anchor": right ? "end" : "start", class: "strong" }, o.nowLabel));
  }
  o.series.forEach(s => svg.append(h("path", {
    d: o.xs.map((x, i) => i === 0 ? `M${X(x).toFixed(1)} ${Y(s.ys[0]).toFixed(1)}` : o.step ? `H${X(x).toFixed(1)}V${Y(s.ys[i]).toFixed(1)}` : `L${X(x).toFixed(1)} ${Y(s.ys[i]).toFixed(1)}`).join(""),
    fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" })));
  const cross = h("line", { y1: Tp, y2: H - B, stroke: "var(--axis)", visibility: "hidden" });
  svg.append(cross);
  const near = v => o.xs.reduce((b, x, i) => Math.abs(x - v) < Math.abs(o.xs[b] - v) ? i : b, 0);
  let pos = near(o.now ?? x0);
  const show = (i, px, py) => {
    pos = i;
    cross.setAttribute("x1", X(o.xs[i])); cross.setAttribute("x2", X(o.xs[i])); cross.setAttribute("visibility", "visible");
    showTip(px, py, `${o.xLabel}: ${o.xFmt(o.xs[i])}`, [...o.series].sort((a, b) => b.ys[i] - a.ys[i]).map(s => [s.color, o.yFmt(s.ys[i]), s.name]));
  };
  const off = () => { cross.setAttribute("visibility", "hidden"); hideTip(); };
  svg.addEventListener("pointermove", e => { const r = svg.getBoundingClientRect(); show(near(x0 + ((e.clientX - r.left) / r.width * W - L) / (W - L - R) * (x1 - x0)), e.clientX, e.clientY); });
  svg.addEventListener("pointerleave", off); svg.addEventListener("blur", off);
  svg.addEventListener("keydown", e => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!d) return;
    e.preventDefault();
    const i = Math.max(0, Math.min(o.xs.length - 1, pos + d)), r = svg.getBoundingClientRect();
    show(i, r.left + X(o.xs[i]) / W * r.width, r.top + 40);
  });
  const open = host.querySelector("details")?.open;
  const rows = (o.tableAt || o.xs.map((_, i) => i)).map(i => [o.xFmt(o.xs[i]), ...o.series.map(s => o.yFmt(s.ys[i]))]);
  host.replaceChildren(svg, h("details", open ? { open: "" } : {}, h("summary", {}, o.tableLabel), table([[o.xLabel, 1], ...o.series.map(s => [s.name, 1])], rows)));
}
