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

// ---- alternatives across criteria: used by the AHP and MAUT reports ----
// m = { names, criteria, weights[k], values[k][a], totals[a], total: label, onWeight?(k, w), fmt?, tick? }
const cut = (s, n) => s.length > n ? s.slice(0, Math.max(1, n - 1)) + "…" : s;
const TX = {
  en: {
    perf: "Performance", perfNote: d => "Gray bars are the weights; each line is an alternative and its score on each criterion. The last column is the result." + (d ? " Drag the top of a bar to change its weight." : ""),
    duel: "Head-to-head", duelNote: "What each criterion adds in favor of one alternative or the other: weight × difference in scores.", vs: "versus", tie: "tie",
    plane: "Two criteria at a time", planeNote: "Top right is best on both. The bigger the circle, the better the overall result. Dashed lines mark the averages.", across: "Horizontal", up: "Vertical",
    weight: "Weight", criterion: "Criterion", table: "View as table",
  },
  es: {
    perf: "Desempeño", perfNote: d => "Las barras grises son los pesos; cada línea es una alternativa y su puntaje en cada criterio. La última columna es el resultado." + (d ? " Arrastra el borde superior de una barra para cambiar su peso." : ""),
    duel: "Cara a cara", duelNote: "Lo que cada criterio suma a favor de una u otra alternativa: peso × diferencia de puntajes.", vs: "contra", tie: "empate",
    plane: "Dos criterios a la vez", planeNote: "Arriba a la derecha es mejor en ambos. Mientras más grande el círculo, mejor el resultado total. Las líneas punteadas marcan los promedios.", across: "Horizontal", up: "Vertical",
    weight: "Peso", criterion: "Criterio", table: "Ver como tabla",
  },
}[LANG];

const fmts = m => [m.fmt || (v => pct(v)), m.tick || (v => pct(v, 0))];

function perfChart(host, m) {
  const [fmt, tick] = fmts(m);
  const n = m.criteria.length, H = 380, Tp = 16, B = 52, L = 48, R = 60;
  const W = Math.max(host.clientWidth || 1000, L + R + 62 * (n + 1)), col = (W - L - R) / (n + 1), bw = Math.min(64, col * 0.55);
  const yt = ticks(0, Math.min(1, 1.08 * Math.max(...m.weights, ...m.values.flat(), ...m.totals))), y1 = Math.max(yt[yt.length - 1], ...m.weights, ...m.values.flat(), ...m.totals);
  const X = k => L + col * (k + 0.5), Y = v => H - B - v / y1 * (H - Tp - B);
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, style: `width:${W}px;touch-action:auto`, role: "group", "aria-label": TX.perf });
  yt.forEach(v => svg.append(h("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: v ? "var(--grid)" : "var(--axis)" }), h("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, tick(v))));
  const heads = [...m.criteria, m.total];
  heads.forEach((c, k) => {
    if (k < n) svg.append(h("rect", { x: X(k) - bw / 2, width: bw, y: Y(m.weights[k]), height: H - B - Y(m.weights[k]), rx: 3, fill: "var(--grid)" }), h("rect", { x: X(k) - bw / 2, width: bw, y: Y(m.weights[k]) - 1, height: 3, rx: 1.5, fill: "var(--ink-2)" }));
    const max = Math.floor(col / 7), words = c.split(" "), first = [];
    while (words.length && [...first, words[0]].join(" ").length <= max) first.push(words.shift());
    if (!first.length) first.push(words.shift());
    [first.join(" "), words.join(" ")].forEach((t, i) => t && svg.append(h("text", { x: X(k), y: H - B + 18 + 15 * i, "text-anchor": "middle", class: k === n ? "strong" : "" }, cut(t, max))));
  });
  svg.append(h("line", { x1: L + col * n, x2: L + col * n, y1: Tp, y2: H - B, stroke: "var(--axis)", "stroke-dasharray": "3 4" }));
  const ys = a => [...m.values.map(v => v[a]), m.totals[a]];
  m.names.forEach((_, a) => svg.append(h("path", { d: ys(a).map((v, k) => `${k ? "L" : "M"}${X(k).toFixed(1)} ${Y(v).toFixed(1)}`).join(""), fill: "none", stroke: color(a), "stroke-width": 2, "stroke-linejoin": "round" })));
  m.names.forEach((_, a) => ys(a).forEach((v, k) => svg.append(h("circle", { cx: X(k), cy: Y(v), r: k === n ? 6 : 4.5, fill: color(a), stroke: "var(--surface)", "stroke-width": 2 }))));
  // Labels of the result, pushed apart when the scores are close.
  const by = m.totals.map((_, a) => a).sort((a, b) => m.totals[b] - m.totals[a]), at = by.map(a => Y(m.totals[a]) + 4);
  for (let i = 1; i < at.length; i++) at[i] = Math.max(at[i], at[i - 1] + 15);
  for (let i = at.length - 1, low = H - B + 4; i >= 0; i--, low -= 15) at[i] = Math.min(at[i], low);
  by.forEach((a, i) => svg.append(h("rect", { x: X(n) + 14, y: at[i] - 7, width: 8, height: 3, rx: 1.5, fill: color(a) }), h("text", { x: X(n) + 26, y: at[i], class: "strong" }, fmt(m.totals[a]))));
  heads.forEach((c, k) => svg.append(hover(h("rect", { x: L + col * k, y: Tp, width: col, height: H - B - Tp, fill: "transparent" }), c,
    [...(k < n ? [["var(--ink-2)", pct(m.weights[k]), TX.weight]] : []), ...m.names.map((s, a) => [color(a), fmt(ys(a)[k]), s]).sort((p, q) => ys(m.names.indexOf(q[2]))[k] - ys(m.names.indexOf(p[2]))[k])])));
  if (m.onWeight) m.criteria.forEach((_, k) => svg.append(h("rect", { x: X(k) - bw / 2, y: Y(m.weights[k]) - 14, width: bw, height: 28, fill: "transparent", style: "cursor:ns-resize;touch-action:none", onpointerdown: e => {
    e.preventDefault(); hideTip();
    // The chart is redrawn while dragging, so the scale and the listeners must outlive it.
    const box = svg.getBoundingClientRect(), base = box.top + (H - B) / H * box.height, span = (H - Tp - B) / H * box.height;
    const move = ev => { hideTip(); m.onWeight(k, Math.max(0, Math.min(1, (base - ev.clientY) / span * y1))); };
    const end = () => { removeEventListener("pointermove", move); removeEventListener("pointerup", end); removeEventListener("pointercancel", end); };
    addEventListener("pointermove", move); addEventListener("pointerup", end); addEventListener("pointercancel", end);
  } })));
  const open = host.querySelector("details")?.open, left = host.firstChild?.scrollLeft || 0, box = h("div", { class: "scroll" }, svg);
  host.replaceChildren(box, h("details", open ? { open: "" } : {}, h("summary", {}, TX.table), table([[TX.criterion], [TX.weight, 1], ...m.names.map(s => [s, 1])],
    [...m.criteria.map((c, k) => [c, pct(m.weights[k]), ...m.values[k].map(v => fmt(v))]), [m.total, "", ...m.totals.map(v => fmt(v))]])));
  box.scrollLeft = left;
}

function duelChart(host, m, a, b) {
  const [fmt] = fmts(m);
  const rows = m.criteria.map((c, k) => [c, m.weights[k] * (m.values[k][a] - m.values[k][b])]), max = Math.max(1e-9, ...rows.map(r => Math.abs(r[1])), Math.abs(m.totals[a] - m.totals[b]));
  const row = ([c, d], strong) => {
    const who = d > 0 ? a : b, zero = Math.abs(d) < 5e-4;
    return h("div", { class: "duel" + (strong ? " sum" : "") }, h("span", {}, c), h("span", { class: "num" }, zero ? TX.tie : `${m.names[who]} +${fmt(Math.abs(d))}`),
      h("div", { class: "both" }, zero ? null : h("div", { style: `${d > 0 ? "right" : "left"}:50%;width:${50 * Math.abs(d) / max}%;background:${color(who)};border-radius:${d > 0 ? "4px 0 0 4px" : "0 4px 4px 0"}` })));
  };
  host.replaceChildren(h("div", { class: "sides" }, h("span", {}, key(color(a)), h("strong", {}, m.names[a]), " " + fmt(m.totals[a])), h("span", {}, fmt(m.totals[b]) + " ", h("strong", {}, m.names[b]), " ", key(color(b)))), ...rows.map(r => row(r)), row([m.total, m.totals[a] - m.totals[b]], true));
}

function planeChart(host, m, i, j) {
  const [fmt, tick] = fmts(m);
  const W = Math.max(280, host.clientWidth || 1000), H = Math.min(440, Math.max(320, W * 0.6)), Tp = 28, B = 46, L = 52, R = 24;
  const axis = k => { const t = ticks(0, 1.15 * Math.max(...m.values[k])); return [t, Math.max(t[t.length - 1], 1.15 * Math.max(...m.values[k]))]; };
  const [xt, x1] = axis(i), [yt, y1] = axis(j), X = v => L + v / x1 * (W - L - R), Y = v => H - B - v / y1 * (H - Tp - B), mean = v => v.reduce((s, x) => s + x, 0) / v.length;
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": TX.plane });
  yt.forEach(v => svg.append(h("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: v ? "var(--grid)" : "var(--axis)" }), h("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, tick(v))));
  xt.forEach(v => svg.append(h("line", { x1: X(v), x2: X(v), y1: Tp, y2: H - B, stroke: v ? "var(--grid)" : "var(--axis)" }), h("text", { x: X(v), y: H - B + 18, "text-anchor": "middle" }, tick(v))));
  const mx = X(mean(m.values[i])), my = Y(mean(m.values[j]));
  svg.append(h("line", { x1: mx, x2: mx, y1: Tp, y2: H - B, stroke: "var(--ink-2)", "stroke-dasharray": "5 5" }), h("line", { x1: L, x2: W - R, y1: my, y2: my, stroke: "var(--ink-2)", "stroke-dasharray": "5 5" }),
    h("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle", class: "strong" }, m.criteria[i]), h("text", { x: 4, y: 14, class: "strong" }, m.criteria[j]));
  const big = Math.max(...m.totals), size = a => 26 * Math.sqrt(m.totals[a] / big), by = m.totals.map((_, a) => a).sort((a, b) => m.totals[b] - m.totals[a]), used = [];
  by.forEach(a => svg.append(hover(h("circle", { cx: X(m.values[i][a]), cy: Y(m.values[j][a]), r: size(a), fill: color(a), "fill-opacity": 0.8, stroke: "var(--surface)", "stroke-width": 2 }), m.names[a], [[null, fmt(m.values[i][a]), m.criteria[i]], [null, fmt(m.values[j][a]), m.criteria[j]], [color(a), fmt(m.totals[a]), m.total]])));
  by.forEach(a => {
    const w = 7 * m.names[a].length, right = X(m.values[i][a]) + size(a) + 6 + w < W, x = X(m.values[i][a]) + (right ? 1 : -1) * (size(a) + 6), x0 = right ? x : x - w;
    let y = Y(m.values[j][a]) + 4;
    while (used.some(u => Math.abs(u.y - y) < 15 && x0 < u.x + u.w && u.x < x0 + w)) y += 15;
    used.push({ x: x0, y, w });
    svg.append(h("text", { x, y, "text-anchor": right ? "start" : "end", class: "strong halo" }, m.names[a]));
  });
  host.replaceChildren(svg);
}

// Adds the three sections; model() gives the current m, and the returned function redraws them.
function exploreCharts(model) {
  const perf = h("div"), duel = h("div"), plane = h("div"), m0 = model(), first = argmax(m0.totals);
  let a = first, b = argmax(m0.totals.map((v, i) => i === first ? -Infinity : v)), i = 0, j = 1, names = "";
  const pick = (id, on) => h("select", { id, onchange: e => { on(+e.target.value); draw(); } }), fill = (el, items, v) => { el.replaceChildren(...items.map((c, k) => h("option", { value: k }, c))); el.value = v; };
  // Choosing what the other list already shows swaps the two.
  const pa = pick("duel-a", v => { if (v === b) b = a; a = v; }), pb = pick("duel-b", v => { if (v === a) a = b; b = v; }), pi = pick("plane-x", v => { if (v === j) j = i; i = v; }), pj = pick("plane-y", v => { if (v === i) i = j; j = v; });
  const legend = h("div", { class: "legend" }, m0.names.map((s, k) => h("span", {}, key(color(k), "line"), s)));
  pb.setAttribute("aria-label", TX.vs);
  fill(pa, m0.names, a); fill(pb, m0.names, b);
  const planeBox = section(TX.plane, TX.planeNote, h("div", { class: "controls" }, h("span", { class: "field" }, h("label", { for: "plane-x" }, TX.across), pi), h("span", { class: "field" }, h("label", { for: "plane-y" }, TX.up), pj)), plane);
  app.append(section(TX.perf, TX.perfNote(!!m0.onWeight), legend, perf));
  if (m0.names.length > 1) app.append(section(TX.duel, TX.duelNote, h("div", { class: "controls" }, pa, h("label", { for: "duel-a" }, TX.vs), pb), duel));
  app.append(planeBox);
  function draw() {
    const m = model(), now = m.criteria.join("\n");
    if (now !== names) { names = now; i = 0; j = 1; fill(pi, m.criteria, 0); fill(pj, m.criteria, 1); }
    pa.value = a; pb.value = b; pi.value = i; pj.value = j;
    perfChart(perf, m);
    if (m.names.length > 1) duelChart(duel, m, a, b);
    planeBox.hidden = m.criteria.length < 2;
    if (!planeBox.hidden) planeChart(plane, m, i, j);
  }
  draw(); onResize(perf, draw);
  return draw;
}
