const T = {
  en: {
    sub: n => `Monte Carlo simulation · ${n} trials`, bestMean: m => m ? "Highest mean" : "Lowest mean", mean: "Mean", often: "Most often the best", oftenSub: p => `in ${p} of the trials`, median: "median",
    dist: "How likely is each result?", distNote: "Set a range to see how often the result falls inside it. Leave a box empty for no limit.", out: "Result", from: "From", to: "To", reset: "Reset",
    inside: "of the trials fall inside", below: "below", above: "above", value: "Value", freq: "Trials",
    cmp: "Which alternative is less risky?", cmpNote: "Chance of ending at each value or below.", sd: "Standard deviation", cv: "Coef. of variation", best: "Chance of being the best",
    min: "Min", max: "Max", stat: "Statistics", statNote: "The interval for the mean tells how precise the simulation is, not where one result may fall.", skew: "Skewness", kurt: "Kurtosis", ci: "95% interval for the mean",
    drive: "What drives the result?", driveNote: "Share of the variation due to each input, from rank correlations. Up: the result rises with the input. Down: it falls.", input: "Input", share: "Share", dir: "Direction", up: "Up", down: "Down",
    fit: "Which distribution does it look like?", fitNote: "Chi-square test, best first. A p-value under 0.05 rejects the distribution; with many trials even small differences are rejected.", family: "Distribution", p: "p-value", chi: "Chi-square", dof: "Degrees of freedom", rejected: "Rejected", kept: "Not rejected", verdict: "At 5%", table: "View as table",
  },
  es: {
    sub: n => `Simulación de Monte Carlo · ${n} simulaciones`, bestMean: m => m ? "Mayor media" : "Menor media", mean: "Media", often: "La mejor con más frecuencia", oftenSub: p => `en el ${p} de las simulaciones`, median: "mediana",
    dist: "¿Qué tan probable es cada resultado?", distNote: "Define un rango para ver con qué frecuencia cae ahí el resultado. Deja una casilla vacía para no poner límite.", out: "Resultado", from: "Desde", to: "Hasta", reset: "Restablecer",
    inside: "de las simulaciones caen dentro", below: "por debajo", above: "por encima", value: "Valor", freq: "Simulaciones",
    cmp: "¿Qué alternativa es menos riesgosa?", cmpNote: "Probabilidad de terminar en cada valor o por debajo.", sd: "Desviación estándar", cv: "Coef. de variación", best: "Prob. de ser la mejor",
    min: "Mín.", max: "Máx.", stat: "Estadísticas", statNote: "El intervalo de la media dice qué tan precisa es la simulación, no dónde puede caer un resultado.", skew: "Asimetría", kurt: "Curtosis", ci: "Intervalo del 95% para la media",
    drive: "¿Qué mueve el resultado?", driveNote: "Parte de la variación debida a cada variable, según correlaciones de rango. Sube: el resultado aumenta con la variable. Baja: disminuye.", input: "Variable", share: "Parte", dir: "Dirección", up: "Sube", down: "Baja",
    fit: "¿A qué distribución se parece?", fitNote: "Prueba chi-cuadrado, de mejor a peor. Un valor p menor que 0,05 rechaza la distribución; con muchas simulaciones se rechazan incluso diferencias pequeñas.", family: "Distribución", p: "Valor p", chi: "Chi-cuadrado", dof: "Grados de libertad", rejected: "Se rechaza", kept: "No se rechaza", verdict: "Al 5%", table: "Ver como tabla",
  },
}[LANG];
const O = D.outputs, spread = Math.max(...O.map(o => o.summary.max)) - Math.min(...O.map(o => o.summary.min));
const digits = spread >= 1000 ? 0 : spread >= 10 ? 1 : spread >= 0.1 ? 3 : 5, val = x => num(x, digits);
// Position in a sorted list: how many values are < x (or <= x).
function count(v, x, orEqual) {
  let a = 0, b = v.length;
  while (a < b) { const m = (a + b) >> 1; (orEqual ? v[m] <= x : v[m] < x) ? a = m + 1 : b = m; }
  return a;
}
const quantile = (v, q) => { const p = q * (v.length - 1), i = Math.floor(p); return i + 1 < v.length ? v[i] + (p - i) * (v[i + 1] - v[i]) : v[i]; };

document.title = D.title + " · riskchoice";
const order = O.map((_, i) => i).sort((a, b) => (O[b].summary.mean - O[a].summary.mean) * (D.maximize ? 1 : -1)), lead0 = order[0];
const often = O.map(o => D.best[o.name]), top0 = argmax(often);
app.append(h("h1", {}, D.title), h("p", { class: "note" }, T.sub(num(D.trials, 0))), h("div", { class: "tiles" }, O.length > 1 ? [
  tile(T.bestMean(D.maximize), O[lead0].name, `${T.mean}: ${val(O[lead0].summary.mean)}`),
  tile(T.often, O[top0].name, T.oftenSub(pct(often[top0]))),
] : [tile(T.mean, val(O[0].summary.mean), `${T.median}: ${val(O[0].summary.median)}`), tile(T.sd, val(O[0].summary.sd)), tile("P10 – P90", `${val(quantile(O[0].values, .1))} – ${val(quantile(O[0].values, .9))}`)]));

// ---- distribution and range ----
let cur = lead0, lo = null, hi = null;
if (D.threshold != null) D.maximize ? lo = D.threshold : hi = D.threshold;
const start = [lo, hi];
const pick = h("select", { id: "out", onchange: e => { cur = +e.target.value; draw(); } }, O.map((o, i) => h("option", { value: i }, o.name)));
pick.value = cur;
const box = (id, set) => h("input", { type: "number", id, step: "any", style: "width:9em", oninput: e => { set(e.target.value === "" ? null : +e.target.value); draw(); } });
const loBox = box("lo", v => lo = v), hiBox = box("hi", v => hi = v), fill = () => { loBox.value = lo ?? ""; hiBox.value = hi ?? ""; };
const say = h("p", { class: "lead", "aria-live": "polite" }), hist = h("div"), stats = h("div"), drivers = h("div"), driveSub = h("p", { class: "lead" });
app.append(section(T.dist, T.distNote, h("div", { class: "controls" },
  [O.length > 1 ? [h("label", { for: "out" }, T.out), pick] : null, [h("label", { for: "lo" }, T.from), loBox], [h("label", { for: "hi" }, T.to), hiBox]].filter(Boolean).map(p => h("span", { class: "field" }, p)),
  h("button", { type: "button", onclick: () => { [lo, hi] = start; fill(); draw(); } }, T.reset)), say, hist));

function histogram() {
  const o = O[cur], v = o.values, a = v[0], b = v[v.length - 1], n = b > a ? 40 : 1, w = (b - a) / n || 1;
  const x0 = b > a ? a : a - 0.5, bins = Array(n).fill(0);
  v.forEach(x => bins[Math.min(n - 1, Math.floor((x - x0) / w))]++);
  const W = Math.max(280, hist.clientWidth || 1000), H = 300, L = 8, Rr = 8, Tp = 24, B = 44, x1 = x0 + n * w, top = Math.max(...bins);
  const X = t => L + (t - x0) / (x1 - x0) * (W - L - Rr), Y = c => H - B - c / top * (H - Tp - B), clamp = t => Math.max(x0, Math.min(x1, t));
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}` }), l = clamp(lo ?? x0), r = clamp(hi ?? x1);
  svg.append(h("clipPath", { id: "in" }, h("rect", { x: X(l), y: 0, width: Math.max(0, X(r) - X(l)), height: H })));
  const bar = (c, i, extra) => h("rect", { x: X(x0 + i * w) + 1, width: Math.max(1, X(x0 + w) - X(x0) - 2), y: Y(c), height: H - B - Y(c), rx: 2, ...extra });
  svg.append(h("g", { fill: "var(--axis)" }, bins.map((c, i) => bar(c, i, {}))), h("g", { fill: "var(--s0)", "clip-path": "url(#in)" }, bins.map((c, i) => bar(c, i, {}))));
  svg.append(h("line", { x1: L, x2: W - Rr, y1: H - B, y2: H - B, stroke: "var(--axis)" }));
  const xt = ticks(x0, x1, W < 500 ? 3 : 6), fmt = tickFmt(xt);
  xt.forEach(t => svg.append(h("text", { x: X(t), y: H - B + 18, "text-anchor": X(t) > W - 30 ? "end" : X(t) < 30 ? "start" : "middle" }, fmt(t))));
  svg.append(h("text", { x: W / 2, y: H - 6, "text-anchor": "middle" }, `${T.value}: ${o.name}`));
  const m = X(o.summary.mean);
  svg.append(h("line", { x1: m, x2: m, y1: Tp - 6, y2: H - B, stroke: "var(--ink)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }), h("text", { x: m + 6, y: Tp - 8, class: "strong" }, `${T.mean}: ${val(o.summary.mean)}`));
  bins.forEach((c, i) => svg.append(hover(h("rect", { x: X(x0 + i * w), y: Tp, width: X(x0 + w) - X(x0), height: H - B - Tp, fill: "transparent" }), `${val(x0 + i * w)} – ${val(x0 + (i + 1) * w)}`, [[null, pct(c / v.length), T.freq.toLowerCase()]])));
  hist.replaceChildren(svg);
}

// ---- comparison ----
if (O.length > 1) {
  const chart = h("div"), a = Math.min(...O.map(o => o.summary.min)), b = Math.max(...O.map(o => o.summary.max)), xs = Array.from({ length: 201 }, (_, i) => a + (b - a) * i / 200);
  const ys = O.map(o => xs.map(x => count(o.values, x, true) / o.values.length));
  const line = () => lineChart(chart, { xs, series: O.map((o, i) => ({ name: o.name, color: color(i), ys: ys[i] })), yMin: 0, yMax: 1, label: T.cmp, xLabel: T.value, xFmt: val, plain: true, yFmt: v => pct(v), yTick: v => pct(v, 0), tableLabel: T.table, tableAt: xs.map((_, i) => i).filter(i => i % 20 === 0) });
  app.append(section(T.cmp, T.cmpNote, h("div", { class: "legend" }, O.map((o, i) => h("span", {}, key(color(i), "line"), o.name))), chart,
    table([[T.out], [T.mean, 1], [T.sd, 1], ["P10", 1], ["P50", 1], ["P90", 1], [T.best, 1]], order.map(i => { const o = O[i]; return [o.name, val(o.summary.mean), val(o.summary.sd), ...[.1, .5, .9].map(q => val(quantile(o.values, q))), pct(D.best[o.name])]; }))));
  line(); onResize(chart, line);
}
app.append(section(T.stat, T.statNote, table([[T.out], ["P50", 1], [T.cv, 1], [T.skew, 1], [T.kurt, 1], [T.min, 1], [T.max, 1], [T.ci, 1]], O.map(o => {
  const s = o.summary, f = (x, d) => x == null ? "–" : num(x, d);
  return [o.name, val(s.median), f(s.cv, 3), f(s.skewness, 2), f(s.kurtosis, 2), val(s.min), val(s.max), o.mean_interval.map(x => num(x, digits + 1)).join(" – ")];
}))));
app.append(section(T.drive, T.driveNote, driveSub, drivers));

// ---- goodness of fit ----
if (O.some(o => o.fit.length)) app.append(section(T.fit, T.fitNote, O.filter(o => o.fit.length).map(o => h("div", {}, O.length > 1 ? h("p", { class: "lead" }, h("strong", {}, o.name)) : null,
  table([[T.family], [T.chi, 1], [T.dof, 1], [T.p, 1], [T.verdict]], o.fit.map(f => [f.distribution, num(f.chi2, 1), num(f.dof, 0), num(f.p_value, 3), f.p_value < 0.05 ? T.rejected : T.kept]))))));

function draw() {
  const o = O[cur], v = o.values, n = v.length, b = lo == null ? 0 : count(v, lo, false), a = hi == null ? 0 : n - count(v, hi, true);
  say.replaceChildren(h("strong", { class: "num" }, pct(Math.max(0, n - a - b) / n, 2)), ` ${T.inside}`, lo != null ? ` · ${pct(b / n, 2)} ${T.below}` : "", hi != null ? ` · ${pct(a / n, 2)} ${T.above}` : "");
  histogram();
  driveSub.replaceChildren(h("strong", {}, o.name));
  const c = Object.entries(o.contribution), top = Math.max(...c.map(x => Math.abs(x[1]))) || 1;
  drivers.replaceChildren(...c.map(([k, s]) => h("div", { class: "bar" }, h("span", {}, k), h("span", { class: "num" }, Math.abs(s) < 5e-4 ? pct(0) : `${pct(Math.abs(s))} ${s > 0 ? "↑ " + T.up : "↓ " + T.down}`),
    h("div", { class: "track" }, h("div", { class: "fill", style: `width:${Math.abs(s) / top * 100}%;background:var(--s${s < 0 ? 1 : 0})` })))));
}
fill(); draw(); onResize(hist, draw);
