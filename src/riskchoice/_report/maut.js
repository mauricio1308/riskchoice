const T = {
  en: {
    sub: "Multi-attribute utility · additive function", best: "Best alternative", util: "Utility", second: "Second", gap: "Lead over the second", top: "Heaviest attribute", weight: "weight",
    move: "What if the weights change?", moveNote: "Move a weight: the others in its group rescale in proportion and the utilities update. Each color is what an attribute adds.", under: "Weights under", reset: "Reset", first: "is first with these weights",
    sens: "Sensitivity to one weight", sensNote: "Utility as the weight of one criterion goes from 0% to 100% of its group. It follows the controls above.", of: "Weight of", now: "now", table: "View as table", wins: "is the best from", to: "to",
    curve: "From values to utility", curveNote: "How each value becomes a utility from 0 to 1.", attr: "Attribute", alt: "Alternative", value: "Value",
    calc: "How it is calculated", calcNote: "Final weight × utility, added over the attributes.", final: "Final weight", total: "Total",
  },
  es: {
    sub: "Utilidad multiatributo · función aditiva", best: "Mejor alternativa", util: "Utilidad", second: "Segunda", gap: "Ventaja sobre la segunda", top: "Atributo de mayor peso", weight: "peso",
    move: "¿Y si cambian los pesos?", moveNote: "Mueve un peso: los demás de su grupo se reajustan en proporción y se actualizan las utilidades. Cada color es lo que aporta un atributo.", under: "Pesos bajo", reset: "Restablecer", first: "queda primera con estos pesos",
    sens: "Sensibilidad a un peso", sensNote: "Utilidad cuando el peso de un criterio va de 0% a 100% de su grupo. Sigue los controles de arriba.", of: "Peso de", now: "actual", table: "Ver como tabla", wins: "es la mejor de", to: "a",
    curve: "De valores a utilidad", curveNote: "Cómo cada valor se convierte en una utilidad de 0 a 1.", attr: "Atributo", alt: "Alternativa", value: "Valor",
    calc: "Cómo se calcula", calcNote: "Peso final × utilidad, sumado sobre los atributos.", final: "Peso final", total: "Total",
  },
}[LANG];
const A = D.alternatives, C = D.attributes, U = D.utilities, G = D.groups, start = G.map(g => [...g.weights]);
let W = start.map(w => [...w]);
const home = {}; G.forEach((g, i) => g.children.forEach((c, j) => { home[c] = [i, j]; }));
function finals(w) { return C.map(c => { let p = 1, n = c; while (n !== D.goal) { const [i, j] = home[n]; p *= w[i][j]; n = G[i].node; } return p; }); }
const score = w => { const f = finals(w); return U.map(r => r.reduce((s, u, i) => s + u * f[i], 0)); };
const order = s => s.map((_, i) => i).sort((a, b) => s[b] - s[a]);

document.title = D.title + " · riskchoice";
const tiles = h("div", { class: "tiles" }), lead = h("p", { class: "lead", "aria-live": "polite" }), sliders = h("div"), bars = h("div"), chart = h("div"), who = h("div"), calc = h("div"), curve = h("div");
const choose = (id, items, on) => h("select", { id, onchange: e => on(+e.target.value) }, items.map((c, i) => h("option", { value: i }, c)));
const open = G.map((g, i) => i).filter(i => G[i].children.length > 1), crit = open.flatMap(i => G[i].children);
let g = open[0] ?? 0, k = 0, a = 0;
const gPick = choose("group", open.map(i => G[i].node), v => { g = open[v]; build(); draw(); }), kPick = choose("crit", crit, v => { k = v; draw(); }), aPick = choose("attr", C, v => { a = v; drawCurve(); });
app.append(h("h1", {}, D.title), h("p", { class: "note" }, T.sub), tiles,
  section(T.move, T.moveNote, h("div", { class: "controls" }, open.length > 1 ? [h("label", { for: "group" }, T.under), gPick] : null, h("button", { type: "button", onclick: () => { W = start.map(w => [...w]); build(); draw(); } }, T.reset)),
    h("div", { class: "cols" }, sliders, h("div", {}, lead, bars)), h("div", { class: "legend" }, C.map((c, i) => h("span", {}, key(color(i)), c)))));
if (crit.length) app.append(section(T.sens, T.sensNote, h("div", { class: "controls" }, h("label", { for: "crit" }, T.of), kPick), h("div", { class: "legend" }, A.map((n, i) => h("span", {}, key(color(i), "line"), n))), chart, who));
const explore = exploreCharts(() => { const f = finals(W); return { names: A, criteria: C, weights: f, values: C.map((_, j) => U.map(r => r[j])), totals: score(W), total: T.total, fmt: v => num(v, 3), tick: v => num(v, 1) }; });
app.append(section(T.curve, T.curveNote, h("div", { class: "controls" }, h("label", { for: "attr" }, T.attr), aPick), curve), section(T.calc, T.calcNote, calc));

let marks = [];
function build() {
  marks = G[g].children.map((c, j) => {
    const out = h("span", { class: "num" }), input = h("input", { type: "range", id: "w" + j, min: 0, max: 100, step: 0.1, oninput: e => { W[g] = reweight(W[g], start[g], j, e.target.value / 100); draw(); } });
    return { out, input, el: h("div", { class: "slider" }, h("label", { for: "w" + j }, c), out, input) };
  });
  sliders.replaceChildren(...marks.map(m => m.el));
}
function draw() {
  const f = finals(W), s = score(W), o = order(s), heavy = argmax(f);
  tiles.replaceChildren(tile(T.best, A[o[0]], `${T.util}: ${num(s[o[0]], 3)}`), tile(T.second, A[o[1]], `${T.util}: ${num(s[o[1]], 3)}`), tile(T.gap, num(s[o[0]] - s[o[1]], 3)), tile(T.top, C[heavy], `${T.weight} ${pct(f[heavy])}`));
  marks.forEach((m, j) => { m.out.textContent = pct(W[g][j]); m.input.value = 100 * W[g][j]; });
  lead.replaceChildren(h("strong", {}, A[o[0]]), " " + T.first);
  bars.replaceChildren(...A.map((n, i) => h("div", { class: "bar" }, h("span", {}, n), h("span", { class: "num" }, num(s[i], 3)),
    h("div", { class: "track", style: "display:flex;gap:2px;height:18px" }, C.map((c, j) => f[j] * U[i][j] > 1e-4 ? hover(h("div", { style: `width:${100 * f[j] * U[i][j]}%;background:${color(j)};border-radius:3px` }), n, [[color(j), num(f[j] * U[i][j], 3), c], [null, pct(f[j]), T.weight], [null, num(U[i][j], 3), T.util.toLowerCase()]]) : null)))));
  if (crit.length) {
    const [i, j] = home[crit[k]], at = w => { const v = W.map(x => [...x]); v[i] = reweight(W[i], start[i], j, w); if (w === 1) v[i] = W[i].map((_, q) => +(q === j)); return score(v); };
    const e0 = at(0), e1 = at(1), xs = Array.from({ length: 101 }, (_, q) => q / 100), mix = w => A.map((_, q) => (1 - w) * e0[q] + w * e1[q]); // it is a straight line
    lineChart(chart, { xs, series: A.map((n, q) => ({ name: n, color: color(q), ys: xs.map(w => mix(w)[q]) })), yMin: 0, yMax: 1, label: T.sens, xLabel: `${T.of} ${crit[k]}`, xFmt: v => pct(v, 0), yFmt: v => num(v, 3), yTick: v => num(v, 1), now: W[i][j], nowLabel: `${T.now}: ${pct(W[i][j])}`, tableLabel: T.table, tableAt: xs.map((_, q) => q).filter(q => q % 10 === 0) });
    const cuts = [0, 1];
    A.forEach((_, p) => A.forEach((_, q) => { const d0 = e0[p] - e0[q], d1 = e1[p] - e1[q]; if (p < q && d0 * d1 < 0) cuts.push(d0 / (d0 - d1)); }));
    cuts.sort((p, q) => p - q);
    const ranges = [];
    for (let q = 1; q < cuts.length; q++) { const b = argmax(mix((cuts[q - 1] + cuts[q]) / 2)), last = ranges[ranges.length - 1]; if (last && last.b === b) last.to = cuts[q]; else if (cuts[q] > cuts[q - 1]) ranges.push({ b, from: cuts[q - 1], to: cuts[q] }); }
    who.replaceChildren(...ranges.map(r => h("p", { class: "lead" }, h("strong", {}, A[r.b]), ` ${T.wins} ${pct(r.from)} ${T.to} ${pct(r.to)}`)));
  }
  explore();
  calc.replaceChildren(table([[T.attr], [T.final, 1], ...A.map(n => [n, 1])], [...C.map((c, j) => [c, pct(f[j], 2), ...A.map((_, i) => `${num(f[j], 3)} × ${num(U[i][j], 3)} = ${num(f[j] * U[i][j], 3)}`)]), [T.total, pct(1, 2), ...s.map(x => h("strong", {}, num(x, 3)))]]));
}
function drawCurve() {
  const [x, u] = D.curves[a], span = x[x.length - 1] - x[0], d = span >= 100 ? 0 : span >= 10 ? 1 : 2;
  const xs = [...new Set([...x, ...D.values.map(r => r[a]), ...Array.from({ length: 61 }, (_, i) => x[0] + span * i / 60)])].sort((p, q) => p - q);
  const y = v => { let i = 1; while (i < x.length - 1 && v > x[i]) i++; return u[i - 1] + (u[i] - u[i - 1]) * (v - x[i - 1]) / (x[i] - x[i - 1]); };
  lineChart(curve, { xs, series: [{ name: T.util, color: "var(--s0)", ys: xs.map(y) }], yMin: 0, yMax: 1, label: T.curve, xLabel: C[a], xFmt: v => num(v, d), plain: true, yFmt: v => num(v, 3), yTick: v => num(v, 1), tableLabel: T.table, tableAt: x.map(v => xs.indexOf(v)) });
  curve.append(table([[T.alt], [T.value, 1], [T.util, 1]], A.map((n, i) => [n, num(D.values[i][a], Number.isInteger(D.values[i][a]) ? 0 : 2), num(U[i][a], 3)])));
}
build(); draw(); drawCurve(); onResize(chart, draw); onResize(curve, drawCurve);
