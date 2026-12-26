const T = {
  en: {
    sub: m => `Expected utility · amounts are ${m ? "gains" : "costs"}`, ev: "Best on average", now: "Best with this tolerance", ce: "Certainty equivalent", prem: "Price of the risk", premSub: "given up on average to avoid it",
    move: "How much risk can you take?", moveNote: "Risk tolerance: the higher it is, the closer to deciding by the average. As a guide, it is near the largest amount you would accept to win or lose half of it on a coin toss.", tol: "Risk tolerance", reset: "Reset", isBest: "is the best with this tolerance", worth: "worth",
    ask: "Find your tolerance with one question", askNote: "A coin toss pays the prize or nothing. Which sure amount would you take instead?", prize: "Prize", sure: "Sure amount", gives: "Your tolerance", use: "Use it", averse: "Enter an amount between 0 and half the prize: above that you would be seeking risk.",
    curve: "The best choice for each attitude", curveNote: "The sure amount worth as much as each alternative. Left: very cautious. Right: close to the average.", nowMark: "now", table: "View as table",
    dist: "The risk of each alternative", distNote: "Chance of ending at each amount or below.", amount: "Amount", alt: "Alternative", mean: "Mean", sd: "Standard deviation", worst: "Worst", best: "Best",
    dom: "Is there a choice for everyone?", domNote: "Dominance compares alternatives without knowing the exact attitude to risk.", d1: "is better for anyone", d2: "is better for anyone who avoids risk", none: "No alternative dominates another: the choice depends on the attitude to risk.", over: "than",
  },
  es: {
    sub: m => `Utilidad esperada · los montos son ${m ? "ganancias" : "costos"}`, ev: "Mejor en promedio", now: "Mejor con esta tolerancia", ce: "Equivalente cierto", prem: "Prima de riesgo", premSub: "lo que se cede en promedio por evitarlo",
    move: "¿Cuánto riesgo puedes asumir?", moveNote: "Tolerancia al riesgo: mientras más alta, más se parece a decidir por el promedio. Como guía, está cerca del mayor monto que aceptarías ganar, o perder la mitad, al lanzar una moneda.", tol: "Tolerancia al riesgo", reset: "Restablecer", isBest: "es la mejor con esta tolerancia", worth: "vale",
    ask: "Encuentra tu tolerancia con una pregunta", askNote: "Una moneda paga el premio o nada. ¿Qué monto seguro aceptarías a cambio?", prize: "Premio", sure: "Monto seguro", gives: "Tu tolerancia", use: "Usarla", averse: "Escribe un monto entre 0 y la mitad del premio: por encima estarías buscando riesgo.",
    curve: "La mejor opción según la actitud", curveNote: "El monto seguro que vale lo mismo que cada alternativa. Izquierda: muy cauteloso. Derecha: cerca del promedio.", nowMark: "actual", table: "Ver como tabla",
    dist: "El riesgo de cada alternativa", distNote: "Probabilidad de terminar en cada monto o por debajo.", amount: "Monto", alt: "Alternativa", mean: "Media", sd: "Desviación estándar", worst: "Peor", best: "Mejor",
    dom: "¿Hay una opción buena para todos?", domNote: "La dominancia compara alternativas sin conocer la actitud exacta al riesgo.", d1: "es mejor para cualquiera", d2: "es mejor para cualquiera que evite el riesgo", none: "Ninguna alternativa domina a otra: la decisión depende de la actitud al riesgo.", over: "que",
  },
}[LANG];
const A = D.alternatives, sign = D.maximize ? 1 : -1, sp = D.spread, dg = sp >= 1000 ? 0 : sp >= 10 ? 1 : 3, money = x => num(x, dg);
const prob = (a, i) => a.p ? a.p[i] : 1 / a.x.length;
function certain(a, R) { // certainty equivalent with exponential utility
  const v = a.x.map(x => -sign * x / R), m = v.reduce((p, q) => Math.max(p, q), -Infinity);
  return -sign * R * (m + Math.log(v.reduce((s, t, i) => s + prob(a, i) * Math.exp(t - m), 0)));
}
const sds = A.map(a => { const m = a.x.reduce((s, x, i) => s + prob(a, i) * x, 0); return Math.sqrt(a.x.reduce((s, x, i) => s + prob(a, i) * (x - m) ** 2, 0)); });
const best = v => argmax(v.map(x => sign * x)), means = A.map(a => a.mean);
const lo = Math.min(Math.log10(sp / 50), Math.log10(D.tolerance)), hi = Math.max(Math.log10(sp * 20), Math.log10(D.tolerance));
let R = D.tolerance;

document.title = D.title + " · riskchoice";
const tiles = h("div", { class: "tiles" }), out = h("span", { class: "num" }), lead = h("p", { class: "lead", "aria-live": "polite" }), chart = h("div"), rows = h("div");
const input = h("input", { type: "range", id: "tol", min: lo, max: hi, step: "any", oninput: e => { R = 10 ** e.target.value; draw(); } });
const prize = h("input", { type: "number", id: "prize", step: "any", style: "width:8em", value: +sp.toPrecision(2), oninput: ask }), sure = h("input", { type: "number", id: "sure", step: "any", style: "width:8em", value: +(sp * 0.4).toPrecision(2), oninput: ask }), answer = h("p", { class: "lead", "aria-live": "polite" });
app.append(h("h1", {}, D.title), h("p", { class: "note" }, T.sub(D.maximize)), tiles,
  section(T.move, T.moveNote, lead, h("div", { class: "slider", style: "max-width:520px" }, h("label", { for: "tol" }, T.tol), out, input), h("button", { type: "button", onclick: () => { R = D.tolerance; draw(); } }, T.reset), rows),
  section(T.ask, T.askNote, h("div", { class: "controls" }, h("span", { class: "field" }, h("label", { for: "prize" }, T.prize), prize), h("span", { class: "field" }, h("label", { for: "sure" }, T.sure), sure)), answer));
const legend = () => h("div", { class: "legend" }, A.map((a, i) => h("span", {}, key(color(i), "line"), a.name)));
app.append(section(T.curve, T.curveNote, legend(), chart));

function ask() {
  const w = +prize.value, c = +sure.value;
  if (!(w > 0 && c > 0 && c < w / 2)) { answer.replaceChildren(T.averse); return; }
  let a = Math.log(w * 1e-4), b = Math.log(w * 1e7);
  for (let i = 0; i < 100; i++) { const m = (a + b) / 2, r = Math.exp(m); -r * Math.log((1 + Math.exp(-w / r)) / 2) < c ? a = m : b = m; }
  const r = Math.exp(a);
  answer.replaceChildren(`${T.gives}: `, h("strong", { class: "num" }, money(r)), " ", h("button", { type: "button", onclick: () => { R = Math.min(10 ** hi, Math.max(10 ** lo, r)); draw(); } }, T.use));
}

const xs = Array.from({ length: 61 }, (_, i) => lo + (hi - lo) * i / 60), ys = A.map(a => xs.map(l => certain(a, 10 ** l)));
const steps = () => { const o = [], pick = chart.clientWidth < 500 ? [1] : [1, 2, 5]; for (let e = Math.floor(lo); e <= hi; e++) for (const m of pick) { const l = Math.log10(m) + e; if (l >= lo && l <= hi) o.push(l); } return o; };
function draw() {
  const ce = A.map(a => certain(a, R)), k = best(ce), e = best(means);
  tiles.replaceChildren(tile(T.ev, A[e].name, `${T.mean}: ${money(means[e])}`), tile(T.now, A[k].name), tile(T.ce, money(ce[k]), A[k].name), tile(T.prem, money(sign * (means[k] - ce[k])), T.premSub));
  out.textContent = money(R); input.value = Math.log10(R);
  lead.replaceChildren(h("strong", {}, A[k].name), ` ${T.isBest} · ${T.worth} ${money(ce[k])}`);
  rows.replaceChildren(table([[T.alt], [T.mean, 1], [T.sd, 1], [T.ce, 1], [T.prem, 1]], A.map((_, i) => i).sort((a, b) => sign * (ce[b] - ce[a])).map(i => [A[i].name, money(means[i]), money(sds[i]), money(ce[i]), money(sign * (means[i] - ce[i]))])));
  lineChart(chart, { xs, series: A.map((a, i) => ({ name: a.name, color: color(i), ys: ys[i] })), label: T.curve, xLabel: T.tol, xFmt: v => money(10 ** v), xTicks: steps(), yFmt: money, now: Math.log10(R), nowLabel: `${T.nowMark}: ${money(R)}`, tableLabel: T.table, tableAt: xs.map((_, i) => i).filter(i => i % 6 === 0) });
}

// ---- distributions ----
const few = A.every(a => a.x.length <= 50), a0 = Math.min(...A.map(a => a.x[0])), a1 = Math.max(...A.map(a => a.x[a.x.length - 1])), pad = (a1 - a0) * 0.04 || 1;
const gx = few ? [...new Set([a0 - pad, ...A.flatMap(a => a.x), a1 + pad])].sort((p, q) => p - q) : Array.from({ length: 201 }, (_, i) => a0 + (a1 - a0) * i / 200);
const cum = A.map(a => { let j = 0, s = 0; return gx.map(x => { while (j < a.x.length && a.x[j] <= x) s += prob(a, j++); return Math.min(1, s); }); });
const cdf = h("div"), drawCdf = () => lineChart(cdf, { xs: gx, series: A.map((a, i) => ({ name: a.name, color: color(i), ys: cum[i] })), step: few, yMin: 0, yMax: 1, label: T.dist, xLabel: T.amount, xFmt: money, plain: true, yFmt: v => pct(v), yTick: v => pct(v, 0), tableLabel: T.table, tableAt: gx.map((_, i) => i).filter(i => few || i % 20 === 0) });
app.append(section(T.dist, T.distNote, legend(), cdf, table([[T.alt], [T.worst, 1], [T.best, 1]], A.map(a => { const e = [a.x[0], a.x[a.x.length - 1]]; if (!D.maximize) e.reverse(); return [a.name, ...e.map(money)]; }))));
app.append(section(T.dom, T.domNote, D.dominated.length ? D.dominated.map(d => h("p", { class: "lead" }, h("strong", {}, d.better), ` ${d.order === 1 ? T.d1 : T.d2} ${T.over} `, h("strong", {}, d.worse))) : h("p", { class: "lead" }, T.none)));
draw(); drawCdf(); ask(); onResize(chart, draw); onResize(cdf, drawCdf);
