const T = {
  en: {
    sub: "Index = weight × standardized benefits − (1 − weight) × standardized risks", best: "Best alternative", index: "Index", weight: s => `Weight of ${s}`,
    move: "What if the weights change?", moveNote: "Move the weight: the index and ranking update.", isFirst: "ranks first with this weight", reset: "Reset",
    sens: "Sensitivity to the weight", sensNote: "Index of each alternative over every possible weight.", now: "now", table: "View as table",
    who: "When does each alternative win?", whoNote: "Ranges of the weight in which each alternative has the highest index.", alt: "Alternative", from: "From", to: "To",
    calc: "How it is calculated", calcNote: "Each score is divided by the largest on its side.", raw: "score", std: "standardized", always: "for any weight",
  },
  es: {
    sub: "Índice = peso × beneficios estandarizados − (1 − peso) × riesgos estandarizados", best: "Mejor alternativa", index: "Índice", weight: s => `Peso de ${s}`,
    move: "¿Y si cambian los pesos?", moveNote: "Mueve el peso: el índice y el ranking se actualizan.", isFirst: "queda primera con este peso", reset: "Restablecer",
    sens: "Sensibilidad al peso", sensNote: "Índice de cada alternativa para todos los pesos posibles.", now: "actual", table: "Ver como tabla",
    who: "¿Cuándo gana cada alternativa?", whoNote: "Rangos del peso en que cada alternativa tiene el mayor índice.", alt: "Alternativa", from: "Desde", to: "Hasta",
    calc: "Cómo se calcula", calcNote: "Cada puntaje se divide por el mayor de su lado.", raw: "puntaje", std: "estandarizado", always: "con cualquier peso",
  },
}[LANG];
const A = D.alternatives, [LB, LR] = D.labels;
const std = v => { const m = Math.max(...v); return v.map(x => x / m); };
const B = std(D.benefits), K = std(D.risks), index = w => A.map((_, i) => w * B[i] - (1 - w) * K[i]);
let w = D.weight;

document.title = D.title + " · riskchoice";
const base = index(w), top0 = argmax(base), range = D.winners.find(r => r.best === A[top0] && r.from <= w && w <= r.to);
const swap = s => s.replace(/benefits|beneficios/, LB.toLowerCase()).replace(/risks|riesgos/, LR.toLowerCase());
app.append(h("h1", {}, D.title), h("p", { class: "note" }, swap(T.sub)), h("div", { class: "tiles" },
  tile(T.best, A[top0], range ? (range.from === 0 && range.to === 1 ? T.always : `${T.weight(LB.toLowerCase())}: ${pct(range.from)} – ${pct(range.to)}`) : null),
  tile(T.index, num(base[top0], 3)), tile(T.weight(LB.toLowerCase()), pct(w, 0)), tile(T.weight(LR.toLowerCase()), pct(1 - w, 0))));

const out = h("span", { class: "num" }), lead = h("p", { class: "lead", "aria-live": "polite" }), chart = h("div"), calc = h("div");
const input = h("input", { type: "range", id: "w", min: 0, max: 100, step: 0.1, oninput: e => { w = e.target.value / 100; draw(); } });
// Bars share one scale, from -1 to 1, so they can go below zero.
const bars = A.map((a, i) => {
  const v = h("span", { class: "num" }), f = h("div", { style: `position:absolute;height:100%;background:${color(i)}` });
  return { v, f, row: h("div", { class: "bar" }, h("span", {}, a), v, h("div", { class: "track", style: "position:relative;border-left:0" }, f, h("div", { style: "position:absolute;left:50%;width:1px;height:100%;background:var(--axis)" }))) };
});
app.append(section(T.move, T.moveNote, h("div", { class: "cols" },
  h("div", {}, h("div", { class: "slider" }, h("label", { for: "w" }, T.weight(LB.toLowerCase())), out, input), h("button", { type: "button", onclick: () => { w = D.weight; draw(); } }, T.reset)),
  h("div", {}, lead, bars.map(b => b.row)))));
app.append(section(T.sens, T.sensNote, h("div", { class: "legend" }, A.map((a, i) => h("span", {}, key(color(i), "line"), a))), chart));
app.append(section(T.who, T.whoNote, table([[T.alt], [T.from, 1], [T.to, 1]], D.winners.map(r => [r.best, pct(r.from), pct(r.to)]))));
app.append(section(T.calc, T.calcNote, calc));

const xs = Array.from({ length: 101 }, (_, i) => i / 100), ys = xs.map(index);
function draw() {
  const s = index(w);
  out.textContent = pct(w); input.value = 100 * w;
  bars.forEach(({ v, f }, i) => {
    v.textContent = num(s[i], 3);
    f.style.left = 50 + Math.min(0, 50 * s[i]) + "%"; f.style.width = Math.abs(50 * s[i]) + "%";
    f.style.borderRadius = s[i] < 0 ? "4px 0 0 4px" : "0 4px 4px 0";
  });
  lead.replaceChildren(h("strong", {}, A[argmax(s)]), " " + T.isFirst);
  lineChart(chart, { xs, series: A.map((n, a) => ({ name: n, color: color(a), ys: ys.map(y => y[a]) })), label: T.sens, xLabel: T.weight(LB.toLowerCase()),
    xFmt: v => pct(v, 0), yFmt: v => num(v, 3), yTick: v => num(v, 1), now: w, nowLabel: `${T.now}: ${pct(w)}`, tableLabel: T.table, tableAt: [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] });
  calc.replaceChildren(table([[T.alt], [`${LB}, ${T.raw}`, 1], [`${LB}, ${T.std}`, 1], [`${LR}, ${T.raw}`, 1], [`${LR}, ${T.std}`, 1], [T.index]],
    A.map((a, i) => [a, num(D.benefits[i], 3), num(B[i], 3), num(D.risks[i], 3), num(K[i], 3), `${num(w, 3)} × ${num(B[i], 3)} − ${num(1 - w, 3)} × ${num(K[i], 3)} = ${num(s[i], 3)}`])));
}
draw(); onResize(chart, draw);
