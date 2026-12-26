const T = {
  en: {
    best: "Highest score", first: "Chance it ranks first", cr: "Worst consistency ratio", people: "Participants",
    crOk: "within the usual 0.10 limit", crBad: "above the usual 0.10 limit",
    method: { distributive: "distributive synthesis", ideal: "ideal synthesis" },
    dyn: "What if the weights change?", dynNote: "Move a weight: its siblings rescale in proportion and the scores update.",
    under: "Weights under", reset: "Reset", isFirst: "ranks first with these weights",
    grad: "Sensitivity to one weight", gradNote: "Scores as one weight goes from 0% to 100%. It follows the sliders above.",
    weightOf: "Weight of", now: "now",
    ranks: "How certain is the ranking?",
    ranksNote: (n, f) => `Share of ${n} simulations in which each alternative takes each place. Judgments given as one number vary by up to ×/÷ ${f}; ranges use their own limits.`,
    place: k => ["1st", "2nd", "3rd"][k] || (k + 1) + "th", interval: "90% score interval", alt: "Alternative", table: "View as table",
    tip: "Which judgment would change the winner?", tipNote: "The smallest change to a single group judgment that puts another alternative first, everything else fixed.",
    noTip: "No single judgment can change the winner within the 1 to 9 scale.",
    under2: "Under", judgment: "Judgment", current: "Now", needed: "Changes at", change: "Change", newWinner: "New winner",
    inc: "Where is the inconsistency?", incNote: "For each set of comparisons, the judgment that clashes most with the others, and the value the others imply.",
    noInc: "There are no sets with three or more items, so inconsistency cannot arise.",
    who: "Who", group: "Group", implied: "Others imply", crNow: "CR", crAfter: "CR if changed",
    dis: "Where does the group disagree?", disNote: "Each dot is one participant. Further right means a stronger preference for the first item.",
    noDis: "Disagreement needs at least two participants.", equal: "equal", person: "Participant", own: "Each participant on their own", score: "Score",
    tree: "What matters most?", treeNote: "The hierarchy: the wider the box, the more it weighs in the decision. It follows the sliders below.", total: "Total",
    over: (a, b) => `${a} over ${b}`,
  },
  es: {
    best: "Mayor puntaje", first: "Probabilidad de quedar primera", cr: "Peor razón de consistencia", people: "Participantes",
    crOk: "dentro del límite usual de 0,10", crBad: "por encima del límite usual de 0,10",
    method: { distributive: "síntesis distributiva", ideal: "síntesis ideal" },
    dyn: "¿Y si cambian los pesos?", dynNote: "Mueve un peso: los demás se reajustan en proporción y los puntajes se actualizan.",
    under: "Pesos bajo", reset: "Restablecer", isFirst: "queda primera con estos pesos",
    grad: "Sensibilidad a un peso", gradNote: "Puntajes cuando un peso va de 0% a 100%. Sigue los controles de arriba.",
    weightOf: "Peso de", now: "actual",
    ranks: "¿Qué tan seguro es el ranking?",
    ranksNote: (n, f) => `Proporción de ${n} simulaciones en que cada alternativa ocupa cada puesto. Los juicios dados como un solo número varían hasta ×/÷ ${f}; los rangos usan sus propios límites.`,
    place: k => (k + 1) + ".º", interval: "Intervalo del 90% del puntaje", alt: "Alternativa", table: "Ver como tabla",
    tip: "¿Qué juicio cambiaría a la ganadora?", tipNote: "El menor cambio en un solo juicio grupal que pone a otra alternativa de primera, con todo lo demás fijo.",
    noTip: "Ningún juicio por sí solo cambia a la ganadora dentro de la escala de 1 a 9.",
    under2: "Bajo", judgment: "Juicio", current: "Ahora", needed: "Cambia en", change: "Cambio", newWinner: "Nueva ganadora",
    inc: "¿Dónde está la inconsistencia?", incNote: "En cada grupo de comparaciones, el juicio que más choca con los demás y el valor que los demás implican.",
    noInc: "No hay grupos de tres o más elementos, así que no puede haber inconsistencia.",
    who: "Quién", group: "Grupo", implied: "Los demás implican", crNow: "CR", crAfter: "CR si se cambia",
    dis: "¿Dónde discrepa el grupo?", disNote: "Cada punto es un participante. Más a la derecha, mayor preferencia por el primer elemento.",
    noDis: "Para ver discrepancias se necesitan al menos dos participantes.", equal: "igual", person: "Participante", own: "Cada participante por separado", score: "Puntaje",
    tree: "¿Qué pesa más?", treeNote: "La jerarquía: mientras más ancha la caja, más pesa en la decisión. Sigue los controles de abajo.", total: "Total",
    over: (a, b) => `${a} sobre ${b}`,
  },
}[LANG];

// ---- model, mirrored from Model._synthesize ----
const local = structuredClone(D.local);
function score(L, n) {
  const p = L[n], c = D.children[n];
  if (!c.length) { const m = D.synthesis === "ideal" ? Math.max(...p) : 1; return p.map(x => x / m); }
  const parts = c.map(k => score(L, k));
  return D.alternatives.map((_, a) => parts.reduce((s, q, k) => s + p[k] * q[a], 0));
}
function synth(L) {
  const s = score(L, D.goal), t = s.reduce((a, b) => a + b, 0);
  return s.map(x => x / t);
}
document.title = D.goal + " · riskchoice";
const win = argmax(D.scores), worst = D.inconsistencies.length ? D.inconsistencies[0].cr : 0;
app.append(h("h1", {}, D.goal), h("p", { class: "note" }, `AHP · ${T.method[D.synthesis]}`),
  h("div", { class: "tiles" },
    tile(T.best, D.alternatives[win], pct(D.scores[win])),
    tile(T.first, pct(D.rank_probability[win][0], 0), D.alternatives[win]),
    tile(T.cr, num(worst), (worst > 0.1 ? "⚠ " + T.crBad : "✓ " + T.crOk)),
    tile(T.people, String(D.participants.length), D.participants.join(", "))));

// ---- dynamic sensitivity ----
const parents = Object.keys(D.children).filter(n => D.children[n].length > 1);
let parent = parents[0], focus = 0;
if (parents.length) {
  const sliders = h("div"), bars = h("div"), lead = h("p", { "aria-live": "polite", style: "margin-bottom:12px" });
  const pick = h("select", { id: "parent", onchange: e => { parent = e.target.value; focus = 0; build(); } }, parents.map(p => h("option", { value: p }, p)));
  const pickW = h("select", { id: "crit", onchange: e => { focus = +e.target.value; draw(); } });
  const chart = h("div");
  const sync = [], tree = h("div");
  let explore = null;
  const setWeight = (k, v) => { local[parent] = reweight(local[parent], D.local[parent], k, v); focus = k; };
  // Scores of the alternatives on each criterion under the chosen node, scaled so the results add up to 1.
  const view = () => {
    const v = D.children[parent].map(c => score(local, c)), raw = score(local, parent), t = raw.reduce((a, b) => a + b, 0);
    return { names: D.alternatives, criteria: D.children[parent], weights: local[parent], values: v.map(q => q.map(x => x / t)), totals: raw.map(x => x / t), total: parent === D.goal ? T.total : parent, onWeight: (k, w) => { setWeight(k, w); draw(); } };
  };
  function branch(n, w, share) { // share: weight within its group
    const c = D.children[n];
    return h("div", { class: "branch", style: `flex:${Math.max(100 * share, 0.01)} 1 0` }, hover(h("div", { class: "box", style: `--tint:${Math.round(8 + 40 * w)}%` }, h("span", {}, n), h("span", { class: "num" }, pct(w))), n, [[null, pct(w), TX.weight.toLowerCase()]]),
      c.length ? h("div", { class: "level" }, c.map((k, i) => branch(k, w * local[n][i], local[n][i]))) : null);
  }
  const barEls = D.alternatives.map((a, i) => {
    const v = h("span", { class: "num" }), f = h("div", { class: "fill", style: `background:${color(i)}` });
    bars.append(h("div", { class: "bar" }, h("span", {}, a), v, h("div", { class: "track" }, f)));
    return { v, f };
  });
  function build() {
    sliders.replaceChildren(); sync.length = 0;
    D.children[parent].forEach((c, k) => {
      const out = h("span", { class: "num" }), id = "w" + k;
      const input = h("input", { type: "range", id, min: 0, max: 100, step: 0.1, oninput: e => {
        setWeight(k, e.target.value / 100); draw(k);
      } });
      sync.push({ out, input });
      sliders.append(h("div", { class: "slider" }, h("label", { for: id }, c), out, input));
    });
    pickW.replaceChildren(...D.children[parent].map((c, k) => h("option", { value: k }, c)));
    draw();
  }
  function draw(active = -1) {
    const w = local[parent], s = synth(local), top = Math.max(...s);
    sync.forEach(({ out, input }, k) => { out.textContent = pct(w[k]); if (k !== active) input.value = 100 * w[k]; });
    barEls.forEach(({ v, f }, i) => { v.textContent = pct(s[i]); f.style.width = 100 * s[i] / Math.max(top, 0.5) + "%"; });
    lead.replaceChildren(h("strong", {}, D.alternatives[argmax(s)]), " " + T.isFirst);
    pickW.value = focus;
    tree.replaceChildren(h("div", { class: "level" }, D.children[D.goal].map((c, k) => branch(c, local[D.goal][k], local[D.goal][k]))));
    gradient(w);
    if (explore) explore();
  }
  function gradient(w) {
    const xs = Array.from({ length: 101 }, (_, i) => i / 100), name = D.children[parent][focus];
    const ys = xs.map(t => synth({ ...local, [parent]: reweight(w, D.local[parent], focus, t) }));
    lineChart(chart, {
      xs, series: D.alternatives.map((n, a) => ({ name: n, color: color(a), ys: ys.map(y => y[a]) })),
      label: `${T.grad}: ${name}`, xLabel: `${T.weightOf} ${name}`, xFmt: t => pct(t, 0), yFmt: v => pct(v), yTick: v => pct(v, 0),
      yMin: 0, now: w[focus], nowLabel: `${T.now}: ${pct(w[focus])}`, tableLabel: T.table, tableAt: [0, 20, 40, 60, 80, 100],
    });
  }
  app.append(section(T.tree, T.treeNote, tree));
  app.append(section(T.dyn, T.dynNote,
    h("div", { class: "controls" }, h("label", { for: "parent" }, T.under), pick, h("button", { type: "button", onclick: () => { Object.assign(local, structuredClone(D.local)); draw(); } }, T.reset)),
    h("div", { class: "cols" }, sliders, h("div", {}, lead, bars))));
  app.append(section(T.grad, T.gradNote,
    h("div", { class: "controls" }, h("label", { for: "crit" }, T.weightOf), pickW),
    h("div", { class: "legend" }, D.alternatives.map((a, i) => h("span", {}, key(color(i), "line"), a))), chart));
  build();
  explore = exploreCharts(view);
  onResize(chart, () => draw());
}

// ---- rank certainty ----
const order = D.alternatives.map((_, i) => i).sort((a, b) => D.scores[b] - D.scores[a]), nA = order.length;
app.append(section(T.ranks, T.ranksNote(num(D.samples, 0), num(D.factor, 1)),
  h("div", { class: "legend" }, order.map((_, k) => h("span", {}, key(rampAt(k, nA)), T.place(k)))),
  order.map(a => h("div", { class: "stackrow" }, h("div", {}, D.alternatives[a]), h("div", { class: "stack" },
    D.rank_probability[a].map((p, k) => p > 0 ? hover(h("div", { style: `flex:${p} 0 0;background:${rampAt(k, nA)}` }), D.alternatives[a], [[rampAt(k, nA), pct(p), T.place(k)]]) : null)))),
  h("details", {}, h("summary", {}, T.table), table([[T.alt], [T.score, 1], [T.interval, 1], ...order.map((_, k) => [T.place(k), 1])],
    order.map(a => [D.alternatives[a], pct(D.scores[a]), D.interval[a].map(v => pct(v)).join(" – "), ...D.rank_probability[a].map(p => pct(p))])))));

// ---- tipping points ----
app.append(section(T.tip, D.tipping.length ? T.tipNote : T.noTip, D.tipping.length ? table(
  [[T.judgment], [T.under2], [T.current, 1], [T.needed, 1], [T.change, 1], [T.newWinner]],
  D.tipping.map(t => [T.over(...t.pair), t.node, ratio(t.current, 2), ratio(t.tipping, 2), (t.tipping > t.current ? "× " : "÷ ") + num(t.factor), t.new_winner])) : null));

// ---- disagreement ----
const dis = section(T.dis, D.disagreements.length ? T.disNote : T.noDis);
if (D.disagreements.length) {
  const few = D.participants.length <= 3, pc = p => few ? color(D.participants.indexOf(p)) : "var(--other)";
  dis.append(h("div", { class: "legend" }, few ? D.participants.map(p => h("span", {}, key(pc(p), "dot"), p)) : h("span", {}, key("var(--other)", "dot"), T.person), h("span", {}, key("var(--ink)", "diamond"), T.group)));
  const X = v => 50 + 48 * Math.log(v) / Math.log(9);
  D.disagreements.forEach(d => {
    const svg = h("svg", { style: "height:36px;margin:0 0 6px;overflow:visible" });
    svg.append(h("line", { x1: "2%", x2: "98%", y1: 14, y2: 14, stroke: "var(--grid)" }));
    [[1 / 9, "1/9"], [1 / 3, "1/3"], [1, T.equal], [3, "3"], [9, "9"]].forEach(([v, l]) => svg.append(h("line", { x1: X(v) + "%", x2: X(v) + "%", y1: 9, y2: 19, stroke: "var(--axis)" }), h("text", { x: X(v) + "%", y: 34, "text-anchor": v < 0.2 ? "start" : v > 8 ? "end" : "middle" }, l)));
    // Participants with the same judgment share one spot: fan them out vertically.
    const seen = {};
    Object.entries(d.values).forEach(([p, v]) => {
      const k = v.toFixed(4), n = seen[k] = (seen[k] || 0) + 1, y = 14 + (n > 1 ? (n % 2 ? 1 : -1) * 10 * Math.floor(n / 2) : 0);
      svg.append(hover(h("circle", { cx: X(v) + "%", cy: y, r: 6, fill: pc(p), stroke: "var(--surface)", "stroke-width": 2 }), T.over(...d.pair), [[pc(p), ratio(v), p]]));
    });
    const g = h("svg", { x: X(d.group) + "%", y: 14, width: 1, height: 1, style: "overflow:visible;margin:0;width:1px;height:1px" }, h("path", { d: "M0-6L6 0L0 6L-6 0Z", fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 1.5 }));
    svg.append(hover(g, T.over(...d.pair), [["var(--ink)", ratio(d.group), T.group]]));
    dis.append(h("div", { style: "margin-top:12px" }, h("div", {}, T.over(...d.pair), h("span", { class: "note" }, ` · ${d.node}`)), svg));
  });
  dis.append(h("details", {}, h("summary", {}, T.table), table([[T.judgment], [T.under2], ...D.participants.map(p => [p, 1]), [T.group, 1]],
    D.disagreements.map(d => [T.over(...d.pair), d.node, ...D.participants.map(p => p in d.values ? ratio(d.values[p]) : "–"), ratio(d.group)]))));
}
if (D.people.length > 1) dis.append(h("h2", { style: "margin-top:24px" }, T.own), table([[T.person], ...order.map((_, k) => [T.place(k)])], D.people.map(p => [p.name, ...p.ranking.map(([a, s]) => `${a} (${pct(s)})`)])));
app.append(dis);

// ---- inconsistency ----
app.append(section(T.inc, D.inconsistencies.length ? T.incNote : T.noInc, D.inconsistencies.length ? table(
  [[T.who], [T.under2], [T.crNow, 1], [T.judgment], [T.current, 1], [T.implied, 1], [T.crAfter, 1]],
  D.inconsistencies.map(r => [r.participant ?? T.group, r.node, (r.cr > 0.1 ? "⚠ " : "") + num(r.cr), T.over(...r.pair), ratio(r.current), ratio(r.implied), num(r.cr_after)])) : null));
