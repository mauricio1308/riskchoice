const T = {
  en: {
    kind: "Decision tree", ev: "expected value", ce: R => `certainty equivalent, risk tolerance ${R}`,
    best: "Best first choice", value: "Value of the best policy", loss: "Chance of a loss", noLoss: "no outcome below zero", exp: "expected value",
    range: "Range of outcomes", worst: "from worst to best with the best policy", cost: "amounts are costs", gain: "amounts are gains",
    tree: "The tree", treeNote: "The best policy is in blue. Select a node to fold or unfold what follows it.",
    decision: "Decision", chance: "Chance", policyKey: "Best policy",
    what: "What if the probabilities change?", whatNote: "Pick an event and move a probability: the others rescale, and the tree and everything up to “Outcome by outcome” updates.",
    event: "Event", reset: "Reset", now: (a, v) => [a, ` is the best first choice, worth ${v}`], nowOnly: v => ["", `The tree is worth ${v}`],
    risk: "How risky is each option?", riskNote: "Chance of ending at or below each amount, choosing the best way after the first decision.",
    amount: "Amount", table: "View as table", option: "Option", mean: "Expected value", sd: "Standard deviation", pLoss: "Chance of a loss", min: "Worst", max: "Best", val: "Value",
    policy: "What to do", policyNote: "The choice at every decision the best policy can reach.", when: "When", start: "At the start", choose: "Choose", reach: "Chance of getting here",
    dist: "Outcome by outcome", distNote: "Every final amount of the best policy and its probability.", prob: "Probability",
    tor: "What matters most?", torNote: v => `Value of the best policy when each input goes from low to high, the rest at their base. The dashed line is the base value, ${v}. It uses the original probabilities.`,
    input: "Input", low: "Low", high: "High", vLow: "Value at low", vHigh: "Value at high", first: "First choice", changes: "changes to", same: "no change",
    proc: "How it is calculated", procNote: "Each node from the ends back to the start.", node: "Node", calc: "Calculation", whole: "The whole tree", total: "Whole tree", bestOf: { true: "largest of", false: "smallest of" },
  },
  es: {
    kind: "Árbol de decisión", ev: "valor esperado", ce: R => `equivalente cierto, tolerancia al riesgo ${R}`,
    best: "Mejor primera decisión", value: "Valor de la política óptima", loss: "Probabilidad de pérdida", noLoss: "ningún resultado bajo cero", exp: "valor esperado",
    range: "Rango de resultados", worst: "del peor al mejor con la política óptima", cost: "los montos son costos", gain: "los montos son ganancias",
    tree: "El árbol", treeNote: "La política óptima está en azul. Selecciona un nodo para plegar o desplegar lo que sigue.",
    decision: "Decisión", chance: "Azar", policyKey: "Política óptima",
    what: "¿Y si cambian las probabilidades?", whatNote: "Elige un evento y mueve una probabilidad: las demás se reajustan, y se actualizan el árbol y todo hasta “Resultado por resultado”.",
    event: "Evento", reset: "Restablecer", now: (a, v) => [a, ` es la mejor primera decisión y vale ${v}`], nowOnly: v => ["", `El árbol vale ${v}`],
    risk: "¿Qué tan riesgosa es cada opción?", riskNote: "Probabilidad de terminar en cada monto o por debajo, decidiendo de la mejor forma después de la primera decisión.",
    amount: "Monto", table: "Ver como tabla", option: "Opción", mean: "Valor esperado", sd: "Desviación estándar", pLoss: "Prob. de pérdida", min: "Peor", max: "Mejor", val: "Valor",
    policy: "Qué hacer", policyNote: "Qué elegir en cada decisión a la que puede llegar la política óptima.", when: "Cuándo", start: "Al inicio", choose: "Elegir", reach: "Prob. de llegar aquí",
    dist: "Resultado por resultado", distNote: "Cada monto final de la política óptima y su probabilidad.", prob: "Probabilidad",
    tor: "¿Qué importa más?", torNote: v => `Valor de la política óptima cuando cada dato va de su valor bajo al alto, con los demás en su valor base. La línea punteada es el valor base, ${v}. Usa las probabilidades originales.`,
    input: "Dato", low: "Bajo", high: "Alto", vLow: "Valor en bajo", vHigh: "Valor en alto", first: "Primera decisión", changes: "cambia a", same: "no cambia",
    proc: "Cómo se calcula", procNote: "Cada nodo, desde los finales hasta el inicio.", node: "Nodo", calc: "Cálculo", whole: "Todo el árbol", total: "Todo el árbol", bestOf: { true: "mayor de", false: "menor de" },
  },
}[LANG];

const N = D.nodes, up = D.maximize, R = D.risk_tolerance;
const prob = N.map(n => n.probability);
const big = Math.max(...N.map(n => Math.abs(n.total)));
const money = v => num(Math.abs(v) < 1e-9 ? 0 : v, big >= 1000 ? 0 : big >= 10 ? 1 : 2);
const short = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;

// ---- mirrored from Tree._solve and Tree.risk_profile ----
function solve(p) {
  const value = [], expected = [], choice = [];
  for (let k = N.length - 1; k >= 0; k--) {
    const n = N[k], c = n.children;
    if (n.kind === "end") value[k] = expected[k] = n.total;
    else if (n.kind === "decision") {
      choice[k] = c.reduce((b, i) => (up ? value[i] > value[b] : value[i] < value[b]) ? i : b, c[0]);
      value[k] = value[choice[k]]; expected[k] = expected[choice[k]];
    } else {
      expected[k] = c.reduce((s, i) => s + p[i] * expected[i], 0);
      if (R == null) value[k] = c.reduce((s, i) => s + p[i] * value[i], 0);
      else {
        const s = up ? 1 : -1, live = c.filter(i => p[i] > 0), top = Math.max(...live.map(i => -s * value[i] / R));
        value[k] = -s * R * (top + Math.log(live.reduce((t, i) => t + p[i] * Math.exp(-s * value[i] / R - top), 0)));
      }
    }
  }
  return { value, expected, choice };
}
function reached(sol, start) {
  const out = [], walk = (k, p) => {
    out.push([k, p]);
    if (N[k].kind === "decision") walk(sol.choice[k], p);
    else if (N[k].kind === "chance") N[k].children.forEach(c => prob[c] > 0 && walk(c, p * prob[c]));
  };
  walk(start, 1);
  return out;
}
function profile(sol, start) {
  const m = new Map();
  reached(sol, start).forEach(([k, p]) => { if (N[k].kind === "end") { const v = +N[k].total.toPrecision(12); m.set(v, (m.get(v) || 0) + p); } });
  const pts = [...m].sort((a, b) => a[0] - b[0]), mean = pts.reduce((s, [v, p]) => s + v * p, 0);
  return { pts, mean, sd: Math.sqrt(pts.reduce((s, [v, p]) => s + p * (v - mean) ** 2, 0)), loss: pts.reduce((s, [v, p]) => v < 0 ? s + p : s, 0) };
}
const path = k => { const out = []; for (; N[k].parent != null; k = N[k].parent) out.unshift([N[N[k].parent].name, N[k].label]); return out; };
const said = k => path(k).map(([n, l]) => `${n}: ${l}`).join(" · ");

const rootDecides = N[0].kind === "decision";
const starts = rootDecides ? N[0].children : [0];
const startName = k => rootDecides ? N[k].label : T.total;

document.title = D.title + " · riskchoice";
const tiles = h("div", { class: "tiles" }), treeBox = h("div", { class: "tree" }), lead = h("p", { class: "lead", "aria-live": "polite" });
const riskBox = h("div"), riskTable = h("div"), policyBox = h("div"), distBox = h("div"), procBox = h("div");
app.append(h("h1", {}, D.title), h("p", { class: "note" }, `${T.kind} · ${R == null ? T.ev : T.ce(money(R))} · ${up ? T.gain : T.cost}`), tiles);
app.append(section(T.tree, T.treeNote, h("div", { class: "legend" },
  h("span", {}, key("none", "square"), T.decision), h("span", {}, key("none", "ring"), T.chance), h("span", {}, key("var(--s0)", "line"), T.policyKey)), treeBox));

// ---- tree drawing ----
const shut = new Set();
function drawTree(sol) {
  const COL = 220, ROW = 46, best = new Set(reached(sol, 0).map(([k]) => k)), pos = {};
  let row = 0, deep = 0;
  const place = (k, d) => {
    deep = Math.max(deep, d);
    const c = shut.has(k) ? [] : N[k].children;
    const ys = c.map(i => place(i, d + 1));
    const y = ys.length ? (ys[0] + ys[ys.length - 1]) / 2 : 34 + ROW * row++;
    pos[k] = [20 + COL * d, y];
    return y;
  };
  place(0, 0);
  const W = 20 + COL * deep + 110, H = 34 + ROW * row;
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "group", "aria-label": T.tree });
  const edges = h("g"), marks = h("g");
  const drawn = Object.keys(pos).map(Number);
  // the best path goes last, on top
  drawn.sort((a, b) => best.has(a) - best.has(b)).forEach(k => {
    const [x, y] = pos[k], n = N[k];
    if (n.parent != null) {
      const [px, py] = pos[n.parent], on = best.has(k);
      edges.append(h("path", { class: "edge" + (on ? " best" : ""), d: `M${px} ${py}L${px + 28} ${y}H${x}` }));
      const under = [prob[k] == null ? null : pct(prob[k]), n.amount ? (n.amount > 0 ? "+" : "") + money(n.amount) : null].filter(Boolean).join("   ");
      marks.append(h("text", { x: px + 34, y: y - 6, class: on ? "strong" : "off" }, short(n.label, 22)), h("text", { x: px + 34, y: y + 15, class: on ? "" : "off" }, under));
    }
  });
  drawn.forEach(k => {
    const [x, y] = pos[k], n = N[k];
    if (n.kind === "end") {
      marks.append(h("path", { d: `M${x} ${y}L${x + 10} ${y - 6}V${y + 6}Z`, fill: "var(--ink-2)" }), h("text", { x: x + 16, y: y + 4, class: best.has(k) ? "strong" : "off" }, money(n.total)));
      return;
    }
    const flip = () => { shut.has(k) ? shut.delete(k) : shut.add(k); hideTip(); drawTree(solve(prob)); treeBox.querySelector(`[data-k="${k}"]`)?.focus(); };
    const cls = "shape" + (shut.has(k) ? " shut" : "");
    const g = h("g", { class: "node", "data-k": k, onclick: flip, onkeydown: e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); } } },
      h("rect", { x: x - 16, y: y - 16, width: 32, height: 32, fill: "transparent" }),
      n.kind === "decision" ? h("rect", { class: cls, x: x - 8, y: y - 8, width: 16, height: 16 }) : h("circle", { class: cls, cx: x, cy: y, r: 9 }));
    const rows = [[null, money(sol.value[k]), R == null ? T.ev : T.val]];
    if (n.kind === "decision") rows.push([null, N[sol.choice[k]].label, T.choose.toLowerCase()]);
    hover(g, n.name, rows);
    g.setAttribute("role", "button"); g.setAttribute("aria-expanded", String(!shut.has(k)));
    marks.append(g, h("text", { x: k ? x : x - 10, y: y - 14, "text-anchor": k ? "middle" : "start", class: "strong" }, money(sol.value[k])));
  });
  svg.append(edges, marks);
  treeBox.replaceChildren(svg);
}

// ---- probabilities ----
const events = N.map((_, k) => k).filter(k => N[k].kind === "chance" && N[k].children.length > 1);
if (events.length) {
  let ev = events[0], sync = [];
  const sliders = h("div", { style: "margin-top:16px;max-width:520px" });
  const pick = h("select", { id: "event", onchange: e => { ev = +e.target.value; build(); } }, events.map(k => h("option", { value: k }, N[k].name + (k ? ` (${said(k)})` : ""))));
  const refresh = (skip = -1) => sync.forEach(({ out, input, c }, i) => { out.textContent = pct(prob[c]); if (i !== skip) input.value = 100 * prob[c]; });
  const build = () => {
    const kids = N[ev].children;
    sync = kids.map((c, i) => {
      const out = h("span", { class: "num" }), id = "p" + i;
      const input = h("input", { type: "range", id, min: 0, max: 100, step: 0.1, oninput: e => {
        reweight(kids.map(j => prob[j]), kids.map(j => N[j].probability), i, e.target.value / 100).forEach((p, j) => { prob[kids[j]] = p; });
        refresh(i); update();
      } });
      return { out, input, c, row: h("div", { class: "slider" }, h("label", { for: id }, N[c].label), out, input) };
    });
    sliders.replaceChildren(...sync.map(s => s.row));
    refresh();
  };
  app.append(section(T.what, T.whatNote, h("div", { class: "controls" }, h("label", { for: "event" }, T.event), pick,
    h("button", { type: "button", onclick: () => { N.forEach((n, k) => { prob[k] = n.probability; }); refresh(); update(); } }, T.reset)), sliders, lead));
  build();
}
app.append(section(T.policy, T.policyNote, policyBox));
app.append(section(T.risk, T.riskNote, starts.length > 1 ? h("div", { class: "legend" }, starts.map((k, i) => h("span", {}, key(color(i), "line"), startName(k)))) : null, riskBox, riskTable));
app.append(section(T.dist, T.distNote, distBox));

function drawRisk(sol) {
  const ps = starts.map(k => profile(sol, k)), xs = [...new Set(ps.flatMap(p => p.pts.map(q => q[0])))].sort((a, b) => a - b);
  const pad = (xs[xs.length - 1] - xs[0]) * 0.05 || 1, wide = [xs[0] - pad, ...xs, xs[xs.length - 1] + pad];
  lineChart(riskBox, {
    xs: wide, step: true, yMin: 0, yMax: 1, xFmt: money, yFmt: v => pct(v), yTick: v => pct(v, 0), xLabel: T.amount, label: T.risk, tableLabel: T.table,
    tableAt: xs.map((_, i) => i + 1),
    series: ps.map((p, i) => ({ name: startName(starts[i]), color: color(i), ys: wide.map(x => p.pts.reduce((s, [v, q]) => v <= x ? s + q : s, 0)) })),
  });
  riskTable.replaceChildren(table([[T.option], ...(R == null ? [] : [[T.val, 1]]), [T.mean, 1], [T.sd, 1], ...(up ? [[T.pLoss, 1]] : []), [T.min, 1], [T.max, 1]],
    ps.map((p, i) => {
      const lo = p.pts[0][0], hi = p.pts[p.pts.length - 1][0];
      return [startName(starts[i]), ...(R == null ? [] : [money(sol.value[starts[i]])]), money(p.mean), money(p.sd), ...(up ? [pct(p.loss, 2)] : []), money(up ? lo : hi), money(up ? hi : lo)];
    })));
}
function drawProc(sol) {
  const rows = [];
  for (let k = N.length - 1; k >= 0; k--) {
    const n = N[k], c = n.children;
    if (n.kind === "end") continue;
    const calc = n.kind === "decision" ? `${T.bestOf[up]} ${c.map(i => `${N[i].label} ${money(sol.value[i])}`).join("; ")}`
      : R == null ? c.map(i => `${num(prob[i], 3)} × ${money(sol.value[i])}`).join(" + ")
        : `${up ? "−" : ""}${money(R)} × ln(${c.map(i => `${num(prob[i], 3)} × e^(${num((up ? -1 : 1) * sol.value[i] / R, 3)})`).join(" + ")})`;
    rows.push([k ? `${n.name} (${said(k)})` : n.name, calc, money(sol.value[k])]);
  }
  procBox.replaceChildren(table([[T.node], [T.calc], [T.val, 1]], rows));
}
function update() {
  const sol = solve(prob), whole = profile(sol, 0), lo = whole.pts[0][0], hi = whole.pts[whole.pts.length - 1][0];
  tiles.replaceChildren(...[
    rootDecides ? tile(T.best, N[sol.choice[0]].label) : null,
    tile(T.value, money(sol.value[0]), R == null ? T.ev : `${T.exp} ${money(sol.expected[0])}`),
    up ? tile(T.loss, pct(whole.loss, 2), whole.loss ? null : T.noLoss) : null,
    tile(T.range, `${money(up ? lo : hi)} ${LANG === "es" ? "a" : "to"} ${money(up ? hi : lo)}`, T.worst)].filter(Boolean));
  const [strong, rest] = rootDecides ? T.now(N[sol.choice[0]].label, money(sol.value[0])) : T.nowOnly(money(sol.value[0]));
  lead.replaceChildren(h("strong", {}, strong), rest);
  drawTree(sol); drawRisk(sol); drawProc(sol);
  policyBox.replaceChildren(table([[T.when], [T.decision], [T.choose], [T.val, 1], [T.reach, 1]],
    reached(sol, 0).filter(([k]) => N[k].kind === "decision").map(([k, p]) => [k ? said(k) : T.start, N[k].name, h("strong", {}, N[sol.choice[k]].label), money(sol.value[k]), pct(p)])));
  distBox.replaceChildren(table([[T.amount, 1], [T.prob, 1], [""]], whole.pts.map(([v, p]) => [money(v), pct(p, 2),
    h("div", { style: `height:12px;min-width:1px;width:${220 * p}px;border-radius:0 4px 4px 0;background:var(--s0);margin-top:4px` })])));
}

// ---- tornado ----
if (D.tornado.length) {
  const t = D.tornado, vals = t.flatMap(r => [r.value_low, r.value_high, r.value_base]), host = h("div");
  const plain = v => num(v, Math.abs(v) >= 1000 || Number.isInteger(v) ? 0 : 2);
  const draw = () => {
    const W = Math.max(280, host.clientWidth || 1000), L = W < 500 ? 10 : 210, top = 10, rowH = W < 500 ? 46 : 34, H = top + rowH * t.length + 30;
    const a = Math.min(...vals), b = Math.max(...vals), pad = (b - a) * 0.04 || 1, X = v => L + (v - a + pad) / (b - a + 2 * pad) * (W - L - 16);
    const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": T.tor });
    ticks(a - pad, b + pad, W < 500 ? 3 : 6).forEach(v => svg.append(h("line", { x1: X(v), x2: X(v), y1: top, y2: H - 26, stroke: "var(--grid)" }), h("text", { x: X(v), y: H - 8, "text-anchor": "middle" }, money(v))));
    t.forEach((r, i) => {
      const y = top + rowH * i + (W < 500 ? 24 : 9), base = X(r.value_base);
      svg.append(h("text", { x: W < 500 ? L : L - 12, y: W < 500 ? y - 6 : y + 12, "text-anchor": W < 500 ? "start" : "end", class: "strong" }, short(r.input, 28)));
      [["low", "var(--s1)"], ["high", "var(--s0)"]].forEach(([side, c]) => {
        const x = X(r["value_" + side]), w = Math.abs(x - base);
        if (w > 0.5) svg.append(hover(h("rect", { x: Math.min(x, base), y, width: w, height: 16, rx: 2, fill: c }), `${r.input} = ${plain(r[side])}`,
          [[c, money(r["value_" + side]), T.val], [null, r["choice_" + side], T.first.toLowerCase()]]));
      });
    });
    const x = X(t[0].value_base);
    svg.append(h("line", { x1: x, x2: x, y1: top, y2: H - 26, stroke: "var(--ink-2)", "stroke-width": 1.5, "stroke-dasharray": "6 4", "pointer-events": "none" }));
    host.replaceChildren(svg);
  };
  const says = (c, r) => c === r.choice_base ? T.same : `${T.changes} ${c}`;
  app.append(section(T.tor, T.torNote(money(t[0].value_base)), h("div", { class: "legend" }, h("span", {}, key("var(--s1)"), T.low), h("span", {}, key("var(--s0)"), T.high)), host,
    h("details", {}, h("summary", {}, T.table), table([[T.input], [T.low, 1], [T.high, 1], [T.vLow, 1], [T.vHigh, 1], [`${T.first}, ${T.low.toLowerCase()}`], [`${T.first}, ${T.high.toLowerCase()}`]],
      t.map(r => [r.input, plain(r.low), plain(r.high), money(r.value_low), money(r.value_high), says(r.choice_low, r), says(r.choice_high, r)])))));
  draw(); onResize(host, draw);
}
app.append(h("section", {}, h("h2", {}, T.proc), h("p", { class: "note" }, T.procNote), procBox));
update();
onResize(riskBox, () => drawRisk(solve(prob)));
