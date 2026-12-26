const T = {
  en: {
    sub: n => `Bayesian network · ${n} variables`, now: "With what is known", before: "Knowing nothing", known: "Known", none: "nothing yet", pe: "Probability of what is known",
    net: "The network", netNote: "Select a state to mark it as known: every other probability updates. Select it again to undo. The thin mark is the probability knowing nothing.", clear: "Clear", start: "Back to the start", chance: "Probability", mark: "Knowing nothing", fact: "Known",
    impossible: "That cannot happen together with what is already known.",
    sens: "What would be most useful to find out?", sensNote: "How far the probability could move when each variable becomes known. The dashed line is its value now.", of: "Probability of", is: "being",
    v: "Variable", low: "Lowest", high: "Highest", if: "If", table: "View as table", all: "Every probability", allNote: "Knowing nothing, and with what is known now.", state: "State",
  },
  es: {
    sub: n => `Red bayesiana · ${n} variables`, now: "Con lo que se sabe", before: "Sin saber nada", known: "Se sabe", none: "nada todavía", pe: "Probabilidad de lo que se sabe",
    net: "La red", netNote: "Selecciona un estado para marcarlo como conocido: las demás probabilidades se actualizan. Selecciónalo otra vez para deshacer. La marca delgada es la probabilidad sin saber nada.", clear: "Limpiar", start: "Volver al inicio", chance: "Probabilidad", mark: "Sin saber nada", fact: "Conocido",
    impossible: "Eso no puede ocurrir junto con lo que ya se sabe.",
    sens: "¿Qué convendría averiguar?", sensNote: "Hasta dónde podría moverse la probabilidad al conocer cada variable. La línea punteada es su valor actual.", of: "Probabilidad de que", is: "sea",
    v: "Variable", low: "Mínimo", high: "Máximo", if: "Si es", table: "Ver como tabla", all: "Todas las probabilidades", allNote: "Sin saber nada y con lo que se sabe ahora.", state: "Estado",
  },
}[LANG];
const V = D.variables, at = Object.fromEntries(V.map((v, i) => [v.name, i])), size = V.map(v => v.states.length), parents = V.map(v => v.parents.map(p => at[p]));

// ---- exact inference by variable elimination; a factor is {n: variables, v: values} ----
function product(fs, keep, out) { // multiply factors and add over the variables in `out`
  const names = [...keep, ...out], dims = names.map(n => size[n]), rows = keep.reduce((a, n) => a * size[n], 1), inner = out.reduce((a, n) => a * size[n], 1);
  const step = fs.map(f => { const s = Array(names.length).fill(0); let k = 1; for (let i = f.n.length - 1; i >= 0; i--) { s[names.indexOf(f.n[i])] = k; k *= size[f.n[i]]; } return s; });
  const at = fs.map(() => 0), pos = names.map(() => 0), res = new Array(rows).fill(0);
  for (let i = 0; i < rows * inner; i++) {
    let p = 1;
    for (let f = 0; f < fs.length; f++) p *= fs[f].v[at[f]];
    res[Math.floor(i / inner)] += p;
    for (let d = names.length - 1; d >= 0; d--) {
      pos[d]++;
      for (let f = 0; f < fs.length; f++) at[f] += step[f][d];
      if (pos[d] < dims[d]) break;
      for (let f = 0; f < fs.length; f++) at[f] -= step[f][d] * dims[d];
      pos[d] = 0;
    }
  }
  return { n: keep, v: res };
}
function joint(target, ev) { // P(target, evidence); target null gives P(evidence)
  const need = new Set(), stack = [...Object.keys(ev).map(Number), ...(target == null ? [] : [target])];
  while (stack.length) { const k = stack.pop(); if (!need.has(k)) { need.add(k); stack.push(...parents[k]); } }
  let fs = [...need].map(k => {
    const n = [...parents[k], k], seen = n.filter(x => x in ev);
    if (!seen.length) return { n, v: V[k].table };
    const keep = n.filter(x => !(x in ev)), pick = seen.map(x => ({ n: [x], v: V[x].states.map((_, i) => +(i === ev[x])) }));
    return product([{ n, v: V[k].table }, ...pick], keep, seen);
  });
  const left = new Set([...need].filter(k => k !== target && !(k in ev)));
  while (left.size) {
    let best = null, cost = Infinity, near = null;
    for (const k of left) { const s = new Set(fs.filter(f => f.n.includes(k)).flatMap(f => f.n)), c = [...s].reduce((a, n) => a * size[n], 1); if (c < cost) { best = k; cost = c; near = s; } }
    left.delete(best); near.delete(best);
    const use = fs.filter(f => f.n.includes(best));
    fs = fs.filter(f => !f.n.includes(best));
    fs.push(product(use, [...near], [best]));
  }
  return product(fs, target == null ? [] : [target], []).v;
}
function posterior(k, ev) {
  if (k in ev) return V[k].states.map((_, i) => +(i === ev[k]));
  const p = joint(k, ev), t = p.reduce((a, b) => a + b, 0);
  return p.map(x => x / t);
}

const initial = Object.fromEntries(Object.entries(D.evidence).map(([n, s]) => [at[n], V[at[n]].states.indexOf(s)]));
let ev = { ...initial }, tv = at[D.target], ts = V[tv].states.indexOf(D.state);
const prior = V.map((_, k) => posterior(k, {}));

// ---- layout: each variable sits below its parents ----
const CW = 204, RH = 20, HH = 28, GX = 28, GY = 52, heightOf = k => HH + size[k] * RH + 8;
const depth = V.map(() => 0);
V.forEach((_, k) => { depth[k] = Math.max(0, ...parents[k].map(p => depth[p] + 1)); }); // parents always come first
// Move a root down next to its children, so arrows stay short.
const kids = V.map((_, k) => V.map((_, c) => c).filter(c => parents[c].includes(k)));
V.forEach((_, k) => { if (!parents[k].length && kids[k].length) depth[k] = Math.min(...kids[k].map(c => depth[c])) - 1; });
// Arrows that skip a level get a narrow place in between, so they go around the cards.
const spots = V.map((_, k) => ({ d: depth[k], w: CW + GX, up: [], down: [] })), routes = [];
V.forEach((_, k) => parents[k].forEach(p => {
  const path = [p];
  for (let d = depth[p] + 1; d < depth[k]; d++) { spots.push({ d, w: 30, up: [], down: [] }); path.push(spots.length - 1); }
  path.push(k); routes.push(path);
  for (let i = 1; i < path.length; i++) { spots[path[i]].up.push(path[i - 1]); spots[path[i - 1]].down.push(path[i]); }
}));
const layers = Array.from({ length: Math.max(...depth) + 1 }, (_, d) => spots.map((_, i) => i).filter(i => spots[i].d === d));
const mid = spots.map(() => 0);
const place = l => { let c = -l.reduce((a, i) => a + spots[i].w, 0) / 2; l.forEach(i => { mid[i] = c + spots[i].w / 2; c += spots[i].w; }); };
layers.forEach(place);
for (let r = 0; r < 24; r++) for (const l of r % 2 ? layers : [...layers].reverse()) {
  const want = Object.fromEntries(l.map(i => { const n = r % 2 ? spots[i].up : spots[i].down; return [i, n.length ? n.reduce((a, x) => a + mid[x], 0) / n.length : mid[i]]; }));
  l.sort((a, b) => want[a] - want[b]); place(l);
}
const wide = Math.max(...layers.map(l => l.reduce((a, i) => a + spots[i].w, 0))), tops = [], deep = [];
layers.reduce((y, l, d) => { deep.push(Math.max(...l.filter(i => i < V.length).map(heightOf))); tops.push(y); return y + deep[d] + GY; }, 6);
const x = k => wide / 2 + mid[k] - CW / 2, y = k => tops[depth[k]];
const tall = Math.max(...V.map((_, k) => y(k) + heightOf(k))) + 6;
const short = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;

const svg = h("svg", { viewBox: `0 0 ${wide} ${tall}`, width: wide, height: tall, role: "group", "aria-label": T.net });
routes.forEach(path => {
  const k = path[path.length - 1], X = i => wide / 2 + mid[i], end = y(k) - 7;
  let px = X(path[0]), py = y(path[0]) + heightOf(path[0]), d = `M${px} ${py}`;
  path.slice(1).forEach(i => {
    const nx = X(i), ny = i === k ? end : tops[spots[i].d], m = Math.min(40, (ny - py) / 2);
    d += `C${px} ${py + m} ${nx} ${ny - m} ${nx} ${ny}`;
    px = nx; py = ny;
    if (i !== k) { py += deep[spots[i].d]; d += `V${py}`; }
  });
  svg.append(h("path", { d, fill: "none", stroke: "var(--axis)", "stroke-width": 1.5 }), h("path", { d: `M${px - 5} ${end - 1}L${px + 5} ${end - 1}L${px} ${end + 7}Z`, fill: "var(--axis)" }));
});
const cards = V.map((v, k) => {
  const frame = h("rect", { x: x(k), y: y(k), width: CW, height: heightOf(k), rx: 8, fill: "var(--surface)" });
  svg.append(frame, h("text", { x: x(k) + 10, y: y(k) + 19, class: "strong", style: "font-weight:600" }, short(v.name, 27)));
  const rows = v.states.map((s, i) => {
    const Y = y(k) + HH + i * RH, bx = x(k) + 102, bw = 48;
    const bar = h("rect", { x: bx, y: Y + 4, height: 12, rx: 2 }), tick = h("rect", { x: bx + bw * prior[k][i] - 1, y: Y + 2, width: 2, height: 16, fill: "var(--ink)" });
    const text = h("text", { x: x(k) + CW - 8, y: Y + 14, "text-anchor": "end", class: "strong", style: "font-variant-numeric:tabular-nums" });
    const name = h("text", { x: x(k) + 10, y: Y + 14 }, short(s, 13)), hit = h("rect", { x: x(k) + 4, y: Y, width: CW - 8, height: RH, rx: 4, fill: "transparent", class: "hit" });
    const act = () => toggle(k, i), g = h("g", { class: "state", tabindex: "0", role: "button", onclick: act, onkeydown: e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } } },
      h("rect", { x: bx, y: Y + 4, width: bw, height: 12, rx: 2, fill: "var(--grid)" }), bar, tick, name, text, hit);
    g.addEventListener("pointermove", e => showTip(e.clientX, e.clientY, `${v.name}: ${s}`, [["var(--s0)", pct(now[k][i], 2), T.chance.toLowerCase()], [null, pct(prior[k][i], 2), T.mark.toLowerCase()]]));
    g.addEventListener("pointerleave", hideTip);
    svg.append(g);
    return { bar, text, name, g, bw };
  });
  return { frame, rows };
});

document.title = D.title + " · riskchoice";
const tiles = h("div", { class: "tiles" }), warn = h("p", { class: "lead", role: "alert" });
const vPick = h("select", { "aria-label": T.v, onchange: e => { tv = +e.target.value; ts = V[tv].states.length - 1; fillStates(); draw(); } }, V.map((v, k) => h("option", { value: k }, v.name)));
const sPick = h("select", { "aria-label": T.state, onchange: e => { ts = +e.target.value; draw(); } });
const fillStates = () => { sPick.replaceChildren(...V[tv].states.map((s, i) => h("option", { value: i }, s))); sPick.value = ts; };
vPick.value = tv; fillStates();
const sens = h("div"), all = h("div");
app.append(h("h1", {}, D.title), h("p", { class: "note" }, T.sub(V.length)), tiles,
  section(T.net, T.netNote, h("div", { class: "controls" }, h("button", { type: "button", onclick: () => { ev = {}; draw(); } }, T.clear),
    Object.keys(initial).length ? h("button", { type: "button", onclick: () => { ev = { ...initial }; draw(); } }, T.start) : null,
    h("span", { class: "legend", style: "margin:0" }, h("span", {}, key("var(--s0)"), T.chance), h("span", {}, key("var(--s1)"), T.fact))), warn, h("div", { class: "tree" }, svg)),
  section(T.sens, T.sensNote, h("div", { class: "controls" }, h("span", {}, T.of), vPick, h("span", {}, T.is), sPick), sens),
  section(T.all, T.allNote, all));

function toggle(k, i) {
  const next = { ...ev };
  if (next[k] === i) delete next[k]; else next[k] = i;
  if (Object.keys(next).length && !(joint(null, next)[0] > 0)) { warn.textContent = "⚠ " + T.impossible; return; }
  ev = next; draw();
}
let now = prior;
function draw() {
  warn.textContent = "";
  now = V.map((_, k) => posterior(k, ev));
  cards.forEach(({ frame, rows }, k) => {
    const known = k in ev;
    frame.setAttribute("stroke", known ? "var(--s1)" : "var(--axis)"); frame.setAttribute("stroke-width", known ? 2.5 : 1);
    rows.forEach((r, i) => {
      r.bar.setAttribute("width", r.bw * now[k][i]); r.bar.setAttribute("fill", known ? "var(--s1)" : "var(--s0)");
      r.text.textContent = pct(now[k][i]); r.g.setAttribute("aria-pressed", ev[k] === i);
      r.name.style.fontWeight = ev[k] === i ? 700 : 400;
      r.g.setAttribute("aria-label", `${V[k].name}: ${V[k].states[i]}, ${pct(now[k][i])}`);
    });
  });
  const known = Object.entries(ev);
  tiles.replaceChildren(tile(`${V[tv].name}: ${V[tv].states[ts]}`, pct(now[tv][ts], 2), T.now), tile(T.before, pct(prior[tv][ts], 2)),
    tile(T.known, String(known.length), known.length ? known.map(([k, i]) => `${V[k].name}: ${V[k].states[i]}`).join(" · ") : T.none),
    tile(T.pe, pct(known.length ? joint(null, ev)[0] : 1, 2)));

  const base = now[tv][ts], rows = V.map((_, k) => k).filter(k => k !== tv && !(k in ev)).map(k => {
    const by = V[k].states.map((s, i) => [s, now[k][i] > 0 ? posterior(tv, { ...ev, [k]: i })[ts] : null]).filter(r => r[1] != null), p = by.map(r => r[1]);
    return { k, by, lo: Math.min(...p), hi: Math.max(...p) };
  }).sort((a, b) => (b.hi - b.lo) - (a.hi - a.lo));
  const open = sens.querySelector("details")?.open;
  if (tv in ev || !rows.length) { sens.replaceChildren(h("p", { class: "lead" }, `${T.known}: ${V[tv].name}`)); }
  else sens.replaceChildren(h("div", { style: "margin-top:16px" }, rows.map(r => h("div", { class: "bar" }, h("span", {}, V[r.k].name), h("span", { class: "num" }, `${pct(r.lo)} – ${pct(r.hi)}`),
    hover(h("div", { class: "track", style: "position:relative;border-left:0;background:var(--grid);border-radius:4px" },
      h("div", { style: `position:absolute;height:100%;border-radius:4px;background:var(--s0);left:${100 * r.lo}%;width:max(2px,${100 * (r.hi - r.lo)}%)` }),
      h("div", { style: `position:absolute;top:-3px;height:20px;border-left:2px dashed var(--ink);left:${100 * base}%` })), V[r.k].name, r.by.map(([s, p]) => [null, pct(p, 2), `${T.if.toLowerCase()} ${s}`]))))),
    h("details", open ? { open: "" } : {}, h("summary", {}, T.table), table([[T.v], [T.state], [`${V[tv].name}: ${V[tv].states[ts]}`, 1]], rows.flatMap(r => r.by.map(([s, p]) => [V[r.k].name, s, pct(p, 2)])))));
  all.replaceChildren(table([[T.v], [T.state], [T.before, 1], [T.now, 1]], V.flatMap((v, k) => v.states.map((s, i) => [i ? "" : v.name, s, pct(prior[k][i], 2), pct(now[k][i], 2)]))));
}
draw();
