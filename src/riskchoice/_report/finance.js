const T = {
  en: {
    sub: r => `Free cash flow · cost of capital ${r} a year`, npv: "Net present value", irr: "Internal rate of return", mirr: "Modified rate of return", ann: "Annual equivalent", bc: "Benefit / cost", pay: "Payback", years: "years", disc: "discounted", noIrr: "none, or more than one", never: "not recovered",
    yes: "Creates value at this cost of capital", no: "Destroys value at this cost of capital", zero: "Breaks even at this cost of capital",
    what: "What if the estimates change?", whatNote: "Move a slider: the indicators, charts and table all update. Depreciation and working capital stay the same.", rate: "Cost of capital", rev: "Revenue", cost: "Costs", inv: "Investment", reset: "Reset",
    margin: "How wrong can the estimates be?", marginNote: "Change in each one, by itself, that leaves the net present value at zero.", line: "Estimate", change: "Change allowed", none: "No change brings it to zero",
    flow: "Cash flow by year", flowNote: "Bars are the free cash flow. The line is its accumulated present value: the project pays back where it crosses zero.", bar: "Free cash flow", acc: "Accumulated present value", year: "Year",
    prof: "Value at other costs of capital", profNote: "Net present value for each rate. It crosses zero at the internal rate of return.", now: "now", table: "View as table",
    calc: "How it is calculated", calcNote: "EBITDA − taxes − working capital − investment + salvage. Taxes apply to EBIT, and are zero in a year with a loss.", ebitda: "EBITDA", dep: "Depreciation", ebit: "EBIT", tax: "Taxes", wk: "Increase in working capital", sal: "Salvage", pv: "Present value", tot: s => `Total ${s}`,
  },
  es: {
    sub: r => `Flujo de caja libre · costo de capital ${r} anual`, npv: "Valor presente neto (VPN)", irr: "Tasa interna de retorno (TIR)", mirr: "Tasa verdadera de rentabilidad (TVR)", ann: "Valor anual equivalente (VAE)", bc: "Beneficio / costo", pay: "Recuperación", years: "años", disc: "descontada", noIrr: "ninguna o más de una", never: "no se recupera",
    yes: "Crea valor con este costo de capital", no: "Destruye valor con este costo de capital", zero: "Queda en equilibrio con este costo de capital",
    what: "¿Y si cambian los estimados?", whatNote: "Mueve un control: se actualizan los indicadores, las gráficas y la tabla. La depreciación y el capital de trabajo no cambian.", rate: "Costo de capital", rev: "Ingresos", cost: "Costos", inv: "Inversión", reset: "Restablecer",
    margin: "¿Cuánto se puede fallar en los estimados?", marginNote: "Cambio en cada uno, por separado, que deja el valor presente neto en cero.", line: "Estimado", change: "Cambio permitido", none: "Ningún cambio lo lleva a cero",
    flow: "Flujo de caja por año", flowNote: "Las barras son el flujo de caja libre. La línea es su valor presente acumulado: el proyecto se recupera donde cruza cero.", bar: "Flujo de caja libre", acc: "Valor presente acumulado", year: "Año",
    prof: "Valor con otros costos de capital", profNote: "Valor presente neto para cada tasa. Cruza cero en la tasa interna de retorno.", now: "actual", table: "Ver como tabla",
    calc: "Cómo se calcula", calcNote: "EBITDA − impuestos − capital de trabajo − inversión + valor de salvamento. Los impuestos se aplican al EBIT y son cero en un año con pérdida.", ebitda: "EBITDA", dep: "Depreciación", ebit: "EBIT", tax: "Impuestos", wk: "Aumento del capital de trabajo", sal: "Valor de salvamento", pv: "Valor presente", tot: s => `Total ${s}`,
  },
}[LANG];
const n = D.investment.length, Y = Array.from({ length: n }, (_, i) => i), total = ls => Y.map(t => ls.reduce((a, l) => a + l.values[t], 0));
const REV = total(D.revenue), COST = total(D.costs), big = Math.max(...REV, ...COST, ...D.investment), dg = big >= 1000 ? 0 : big >= 10 ? 1 : 3, cash = x => num(x, dg);

function project(s) {
  const rev = REV.map(x => x * s.rev), cost = COST.map(x => x * s.cost), inv = D.investment.map(x => x * s.inv), ebitda = Y.map(t => rev[t] - cost[t]), ebit = Y.map(t => ebitda[t] - D.depreciation[t]);
  const tax = ebit.map(x => D.tax * Math.max(x, 0)), flow = Y.map(t => ebitda[t] - tax[t] - D.working[t] - inv[t] + D.salvage[t]);
  return { rev, cost, inv, ebitda, ebit, tax, flow };
}
const npv = (r, f) => f.reduce((a, x, t) => a + x / (1 + r) ** t, 0);
function irr(f) {
  const g = i => Math.log(1e-3) + i * Math.log(1e6) / 2000, v = u => { const top = Math.max(1, Math.exp(-u * (f.length - 1))); return f.reduce((a, x, t) => a + x * Math.exp(-u * t) / top, 0); };
  let at = -1, many = 0, last = v(g(0)) < 0;
  for (let i = 1; i <= 2000; i++) { const s = v(g(i)) < 0; if (s !== last) { many++; at = i - 1; } last = s; }
  if (many !== 1) return null;
  let a = g(at), b = g(at + 1);
  const neg = v(a) < 0;
  for (let i = 0; i < 60; i++) { const m = (a + b) / 2; (v(m) < 0) === neg ? a = m : b = m; }
  return Math.expm1((a + b) / 2);
}
function payback(f, r) {
  let c = 0; const acc = f.map((x, t) => c += x / (1 + r) ** t);
  let k = -1; acc.forEach((x, t) => { if (x < 0) k = t; });
  return { acc, years: k < 0 ? 0 : k === n - 1 ? null : k + acc[k] / (acc[k] - acc[k + 1]) };
}
function indicators(r, f) {
  const into = npv(r, f.map(x => Math.max(x, 0))), out = npv(r, f.map(x => Math.max(-x, 0))), v = into - out;
  return { npv: v, irr: irr(f), mirr: into > 0 && out > 0 ? (1 + r) * (into / out) ** (1 / (n - 1)) - 1 : null, ann: v / Y.slice(1).reduce((a, t) => a + (1 + r) ** -t, 0), bc: out > 0 ? into / out : null, pay: payback(f, 0).years, dpay: payback(f, r).years };
}
// Scale of one estimate that makes the value zero; the value moves in one direction with each.
function breakEven(k) {
  const v = x => npv(s.rate, project({ ...s, [k]: x }).flow);
  let a = 0, b = 20;
  if ((v(a) < 0) === (v(b) < 0)) return null;
  const neg = v(a) < 0;
  for (let i = 0; i < 60; i++) { const m = (a + b) / 2; (v(m) < 0) === neg ? a = m : b = m; }
  return a;
}

const first = { rate: D.rate, rev: 1, cost: 1, inv: 1 };
let s = { ...first };
document.title = D.title + " · riskchoice";
const sub = h("p", { class: "note" }), tiles = h("div", { class: "tiles" }), lead = h("p", { class: "lead", "aria-live": "polite" });
const maxRate = Math.max(0.5, Math.ceil(D.rate * 20) / 10), signed = x => (x > 0 ? "+" : "") + pct(x);
const controls = [["rate", T.rate, 0, 100 * maxRate, 0.1], ["rev", T.rev, 50, 150, 0.5], ["cost", T.cost, 50, 150, 0.5], ["inv", T.inv, 50, 150, 0.5]].map(([k, label, lo, hi, step]) => {
  const out = h("span", { class: "num" }), input = h("input", { type: "range", id: k, min: lo, max: hi, step, oninput: e => { s[k] = e.target.value / 100; draw(); } });
  return { k, out, input, el: h("div", { class: "slider" }, h("label", { for: k }, label), out, input) };
});
const margin = h("div"), bars = h("div"), prof = h("div"), calc = h("div");
app.append(h("h1", {}, D.title), sub, tiles, section(T.what, T.whatNote, lead, h("div", { class: "cols", style: "margin-top:0" }, h("div", {}, controls.slice(0, 2).map(c => c.el)), h("div", {}, controls.slice(2).map(c => c.el))),
  h("button", { type: "button", onclick: () => { s = { ...first }; draw(); } }, T.reset)),
  section(T.margin, T.marginNote, margin),
  section(T.flow, T.flowNote, h("div", { class: "legend" }, h("span", {}, key("var(--s0)"), T.bar), h("span", {}, key("var(--s1)", "line"), T.acc)), bars),
  section(T.prof, T.profNote, prof), section(T.calc, T.calcNote, calc));

function flowChart(f, acc) {
  const W = Math.max(280, bars.clientWidth || 1000), H = 320, Tp = 24, B = 40, all = [0, ...f, ...acc], raw = ticks(Math.min(...all), Math.max(...all)), st = raw[1] - raw[0];
  const y0 = Math.floor(Math.min(...all) / st + 1e-9) * st, y1 = Math.ceil(Math.max(...all) / st - 1e-9) * st, yt = ticks(y0, y1), fy = tickFmt(yt), L = 16 + 7 * Math.max(...yt.map(v => fy(v).length));
  const w = (W - L - 8) / n, X = t => L + (t + 0.5) * w, YY = v => H - B - (v - y0) / (y1 - y0) * (H - Tp - B), bw = Math.min(56, w * 0.6);
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}` });
  yt.forEach(v => svg.append(h("line", { x1: L, x2: W - 8, y1: YY(v), y2: YY(v), stroke: Math.abs(v) < st * 1e-6 ? "var(--axis)" : "var(--grid)" }), h("text", { x: L - 8, y: YY(v) + 4, "text-anchor": "end" }, fy(v))));
  f.forEach((v, t) => svg.append(h("rect", { x: X(t) - bw / 2, width: bw, y: Math.min(YY(v), YY(0)), height: Math.max(1, Math.abs(YY(v) - YY(0))), rx: 3, fill: "var(--s0)" }), h("text", { x: X(t), y: H - B + 18, "text-anchor": "middle" }, String(t))));
  svg.append(h("text", { x: (L + W) / 2, y: H - 4, "text-anchor": "middle" }, T.year));
  svg.append(h("path", { d: acc.map((v, t) => `${t ? "L" : "M"}${X(t)} ${YY(v)}`).join(""), fill: "none", stroke: "var(--s1)", "stroke-width": 2 }), ...acc.map((v, t) => h("circle", { cx: X(t), cy: YY(v), r: 4, fill: "var(--s1)", stroke: "var(--surface)", "stroke-width": 2 })));
  f.forEach((v, t) => svg.append(hover(h("rect", { x: L + t * w, y: Tp, width: w, height: H - B - Tp, fill: "transparent" }), `${T.year} ${t}`, [["var(--s0)", cash(v), T.bar.toLowerCase()], ["var(--s1)", cash(acc[t]), T.acc.toLowerCase()]])));
  bars.replaceChildren(svg);
}

function draw() {
  const p = project(s), i = indicators(s.rate, p.flow), { acc } = payback(p.flow, s.rate), f = (x, d) => x == null ? "–" : num(x, d);
  sub.textContent = T.sub(pct(s.rate));
  tiles.replaceChildren(tile(T.npv, cash(i.npv)), tile(T.irr, i.irr == null ? "–" : pct(i.irr, 2), i.irr == null ? T.noIrr : null), tile(T.mirr, i.mirr == null ? "–" : pct(i.mirr, 2)), tile(T.ann, cash(i.ann)), tile(T.bc, f(i.bc, 2)),
    tile(T.pay, i.pay == null ? "–" : `${num(i.pay, 1)} ${T.years}`, i.pay == null ? T.never : `${T.disc}: ${i.dpay == null ? T.never : num(i.dpay, 1) + " " + T.years}`));
  const flat = Math.abs(i.npv) < 1e-9 * big;
  lead.replaceChildren(h("strong", {}, `${flat ? "=" : i.npv > 0 ? "✓" : "✗"} ${flat ? T.zero : i.npv > 0 ? T.yes : T.no}`), ` · ${T.npv}: ${cash(i.npv)}`);
  controls.forEach(({ k, out, input }) => { input.value = 100 * s[k]; out.textContent = k === "rate" ? pct(s[k]) : signed(s[k] - 1); });
  margin.replaceChildren(table([[T.line], [T.change, 1]], [["rev", T.rev], ["cost", T.cost], ["inv", T.inv]].map(([k, l]) => { const b = breakEven(k); return [l, b == null || s[k] === 0 ? T.none : signed(b / s[k] - 1)]; }).concat([[T.rate, i.irr == null ? "–" : `${pct(s.rate)} → ${pct(i.irr)}`]])));
  flowChart(p.flow, acc);
  const end = Math.max(maxRate, i.irr != null && i.irr < 2 ? Math.ceil(i.irr * 12) / 10 : 0), xs = Array.from({ length: 101 }, (_, j) => end * j / 100);
  lineChart(prof, { xs, series: [{ name: T.npv, color: "var(--s0)", ys: xs.map(r => npv(r, p.flow)) }], label: T.prof, xLabel: T.rate, xFmt: v => pct(v), yFmt: cash, now: s.rate, nowLabel: `${T.now}: ${pct(s.rate)}`, tableLabel: T.table, tableAt: xs.map((_, j) => j).filter(j => j % 10 === 0) });
  const row = (l, v, sign = 1) => [l, ...v.map(x => cash(sign * x))], strong = r => r.map(c => h("strong", {}, c)), any = v => v.some(x => x !== 0);
  const group = (ls, k, name) => ls.length > 1 ? [...ls.map(l => row(l.name, l.values.map(x => x * s[k]))), row(T.tot(name.toLowerCase()), total(ls).map(x => x * s[k]))] : [row(ls[0].name === "Revenue" || ls[0].name === "Costs" ? name : ls[0].name, ls[0].values.map(x => x * s[k]))];
  calc.replaceChildren(table([[T.year], ...Y.map(t => [String(t), 1])], [...group(D.revenue, "rev", T.rev), ...(any(COST) ? group(D.costs, "cost", T.cost) : []), strong(row(T.ebitda, p.ebitda)), ...(any(D.depreciation) ? [row(T.dep, D.depreciation)] : []), row(T.ebit, p.ebit), row(T.tax, p.tax),
    ...(any(D.working) ? [row(T.wk, D.working)] : []), row(T.inv, p.inv), ...(any(D.salvage) ? [row(T.sal, D.salvage)] : []), strong(row(T.bar, p.flow)), row(T.pv, p.flow.map((x, t) => x / (1 + s.rate) ** t)), row(T.acc, acc)]));
}
draw(); onResize(bars, draw);
