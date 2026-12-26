"""Discrete Bayesian networks with exact inference."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Variable:
    """A variable, its states, and its probabilities given each combination of its parents.

    ``table`` has one axis per parent and a last one for the variable itself.
    """

    name: str
    states: tuple[str, ...]
    parents: tuple[str, ...] = ()
    table: np.ndarray = field(default=None, repr=False)


def _combine(factors, names: tuple[str, ...]) -> np.ndarray:
    """Multiply factors ``(names, array)`` over the axes in ``names``."""
    out = np.ones([1] * len(names))
    for own, a in factors:
        order = sorted(range(len(own)), key=lambda i: names.index(own[i]))
        shape = [1] * len(names)
        for i in order:
            shape[names.index(own[i])] = a.shape[i]
        out = out * a.transpose(order).reshape(shape)
    return out


def _parents_first(parents: dict[str, list[str]]) -> list[str]:
    """Order the variables so that each one comes after its parents."""
    waiting, order = dict(parents), []
    while waiting:
        ready = [n for n, given in waiting.items() if all(p not in waiting for p in given)]
        if not ready:
            raise ValueError("the arrows form a cycle")
        for n in ready:
            del waiting[n]
        order += ready
    return order


class Network:
    """A Bayesian network. Add each variable after its parents::

        net = Network()
        net.add("Rain", {"Yes": 0.2, "No": 0.8})
        net.add("Grass", {"Yes": {"Wet": 0.9, "Dry": 0.1}, "No": {"Wet": 0.1, "Dry": 0.9}}, parents="Rain")
        net.probabilities("Rain", {"Grass": "Wet"})
    """

    def __init__(self):
        self.variables: dict[str, Variable] = {}

    def add(self, name: str, table: dict, parents=()) -> None:
        """Add a variable.

        Without parents, ``table`` is ``{state: probability}``. With parents, it has
        one such row for each combination of their states: ``{state of the parent: row}``
        for one parent, ``{(state of the first, state of the second): row}`` for more.
        """
        parents = (parents,) if isinstance(parents, str) else tuple(parents)
        if name in self.variables:
            raise ValueError(f"{name!r} is already in the network")
        for p in parents:
            if p not in self.variables:
                raise ValueError(f"{name!r}: add its parent {p!r} first")
        if len(set(parents)) < len(parents):
            raise ValueError(f"{name!r} has a repeated parent")
        combos = list(product(*(self.variables[p].states for p in parents)))
        rows = {(): table} if not parents else {k if isinstance(k, tuple) else (k,): r for k, r in table.items()}
        if set(rows) != set(combos):
            missing, extra = [c for c in combos if c not in rows], [c for c in rows if c not in combos]
            raise ValueError(f"{name!r}: the table needs one row per combination of {parents}"
                             + (f"; missing {missing}" if missing else "") + (f"; unknown {extra}" if extra else ""))
        states = tuple(rows[combos[0]])
        if len(states) < 2:
            raise ValueError(f"{name!r} needs at least two states")
        values = []
        for c in combos:
            row = rows[c]
            if set(row) != set(states):
                raise ValueError(f"{name!r}: every row must have the states {states}")
            values.append([float(row[s]) for s in states])
        self._store(name, states, parents, np.array(values))

    def _store(self, name, states, parents, values):
        shape = [len(self.variables[p].states) for p in parents] + [len(states)]
        a = np.asarray(values, dtype=float).reshape(shape)
        if not ((a >= 0) & (a <= 1)).all() or (abs(a.sum(axis=-1) - 1) > 1e-6).any():
            raise ValueError(f"{name!r}: each row must have probabilities between 0 and 1 that add up to 1")
        self.variables[name] = Variable(name, tuple(states), tuple(parents), a)

    # ---- inference -----------------------------------------------------

    def _index(self, name: str, state: str | None = None) -> int:
        if name not in self.variables:
            raise KeyError(f"{name!r} is not in the network")
        if state is None:
            return 0
        states = self.variables[name].states
        if state not in states:
            raise KeyError(f"{name!r} has no state {state!r}; choose from {states}")
        return states.index(state)

    def _joint(self, targets: tuple[str, ...], evidence: dict[str, str]) -> np.ndarray:
        """P(targets, evidence) by variable elimination."""
        needed, stack = set(), [*targets, *evidence]
        while stack:  # variables that are neither ancestors nor asked about do not matter
            n = stack.pop()
            if n not in needed:
                needed.add(n)
                stack += self.variables[n].parents
        factors = []
        for n in needed:
            v = self.variables[n]
            names, a = (*v.parents, n), v.table
            for e, s in evidence.items():
                if e in names:
                    a = a.take(self._index(e, s), axis=names.index(e))
                    names = tuple(x for x in names if x != e)
            factors.append((names, a))
        left = needed - set(targets) - set(evidence)
        while left:
            def size(n):
                near = {x for names, _ in factors if n in names for x in names}
                return np.prod([len(self.variables[x].states) for x in near]), n

            out = min(left, key=size)
            left.remove(out)
            touched = [f for f in factors if out in f[0]]
            factors = [f for f in factors if out not in f[0]]
            names = tuple(sorted({x for f in touched for x in f[0]} - {out})) + (out,)
            factors.append((names[:-1], _combine(touched, names).sum(axis=-1)))
        return np.broadcast_to(_combine(factors, targets), [len(self.variables[t].states) for t in targets])

    def _check(self, evidence) -> dict[str, str]:
        evidence = dict(evidence or {})
        for n, s in evidence.items():
            self._index(n, s)
        return evidence

    def probability_of(self, evidence: dict[str, str]) -> float:
        """Probability of seeing all of ``evidence`` together."""
        return float(self._joint((), self._check(evidence)))

    def probabilities(self, target: str, evidence: dict[str, str] | None = None) -> dict[str, float]:
        """Probability of each state of ``target`` given what is known."""
        evidence = self._check(evidence)
        self._index(target)
        if target in evidence:
            if self.probability_of(evidence) <= 0:
                raise ValueError("this evidence is impossible in the network")
            return {s: float(s == evidence[target]) for s in self.variables[target].states}
        p = self._joint((target,), evidence)
        if p.sum() <= 0:
            raise ValueError("this evidence is impossible in the network")
        return dict(zip(self.variables[target].states, (p / p.sum()).tolist()))

    def all_probabilities(self, evidence: dict[str, str] | None = None) -> dict[str, dict[str, float]]:
        """:meth:`probabilities` of every variable."""
        return {n: self.probabilities(n, evidence) for n in self.variables}

    def sensitivity(self, target: str, state: str, evidence: dict[str, str] | None = None) -> list[dict]:
        """How far finding out each other variable could move the probability of a state.

        Largest range first. ``by_state`` has the probability of ``state`` after seeing
        each state of the variable; states that cannot happen are left out.
        """
        evidence = self._check(evidence)
        self._index(target, state)
        base = self.probabilities(target, evidence)[state]
        out = []
        for name, v in self.variables.items():
            if name == target or name in evidence:
                continue
            possible = self.probabilities(name, evidence)
            by = {s: self.probabilities(target, {**evidence, name: s})[state] for s in v.states if possible[s] > 0}
            out.append({"variable": name, "base": base, "low": min(by.values()), "high": max(by.values()),
                        "by_state": by})
        return sorted(out, key=lambda r: r["low"] - r["high"])

    # ---- files ---------------------------------------------------------

    @classmethod
    def from_hugin(cls, path) -> Network:
        """Read a Hugin file (``.net`` or ``.oobn``) that only has discrete chance nodes."""
        raw = Path(path).read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("cp1252")
        text = re.sub(r"%[^\n]*", "", text)  # comments
        if re.search(r"^\s*(decision|utility|instance|continuous|function)\b", text, re.M):
            raise ValueError("only discrete chance nodes are supported")
        states, labels = {}, {}
        for name, body in re.findall(r"\bnode\s+(\w+)\s*\{(.*?)\}", text, re.S):
            m = re.search(r"\bstates\s*=\s*\(((?:\s*\"[^\"]*\")+)\s*\)", body)
            if not m:
                raise ValueError(f"{name!r} has no states")
            states[name] = re.findall(r'"([^"]*)"', m[1])
            label = re.search(r'\blabel\s*=\s*"([^"]*)"', body)
            labels[name] = label[1].strip() if label and label[1].strip() else name
        if len(set(labels.values())) < len(labels):
            labels = {n: n for n in labels}
        tables = {}
        for name, given, body in re.findall(r"\bpotential\s*\(\s*(\w+)\s*(?:\|([^)]*))?\)\s*\{(.*?)\}", text, re.S):
            m = re.search(r"\bdata\s*=\s*([^;]*);", body)
            if not m:
                raise ValueError(f"{name!r} has no table of probabilities (is it given as a formula?)")
            tables[name] = (given.split(), [float(x) for x in re.findall(r"[-+\d.eE]+", m[1])])
        if not states or states.keys() != tables.keys():
            raise ValueError("this file does not have a table of probabilities for each node")
        net = cls()
        for n in _parents_first({n: given for n, (given, _) in tables.items()}):
            given, data = tables[n]
            size = len(states[n]) * int(np.prod([len(states[p]) for p in given]))
            if len(data) != size:
                raise ValueError(f"{n!r} has {len(data)} probabilities and needs {size}")
            net._store(labels[n], states[n], [labels[p] for p in given], np.array(data))
        return net

    @classmethod
    def from_bif(cls, path) -> Network:
        """Read a file in the BIF format, which other Python and R packages write."""
        text = re.sub(r"//[^\n]*", "", Path(path).read_text(encoding="utf-8"))
        states = {n.strip(): [s.strip() for s in body.split(",")] for n, body in re.findall(
            r"\bvariable\s+(\S+)\s*\{\s*type\s+discrete\s*\[\s*\d+\s*\]\s*\{([^}]*)\}", text)}
        blocks = {}
        for head, body in re.findall(r"\bprobability\s*\(([^)]*)\)\s*\{(.*?)\}", text, re.S):
            name, _, given = head.partition("|")
            blocks[name.strip()] = ([p.strip() for p in given.split(",") if p.strip()], body)
        if not states or states.keys() != blocks.keys():
            raise ValueError("this file does not have a table of probabilities for each discrete variable")

        def numbers(s):
            return [float(x) for x in s.replace(",", " ").split()]

        net = cls()
        for n in _parents_first({n: given for n, (given, _) in blocks.items()}):
            given, body = blocks[n]
            if given:
                rows = {tuple(s.strip() for s in k.split(",")): dict(zip(states[n], numbers(v)))
                        for k, v in re.findall(r"\(([^)]*)\)([^;]*);", body)}
            else:
                m = re.search(r"\btable\b([^;]*);", body)
                rows = dict(zip(states[n], numbers(m[1]))) if m else {}
            net.add(n, rows, given)
        return net

    @classmethod
    def from_data(cls, data, parents: dict, prior: float = 0.0) -> Network:
        """Estimate the tables from observed cases, for arrows you already know.

        ``data`` has one column per variable, such as a pandas ``DataFrame`` or a
        dictionary of lists, and ``parents`` maps every variable to its parents:
        ``{"Rain": [], "Grass": ["Rain"]}``. Each probability is a share of the cases.
        ``prior`` adds that many imaginary cases to every cell; 1 avoids zeros when some
        combinations are rare.
        """
        parents = {n: [p] if isinstance(p, str) else list(p) for n, p in parents.items()}
        for n, given in parents.items():
            for p in given:
                if p not in parents:
                    raise ValueError(f"{n!r} has the parent {p!r}, which is missing from parents")
        if prior < 0:
            raise ValueError("prior cannot be negative")
        states, codes = {}, {}
        for n in parents:
            column = list(data[n])
            if any(v is None or v != v for v in column):
                raise ValueError(f"{n!r} has missing values")
            column = np.array([str(v) for v in column])
            values, codes[n] = np.unique(column, return_inverse=True)
            states[n] = values.tolist()
        if len({len(c) for c in codes.values()}) != 1:
            raise ValueError("every column must have the same number of cases")
        net = cls()
        for n in _parents_first(parents):
            axes = [*parents[n], n]
            count = np.full([len(states[a]) for a in axes], float(prior))
            np.add.at(count, tuple(codes[a].reshape(-1) for a in axes), 1)
            total = count.sum(axis=-1, keepdims=True)
            if (total == 0).any():
                where = np.argwhere(total[..., 0] == 0)[0]
                seen = {p: states[p][i] for p, i in zip(parents[n], where)}
                raise ValueError(f"{n!r}: no case has {seen}; use prior=1 to fill the gaps")
            if len(states[n]) < 2:
                raise ValueError(f"{n!r} always has the same value")
            net._store(n, states[n], parents[n], count / total)
        return net

    def report(self, path, target: str | None = None, state: str | None = None, title: str = "Bayesian network",
               evidence: dict[str, str] | None = None, lang: str = "en") -> Path:
        """Write a self-contained interactive HTML report.

        ``target`` and ``state`` choose the probability to study first: the last
        variable and its last state by default. ``evidence`` is what is known at the start.
        """
        from .._report import write_page

        if not self.variables:
            raise ValueError("the network is empty")
        evidence = self._check(evidence)
        if evidence and self.probability_of(evidence) <= 0:
            raise ValueError("this evidence is impossible in the network")
        target = target or list(self.variables)[-1]
        self._index(target)
        state = state or self.variables[target].states[-1]
        self._index(target, state)
        return write_page(path, "bayes", {
            "title": title, "target": target, "state": state, "evidence": evidence,
            "variables": [{"name": v.name, "states": v.states, "parents": v.parents, "table": v.table.ravel().tolist()}
                          for v in self.variables.values()],
        }, lang)
