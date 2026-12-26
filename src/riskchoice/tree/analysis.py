"""Probability revision and sensitivity analysis for decision trees."""

from __future__ import annotations

from collections.abc import Callable

from .model import Tree


def revise(prior: dict, likelihood: dict) -> tuple[dict, dict]:
    """Bayes' theorem, in the order a tree with a test or study needs.

    ``prior[state]`` is the probability of each state and ``likelihood[state][signal]``
    the probability of each signal in that state. Returns ``(signals, posterior)``:
    ``signals[signal]`` and ``posterior[signal][state]``.
    """
    if abs(sum(prior.values()) - 1) > 1e-6 or min(prior.values()) < 0:
        raise ValueError("prior probabilities must be non-negative and add up to 1")
    if likelihood.keys() != prior.keys():
        raise ValueError("likelihood must have the same states as prior")
    names = list(next(iter(likelihood.values())))
    for state, row in likelihood.items():
        if set(row) != set(names) or abs(sum(row.values()) - 1) > 1e-6 or min(row.values()) < 0:
            raise ValueError(f"likelihood of {state!r} must cover every signal and add up to 1")
    signals = {s: sum(prior[x] * likelihood[x][s] for x in prior) for s in names}
    posterior = {s: {x: prior[x] * likelihood[x][s] / signals[s] for x in prior} for s in names if signals[s] > 0}
    return signals, posterior


def _first_choice(tree: Tree) -> str:
    return next(iter(tree.options)) if tree.nodes[0].kind == "decision" else ""


def tornado(build: Callable[..., Tree], ranges: dict[str, tuple[float, float, float]]) -> list[dict]:
    """Effect of each input on the value of the optimal policy, one at a time.

    ``build`` receives every input by name and returns a tree; ``ranges`` gives
    ``(low, base, high)`` for each. Largest swing first. ``choice_low`` and
    ``choice_high`` show whether the first decision changes.
    """
    for name, (low, base, high) in ranges.items():
        if not low <= base <= high:
            raise ValueError(f"{name!r}: expected low <= base <= high")
    centre = {name: r[1] for name, r in ranges.items()}
    base = build(**centre)
    out = []
    for name, (low, _, high) in ranges.items():
        a, b = build(**{**centre, name: low}), build(**{**centre, name: high})
        out.append({"input": name, "low": low, "base": centre[name], "high": high,
                    "value_low": a.value, "value_base": base.value, "value_high": b.value,
                    "choice_low": _first_choice(a), "choice_base": _first_choice(base),
                    "choice_high": _first_choice(b)})
    return sorted(out, key=lambda r: -(max(r["value_low"], r["value_base"], r["value_high"])
                                       - min(r["value_low"], r["value_base"], r["value_high"])))


def sweep(build: Callable[..., Tree], base: dict, name: str, values) -> list[dict]:
    """Value of every option of the first decision as one input takes each of ``values``."""
    if name not in base:
        raise KeyError(f"{name!r} is not in base")
    out = []
    for v in values:
        options = build(**{**base, name: v}).options
        out.append({name: v, "best": next(iter(options)), "options": options})
    return out
