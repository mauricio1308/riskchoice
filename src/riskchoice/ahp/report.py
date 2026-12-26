"""Self-contained interactive HTML report."""

from __future__ import annotations

from .._report import write_page


def report_data(model, samples: int, factor: float, seed) -> dict:
    """Everything the page needs, as plain JSON-ready values."""
    ev = model.evaluate()
    sim = model.simulate(samples=samples, factor=factor, seed=seed)
    people = []
    for p in model.participants:
        if model.is_complete(p):
            own = model.evaluate(p)
            people.append({"name": p, "ranking": own.ranking})
    return {
        "goal": model.goal,
        "alternatives": list(model.alternatives),
        "synthesis": model.synthesis,
        "children": {n: list(c) for n, c in model.children.items()},
        "local": {n: v.tolist() for n, v in ev.local.items()},
        "scores": ev.scores.tolist(),
        "consistency": ev.consistency,
        "rank_probability": sim.rank_probability.tolist(),
        "interval": sim.interval().tolist(),
        "samples": samples,
        "factor": factor,
        "participants": list(model.participants),
        "people": people,
        "inconsistencies": model.inconsistencies()[:8],
        "disagreements": model.disagreements()[:8],
        "tipping": model.tipping_points()[:8],
    }


def write_report(model, path, lang="en", samples=5000, factor=1.5, seed=0):
    return write_page(path, "ahp", report_data(model, samples, factor, seed), lang)
