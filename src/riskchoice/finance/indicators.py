"""Investment indicators for a series of cash flows.

``flows`` starts at period 0. Its last axis is time, so an array of shape
``(trials, periods)`` gives one value per trial of a simulation. An indicator that
does not exist is ``nan``.
"""

from __future__ import annotations

import numpy as np


def _flows(flows) -> np.ndarray:
    f = np.asarray(flows, dtype=float)
    if f.ndim < 1 or f.shape[-1] < 2 or not np.isfinite(f).all():
        raise ValueError("flows needs at least two finite periods, starting at period 0")
    return f


def _factors(rate, f: np.ndarray) -> np.ndarray:
    rate = np.asarray(rate, dtype=float)
    if not (rate > -1).all():
        raise ValueError("rate must be above -1; write 12% as 0.12")
    return (1 + rate[..., None]) ** -np.arange(f.shape[-1])


def _plain(x):
    return float(x) if np.ndim(x) == 0 else x


def npv(rate, flows):
    """Net present value at ``rate`` per period. Period 0 is not discounted."""
    f = _flows(flows)
    return _plain((f * _factors(rate, f)).sum(axis=-1))


def annual_equivalent(rate, flows):
    """The equal amount per period, from period 1, worth the same as the net present value."""
    f = _flows(flows)
    r = np.asarray(rate, dtype=float)
    annuity = _factors(r, f)[..., 1:].sum(axis=-1)
    return _plain(np.asarray(npv(r, f)) / annuity)


def _split(rate, f):
    """Present value of what comes in and of what goes out."""
    d = _factors(rate, f)
    return (np.maximum(f, 0) * d).sum(axis=-1), (np.maximum(-f, 0) * d).sum(axis=-1)


def benefit_cost(rate, flows):
    """Present value of the positive flows over that of the negative ones."""
    into, out = _split(rate, _flows(flows))
    return _plain(np.divide(into, out, out=np.full(np.shape(into), np.nan), where=out > 0))


def mirr(rate, flows, reinvestment_rate=None):
    """Modified internal rate of return, or true rate of return.

    Money received is reinvested at ``reinvestment_rate`` (``rate`` by default), and
    money invested is brought to period 0 at ``rate``. Unlike the IRR, it always has one value.
    """
    f = _flows(flows)
    again = rate if reinvestment_rate is None else reinvestment_rate
    into, _ = _split(again, f)
    _, out = _split(rate, f)
    n = f.shape[-1] - 1
    ratio = np.divide(into, out, out=np.full(np.shape(into), np.nan), where=(out > 0) & (into > 0))
    return _plain((1 + np.asarray(again)) * ratio ** (1 / n) - 1)


def payback(flows, rate: float = 0.0):
    """Periods until the investment is recovered, with interpolation. Discounted if ``rate`` is given.

    It is the moment from which the accumulated flow no longer falls below zero.
    """
    f = _flows(flows)
    total = np.cumsum(f * _factors(rate, f), axis=-1)
    flat = total.reshape(-1, f.shape[-1])
    out = np.full(len(flat), np.nan)
    for i, c in enumerate(flat):
        below = np.flatnonzero(c < 0)
        if not len(below):
            out[i] = 0.0
        elif below[-1] < len(c) - 1:
            k = below[-1]
            out[i] = k + c[k] / (c[k] - c[k + 1])
    return _plain(out.reshape(f.shape[:-1])[()])


def irr(flows):
    """Internal rate of return per period.

    It is ``nan`` when no rate makes the net present value zero, and also when
    several do, because then none of them can be read as the return of the
    project. :func:`mirr` always works.
    """
    f = _flows(flows)
    flat = f.reshape(-1, f.shape[-1])
    # Candidates: rates from -99.9% to 100,000%, evenly spaced in log(1 + rate).
    g = np.linspace(np.log(1e-3), np.log(1e3), 2001)
    powers = np.exp(-np.outer(np.arange(f.shape[-1]), g))
    out = np.full(len(flat), np.nan)
    for start in range(0, len(flat), 2000):
        part = flat[start:start + 2000]
        scale = np.abs(part).max(axis=1, keepdims=True)
        part = part / np.where(scale > 0, scale, 1)
        # Scaling by (1 + rate) ** t keeps signs and avoids overflow for the lowest rates.
        value = part @ (powers / powers.max(axis=0))
        change = np.signbit(value[:, 1:]) != np.signbit(value[:, :-1])
        one = np.flatnonzero(change.sum(axis=1) == 1)
        at = change[one].argmax(axis=1)
        lo, hi = g[at], g[at + 1]
        rows, up = part[one], value[one, at] < 0
        t = np.arange(f.shape[-1])
        for _ in range(60):
            mid = (lo + hi) / 2
            v = (rows * np.exp(-mid[:, None] * t)).sum(axis=1)
            left = (v < 0) == up
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        out[start + one] = np.expm1((lo + hi) / 2)
    return _plain(out.reshape(f.shape[:-1])[()])
