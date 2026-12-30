"""Initial value problems y' = f(t, y) for scalar or vector y."""

from dataclasses import dataclass

import numpy as np

from .tableaux import DOPRI5, RK4


@dataclass(frozen=True)
class Solution:
    t: np.ndarray
    y: np.ndarray
    rejected: int = 0


def _stages(f, t, y, h, tableau):
    a, c = tableau.matrix, tableau.nodes
    k = np.zeros((tableau.stages, y.size))
    for i in range(tableau.stages):
        k[i] = f(t + c[i] * h, y + h * (a[i, :i] @ k[:i]))
    return k


def solve_fixed(f, t_span, y0, steps, tableau=RK4):
    """Integrate with `steps` equal steps."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    t = np.linspace(*t_span, steps + 1)
    y = np.empty((steps + 1, np.size(y0)))
    y[0] = y0
    b = np.array(tableau.b)
    for n in range(steps):
        h = t[n + 1] - t[n]
        y[n + 1] = y[n] + h * (b @ _stages(f, t[n], y[n], h, tableau))
    return Solution(t, y)


def solve_adaptive(f, t_span, y0, rtol=1e-8, atol=1e-10, tableau=DOPRI5,
                   max_steps=100_000):
    """Integrate forward, choosing each step from an embedded error estimate."""
    if tableau.b_hat is None:
        raise ValueError(f"{tableau.name} has no embedded error estimator")
    t, t_end = map(float, t_span)
    if t_end <= t:
        raise ValueError("t_span must be increasing")
    y = np.atleast_1d(np.array(y0, dtype=float))
    b = np.array(tableau.b)
    error_weights = b - np.array(tableau.b_hat)
    h = (t_end - t) / 100
    ts, ys, rejected = [t], [y], 0

    for _ in range(max_steps):
        last = h >= t_end - t
        h = min(h, t_end - t)
        k = _stages(f, t, y, h, tableau)
        y_new = y + h * (b @ k)
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        error = np.sqrt(np.mean((h * (error_weights @ k) / scale) ** 2))
        if error <= 1:
            t = t_end if last else t + h
            y = y_new
            ts.append(t)
            ys.append(y)
            if last:
                return Solution(np.array(ts), np.array(ys), rejected)
        else:
            rejected += 1
        factor = 0.9 * max(error, 1e-10) ** (-1 / tableau.order)
        h *= min(5.0, max(0.2, factor))
    raise RuntimeError("maximum number of steps exceeded")
