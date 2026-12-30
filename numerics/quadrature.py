"""Quadrature on a finite interval."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=64)
def gauss_legendre_rule(n):
    """Nodes and weights of the n-point rule on [-1, 1].

    The nodes are the roots of the Legendre polynomial P_n, found by Newton's
    method from the Chebyshev-like initial guess.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    x = np.cos(np.pi * (np.arange(n) + 0.75) / (n + 0.5))
    for _ in range(100):
        previous, current = np.ones(n), x.copy()
        for k in range(2, n + 1):
            previous, current = current, ((2 * k - 1) * x * current - (k - 1) * previous) / k
        derivative = n * (x * current - previous) / (x * x - 1)
        step = current / derivative
        x = x - step
        if np.max(np.abs(step)) < 1e-15:
            break
    weights = 2 / ((1 - x * x) * derivative**2)
    order = np.argsort(x)
    x, weights = x[order], weights[order]
    x.setflags(write=False)
    weights.setflags(write=False)
    return x, weights


def gauss_legendre(f, a, b, n):
    """Exact for polynomials of degree at most 2n - 1. `f` must accept arrays."""
    x, w = gauss_legendre_rule(n)
    mid, half = (a + b) / 2, (b - a) / 2
    return float(half * np.sum(w * f(mid + half * x)))


def trapezoid(f, a, b, n):
    """Composite trapezoidal rule with n subintervals. `f` must accept arrays."""
    y = f(np.linspace(a, b, n + 1))
    return float((b - a) / n * (np.sum(y) - (y[0] + y[-1]) / 2))


def romberg(f, a, b, tol=1e-12, max_levels=20):
    """Richardson extrapolation of the trapezoidal rule."""
    row = [trapezoid(f, a, b, 1)]
    for level in range(1, max_levels):
        new = [trapezoid(f, a, b, 2**level)]
        for j, coarse in enumerate(row, start=1):
            new.append(new[-1] + (new[-1] - coarse) / (4**j - 1))
        if level >= 3 and abs(new[-1] - row[-1]) <= tol * max(1, abs(new[-1])):
            return new[-1]
        row = new
    raise RuntimeError("Romberg integration did not converge")
