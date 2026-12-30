"""Nonlinear equations."""

import numpy as np


def newton(f, df, x0, tol=1e-12, max_iter=50):
    """Return the list of Newton iterates for a real or complex start."""
    iterates = [x0]
    for _ in range(max_iter):
        x = iterates[-1]
        fx = f(x)
        if fx == 0:
            return iterates
        slope = df(x)
        if slope == 0:
            raise ZeroDivisionError("derivative vanished")
        iterates.append(x - fx / slope)
        if abs(iterates[-1] - x) <= tol * max(1, abs(iterates[-1])):
            return iterates
    raise RuntimeError("Newton's method did not converge")


def newton_basins(f, df, roots, grid, max_iter=50, tol=1e-6):
    """Run Newton's method from every point of a complex grid.

    Returns the index of the root each point reached (-1 if none) and the
    number of iterations it took.
    """
    z = np.array(grid, dtype=complex)
    roots = np.asarray(roots, dtype=complex)
    index = np.full(z.shape, -1)
    count = np.full(z.shape, max_iter)
    for i in range(max_iter + 1):
        for k, root in enumerate(roots):
            hit = (index < 0) & (np.abs(z - root) < tol)
            index[hit], count[hit] = k, i
        active = index < 0
        if i == max_iter or not active.any():
            break
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            z[active] -= f(z[active]) / df(z[active])
    return index, count
