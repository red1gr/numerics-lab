"""Explicit Runge-Kutta methods as Butcher tableaux, with their theory."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from math import prod

import numpy as np


@dataclass(frozen=True)
class Tableau:
    """An explicit Runge-Kutta method, optionally with an embedded estimator."""

    name: str
    a: tuple
    b: tuple
    order: int
    b_hat: tuple | None = None

    @property
    def stages(self):
        return len(self.b)

    @property
    def matrix(self):
        """The s x s strictly lower triangular matrix A."""
        out = np.zeros((self.stages, self.stages))
        for i, row in enumerate(self.a):
            out[i, : len(row)] = row
        return out

    @property
    def nodes(self):
        """The abscissae c, given by the row sums of A."""
        return self.matrix.sum(axis=1)

    def stability_function(self, z):
        """R(z) such that y_{n+1} = R(h*lambda) y_n for y' = lambda*y."""
        z = np.asarray(z, dtype=complex)
        a, b = self.matrix, np.array(self.b)
        power, total, term = np.ones(self.stages), np.ones_like(z), np.ones_like(z)
        # A is nilpotent, so the Neumann series for (I - zA)^-1 is finite.
        for _ in range(self.stages):
            term = term * z
            total = total + term * (b @ power)
            power = a @ power
        return total


@lru_cache(maxsize=None)
def rooted_trees(n):
    """All unlabelled rooted trees with n vertices, as nested tuples."""
    if n == 1:
        return ((),)
    smaller = [(size, tree) for size in range(1, n) for tree in rooted_trees(size)]
    found = []
    for count in range(1, n):
        for children in combinations_with_replacement(smaller, count):
            if sum(size for size, _ in children) == n - 1:
                found.append(tuple(tree for _, tree in children))
    return tuple(found)


def _size(tree):
    return 1 + sum(map(_size, tree))


def _density(tree):
    return _size(tree) * prod(map(_density, tree))


def _weights(a, tree):
    out = np.ones(len(a))
    for child in tree:
        out = out * (a @ _weights(a, child))
    return out


def verified_order(tableau, weights=None, max_order=6, tol=1e-12):
    """Largest p satisfying Butcher's order conditions b.Phi(t) = 1/gamma(t)."""
    a = tableau.matrix
    b = np.array(tableau.b if weights is None else weights)
    for order in range(1, max_order + 1):
        for tree in rooted_trees(order):
            if abs(b @ _weights(a, tree) - 1 / _density(tree)) > tol:
                return order - 1
    return max_order


EULER = Tableau("Euler", ((),), (1,), 1)

HEUN = Tableau("Heun", ((), (1,)), (1 / 2, 1 / 2), 2)

KUTTA3 = Tableau("Kutta 3", ((), (1 / 2,), (-1, 2)), (1 / 6, 2 / 3, 1 / 6), 3)

RK4 = Tableau(
    "RK4", ((), (1 / 2,), (0, 1 / 2), (0, 0, 1)), (1 / 6, 1 / 3, 1 / 3, 1 / 6), 4
)

_DOPRI_B = (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0)

DOPRI5 = Tableau(
    "Dormand-Prince 5(4)",
    (
        (),
        (1 / 5,),
        (3 / 40, 9 / 40),
        (44 / 45, -56 / 15, 32 / 9),
        (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
        (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
        _DOPRI_B[:6],
    ),
    _DOPRI_B,
    5,
    b_hat=(5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200,
           187 / 2100, 1 / 40),
)

METHODS = (EULER, HEUN, KUTTA3, RK4, DOPRI5)
