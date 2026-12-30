"""Numerical analysis with verifiable theory."""

from .analysis import fit_order
from .ode import Solution, solve_adaptive, solve_fixed
from .quadrature import gauss_legendre, gauss_legendre_rule, romberg, trapezoid
from .roots import newton, newton_basins
from .tableaux import (DOPRI5, EULER, HEUN, KUTTA3, METHODS, RK4, Tableau,
                       rooted_trees, verified_order)

__all__ = [
    "fit_order",
    "Solution", "solve_adaptive", "solve_fixed",
    "gauss_legendre", "gauss_legendre_rule", "romberg", "trapezoid",
    "newton", "newton_basins",
    "Tableau", "METHODS", "EULER", "HEUN", "KUTTA3", "RK4", "DOPRI5",
    "rooted_trees", "verified_order",
]
