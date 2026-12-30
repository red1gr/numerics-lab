"""Classical numerical methods with measurable convergence orders."""

from .convergence import observed_orders
from .integration import midpoint, simpson, trapezoid
from .ode import euler, heun, rk4
from .roots import bisection, newton, secant

__all__ = [
    "bisection", "newton", "secant",
    "midpoint", "trapezoid", "simpson",
    "euler", "heun", "rk4",
    "observed_orders",
]
