"""Print the measured convergence order of every method."""

from math import cos, e, exp, pi, sin, sqrt

from numerics import (bisection, euler, heun, midpoint, newton,
                      observed_orders, rk4, secant, simpson, trapezoid)

SIZES = [16, 32, 64, 128]


def report(name, errors, theory):
    order = observed_orders(errors)[-1]
    print(f"{name:<10} error={errors[-1]:.2e}  order={order:.2f}  theory={theory}")


def main():
    print("Quadrature: integral of sin on [0, pi]")
    for rule, theory in ((midpoint, 2), (trapezoid, 2), (simpson, 4)):
        report(rule.__name__, [abs(rule(sin, 0, pi, n) - 2) for n in SIZES], theory)

    print("\nODE: y' = y, y(0) = 1, evaluated at t = 1")
    for solver, theory in ((euler, 1), (heun, 2), (rk4, 4)):
        errors = [abs(solver(lambda t, y: y, 0, 1.0, 1, n) - e) for n in SIZES]
        report(solver.__name__, errors, theory)

    print("\nRoots: iterations to solve x^2 = 2")
    f = lambda x: x * x - 2
    runs = {
        "bisection": bisection(f, 1, 2),
        "secant": secant(f, 1, 2),
        "newton": newton(f, lambda x: 2 * x, 1.0),
    }
    for name, iterates in runs.items():
        print(f"{name:<10} iterates={len(iterates):<3} error={abs(iterates[-1] - sqrt(2)):.1e}")


if __name__ == "__main__":
    main()
