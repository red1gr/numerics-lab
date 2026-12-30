import unittest
from math import e, pi, sin, sqrt

from numerics import (bisection, euler, heun, midpoint, newton,
                      observed_orders, rk4, secant, simpson, trapezoid)


def square_minus_two(x):
    return x * x - 2


class RootTests(unittest.TestCase):
    def test_all_methods_find_sqrt_two(self):
        for iterates in (
            bisection(square_minus_two, 1, 2),
            secant(square_minus_two, 1, 2),
            newton(square_minus_two, lambda x: 2 * x, 1.0),
        ):
            self.assertAlmostEqual(iterates[-1], sqrt(2), places=10)

    def test_bisection_needs_a_sign_change(self):
        with self.assertRaises(ValueError):
            bisection(square_minus_two, 2, 3)


class OrderTests(unittest.TestCase):
    def assert_order(self, errors, expected):
        self.assertAlmostEqual(observed_orders(errors)[-1], expected, delta=0.1)

    def test_quadrature_orders(self):
        for rule, order in ((midpoint, 2), (trapezoid, 2), (simpson, 4)):
            with self.subTest(rule=rule.__name__):
                self.assert_order([abs(rule(sin, 0, pi, n) - 2) for n in (32, 64, 128)], order)

    def test_ode_orders(self):
        for solver, order in ((euler, 1), (heun, 2), (rk4, 4)):
            with self.subTest(solver=solver.__name__):
                errors = [abs(solver(lambda t, y: y, 0, 1.0, 1, n) - e) for n in (32, 64, 128)]
                self.assert_order(errors, order)

    def test_simpson_rejects_odd_n(self):
        with self.assertRaises(ValueError):
            simpson(sin, 0, pi, 3)


if __name__ == "__main__":
    unittest.main()
