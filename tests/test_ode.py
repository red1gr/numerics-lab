import unittest

import numpy as np

from numerics import (DOPRI5, METHODS, RK4, fit_order, rooted_trees,
                      solve_adaptive, solve_fixed, verified_order)


class TheoryTests(unittest.TestCase):
    def test_number_of_rooted_trees(self):
        self.assertEqual([len(rooted_trees(n)) for n in range(1, 7)], [1, 1, 2, 4, 9, 20])

    def test_order_conditions(self):
        for method in METHODS:
            with self.subTest(method=method.name):
                self.assertEqual(verified_order(method), method.order)
        self.assertEqual(verified_order(DOPRI5, DOPRI5.b_hat), 4)

    def test_stability_function_of_rk4(self):
        z = -1.3 + 0.7j
        taylor = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
        self.assertAlmostEqual(complex(RK4.stability_function(z)), taylor, places=13)


class SolverTests(unittest.TestCase):
    def test_observed_orders(self):
        steps = np.array([16, 32, 64, 128])
        for method in METHODS:
            with self.subTest(method=method.name):
                errors = [abs(solve_fixed(lambda t, y: y, (0, 1), 1.0, n, method).y[-1, 0]
                              - np.e) for n in steps]
                self.assertAlmostEqual(fit_order(1 / steps, errors), method.order, delta=0.2)

    def test_adaptive_meets_tolerance_on_a_system(self):
        oscillator = lambda t, y: np.array([y[1], -y[0]])
        sol = solve_adaptive(oscillator, (0, 2 * np.pi), [1, 0], rtol=1e-10, atol=1e-12)
        self.assertEqual(sol.t[-1], 2 * np.pi)
        np.testing.assert_allclose(sol.y[-1], [1, 0], atol=1e-8)

    def test_invalid_arguments(self):
        f = lambda t, y: y
        with self.assertRaises(ValueError):
            solve_fixed(f, (0, 1), 1.0, 0)
        with self.assertRaises(ValueError):
            solve_adaptive(f, (1, 0), 1.0)
        with self.assertRaises(ValueError):
            solve_adaptive(f, (0, 1), 1.0, tableau=RK4)


if __name__ == "__main__":
    unittest.main()
