import unittest

import numpy as np

from numerics import (gauss_legendre, gauss_legendre_rule, newton,
                      newton_basins, romberg)


class QuadratureTests(unittest.TestCase):
    def test_rule_matches_numpy(self):
        for n in (1, 2, 5, 20, 64):
            with self.subTest(n=n):
                expected = np.polynomial.legendre.leggauss(n)
                np.testing.assert_allclose(gauss_legendre_rule(n), expected, atol=1e-13)

    def test_exactness_degree(self):
        n = 4
        for degree in range(2 * n):
            exact = (1 - (-1) ** (degree + 1)) / (degree + 1)
            self.assertAlmostEqual(gauss_legendre(lambda x: x**degree, -1, 1, n), exact)
        self.assertGreater(abs(gauss_legendre(lambda x: x**8, -1, 1, n) - 2 / 9), 1e-3)

    def test_romberg(self):
        self.assertAlmostEqual(romberg(np.exp, 0, 1), np.e - 1, places=12)


class RootTests(unittest.TestCase):
    def test_newton_converges_quadratically(self):
        xs = newton(lambda x: x * x - 2, lambda x: 2 * x, 1.0)
        e = [abs(x - np.sqrt(2)) for x in xs[1:4]]
        self.assertLess(e[1], e[0] ** 2)
        self.assertLess(e[2], e[1] ** 2)

    def test_basins(self):
        index, count = newton_basins(lambda z: z**2 - 1, lambda z: 2 * z,
                                     [1, -1], np.array([2, -2, 0]))
        self.assertEqual(index.tolist(), [0, 1, -1])
        self.assertLess(count[0], 10)


if __name__ == "__main__":
    unittest.main()
