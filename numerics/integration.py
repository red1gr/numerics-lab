"""Composite quadrature rules on [a, b] with n subintervals."""


def _step(a, b, n):
    if n < 1:
        raise ValueError("n must be at least 1")
    return (b - a) / n


def midpoint(f, a, b, n):
    h = _step(a, b, n)
    return h * sum(f(a + (i + 0.5) * h) for i in range(n))


def trapezoid(f, a, b, n):
    h = _step(a, b, n)
    return h * ((f(a) + f(b)) / 2 + sum(f(a + i * h) for i in range(1, n)))


def simpson(f, a, b, n):
    h = _step(a, b, n)
    if n % 2:
        raise ValueError("Simpson's rule needs an even n")
    odd = sum(f(a + i * h) for i in range(1, n, 2))
    even = sum(f(a + i * h) for i in range(2, n, 2))
    return h / 3 * (f(a) + f(b) + 4 * odd + 2 * even)
