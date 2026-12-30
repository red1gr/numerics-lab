"""Root finding. Each function returns the list of iterates, last one best."""


def bisection(f, a, b, tol=1e-12, max_iter=200):
    fa, fb = f(a), f(b)
    if fa == 0:
        return [a]
    if fb == 0:
        return [b]
    if (fa > 0) == (fb > 0):
        raise ValueError("f(a) and f(b) must have opposite signs")
    iterates = []
    for _ in range(max_iter):
        m = (a + b) / 2
        fm = f(m)
        iterates.append(m)
        if fm == 0 or (b - a) / 2 < tol:
            return iterates
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    raise RuntimeError("bisection did not converge")


def newton(f, df, x0, tol=1e-12, max_iter=50):
    iterates = [x0]
    x = x0
    for _ in range(max_iter):
        fx = f(x)
        if fx == 0:
            return iterates
        slope = df(x)
        if slope == 0:
            raise ZeroDivisionError("derivative vanished")
        step = fx / slope
        x -= step
        iterates.append(x)
        if abs(step) < tol:
            return iterates
    raise RuntimeError("Newton's method did not converge")


def secant(f, x0, x1, tol=1e-12, max_iter=100):
    iterates = [x0, x1]
    f0, f1 = f(x0), f(x1)
    for _ in range(max_iter):
        if f1 == 0:
            return iterates
        if f1 == f0:
            raise ZeroDivisionError("flat secant line")
        x0, x1 = x1, x1 - f1 * (x1 - x0) / (f1 - f0)
        f0, f1 = f1, f(x1)
        iterates.append(x1)
        if abs(x1 - x0) < tol:
            return iterates
    raise RuntimeError("secant method did not converge")
