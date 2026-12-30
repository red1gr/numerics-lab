"""Fixed-step solvers for y' = f(t, y). Each returns y at t1."""


def _solve(step, f, t0, y0, t1, n):
    if n < 1:
        raise ValueError("n must be at least 1")
    h = (t1 - t0) / n
    y = y0
    for i in range(n):
        y = step(f, t0 + i * h, y, h)
    return y


def _euler_step(f, t, y, h):
    return y + h * f(t, y)


def _heun_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h, y + h * k1)
    return y + h * (k1 + k2) / 2


def _rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h * k1 / 2)
    k3 = f(t + h / 2, y + h * k2 / 2)
    k4 = f(t + h, y + h * k3)
    return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def euler(f, t0, y0, t1, n):
    return _solve(_euler_step, f, t0, y0, t1, n)


def heun(f, t0, y0, t1, n):
    return _solve(_heun_step, f, t0, y0, t1, n)


def rk4(f, t0, y0, t1, n):
    return _solve(_rk4_step, f, t0, y0, t1, n)
