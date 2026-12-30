"""Regenerate every figure in docs/figures."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb

from numerics import (METHODS, fit_order, newton_basins, solve_adaptive,
                      solve_fixed)

OUT = ROOT / "docs" / "figures"


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def convergence():
    fig, ax = plt.subplots(figsize=(7.5, 5))
    steps = np.array([8, 16, 32, 64, 128, 256])
    for method in METHODS:
        errors = [abs(solve_fixed(lambda t, y: y, (0, 1), 1.0, n, method).y[-1, 0] - np.e)
                  for n in steps]
        slope = fit_order(1 / steps, errors)
        ax.loglog(1 / steps, errors, "o-", label=f"{method.name}: slope {slope:.2f}")
    ax.set(xlabel="step size h", ylabel="error at t = 1",
           title="Global error for y' = y")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    save(fig, "convergence.png")


def stability():
    x, y = np.meshgrid(np.linspace(-5, 2, 500), np.linspace(-4, 4, 500))
    fig, ax = plt.subplots(figsize=(7, 7))
    handles = []
    for i, method in enumerate(METHODS):
        color = f"C{i}"
        ax.contour(x, y, np.abs(method.stability_function(x + 1j * y)), [1], colors=color)
        handles.append(plt.Line2D([], [], color=color, label=method.name))
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set(xlabel="Re(hλ)", ylabel="Im(hλ)", aspect="equal",
           title="Boundaries of the stability regions |R(z)| = 1")
    ax.legend(handles=handles, loc="upper left")
    save(fig, "stability.png")


def arenstorf():
    """A periodic orbit of the restricted three-body problem."""
    mu = 0.012277471
    period = 17.0652165601579625

    def f(_, s):
        x, y, u, v = s
        d1 = ((x + mu) ** 2 + y**2) ** 1.5
        d2 = ((x - 1 + mu) ** 2 + y**2) ** 1.5
        return np.array([
            u, v,
            x + 2 * v - (1 - mu) * (x + mu) / d1 - mu * (x - 1 + mu) / d2,
            y - 2 * u - (1 - mu) * y / d1 - mu * y / d2,
        ])

    y0 = [0.994, 0.0, 0.0, -2.00158510637908252]
    sol = solve_adaptive(f, (0, period), y0, rtol=1e-10, atol=1e-12)
    fig, (orbit, step) = plt.subplots(1, 2, figsize=(12, 5))
    orbit.plot(sol.y[:, 0], sol.y[:, 1], lw=1)
    orbit.plot([-mu, 1 - mu], [0, 0], "ko")
    orbit.set(title="Arenstorf orbit", xlabel="x", ylabel="y", aspect="equal")
    step.semilogy(sol.t[1:], np.diff(sol.t), lw=1)
    step.set(title=f"Adaptive step size ({len(sol.t) - 1} accepted steps)",
             xlabel="t", ylabel="h")
    save(fig, "arenstorf.png")


def basins():
    x, y = np.meshgrid(np.linspace(-1.6, 1.6, 900), np.linspace(-1.6, 1.6, 900))
    roots = np.exp(2j * np.pi * np.arange(5) / 5)
    index, count = newton_basins(lambda z: z**5 - 1, lambda z: 5 * z**4,
                                 roots, x + 1j * y)
    hsv = np.dstack([
        np.clip(index, 0, None) / len(roots),
        np.full(index.shape, 0.65),
        np.where(index < 0, 0, 1 - 0.8 * np.sqrt(count / 50)),
    ])
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(hsv_to_rgb(hsv), extent=(-1.6, 1.6, -1.6, 1.6), origin="lower")
    ax.plot(roots.real, roots.imag, "wo", mec="black")
    ax.set(title="Newton basins of z⁵ − 1", xlabel="Re(z)", ylabel="Im(z)")
    save(fig, "newton_basins.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for figure in (convergence, stability, arenstorf, basins):
        figure()
        print(f"wrote {figure.__name__}")
