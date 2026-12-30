# numerics-lab

[![CI](https://github.com/red1gr/numerics-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/red1gr/numerics-lab/actions/workflows/ci.yml)

A small numerical analysis library where the theory is checked by code: order conditions, convergence rates and stability regions are computed, not just quoted.

![Newton basins of z^5 - 1](docs/figures/newton_basins.png)

## What it is for

- **Learning:** see why RK4 is fourth order, and what limits the step size.
- **Experimenting:** define your own Butcher tableau, then verify its order and compute its stability function.
- **Solving small problems:** integrate ODE systems with error control, compute integrals and find roots.

It is meant for study and experiments. For production work, use SciPy.

## Install

```bash
git clone https://github.com/red1gr/numerics-lab.git
cd numerics-lab
pip install ".[figures]"
```

Needs Python 3.10 or newer and NumPy. Matplotlib is only needed for the figures.

## Usage

Solve `y' = -2ty`, `y(0) = 1` with adaptive step size:

```python
from numerics import solve_adaptive

solution = solve_adaptive(lambda t, y: -2 * t * y, (0, 2), 1.0)
print(solution.y[-1, 0])  # close to exp(-4)
```

Integrate, and check the order of a method of your own:

```python
import numpy as np
from numerics import Tableau, gauss_legendre, romberg, verified_order

gauss_legendre(np.exp, 0, 1, 5)
romberg(np.exp, 0, 1)

ralston = Tableau("Ralston", ((), (2 / 3,)), (1 / 4, 3 / 4), order=2)
verified_order(ralston)  # 2
```

## The mathematics

### Runge-Kutta methods

An s-stage explicit method for $y' = f(t, y)$ computes

$$k_i = f\Big(t_n + c_i h,\; y_n + h \sum_{j<i} a_{ij} k_j\Big), \qquad y_{n+1} = y_n + h \sum_{i=1}^{s} b_i k_i$$

The coefficients $(A, b, c)$ form its **Butcher tableau**. Included: Euler, Heun, Kutta's third-order method, RK4 and Dormand-Prince 5(4).

### Order conditions

A method has order at least $p$ exactly when, for every rooted tree $\tau$ with at most $p$ vertices,

$$b^{\top} \Phi(\tau) = \frac{1}{\gamma(\tau)}$$

where $\Phi$ is the elementary weight and $\gamma$ the tree density. `verified_order` generates the trees and checks each condition in floating point, up to order 6. There are 1, 1, 2, 4, 9 and 20 trees with 1 to 6 vertices.

### Convergence

The global error of an order $p$ method behaves like $C h^p$, so it is a line of slope $p$ on log-log axes. `fit_order` measures that slope by least squares and discards errors at round-off level.

![Convergence of the Runge-Kutta methods](docs/figures/convergence.png)

### Stability

Applied to $y' = \lambda y$, a method gives $y_{n+1} = R(h\lambda)\, y_n$ with

$$R(z) = 1 + z\, b^{\top} (I - zA)^{-1} \mathbf{1}$$

The numerical solution does not grow when $|R(h\lambda)| \le 1$. Every explicit method has a bounded stability region, which is why stiff problems force tiny steps.

![Stability regions](docs/figures/stability.png)

### Adaptive step size

Dormand-Prince gives fifth- and fourth-order results from shared stages. Their difference estimates the local error $\varepsilon$, scaled by `atol + rtol * |y|`. A step is accepted when $\varepsilon \le 1$, and the step size is then multiplied by $0.9\,\varepsilon^{-1/5}$, limited to the range 0.2 to 5.

The Arenstorf orbit, a periodic solution of the restricted three-body problem, shows why this matters: the step shrinks sharply near the smaller body.

![Arenstorf orbit and step sizes](docs/figures/arenstorf.png)

### Quadrature

- **Gauss-Legendre:** the nodes are the roots of $P_n$, found by Newton's method. The $n$-point rule is exact for polynomials of degree $2n - 1$.
- **Romberg:** Richardson extrapolation removes successive even powers of $h$ from the trapezoidal error.

### Newton's method

$$z_{k+1} = z_k - \frac{f(z_k)}{f'(z_k)}$$

Convergence is quadratic near a simple root. Globally it is far less tame: for $z^5 - 1$, the boundaries between basins of attraction are fractal (the picture at the top). Darker points need more iterations.

## Project layout

| Path                      | Contents                                 |
| ------------------------- | ---------------------------------------- |
| `numerics/tableaux.py`    | Butcher tableaux, rooted trees, `R(z)`   |
| `numerics/ode.py`         | Fixed-step and adaptive solvers          |
| `numerics/quadrature.py`  | Gauss-Legendre, trapezoid, Romberg       |
| `numerics/roots.py`       | Newton's method and basins of attraction |
| `numerics/analysis.py`    | Convergence order fitting                |
| `scripts/make_figures.py` | Regenerates every figure                 |
| `tests/`                  | Unit tests                               |

## Development

```bash
python -m unittest -v
python scripts/make_figures.py
```

## License

[Apache 2.0](LICENSE)
