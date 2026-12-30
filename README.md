# numerics-lab

Classical numerical methods in plain Python. Experiments measure the convergence order of the quadrature and ODE methods against theory, and compare how many iterates the root finders need.

## Methods

| Topic       | Methods                     | Theoretical order |
| ----------- | --------------------------- | ----------------- |
| Roots       | bisection, secant, Newton   | 1, about 1.618, 2 |
| Quadrature  | midpoint, trapezoid, Simpson | 2, 2, 4          |
| ODE solvers | Euler, Heun, RK4            | 1, 2, 4           |

Root-finding orders assume a simple root and a good enough starting point. Bisection's error bound halves at each step.

## Measuring the order

If the error behaves like `C h^p`, then halving `h` divides it by `2^p`, so

```
p ≈ log2(e(h) / e(h/2))
```

## Results

Errors at n = 128, from `python experiments.py`:

| Method    | Error    | Measured order | Theory |
| --------- | -------- | -------------- | ------ |
| midpoint  | 5.02e-05 | 2.00           | 2      |
| trapezoid | 1.00e-04 | 2.00           | 2      |
| Simpson   | 4.03e-09 | 4.00           | 4      |
| Euler     | 1.05e-02 | 0.99           | 1      |
| Heun      | 2.75e-05 | 1.99           | 2      |
| RK4       | 8.38e-11 | 3.99           | 4      |

Quadrature integrates `sin` on `[0, π]`. The ODE is `y' = y`, `y(0) = 1`, evaluated at `t = 1`.

## Run it

Needs Python 3.10 or newer, with no dependencies.

```bash
python experiments.py
python -m unittest -v
```

## License

[Apache 2.0](LICENSE)
