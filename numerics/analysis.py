"""Convergence analysis."""

import numpy as np


def fit_order(h, errors, floor=1e-13):
    """Least-squares slope of log(error) against log(h).

    Errors at or below `floor` are dominated by round-off and are ignored.
    """
    h, errors = np.asarray(h, float), np.asarray(errors, float)
    keep = errors > floor
    if keep.sum() < 2:
        raise ValueError("need at least two errors above the round-off floor")
    return float(np.polyfit(np.log(h[keep]), np.log(errors[keep]), 1)[0])
