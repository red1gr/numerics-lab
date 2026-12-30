"""Estimate the order of a method from its errors."""

from math import log


def observed_orders(errors, ratio=2):
    """Orders p_k = log(e_k / e_{k+1}) / log(ratio).

    `errors` must come from step sizes that shrink by `ratio` each time.
    """
    return [log(a / b) / log(ratio) for a, b in zip(errors, errors[1:])]
