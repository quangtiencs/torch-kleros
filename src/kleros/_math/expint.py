"""The exponential integrals ``E1`` and ``Ein`` in Python floats."""

import math

from kleros._math.basic import EULER_GAMMA

_EIN_FLOAT_SWITCH = 1.0


_E1_CF_FLOAT_STEPS = 80


def _ein_series_float(x: float) -> float:
    """Return ``Ein(x) = sum_k (-1)^(k+1) x^k / (k k!)`` for ``0 <= x <= 4``."""
    out, term, k = 0.0, 1.0, 1
    while True:
        term *= x / k
        add = term / k if k % 2 else -term / k
        out += add
        if abs(add) < 1e-17 * max(abs(out), 1e-300):
            return out
        k += 1


def e1_cf_float(x: float) -> float:
    """Return ``exp(x) E1(x)`` for ``x > 1`` from 80 steps of its continued fraction."""
    f = x + (2 * _E1_CF_FLOAT_STEPS + 1)
    for k in range(_E1_CF_FLOAT_STEPS, 0, -1):
        f = x + (2 * k - 1) - k * k / f
    return 1 / f


def ein_float(x: float) -> float:
    """Return ``Ein(x) = E1(x) + log x + gamma`` for ``x >= 0`` in Python."""
    if x <= 4.0:
        return _ein_series_float(x)
    return math.log(x) + EULER_GAMMA + math.exp(-x) * e1_cf_float(x)


def e1_float(x: float) -> float:
    """Return the exponential integral ``E1(x)`` for ``x > 0`` in Python."""
    if x <= _EIN_FLOAT_SWITCH:
        return _ein_series_float(x) - EULER_GAMMA - math.log(x)
    return math.exp(-x) * e1_cf_float(x)
