"""Bisection steps of the Poisson and negative binomial quantiles (design 0021, D6)."""

import math

import torch
from torch import Tensor

from kleros import _math

# Steps without max_stddev: the quantiles at levels in [1e-3, 1 - 1e-3] stay exact up to a
# standard deviation of about 3e7.
DEFAULT_STEPS = 30


def check_count_steps(bisection_steps: int | None, max_stddev: float | None) -> None:
    """Raise ``ValueError`` unless at most one of the two is given, each valid."""
    if bisection_steps is not None and (
        isinstance(bisection_steps, bool)
        or not isinstance(bisection_steps, int)
        or bisection_steps < 1
    ):
        raise ValueError(f"bisection_steps must be an int >= 1, got {bisection_steps!r}")
    if max_stddev is not None and (
        isinstance(max_stddev, bool)
        or not isinstance(max_stddev, int | float)
        or not math.isfinite(max_stddev)
        or max_stddev <= 0
    ):
        raise ValueError(f"max_stddev must be a finite number > 0, got {max_stddev!r}")
    if bisection_steps is not None and max_stddev is not None:
        raise ValueError(
            f"pass bisection_steps or max_stddev, not both; got bisection_steps="
            f"{bisection_steps} and max_stddev={max_stddev:g}. max_stddev derives the steps."
        )


def count_steps(
    bisection_steps: int | None, max_stddev: float | None, q_low: float, q_high: float
) -> int:
    """Return the integer bisection steps for levels in ``[q_low, q_high]``."""
    if bisection_steps is not None:
        return bisection_steps
    if max_stddev is None:
        return DEFAULT_STEPS
    return _math.count_bisection_steps(float(max_stddev), q_low, q_high)


def noise_levels(dtype: torch.dtype) -> tuple[float, float]:
    """Return the widest levels of ``U(0, 1)`` noise in ``dtype``, ``(tiny, 1 - eps / 2)``."""
    info = torch.finfo(dtype)
    return info.tiny, 1 - info.eps / 2


def count_steps_warning(name: str, max_stddev: float | None, stddev: Tensor) -> list[str]:
    """Warn when a standard deviation in ``stddev`` exceeds ``max_stddev``."""
    if max_stddev is None or stddev.numel() == 0:
        return []
    largest = float(stddev.detach().max())
    if not largest > max_stddev:  # also quiet for NaN
        return []
    fix = (
        f"Pass max_stddev={math.ceil(largest)} or larger to the constructor."
        if math.isfinite(largest)
        else "No max_stddev covers it: drop max_stddev, or keep the params finite."
    )
    return [
        f"{name} derives its bisection steps from max_stddev={max_stddev:g}, but params have "
        f"a standard deviation up to {largest:g}: their quantiles and samples can be wrong. " + fix
    ]
