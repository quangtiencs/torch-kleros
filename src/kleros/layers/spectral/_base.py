"""Shared code of the spectral layers: argument checks and the soft normalisation."""

import math

import torch
from torch import Tensor

# Power-iteration steps run when a layer is built or its weights are reset, so that the
# first forward pass already uses an accurate estimate of the spectral norm (as torch's
# spectral_norm does).
INIT_ITERATIONS = 15


def check_coeff(name: str, coeff: object) -> float:
    """Return ``coeff`` as a float, or raise if it is not positive and finite."""
    if (
        isinstance(coeff, bool)
        or not isinstance(coeff, int | float)
        or not math.isfinite(coeff)
        or coeff <= 0
    ):
        raise ValueError(
            f"{name} needs a finite coeff > 0, the bound on its Lipschitz constant, got "
            f"{coeff!r}; for example coeff=0.95 in residual blocks, coeff=3.0 in a deep "
            "convolutional network"
        )
    return float(coeff)


def check_iterations(name: str, n_power_iterations: object) -> int:
    """Return ``n_power_iterations``, or raise if it is not an int >= 1."""
    if (
        isinstance(n_power_iterations, bool)
        or not isinstance(n_power_iterations, int)
        or n_power_iterations < 1
    ):
        raise ValueError(
            f"{name} needs an int n_power_iterations >= 1, got {n_power_iterations!r}; "
            "1 is enough, because the estimate is refined at every training step"
        )
    return n_power_iterations


def check_size(name: str, label: str, size: object) -> int:
    """Return ``size``, or raise if it is not an int >= 1."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"{name} needs an int {label} >= 1, got {size!r}")
    return size


def compute_dtype(weight: Tensor) -> torch.dtype:
    """Return the dtype of the norm estimate: the weight's, at least float32."""
    return torch.promote_types(weight.dtype, torch.float32)


def soft_scale(sigma: Tensor, coeff: float) -> Tensor:
    """Return ``max(1, sigma / coeff)``, the divisor of the weight."""
    return torch.clamp(sigma / coeff, min=1.0)
