"""Candidate formulas of design 0013: a Student-t head with one learned df per element.

Not library code. ``nu_from_theta`` is the bounded log link, ``log_norm`` the normalising
constant with its series for large ``nu``, ``scale_from`` the three scale links that the
design compares: A (the network gives ``scale``), B (it gives ``stddev``) and C (it gives
``s`` with ``scale = s * nu / (nu + 1)``, orthogonal to ``nu``).
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

NU_MIN = 2.0
NU_MAX = 1000.0
DELTA = 1e-6
SERIES_FROM = 20.0
THETA_MAX = math.log(NU_MAX - NU_MIN - DELTA)


def nu_from_theta(theta: Tensor) -> Tensor:
    """Return ``nu`` in ``(NU_MIN + DELTA, NU_MAX)``, log-linear below the soft ceiling."""
    theta_eff = THETA_MAX - F.softplus(THETA_MAX - theta)
    return NU_MIN + DELTA + torch.exp(theta_eff)


def theta_from_nu(nu: float) -> float:
    """Return the ``theta`` that gives ``nu`` (inverse of :func:`nu_from_theta`)."""
    theta_eff = math.log(nu - NU_MIN - DELTA)
    # theta_eff = THETA_MAX - softplus(THETA_MAX - theta)  =>  invert the softplus
    gap = THETA_MAX - theta_eff
    return THETA_MAX - math.log(math.expm1(gap))


def log_norm(nu: Tensor) -> Tensor:
    """Return ``lgamma((nu+1)/2) - lgamma(nu/2) - log(nu pi)/2``, series for large ``nu``."""
    big = nu >= SERIES_FROM
    nu_small = torch.where(big, torch.full_like(nu, 2.0), nu)
    nu_big = torch.where(big, nu, torch.full_like(nu, SERIES_FROM))
    direct = (
        torch.lgamma((nu_small + 1) / 2)
        - torch.lgamma(nu_small / 2)
        - 0.5 * torch.log(nu_small * math.pi)
    )
    r = 1 / nu_big
    series = -0.5 * math.log(2 * math.pi) + r * (-0.25 + r * r * (1 / 24 - r * r / 20))
    return torch.where(big, series, direct)


def log_prob(y: Tensor, loc: Tensor, scale: Tensor, nu: Tensor) -> Tensor:
    """Return the Student-t log density, the form of the fixed-df head with a tensor ``nu``."""
    z = (y - loc) / scale
    return log_norm(nu) - torch.log(scale) - (nu + 1) / 2 * torch.log1p(z * z / nu)


def scale_from(link: str, positive: Tensor, nu: Tensor) -> Tensor:
    """Return ``scale`` from the positive network output under link A, B or C."""
    if link == "A":
        return positive
    if link == "B":
        return positive * torch.sqrt((nu - 2) / nu)
    if link == "C":
        return positive * nu / (nu + 1)
    raise ValueError(f"link must be 'A', 'B' or 'C', got {link!r}")
