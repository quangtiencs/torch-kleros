"""Candidate formulas of design 0011: the published CRPS of each family, restated.

Each function is the closed form as its source prints it, written with ``torch.special``
and without any centring. ``accuracy.py`` compares them, and the library's centred forms,
with quadrature. They are the references of "Not adopted (measured)", not library code.
"""

import math

import torch
from torch import Tensor

SQRT_PI = math.sqrt(math.pi)
EULER_GAMMA = 0.5772156649015329


def _phi(z: Tensor) -> Tensor:
    return torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _ndtr(z: Tensor) -> Tensor:
    return torch.special.ndtr(z)


def normal(loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Gneiting and Raftery (2007), equation 21."""
    z = (y - loc) / scale
    return scale * (z * (2 * _ndtr(z) - 1) + 2 * _phi(z) - 1 / SQRT_PI)


def laplace(loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Jordan et al. (2019), appendix A: ``|z| + exp(-|z|) - 3/4``."""
    z = ((y - loc) / scale).abs()
    return scale * (z + torch.exp(-z) - 0.75)


def logistic(loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Jordan et al. (2019): ``z - 2 log F(z) - 1`` with ``F`` the logistic function."""
    z = (y - loc) / scale
    return scale * (z - 2 * torch.log(torch.sigmoid(z)) - 1)


def student_t(loc: Tensor, scale: Tensor, y: Tensor, df: float) -> Tensor:
    """Jordan et al. (2019), for ``df > 1``; the cdf from ``scipy``."""
    import scipy.special as sc
    import scipy.stats as st

    z = (y - loc) / scale
    cdf = torch.as_tensor(st.t.cdf(z.numpy(), df), dtype=z.dtype)
    pdf = torch.as_tensor(st.t.pdf(z.numpy(), df), dtype=z.dtype)
    const = 2 * math.sqrt(df) * sc.beta(0.5, df - 0.5) / ((df - 1) * sc.beta(0.5, df / 2) ** 2)
    return scale * (z * (2 * cdf - 1) + 2 * pdf * (df + z * z) / (df - 1) - const)


def gumbel(loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Jordan et al. (2019): ``-z - 2 Ei(log F(z)) + C - log 2``; ``Ei`` from ``scipy``."""
    import scipy.special as sc

    z = (y - loc) / scale
    ei = torch.as_tensor(sc.expi(-torch.exp(-z).numpy()), dtype=z.dtype)
    return scale * (-z - 2 * ei + EULER_GAMMA - math.log(2.0))


def asymmetric_laplace(loc: Tensor, scale: Tensor, asymmetry: Tensor, y: Tensor) -> Tensor:
    """Jordan et al. (2019), the two-piece exponential with scales ``s1`` and ``s2``."""
    s1, s2 = scale * asymmetry, scale / asymmetry
    d = y - loc
    s = torch.where(d < 0, s1, s2)
    const = (s1**3 + s2**3) / (2 * (s1 + s2) ** 2)
    return d.abs() + 2 * s * s / (s1 + s2) * (torch.exp(-d.abs() / s) - 1) + const


def lognormal(loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Baran and Lerch (2015), equation 4."""
    w = (torch.log(y) - loc) / scale
    mean = torch.exp(loc + 0.5 * scale * scale)
    return y * (2 * _ndtr(w) - 1) - 2 * mean * (
        _ndtr(w - scale) + _ndtr(scale / math.sqrt(2.0)) - 1
    )


def _a(x: Tensor) -> Tensor:
    """Return the integral of ``Phi(t)^2`` from minus infinity to ``x``."""
    finite = torch.isfinite(x)
    xs = torch.where(finite, x, torch.zeros_like(x))
    value = xs * _ndtr(xs) ** 2 + 2 * _ndtr(xs) * _phi(xs) - _ndtr(math.sqrt(2.0) * xs) / SQRT_PI
    return torch.where(finite, value, torch.zeros_like(x))


def censored_normal(loc: Tensor, scale: Tensor, y: Tensor, low: float, high: float) -> Tensor:
    """The normal score minus the integrals beyond the bounds (Jordan et al. 2019)."""
    z = (y.clamp(low, high) - loc) / scale
    lower = torch.full_like(z, -math.inf) if math.isinf(low) else (low - loc) / scale
    upper = torch.full_like(z, math.inf) if math.isinf(high) else (high - loc) / scale
    plain = z * (2 * _ndtr(z) - 1) + 2 * _phi(z) - 1 / SQRT_PI
    return scale * (plain - _a(lower) - _a(-upper)) + (y - y.clamp(low, high)).abs()


def truncated_normal(loc: Tensor, scale: Tensor, y: Tensor, low: float, high: float) -> Tensor:
    """Jordan et al. (2019), the normal truncated to ``[low, high]``."""
    z = (y.clamp(low, high) - loc) / scale
    lower = torch.full_like(z, -math.inf) if math.isinf(low) else (low - loc) / scale
    upper = torch.full_like(z, math.inf) if math.isinf(high) else (high - loc) / scale
    fl, fu = _ndtr(lower), _ndtr(upper)
    mass = fu - fl
    root = math.sqrt(2.0)
    core = (
        z * mass * (2 * _ndtr(z) - fl - fu)
        + 2 * _phi(z) * mass
        - (_ndtr(root * upper) - _ndtr(root * lower)) / SQRT_PI
    )
    return scale * core / mass**2 + (y - y.clamp(low, high)).abs()


def gamma(concentration: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Scheuerer and Moeller (2015), with the two incomplete gamma functions of torch."""
    a, x = concentration, y / scale
    lower, shifted = torch.special.gammainc(a, x), torch.special.gammainc(a + 1, x)
    inv_beta = torch.exp(torch.lgamma(a + 0.5) - torch.lgamma(a)) / SQRT_PI
    return scale * (x * (2 * lower - 1) - a * (2 * shifted - 1) - inv_beta)


def weibull(scale: Tensor, concentration: Tensor, y: Tensor) -> Tensor:
    """Jordan et al. (2019); the lower incomplete gamma function from torch."""
    k = concentration
    t = (y / scale) ** k
    cdf = -torch.expm1(-t)
    first = torch.exp(torch.lgamma(1 + 1 / k))
    lower = torch.special.gammainc(1 + 1 / k, t) * first
    return y * (2 * cdf - 1) - 2 * scale * lower + scale * first * 2 ** (-1 / k)


def beta(proportion: Tensor, concentration: Tensor, y: Tensor) -> Tensor:
    """Taillardat et al. (2016); the incomplete beta functions from ``scipy``."""
    import scipy.special as sc

    a, b = proportion * concentration, (1 - proportion) * concentration
    an, bn, yn = a.numpy(), b.numpy(), y.numpy()
    cdf = torch.as_tensor(sc.betainc(an, bn, yn), dtype=y.dtype)
    shifted = torch.as_tensor(sc.betainc(an + 1, bn, yn), dtype=y.dtype)
    ratio = torch.as_tensor(
        sc.beta(2 * an, 2 * bn) / (an * sc.beta(an, bn) ** 2), dtype=y.dtype
    )
    return y * (2 * cdf - 1) + proportion * (1 - 2 * shifted - 2 * ratio)


def _abs_normal(mean: Tensor, std: Tensor) -> Tensor:
    """Return ``E|N(mean, std^2)|``."""
    z = mean / std
    return mean * torch.erf(z / math.sqrt(2.0)) + 2 * std * _phi(z)


def mixture_normal(logits: Tensor, loc: Tensor, scale: Tensor, y: Tensor) -> Tensor:
    """Grimit et al. (2006), equation 5."""
    w = torch.softmax(logits, -1)
    first = (w * _abs_normal(y[..., None] - loc, scale)).sum(-1)
    pair_mean = loc[..., :, None] - loc[..., None, :]
    pair_std = torch.sqrt(scale[..., :, None] ** 2 + scale[..., None, :] ** 2)
    pairs = w[..., :, None] * w[..., None, :] * _abs_normal(pair_mean, pair_std)
    return first - 0.5 * pairs.sum((-2, -1))


def from_samples(draws: Tensor, other: Tensor, y: Tensor) -> Tensor:
    """Return the estimate ``E|X - y| - E|X - X'| / 2`` from two sets of draws."""
    return (draws - y).abs().mean(0) - 0.5 * (draws - other).abs().mean(0)
