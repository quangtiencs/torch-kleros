"""CRPS of the two-piece (Fernandez-Steel) Student's t: centred form and the naive one.

Plain functions of ``loc``, ``scale``, ``asymmetry`` (gamma), the target ``y`` and the fixed
``df``, in original units. Not library code: a prototype to measure.

With ``p = 1 / (1 + gamma^2)``, ``Z = -|T| / gamma`` with probability ``p`` and
``Z = gamma |T|`` otherwise, ``T`` a standard Student's t. With ``z = (y - loc) / scale``
and, on the side of ``z``, the half-scale ``s`` (``gamma`` above ``loc``, ``1 / gamma``
below), the side's probability ``w`` (``1 - p`` above, ``p`` below) and ``x = z / s``:

    CRPS / scale = z (2F(z) - 1) + 2 s w K1 expm1(-(nu - 1) / 2 log1p(x^2 / nu))
                   + 2 K0 (p^2 / gamma + (1 - p)^2 gamma)

with ``K1 = E|T| = 2 nu c / (nu - 1)`` and ``K0`` the Student's t score at its centre.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros.layers.heads.student_t import crps_constants, standard_cdf, standard_log_tail

# Below this |x| the odd part 2 T(|x|) - 1 comes from its series, as in student_t.py.
_CRPS_SERIES = 1e-3


def check_df(df: float) -> tuple[float, float]:
    """Return ``K1, K0``, or raise the proposed error for ``df <= 1``."""
    if not df > 1:
        raise ValueError(
            f"the CRPS of IndependentSkewStudentT needs df > 1, where the mean exists; "
            f"got df={df!r}. Use df > 1, or train with kleros.losses.NLLLoss(head)"
        )
    k1, k0 = crps_constants(df)
    assert k1 is not None
    return k1, k0


def centred(loc: Tensor, scale: Tensor, g: Tensor, y: Tensor, df: float) -> Tensor:
    k1, k0 = check_df(df)
    nu = df
    log_c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
    density = math.exp(log_c)
    t = torch.log(g)
    log_p, log_q = -F.softplus(2 * t), -F.softplus(-2 * t)  # p and 1 - p
    diff = y - loc
    z = diff / scale
    right = z >= 0
    # the side of the target: half-scale s = exp(+-t), probability w, standard x = z / s
    log_sw = torch.where(right, t + log_q, log_p - t)  # log(s w)
    w = torch.where(right, torch.exp(log_q), torch.exp(log_p))
    x = torch.where(right, z / g, z * g)
    ax = x.abs()
    small = ax < _CRPS_SERIES
    xs = torch.where(small, torch.ones_like(ax), ax)
    series = 2 * density * ax * (1 - (nu + 1) / (6 * nu) * ax * ax)
    # The tail from standard_log_tail: the Chebyshev form of design 0021 where it has
    # coefficients (float32 up to df ~ 1900, float64 up to ~ 270), cheaper and three times
    # more accurate in float32 than the series of betainc that standard_tail uses below
    # df = 10 (absolute error 1.0e-7 against 3.8e-7 at df = 3, explore/tail_accuracy.py).
    tail = torch.exp(standard_log_tail(xs, nu))
    odd = torch.where(small, series, 1 - 2 * tail)  # 2 T(|x|) - 1
    # 2F(z) - 1 = (2p - 1) +- 2 w odd, with 2p - 1 = -tanh(log gamma)
    two_f = -torch.tanh(t) + torch.where(right, 2 * w * odd, -2 * w * odd)
    spread = 2 * torch.exp(log_sw) * k1 * torch.expm1(-(nu - 1) / 2 * torch.log1p(x * x / nu))
    centre = 2 * k0 * (torch.exp(2 * log_p - t) + torch.exp(2 * log_q + t))
    return (diff * two_f + scale * (spread + centre)).clamp(min=0.0)


def naive(loc: Tensor, scale: Tensor, g: Tensor, y: Tensor, df: float) -> Tensor:
    """The two-piece decomposition with the published Student's t score (Jordan et al.).

    ``scale ((2p - 1) z + (2 s^2 / S) CRPS_t(z / s) + 2 (s'^2 - 1) K0 / S)``, ``S = gamma
    + 1/gamma``, ``s'`` the other half-scale, and ``CRPS_t(x) = x (2T(x) - 1)
    + 2 t(x) (nu + x^2) / (nu - 1) - 2 sqrt(nu) B(1/2, nu - 1/2) / ((nu - 1) B(1/2, nu/2)^2)``.
    """
    _, k0 = check_df(df)
    nu = df
    log_c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
    lbeta = lambda a, b: math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)  # noqa: E731
    const = 2 * math.sqrt(nu) * math.exp(lbeta(0.5, nu - 0.5) - 2 * lbeta(0.5, nu / 2)) / (nu - 1)
    z = (y - loc) / scale
    s1, s2 = 1 / g, g
    big_s = s1 + s2
    p = s1 / big_s
    right = z >= 0
    s = torch.where(right, s2, s1)
    other = torch.where(right, s1, s2)
    x = z / s
    pdf = math.exp(log_c) * torch.pow(1 + x * x / nu, -(nu + 1) / 2)
    crps_t = x * (2 * standard_cdf(x, nu) - 1) + 2 * pdf * (nu + x * x) / (nu - 1) - const
    return scale * ((2 * p - 1) * z + 2 * s * s / big_s * crps_t + 2 * (other * other - 1) * k0 / big_s)
