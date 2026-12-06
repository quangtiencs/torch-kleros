"""Candidate formulas of design 0010: a piecewise-linear quantile function with two tails.

Prototype code, not library code. A distribution is given by its quantile function

    Q(a) = k_1 + s_l log(a / a_1)                       a <  a_1          (left tail)
    Q(a) = k_i + (k_{i+1} - k_i) (a - a_i) / (a_{i+1} - a_i)   a_i <= a <= a_{i+1}
    Q(a) = k_K - s_r log((1 - a) / (1 - a_K))           a >  a_K          (right tail)

with levels ``a_1 < ... < a_K`` and knots ``k_1 < ... < k_K``. Two parameterisations:

- ``fixed_params``: the levels are constants of the head and the network predicts the
  knots (an anchor and positive gaps) and the two tail scales (the incremental quantile
  function of Park et al. 2022 with one linear piece per interval).
- ``learned_params``: the network predicts the levels too (softmax spacings on [0, 1]) and
  the slope of every piece, with no tails (the spline quantile function of Gasthaus et al.
  2019, as ``gluonts.torch.distributions.PiecewiseLinear``).

Every function takes a ``Spline``; ``levels[..., 0] = 0`` or ``levels[..., -1] = 1`` means
that the tail is absent. A first version passed the knots and took their differences as the
gaps: in float32 two knots a gap of ``min_positive`` apart round to the same number, and
the CRPS was 0/0 (design 0010, A3). The gaps are therefore kept, and every formula works
with ``y - anchor`` and the offsets of the knots from the anchor.
"""

import math
from statistics import NormalDist
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

_N = NormalDist()


def default_levels(num_knots: int) -> tuple[float, ...]:
    """Levels spread evenly in the normal score between 0.01 and 0.99, the median included."""
    if num_knots % 2 == 0 or num_knots < 3:
        raise ValueError("num_knots must be odd and >= 3")
    z_max = _N.inv_cdf(0.99)
    half = num_knots // 2
    return tuple(_N.cdf(z_max * i / half) for i in range(-half, half + 1))


def uniform_levels(num_knots: int, lo: float = 0.05) -> tuple[float, ...]:
    """Levels spread evenly in probability between ``lo`` and ``1 - lo``."""
    return tuple(lo + (1 - 2 * lo) * i / (num_knots - 1) for i in range(num_knots))


def normal_reference(levels: tuple[float, ...]) -> tuple[list[float], float, float]:
    """Gaps and tail scales of the standard normal at ``levels``.

    The tail scales make the density continuous at the outer knots:
    ``a_1 / s_l = phi(z_1)``.
    """
    z = [_N.inv_cdf(a) for a in levels]
    gaps = [b - a for a, b in zip(z[:-1], z[1:], strict=True)]
    left = levels[0] / _N.pdf(z[0])
    right = (1 - levels[-1]) / _N.pdf(z[-1])
    return gaps, left, right


class Spline(NamedTuple):
    """A quantile function: an anchor, the offsets of the knots from it, gaps and tails.

    ``anchor [...]`` is one knot; ``offsets [..., K]`` are the knots minus the anchor,
    summed from the gaps and never recovered from the knots; ``gaps [..., K - 1]`` are the
    differences of consecutive knots; ``levels`` is ``[K]`` or ``[..., K]``.
    """

    anchor: Tensor
    offsets: Tensor
    gaps: Tensor
    levels: Tensor
    s_l: Tensor
    s_r: Tensor

    def double(self) -> "Spline":
        return Spline(*(t.double() for t in self))

    def float(self) -> "Spline":
        return Spline(*(t.float() for t in self))

    @property
    def knots(self) -> Tensor:
        return self.anchor[..., None] + self.offsets


def fixed_params(
    raw: Tensor,
    levels: tuple[float, ...],
    *,
    min_positive: float = 1e-6,
    reference: bool = True,
    loc: float = 0.0,
    scale: float = 1.0,
) -> Spline:
    """Map raw ``[..., K + 2]`` to a quantile function with fixed levels.

    Layout: ``[anchor, gap_1 .. gap_{K-1}, left, right]``. The anchor is the knot whose level
    is nearest to 0.5; the knots above it add the gaps and the knots below subtract them, so
    a gap moves only the knots further out. With ``reference=True`` every positive value is
    multiplied by the standard normal's, so that raw = 0 is the normal with scale
    ``softplus(0)``, as ``IndependentNormal`` at raw = 0. ``loc`` and ``scale`` are the
    standardisation statistics: the anchor has the role location, the rest the role scale.
    """
    k = len(levels)
    m = min(range(k), key=lambda i: abs(levels[i] - 0.5))
    gaps = F.softplus(raw[..., 1:k]) + min_positive
    tails = F.softplus(raw[..., k:]) + min_positive
    if reference:
        ref_gaps, ref_l, ref_r = normal_reference(levels)
        gaps = gaps * torch.tensor(ref_gaps, dtype=raw.dtype, device=raw.device)
        tails = tails * torch.tensor([ref_l, ref_r], dtype=raw.dtype, device=raw.device)
    gaps, tails = scale * gaps, scale * tails
    up = torch.cumsum(gaps[..., m:], -1)
    down = -torch.cumsum(gaps[..., :m].flip(-1), -1).flip(-1)
    offsets = torch.cat([down, torch.zeros_like(raw[..., :1]), up], -1)
    lv = torch.tensor(levels, dtype=raw.dtype, device=raw.device)
    return Spline(loc + scale * raw[..., 0], offsets, gaps, lv, tails[..., 0], tails[..., 1])


def learned_params(raw: Tensor, num_pieces: int, *, min_positive: float = 1e-6) -> Spline:
    """Map raw ``[..., 2P + 1]`` to a quantile function with learned levels and no tails.

    Layout: ``[gamma, slope_1 .. slope_P, spacing_1 .. spacing_P]``; ``Q(0) = gamma``, the
    levels are the cumulative softmax of the spacings and piece ``j`` has the slope
    ``softplus(slope_j)`` (GluonTS takes the absolute value).
    """
    p = num_pieces
    slopes = F.softplus(raw[..., 1 : p + 1]) + min_positive
    spacing = torch.softmax(raw[..., p + 1 :], -1)
    zero = torch.zeros_like(raw[..., :1])
    levels = torch.cat([zero, torch.cumsum(spacing, -1)[..., :-1], torch.ones_like(zero)], -1)
    gaps = slopes * spacing
    offsets = torch.cat([zero, torch.cumsum(gaps, -1)], -1)
    one = torch.ones_like(raw[..., 0])
    return Spline(raw[..., 0], offsets, gaps, levels, one, one)


def _tails(q: Spline) -> tuple[Tensor, Tensor]:
    return q.levels[..., 0], 1 - q.levels[..., -1]


def quantile(q: Spline, u: Tensor) -> Tensor:
    """``Q(u)`` for ``u [...]``, without a branch: each piece adds its clamped share."""
    a, b = q.levels[..., :-1], q.levels[..., 1:]
    t = ((u[..., None] - a) / (b - a)).clamp(0, 1)
    a1, bk = _tails(q)
    tiny = torch.finfo(u.dtype).tiny
    left = q.s_l * torch.log(torch.minimum(u, a1).clamp(min=tiny) / a1.clamp(min=tiny))
    right = q.s_r * torch.log(torch.minimum(1 - u, bk).clamp(min=tiny) / bk.clamp(min=tiny))
    return q.anchor + q.offsets[..., 0] + (q.gaps * t).sum(-1) + left - right


def cdf(q: Spline, y: Tensor) -> Tensor:
    """``F(y)``: the left tail, the clamped share of every piece, the right tail."""
    a, b = q.levels[..., :-1], q.levels[..., 1:]
    r = y - q.anchor
    t = ((r[..., None] - q.offsets[..., :-1]) / q.gaps).clamp(0, 1)
    a1, bk = _tails(q)
    left = a1 * torch.exp((r - q.offsets[..., 0]).clamp(max=0) / q.s_l)
    right = bk * -torch.expm1(-(r - q.offsets[..., -1]).clamp(min=0) / q.s_r)
    return left + ((b - a) * t).sum(-1) + right


def log_prob(q: Spline, y: Tensor) -> Tensor:
    """Log density: exponential in the tails, constant ``(a_{i+1} - a_i) / gap_i`` between."""
    a, b = q.levels[..., :-1], q.levels[..., 1:]
    r = y - q.anchor
    tiny = torch.finfo(y.dtype).tiny
    a1, bk = _tails(q)
    left = torch.log(a1.clamp(min=tiny)) - torch.log(q.s_l)
    left = left + (r - q.offsets[..., 0]).clamp(max=0) / q.s_l
    right = torch.log(bk.clamp(min=tiny)) - torch.log(q.s_r)
    right = right - (r - q.offsets[..., -1]).clamp(min=0) / q.s_r
    inf = torch.full_like(left, -math.inf)
    left = torch.where(a1 > 0, left, inf)
    right = torch.where(bk > 0, right, inf)
    mid = torch.log((b - a).clamp(min=tiny)) - torch.log(q.gaps)
    table = torch.cat([left[..., None], mid, right[..., None]], -1)
    index = (r[..., None] >= q.offsets).sum(-1, keepdim=True)
    return table.gather(-1, index)[..., 0]


def _mean_offset(q: Spline) -> Tensor:
    a, b = q.levels[..., :-1], q.levels[..., 1:]
    a1, bk = _tails(q)
    mid = ((b - a) * (q.offsets[..., :-1] + q.gaps / 2)).sum(-1)
    return a1 * (q.offsets[..., 0] - q.s_l) + mid + bk * (q.offsets[..., -1] + q.s_r)


def mean(q: Spline) -> Tensor:
    """Mean: the anchor plus a weighted sum of offsets, never of the knots themselves."""
    return q.anchor + _mean_offset(q)


def variance(q: Spline) -> Tensor:
    """Variance as a sum of non-negative terms around the mean."""
    a, b = q.levels[..., :-1], q.levels[..., 1:]
    m = _mean_offset(q)
    u = q.offsets[..., :-1] - m[..., None]
    v = u + q.gaps
    a1, bk = _tails(q)
    mid = ((b - a) * (u * u + u * v + v * v) / 3).sum(-1)
    left = a1 * ((q.offsets[..., 0] - q.s_l - m) ** 2 + q.s_l**2)
    right = bk * ((q.offsets[..., -1] + q.s_r - m) ** 2 + q.s_r**2)
    return left + mid + right


def crps(q: Spline, y: Tensor) -> Tensor:
    """CRPS ``= int (F(x) - 1{x >= y})^2 dx``, piece by piece, every term non-negative.

    A piece ``[k_i, k_{i+1}]`` is split at ``y`` clamped into it: ``F^2`` is integrated
    below the split and ``(1 - F)^2`` above, both of a linear ``F``. A tail adds
    ``a_1^2 s_l / 2 + d - 2 a_1 s_l (1 - exp(-d / s_l))`` with ``d`` the distance of ``y``
    beyond the outer knot.
    """
    a, b = q.levels[..., :-1], q.levels[..., 1:]
    r = y - q.anchor
    t = ((r[..., None] - q.offsets[..., :-1]) / q.gaps).clamp(0, 1)
    f = a + (b - a) * t
    below = q.gaps * t * (a * a + a * f + f * f) / 3
    above = q.gaps * (1 - t) * ((1 - f) ** 2 + (1 - f) * (1 - b) + (1 - b) ** 2) / 3
    a1, bk = _tails(q)
    d_l = (q.offsets[..., 0] - r).clamp(min=0)
    d_r = (r - q.offsets[..., -1]).clamp(min=0)
    left = a1 * a1 * q.s_l / 2 + d_l + 2 * a1 * q.s_l * torch.expm1(-d_l / q.s_l)
    right = bk * bk * q.s_r / 2 + d_r + 2 * bk * q.s_r * torch.expm1(-d_r / q.s_r)
    return left + (below + above).sum(-1) + right


def crps_gluonts(gamma: Tensor, slopes: Tensor, spacing: Tensor, z: Tensor) -> Tensor:
    """CRPS of ``gluonts.torch.distributions.PiecewiseLinear``, restated from its source.

    ``slopes`` are the slopes of the pieces and ``spacing`` their widths in level (they sum
    to 1). Used only to check ``crps`` against an independent formula.
    """
    b = torch.cat([slopes[..., :1], torch.diff(slopes, dim=-1)], -1)
    zero = torch.zeros_like(spacing[..., :1])
    t = torch.cat([zero, torch.cumsum(spacing, -1)[..., :-1]], -1)
    knots_eval = gamma[..., None] + (b[..., None, :] * F.relu(t[..., :, None] - t[..., None, :])).sum(-1)
    mask = (knots_eval < z[..., None]).to(z.dtype)
    sum_slopes = (mask * b).sum(-1)
    safe = torch.where(sum_slopes == 0, torch.ones_like(sum_slopes), sum_slopes)
    u = torch.where(
        sum_slopes == 0,
        torch.zeros_like(sum_slopes),
        (z - gamma + (b * t * mask).sum(-1)) / safe,
    )
    u = u.clamp(max=1)
    big = torch.maximum(u[..., None], t)
    coeff = (1 - t**3) / 3 - t - big**2 + 2 * big * t
    return (2 * u - 1) * (z - gamma) + (b * coeff).sum(-1)


def quantile_at(q: Spline, levels: tuple[float, ...], level: float) -> Tensor:
    """``Q(level)`` for a constant level and the constant ``levels`` of the knots.

    The piece is found in Python, so the graph holds one multiplication and two additions
    per served level (a logarithm of a constant in the tails).
    """
    if level < levels[0]:
        return q.anchor + q.offsets[..., 0] + q.s_l * math.log(level / levels[0])
    if level > levels[-1]:
        return q.anchor + q.offsets[..., -1] - q.s_r * math.log((1 - level) / (1 - levels[-1]))
    i = max(j for j in range(len(levels) - 1) if levels[j] <= level)
    share = (level - levels[i]) / (levels[i + 1] - levels[i])
    return q.anchor + q.offsets[..., i] + q.gaps[..., i] * share
