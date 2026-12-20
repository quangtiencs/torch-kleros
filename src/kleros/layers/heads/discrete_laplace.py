"""Asymmetric discrete Laplace distribution head for signed integers."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentDiscreteLaplace"]


def _is_integer(y: Tensor) -> Tensor:
    return torch.isfinite(y) & (y == torch.floor(y))


# Below this many negative integers between k and 0 the excess sums them directly; from
# there the closed form, in the expansion that cancels its terms of size s^2 by hand.
_DIRECT_TERMS = 32


def expm1_plus(x: Tensor) -> Tensor:
    """Return ``e^-x - 1 + x >= 0`` for ``x >= 0``, from its series below ``x = 1/2``."""
    small = x < 0.5
    xs = torch.where(small, x, torch.zeros_like(x))
    # x^2 sum_{n >= 2} (-x)^(n - 2) / n!, by Horner from n = 16.
    series = torch.zeros_like(x)
    for n in range(16, 1, -1):
        series = series * (-xs) + 1 / math.factorial(n)
    series = xs * xs * series
    big = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, series, torch.expm1(-big) + big)


def _log_excess(s: Tensor) -> Tensor:
    """Return ``(1 + s) log(1 + 1/s) - 1 = sum_n (-1)^(n+1) u^n / (n (n + 1)) > 0``, ``u = 1/s``."""
    u = 1 / s
    small = u < 0.5
    us = torch.where(small, u, torch.zeros_like(u))
    series = torch.zeros_like(u)
    for n in range(50, 0, -1):
        series = series * us + (-1) ** (n + 1) / (n * (n + 1))
    series = series * us
    big = torch.where(small, torch.ones_like(s), s)
    return torch.where(small, series, (1 + big) * torch.log1p(1 / big) - 1)


class IndependentDiscreteLaplace(DistributionHead):
    r"""Asymmetric discrete Laplace distribution head for signed integers.

    Maps the network output to the positive and negative geometric rates of an
    independent asymmetric discrete Laplace distribution [1]_ (the difference of two
    independent geometric random variables) for every element of the target. It suits
    signed integer targets such as net count changes, score differences, inventory
    deltas or tick movements.

    Read more in the :ref:`User Guide <heads-discrete-laplace>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    min_positive : float, default=1e-6
        Floor of ``rate_pos`` and ``rate_neg``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` or ``target_scale`` is passed: signed integers have no
        standardisation role.
    ValueError
        If ``event_shape`` or ``min_positive`` is invalid.

    See Also
    --------
    IndependentPoisson : Non-negative counts.
    IndependentAsymmetricLaplace : Continuous two-piece exponential distribution.

    Notes
    -----
    The support is all integers :math:`k \in \mathbb{Z}`; non-integer values have
    ``log_prob = -inf``. With :math:`s_+` = ``rate_pos`` and :math:`s_-` = ``rate_neg``
    (both ``"positive_exp"``, no role), let
    :math:`p_+ = s_+ / (1 + s_+)` and :math:`p_- = s_- / (1 + s_-)`. The distribution
    is that of :math:`G_+ - G_-` with independent geometric variables of means
    :math:`s_+` and :math:`s_-`, and its mass function is

    .. math::

        P(Y = k) = \frac{1}{1 + s_+ + s_-}
        \begin{cases}
            p_+^k & k \ge 0 \\
            p_-^{-k} & k < 0
        \end{cases}

    with :math:`\log p_\pm = -\operatorname{softplus}(-\log s_\pm)` so there is no
    cancellation at large rates. The mean is :math:`s_+ - s_-` and the standard
    deviation :math:`\sqrt{s_+(1 + s_+) + s_-(1 + s_-)}`.

    The cdf is closed form:
    :math:`\frac{1 + s_-}{1 + s_+ + s_-} p_-^{-k}` for :math:`k < 0` and
    :math:`1 - \frac{s_+}{1 + s_+ + s_-} p_+^k` for :math:`k \ge 0` (with
    :math:`k = \lfloor y \rfloor`). Integer quantiles
    :math:`\min\{k \in \mathbb{Z} : F(k) \ge q\}` are closed form and ONNX-safe (exact
    tier, no bisection; may be off by one when ``q`` sits within rounding of a jump).
    ``transform_noise`` maps two standard exponentials to
    :math:`\lfloor -E_+ / \log p_+ \rfloor - \lfloor -E_- / \log p_- \rfloor` in closed
    form. ``rsample`` does not exist and ``to_torch`` raises ``NotImplementedError``.

    The distribution has no location parameter: its mode is always 0, and the mean
    :math:`s_+ - s_-` moves away from 0 only by widening the distribution, since the
    standard deviation is at least :math:`|s_+ - s_-|`. It suits targets centred near
    0; a target concentrated away from 0, such as ``30 ± 3``, needs its centre
    subtracted first by a known offset, or another head.

    :meth:`~kleros.layers.DistributionHead.crps`, the ranked probability score
    :math:`\sum_k (F(k) - \mathbf{1}\{y \le k\})^2`, is a sum of two geometric
    series in closed form, its partial sums written with ``expm1``: within 3.1e-6
    relative in float32 for rates from 1e-3 to 1e6.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log(1 + s_+ + s_-) + \sum_\pm s_\pm (1 + s_\pm) \log(1 + 1/s_\pm) /
    (1 + s_+ + s_-)`, positive terms.
    :meth:`~kleros.layers.DistributionHead.expected_excess` is, from :math:`k \ge -1`,
    the geometric tail :math:`p_+^j (1 + s_+)(j - k + s_+) / Z` with
    :math:`j = \lfloor k \rfloor + 1`; below, the outcomes :math:`y \ge 0` add
    :math:`(1 + s_+)(s_+ - k) / Z` and those between :math:`k` and 0 a finite geometric
    sum, added term by term up to 31 terms and beyond in a closed form whose terms of the
    size of :math:`s_-^2` are cancelled by hand (series of
    :math:`e^{-x} - 1 + x` and :math:`(1 + s)\log(1 + 1/s) - 1`). The deficit swaps the
    rates. ``upper_cvar`` and ``lower_cvar`` are the integer quantile plus the excess over
    the tail mass (Rockafellar and Uryasev). Against mpmath, for rates from 1e-3 to 1e4:
    within 1e-5 in float32 and 1e-13 in float64.

    References
    ----------
    .. [1] Kozubowski, T. J. and Inusah, S. (2006). A skew Laplace distribution on
       integers. *Annals of the Institute of Statistical Mathematics* 58(3), 555-571.
       :doi:`10.1007/s10463-005-0029-1`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentDiscreteLaplace(event_shape=1)
    >>> head.input_size
    2
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.mean(params).shape
    torch.Size([4, 1])
    >>> head.log_prob(params, torch.tensor([[-2.0], [0.0], [3.0], [0.5]])).shape
    torch.Size([4, 1])
    """

    _noise_names = ("neg", "pos")

    has_crps = True
    has_entropy = True
    has_cvar = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``rate_pos`` and ``rate_neg``, both of shape ``event_shape``.

        Both use the log link ``"positive_exp"`` with no standardisation role.

        Returns
        -------
        dict of str to ParamSpec
            The two distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentDiscreteLaplace().param_specs())
        ['rate_pos', 'rate_neg']
        """
        e = self.event_shape
        return {
            "rate_pos": ParamSpec(e, "positive_exp"),
            "rate_neg": ParamSpec(e, "positive_exp"),
        }

    @staticmethod
    def _log_p(rate: Tensor) -> Tensor:
        """Return ``log(rate / (1 + rate)) = -softplus(-log rate) < 0``."""
        return -F.softplus(-torch.log(rate))

    def _in_support(self, y: Tensor) -> Tensor:
        return _is_integer(y)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        s1, s2 = p["rate_pos"], p["rate_neg"]
        valid = _is_integer(y)
        k = torch.where(valid, y, torch.zeros_like(y))
        log_z = -torch.log1p(s1 + s2)
        tail = torch.where(k >= 0, k * self._log_p(s1), (-k) * self._log_p(s2))
        return torch.where(valid, log_z + tail, torch.full_like(tail, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        s1, s2 = p["rate_pos"], p["rate_neg"]
        k = torch.floor(y)
        denom = 1 + s1 + s2
        lower = ((1 + s2) / denom) * torch.exp((-k.clamp(max=-1.0)) * self._log_p(s2))
        upper = 1 - (s1 / denom) * torch.exp(k.clamp(min=0.0) * self._log_p(s1))
        return torch.where(k < 0, lower, upper).clamp(0.0, 1.0)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # The integral of the step cdf over unit intervals, each tail a geometric series
        # summed in closed form. With D = 1 + s1 + s2, 1 - F(k) = a p1^k for k >= 0 and
        # F(k) = b p2^-k for k < 0; 1 / (1 - p^2) = (1 + s)^2 / (1 + 2s) has no cancellation
        # and the partial sums use expm1, so wide and narrow distributions keep their digits.
        s1, s2 = p["rate_pos"], p["rate_neg"]
        log_p1, log_p2 = self._log_p(s1), self._log_p(s2)
        d = 1 + s1 + s2
        a, b = s1 / d, (1 + s2) / d
        g1 = (1 + s1) ** 2 / (1 + 2 * s1)
        g2 = (1 + s2) ** 2 / (1 + 2 * s2)
        m = torch.floor(y)
        f = y - m
        # m >= 0: k < 0 all below y, 0 <= k < m below, k = m split, k > m above.
        mp = m.clamp(min=0.0)
        pm = torch.exp(mp * log_p1)
        below = (
            b * b * torch.exp(2 * log_p2) * g2
            + mp
            + 2 * a * (1 + s1) * torch.expm1(mp * log_p1)
            - a * a * g1 * torch.expm1(2 * mp * log_p1)
        )
        above = a * a * g1 * (pm * pm) * torch.exp(2 * log_p1)
        pos = below + f * (1 - a * pm) ** 2 + (1 - f) * (a * pm) ** 2 + above
        # m < 0, j = -m: k < m below, k = m split, m < k < 0 and k >= 0 above.
        j = (-m).clamp(min=1.0)
        pj = torch.exp(j * log_p2)
        n = j - 1
        below_n = b * b * g2 * (pj * pj) * torch.exp(2 * log_p2)
        above_n = (
            n
            + 2 * b * torch.exp(log_p2) * (1 + s2) * torch.expm1(n * log_p2)
            - b * b * torch.exp(2 * log_p2) * g2 * torch.expm1(2 * n * log_p2)
            + a * a * g1
        )
        neg = below_n + f * (b * pj) ** 2 + (1 - f) * (1 - b * pj) ** 2 + above_n
        return torch.where(m >= 0, pos, neg).clamp(min=0.0)

    def _entropy(self, p: Params) -> Tensor:
        # log Z + E[|k|] -log p on each side, E[k; k >= 0] = s1 (1 + s1) / Z: positive terms,
        # with (1 + s) / Z <= 1 first so that s (1 + s) never overflows.
        s1, s2 = p["rate_pos"], p["rate_neg"]
        z = 1 + s1 + s2
        side1 = s1 * ((1 + s1) / z) * F.softplus(-torch.log(s1))
        side2 = s2 * ((1 + s2) / z) * F.softplus(-torch.log(s2))
        return torch.log1p(s1 + s2) + side1 + side2

    def _side_excess(self, s1: Tensor, s2: Tensor, k: Tensor) -> Tensor:
        """Return ``E[(Y - k)+]`` with ``s1`` = ``rate_pos`` and ``s2`` = ``rate_neg``.

        From ``k >= -1``: ``p1^j (1 + s1) (j - k + s1) / Z``, ``j = floor(k) + 1``. Below:
        ``(A + B) / Z`` with ``A = (1 + s1)(s1 + d)`` for the outcomes ``y >= 0``,
        ``d = -k``, and ``B = sum_{m=1}^{M} (d - m) p2^m`` for ``k < -m < 0``, summed
        directly up to ``M < 32`` and from there in closed form, written as
        ``-M f - (M + 1) delta (f + s2) + (1 + s2)(f + s2) E(x)`` with ``f = M + 1 - d``,
        ``x = (M + 1) log(1 + 1/s2)``, ``delta = (1 + s2) log(1 + 1/s2) - 1`` and
        ``E(x) = e^-x - 1 + x``: the terms of size ``s2^2`` of the plain closed form cancel
        by hand.
        """
        z = 1 + s1 + s2
        log_p1, log_p2 = self._log_p(s1), self._log_p(s2)
        near = k >= -1
        kn = torch.where(near, k, torch.zeros_like(k))
        j = torch.floor(kn) + 1
        upper = torch.exp(j * log_p1) * (1 + s1) * ((j - kn) + s1) / z
        d = torch.where(near, torch.full_like(k, 2.0), -k)
        m_top = torch.ceil(d) - 1
        a = (1 + s1) * (s1 + d)
        direct = torch.zeros_like(k)
        for m in range(1, _DIRECT_TERMS):
            direct = direct + torch.relu(d - m) * torch.exp(m * log_p2)
        f = m_top + 1 - d
        x = (m_top + 1) * F.softplus(-torch.log(s2))
        closed = (
            -m_top * f
            - (m_top + 1) * _log_excess(s2) * (f + s2)
            + (1 + s2) * (f + s2) * expm1_plus(x)
        )
        b = torch.where(m_top < _DIRECT_TERMS, direct, closed.clamp(min=0.0))
        return torch.where(near, upper, (a + b) / z)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self._side_excess(p["rate_pos"], p["rate_neg"], k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        # -Y is discrete Laplace with the rates swapped.
        return self._side_excess(p["rate_neg"], p["rate_pos"], -k)

    def _mean(self, p: Params) -> Tensor:
        return p["rate_pos"] - p["rate_neg"]

    def _stddev(self, p: Params) -> Tensor:
        s1, s2 = p["rate_pos"], p["rate_neg"]
        return torch.sqrt(s1 * (1 + s1) + s2 * (1 + s2))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        s1, s2 = p["rate_pos"][..., None], p["rate_neg"][..., None]
        log_p1, log_p2 = self._log_p(s1), self._log_p(s2)
        denom = 1 + s1 + s2
        f_neg1 = s2 / denom
        f_zero = (1 + s2) / denom
        q = torch.tensor(levels, dtype=s1.dtype, device=s1.device)
        tiny = torch.finfo(s1.dtype).tiny
        # For q <= F(-1): smallest k <= -1 with ((1 + s2)/denom) * p2^(-k) >= q.
        ratio_neg = (q * denom / (1 + s2)).clamp(min=tiny, max=1.0)
        k_neg = (-torch.floor(torch.log(ratio_neg) / log_p2)).clamp(max=-1.0)
        # For q > F(0): smallest k >= 1 with (s1/denom) * p1^k <= 1 - q.
        ratio_pos = ((1 - q) * denom / s1).clamp(min=tiny, max=1.0)
        k_pos = (-torch.floor(-torch.log(ratio_pos) / log_p1)).clamp(min=1.0)
        zero = torch.zeros_like(k_pos)
        return torch.where(q <= f_neg1, k_neg, torch.where(q <= f_zero, zero, k_pos))

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["rate_pos"])

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        neg, pos = torch.empty((2, *shape), dtype=dtype, device=device).exponential_(
            generator=generator
        )
        return {"neg": neg, "pos": pos}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        g_pos = torch.floor(-noise["pos"] / self._log_p(p["rate_pos"]))
        g_neg = torch.floor(-noise["neg"] / self._log_p(p["rate_neg"]))
        return g_pos - g_neg
