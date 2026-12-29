"""Negative binomial distribution head for overdispersed counts."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.beta import beta_excess
from kleros.layers.heads.gamma import gamma_quantile_at
from kleros.layers.heads.poisson import _is_count

__all__ = ["IndependentNegativeBinomial"]


# ---------------------------------------------------------------- the CRPS (design 0026)

# From this shape the score is Parseval's identity, below it the centred forms in the cdf.
_CRPS_PARSEVAL_SHAPE = 10.0
_CRPS_NODES = {torch.float32: 48, torch.float64: 128}
_CRPS_TAIL = {torch.float32: 20.0, torch.float64: 37.0}
_SERIES_T = 0.5
_SERIES_TERMS = {torch.float32: 30, torch.float64: 56}
# D: trapezoidal rule in v on [0, d_v], step d_h, u = w sinh(v); S0: trapezoidal rule in
# x = log(tau) on [xc - s_low, xc + s_high], step s_h.
_QUAD = {
    torch.float32: {"d_v": 16.0, "d_h": 0.27, "s_low": 17.0, "s_high": 20.0, "s_h": 0.5},
    torch.float64: {"d_v": 32.0, "d_h": 0.135, "s_low": 37.0, "s_high": 42.0, "s_h": 0.25},
}


def _divergence(mu: Tensor, r: Tensor, n: Tensor) -> Tensor:
    """``n log(n / mu) - (n + r) log((n + r) / (mu + r)) >= 0``, centred, for ``n >= 1``.

    Below ``|t| = 1/2``, ``t = (n - mu) / mu``, the series
    ``mu sum_k (-1)^k t^k (1 - q^(k-1)) / (k (k - 1))`` with ``q = mu / (mu + r)``;
    elsewhere whichever of two direct forms has the smaller terms.
    """
    delta = n - mu
    t = delta / mu
    log_q = -torch.log1p(r / mu)
    near = t.abs() < _SERIES_T
    ts = torch.where(near, t, torch.zeros_like(t))
    acc = torch.zeros_like(ts)
    for k in range(_SERIES_TERMS.get(mu.dtype, 30), 1, -1):
        coef = -torch.expm1((k - 1) * log_q) / (k * (k - 1))
        acc = (acc + (-1) ** k * coef) * ts
    series = mu * acc * ts
    far = t < -0.5
    lt = torch.where(far, torch.log(n) - torch.log(mu), torch.log1p(torch.where(far, 0 * t, t)))
    beta = -r * delta / ((mu + r) * n)
    low = beta < -0.5
    lb = torch.where(
        low,
        torch.log(mu) + torch.log(n + r) - torch.log(mu + r) - torch.log(n),
        torch.log1p(torch.where(low, 0 * beta, beta)),
    )
    small_r = -r * lt - (n + r) * lb
    pa = mu * _math.log1p_bregman(t)
    pb = (mu + r) * _math.log1p_bregman(delta / (mu + r))
    use_small = r * lt.abs() + (n + r) * lb.abs() < pa + pb
    direct = torch.where(use_small, small_r, pa - pb)
    return torch.where(near, series, direct).clamp(min=0.0)


def _mass_ratio(mu: Tensor, r: Tensor, n: Tensor) -> Tensor:
    """``(1 + n/r) P(n)``, the mass of shape ``r + 1`` at ``n`` over ``p``, for ``n >= 0``.

    ``r >= 1``: Stirling's formula around the divergence; ``r < 1``, where it is of order
    1 in a heavy tail, a form whose terms are of order ``r log(n r / mu)``.
    """
    k = n.clamp(min=1.0)
    big = r >= 1
    rb = torch.where(big, r, torch.ones_like(r))
    rem = _math.stirling_rem(k + rb) - _math.stirling_rem(k) - _math.stirling_rem(rb)
    fr_big = torch.exp(-_divergence(mu, rb, k) + rem) * torch.sqrt(
        (k + rb) / (2 * math.pi * k * rb)
    )
    rs = torch.where(big, torch.full_like(r, 0.5), r)
    k1 = n + 1
    fr_small = torch.exp(
        rs * torch.log((k1 + rs) * (rs / (rs + mu)))
        + (n + 0.5) * torch.log1p(rs / k1)
        - rs
        - n * torch.log1p(rs / mu)
        + (_math.stirling_rem(k1 + rs) - _math.stirling_rem(k1))
        - torch.lgamma(1 + rs)
    )
    at0 = torch.exp(-r * torch.log1p(mu / r))
    return torch.where(n == 0, at0, torch.where(big, fr_big, fr_small))


def _spread(mu: Tensor, r: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``D = E|X - X'| / 2`` and ``S0 = E min(X, X')`` by quadrature.

    With ``m = mu / r``, ``beta = 1 + 2m`` and ``kappa = 4m (1 + m)``:
    ``D = (r kappa / (pi beta)) int_0^inf (1 + u^2)^-(r+1) (1 + u^2/beta^2)^(r-1) du`` on
    ``u = w sinh(v)``, and ``S0 = (1/(2 pi)) int_0^inf |1 - phi|^2 / tau^2 dtau`` on
    ``x = log tau``, both integrands non-negative; ``S0 = mu - D`` where ``D < mu / 2``.
    """
    qd = _QUAD.get(mu.dtype, _QUAD[torch.float32])
    m = mu / r
    beta = 1 + 2 * m
    h = qd["d_h"]
    v = torch.arange(0.0, qd["d_v"] + h / 2, h, dtype=mu.dtype, device=mu.device)
    wts = torch.full_like(v, h)
    wts[0] = h / 2
    # kappa = beta^2 - 1 overflows float32 where mu / r does not: every product is formed
    # from kappa / beta^2 = (2m / beta)(2(1 + m) / beta) <= 1, kappa / beta and log kappa.
    shrink = (2 * m / beta) * (2 * (1 + m) / beta)
    kappa_over_beta = 2 * m * (2 * (1 + m) / beta)
    log_kappa = math.log(4) + torch.log(m) + torch.log1p(m)
    rr, bb, ss = r[..., None], beta[..., None], shrink[..., None]
    with torch.no_grad():
        w = torch.rsqrt(1 + rr * ss)
    u = w * torch.sinh(v)
    t2 = (u / bb) ** 2
    log_g = -2 * torch.log1p(u * u) - (rr - 1) * torch.log1p(ss * (u * u) / (1 + t2))
    d = r * kappa_over_beta / math.pi * (torch.exp(log_g) * torch.cosh(v) * wts).sum(-1) * w[..., 0]
    h = qd["s_h"]
    threshold = 40.0 if mu.dtype == torch.float64 else 20.0
    with torch.no_grad():
        xc = -0.5 * F.softplus(log_kappa + torch.log(torch.clamp(r, min=1.0)), threshold=threshold)
    steps = torch.arange(-qd["s_low"], qd["s_high"] + h / 2, h, dtype=mu.dtype, device=mu.device)
    x = xc[..., None] + steps
    tau = torch.exp(x)
    # r log1p(kappa sigmoid(2x)), with kappa in log space.
    rl = rr * F.softplus(log_kappa[..., None] + F.logsigmoid(2 * x), threshold=threshold)
    theta = torch.atan(2 * m[..., None] * tau / (1 + bb * tau * tau))
    s0_int = (
        torch.expm1(-0.5 * rl) ** 2 + 4 * torch.exp(-0.5 * rl) * torch.sin(0.5 * rr * theta) ** 2
    )
    s0 = torch.where(d >= 0.5 * mu, h / (2 * math.pi) * (s0_int * torch.exp(-x)).sum(-1), mu - d)
    return d, s0


def _centred_crps(mu: Tensor, r: Tensor, y: Tensor) -> Tensor:
    """Return the score from the cdf, in two exact forms.

    ``(y - mu)(2F - 1) + 2 mu fr - D`` near the mean, or
    ``S0 - y + 2yF - 2 mu G`` where ``D >= mu / 2``, with ``n = floor(y)``,
    ``fr = (1 + n/r) P(n)`` and ``G = F(n) - fr = I_p(r + 1, n)``.
    """
    # Above the window where the upper tail is below exp(-tail) (Bernstein, scale 1 + mu/r),
    # the score is the window's edge plus the distance: the float32 incomplete beta function
    # leaves an absolute error of up to 3e-5 in 1 - F far in the tail, which (y - mu) would
    # multiply.
    with torch.no_grad():
        tail = _CRPS_TAIL.get(mu.dtype, 20.0)
        reach = tail * (1 + mu / r)
        edge = torch.floor(mu + reach + torch.sqrt(reach * reach + 2 * tail * mu * (1 + mu / r)))
    beyond = (y - edge).clamp(min=0.0)
    y = y - beyond
    n = torch.floor(y)
    d, s0 = _spread(mu, r)
    pos = n >= 1
    shape_b = torch.where(pos, n, torch.ones_like(n))
    prob, prob1 = r / (r + mu), mu / (r + mu)
    g = _math.betainc(r + 1, shape_b, prob, prob1, a_at_least_one=True, b_at_least_one=True)
    gc = 1 - g
    g = torch.where(pos, g, torch.zeros_like(g))
    gc = torch.where(pos, gc, torch.ones_like(gc))
    neg = n < 0
    fr = torch.where(neg, torch.zeros_like(mu), _mass_ratio(mu, r, n.clamp(min=0.0)))
    big_f = torch.where(neg, torch.zeros_like(g), g + fr)
    odd = torch.where(big_f <= 0.5, 2 * big_f - 1, 1 - 2 * (gc - fr))
    odd = torch.where(neg, -torch.ones_like(odd), odd)
    near_mean = (y - mu) * odd + 2 * mu * fr - d
    near_zero = s0 - y + 2 * y * big_f - 2 * mu * g
    return torch.where(d >= 0.5 * mu, near_zero, near_mean).clamp(min=0.0) + beyond


def _parseval_crps(mu: Tensor, r: Tensor, y: Tensor) -> Tensor:
    """Return the score by :func:`kleros._math.parseval_rps`.

    With ``b = mu / r``: ``log rho = -(r/2) log1p(4b(1 + b) sin^2(theta/2))``, the
    offset ``mu - m`` and the residual
    ``r (atan2(b sin theta, 1 + 2b sin^2(theta/2)) - b theta)``, by a rotation to relative
    accuracy where ``b theta < 1``.
    """
    b = mu / r
    bb, rr = b[..., None], r[..., None]

    def residual(theta: Tensor) -> Tensor:
        s2 = torch.sin(theta / 2) ** 2
        bt = bb * theta
        x = 1 + 2 * bb * s2
        direct = torch.atan2(bb * torch.sin(theta), x) - bt
        small = bt < 1
        bts = torch.where(small, bt, torch.zeros_like(bt))
        half = torch.sin(bts / 2)
        num = (
            -bts * (2 * half * half + 2 * bb * s2)
            + bb * _math.sin_minus_x(theta) * torch.cos(bts)
            - _math.sin_minus_x(bts) * x
        )
        den = x * torch.cos(bts) + bb * torch.sin(theta) * torch.sin(bts)
        return rr * torch.where(small, torch.atan2(num, den), direct)

    with torch.no_grad():
        var, scale = mu * (1 + b), 1 + b
    return _math.parseval_rps(
        y,
        mu.detach(),
        var,
        lambda m: mu - m,
        lambda s2: -(rr / 2) * torch.log1p(4 * (bb * (1 + bb)) * s2),
        residual,
        nodes=_CRPS_NODES.get(mu.dtype, 48),
        tail=_CRPS_TAIL.get(mu.dtype, 20.0),
        tail_scale=scale,
        c_max=1 / (b.detach() + 0.5),
    )


def negative_binomial_crps(mu: Tensor, r: Tensor, y: Tensor) -> Tensor:
    """Return the CRPS of a negative binomial (mean ``mu``, shape ``r``) at ``y``.

    Parseval's identity from shape 10, where the incomplete beta function loses digits at
    large shapes; below it the centred forms in the cdf, where the characteristic
    function decays too slowly for a short quadrature.
    """
    many = r >= _CRPS_PARSEVAL_SHAPE
    r_low = torch.where(many, torch.ones_like(r), r)
    r_high = torch.where(many, r, torch.full_like(r, _CRPS_PARSEVAL_SHAPE))
    return torch.where(many, _parseval_crps(mu, r_high, y), _centred_crps(mu, r_low, y))


class IndependentNegativeBinomial(DistributionHead):
    r"""Negative binomial distribution head for overdispersed counts.

    Maps the network output to the mean count and the concentration of an independent
    negative binomial distribution (NB2) for every element of the target. Its variance
    exceeds its mean, as with demand, clicks or claims, where a Poisson head would be
    overconfident.

    Read more in the :ref:`User Guide <heads-negative-binomial>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the mean
        count.
    min_positive : float, default=1e-6
        Floor of ``rate`` (relative to ``target_scale``) and of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If an argument is invalid.

    See Also
    --------
    IndependentPoisson : The limit of large ``concentration``, variance equal to the mean.

    Notes
    -----
    The support is the non-negative integers, in any real or integer dtype. With
    :math:`\mu` = ``rate`` (``"positive_exp"``, role ``"scale"``), the mean count, and
    :math:`r` = ``concentration`` (``"positive_exp"``, no role), the mass function is

    .. math::

        P(y = k) = \frac{\Gamma(k + r)}{k!\,\Gamma(r)} p^r (1 - p)^k, \qquad
        p = \frac{r}{r + \mu},

    the mean is :math:`\mu` and the variance :math:`\mu + \mu^2 / r`. This is NumPyro's
    ``NegativeBinomial2``; ``rate`` here is the mean count, not the rate of NumPyro's
    ``GammaPoisson``. ``to_torch`` passes ``total_count = r`` and ``logits = log(mu / r)``.
    Standardisation is scale-only on ``rate``, as for the Poisson head. ``log_prob`` is
    :math:`\log(p^r (1 - p)^{k + 1} / B(r, k + 1)) - \log(k + r) - \log(1 - p)` with the
    centred beta prefactor, so no ``lgamma`` differences cancel for large counts.

    The cdf is :math:`I_p(r, \lfloor y \rfloor + 1)` with the ONNX-safe incomplete beta
    function, given :math:`p` and :math:`1 - p = \mu / (r + \mu)` separately. Quantiles
    are integers, :math:`\min\{k : F(k) \ge q\}`. With :math:`x_q` the quantile of the
    gamma distribution with shape :math:`r` and mean :math:`\mu`, and :math:`m` the root of
    :math:`G(m) = G_\Gamma(x_q)`, where :math:`G` and :math:`G_\Gamma` are the signed
    roots of twice the divergences of the two families from their member with mean
    :math:`\mu`: for every integer :math:`k`, :math:`F(k - 1) \le F_\Gamma(x_k) \le F(k)`
    with :math:`G_\Gamma(x_k) = G(k)` and :math:`F_\Gamma` the gamma cdf [1]_. Both
    signed roots increase, so
    :math:`F(\lceil m \rceil) \ge q > F(\lceil m \rceil - 2)`: the quantile is
    :math:`\lceil m \rceil - 1` or :math:`\lceil m \rceil`. Six Newton steps give
    :math:`x_q`, four give :math:`m`, and two steps of integer bisection with the cdf pick
    the quantile, at any mean and concentration (design 0024). Where ``q`` lies within the
    accuracy of the cdf of a jump of :math:`F`, the neighbouring count can come out; for
    heavy tails (``concentration`` below 0.1) in float32 that can be far, while the level
    stays within the special tier. ``sample`` draws a gamma rate and then
    a Poisson count; ``transform_noise`` is the ONNX-safe inverse cdf of ``U(0, 1)`` noise.
    ``rsample`` does not exist.

    :meth:`~kleros.layers.DistributionHead.crps`, the ranked probability score
    :math:`\sum_{k \ge 0} (F(k) - \mathbf{1}\{y \le k\})^2`, takes one of two
    forms (design 0026). From ``concentration`` 10 it is Parseval's identity, as for
    :class:`IndependentPoisson`, with 48 nodes in float32 (128 in float64). Below,
    where the characteristic function decays too slowly for a short quadrature, it is
    :math:`(y - \mu)(2F - 1) + 2\mu(1 + n/r) P(n) - D` near the mean and
    :math:`S_0 - y + 2yF - 2\mu I_p(r + 1, n)` where :math:`D \ge \mu/2`, with
    :math:`D = \tfrac12 E|X - X'|` and :math:`S_0 = E \min(X, X')` from quadratures
    with non-negative integrands. The second form inherits the float32 error of the
    incomplete beta function: within 2e-5 relative, or relative to 1e-3 standard
    deviations, against 3e-7 for the first; a target beyond the window where the
    upper tail is below :math:`e^{-20}` (:math:`e^{-37}` in float64) scores the
    window's edge plus its distance,
    so that the cdf's error far in the tail does not grow with ``y``. The score costs
    about 20 times the NLL.

    :meth:`~kleros.layers.DistributionHead.expected_excess` uses the gamma-Poisson
    mixture: with :math:`n = \lfloor k \rfloor`, :math:`p = r/(r + \mu)` and
    :math:`U \sim \mathrm{Beta}(r, n + 1)`,
    :math:`E[(Y - k)^+] = (r + n + 1)/p \, E[(U - p)^+] + (n + 1 - k) P(Y > n)`, two
    positive terms, the first the beta excess of :class:`IndependentBeta`; the deficit is
    :math:`(r + m)/p \, E[(p - U)^+]` with :math:`U \sim \mathrm{Beta}(r, m)`,
    :math:`m = \lfloor k \rfloor`, plus :math:`(k - m) P(Y \le m)`. The upper conditional
    value at risk is Rockafellar and Uryasev's at the integer quantile; the lower one
    counts the values below the quantile :math:`m` from :math:`y p(y) = \mu p'(y - 1)`,
    :math:`p'` the head with concentration :math:`r + 1`:
    :math:`(\mu F'(m - 2) + m(\alpha - F(m - 1)))/\alpha`, which does not cancel where a
    small concentration puts a spike at 0 (design 0045). Against mpmath for means from
    0.05 to 1e4 and concentrations from 0.05 to 300, at levels from 1e-4 to 1 - 1e-4:
    within 1e-11 in float64; in float32 within 3e-4 for the tail means and 5e-3 for the
    excess, which inherits the float32 error of the beta excess far in a concentrated
    tail.

    References
    ----------
    .. [1] Harremoës, P. (2016). Bounds on tail probabilities for negative binomial
       distributions. *Kybernetika* 52(6), 943–966. :arxiv:`1601.05179`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNegativeBinomial(event_shape=1, target_scale=20.0)
    >>> # raw is unconstrained; the head keeps rate and concentration > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.mean(params)[0], head.stddev(params)[0]
    (tensor([20.]), tensor([20.4939]))
    """

    has_crps = True
    has_cvar = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape, target_scale=target_scale, min_positive=min_positive
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``rate`` and ``concentration``, both of shape ``event_shape``.

        ``rate`` is the mean count with the role ``"scale"``; ``concentration`` is
        unitless. Both use the log link ``"positive_exp"``.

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
        >>> list(kleros.layers.IndependentNegativeBinomial().param_specs())
        ['rate', 'concentration']
        """
        e = self.event_shape
        return {
            "rate": ParamSpec(e, "positive_exp", role="scale"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    @staticmethod
    def _probs(p: Params) -> tuple[Tensor, Tensor]:
        """Return ``p = r / (r + mu)`` and ``1 - p = mu / (r + mu)``, each without rounding."""
        mu, r = p["rate"], p["concentration"]
        return r / (r + mu), mu / (r + mu)

    def _in_support(self, y: Tensor) -> Tensor:
        return _is_count(y)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        r = p["concentration"]
        prob, prob1 = self._probs(p)
        count = _is_count(y)
        k = torch.where(count, y, torch.zeros_like(y))
        lp = _math.log_beta_prefactor(r, k + 1, prob, prob1) - torch.log(k + r) - torch.log(prob1)
        return torch.where(count, lp, torch.full_like(lp, -torch.inf))

    def _cdf_at(self, r: Tensor, prob: Tensor, prob1: Tensor, k: Tensor) -> Tensor:
        """``P(Y <= k)`` for integer-valued ``k`` (0 below 0)."""
        kk = torch.floor(k).clamp(min=-1.0)
        c = _math.betainc(r.expand_as(kk), kk.clamp(min=0.0) + 1, prob, prob1, b_at_least_one=True)
        return torch.where(kk < 0, torch.zeros_like(c), c)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        prob, prob1 = self._probs(p)
        return self._cdf_at(p["concentration"], prob, prob1, y)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        return negative_binomial_crps(p["rate"], p["concentration"], y)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # The head is Poisson given a gamma rate: with n = floor(k), the Poisson head's
        # dual mixed over the rate is a beta excess (design 0045), U ~ Beta(r, n + 1):
        # E[(Y - n)+] = (r + n + 1) / prob * E[(U - prob)+] + P(Y >= n + 1), and between
        # counts the excess is linear: E[(Y - k)+] adds (n + 1 - k) P(Y >= n + 1).
        mu, r = p["rate"].expand_as(k), p["concentration"].expand_as(k)
        prob, prob1 = self._probs({"rate": mu, "concentration": r})
        inside = k >= 0
        n = torch.floor(torch.where(inside, k, torch.zeros_like(k)))
        a = n + 1
        above = _math.betainc(a, r, prob1, prob, a_at_least_one=True)  # P(Y >= n + 1)
        whole = (r + a) / prob * beta_excess(r, a, prob, prob1)
        excess = whole + (a - torch.where(inside, k, n)) * above
        return torch.where(inside, excess, mu - k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        # With m = floor(k) >= 1, U ~ Beta(r, m): E[(m - Y)+] = (r + m) / prob *
        # E[(prob - U)+], the beta deficit, and between counts (k - m) P(Y <= m).
        mu, r = p["rate"].expand_as(k), p["concentration"].expand_as(k)
        prob, prob1 = self._probs({"rate": mu, "concentration": r})
        m = torch.floor(k.clamp(min=0.0))
        a = m.clamp(min=1.0)
        at_or_below = _math.betainc(r, m + 1, prob, prob1, b_at_least_one=True)  # P(Y <= m)
        whole = torch.where(
            m >= 1, (r + a) / prob * beta_excess(a, r, prob1, prob), torch.zeros_like(k)
        )
        deficit = whole + (k - m) * at_or_below
        return torch.where(k >= 0, deficit, torch.zeros_like(k))

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # The upper mean adds positive terms (the default). The lower one, q - E[(q - Y)+]
        # / level, cancels where the tail lies far below its quantile (a small
        # concentration), so it is the sum of the counts below the quantile m, from
        # y p(y) = mu p'(y - 1), p' with concentration r + 1 (design 0045):
        # (mu F'(m - 2) + m (level - F(m - 1))) / level, two positive terms.
        if upper:
            return super()._tail_means(p, levels, upper)
        m = self._quantiles(p, levels)
        mu, r = p["rate"][..., None], p["concentration"][..., None]
        prob, prob1 = self._probs({"rate": mu, "concentration": r})
        prob, prob1, r = prob.expand_as(m), prob1.expand_as(m), r.expand_as(m)
        level = torch.tensor(levels, dtype=m.dtype, device=m.device)
        below = self._cdf_at(r, prob, prob1, m - 1)
        counts = mu * self._cdf_at(r + 1, prob, prob1, m - 2)
        return (counts + m * (level - below).clamp(min=0.0)) / level

    def _mean(self, p: Params) -> Tensor:
        return p["rate"]

    def _stddev(self, p: Params) -> Tensor:
        mu = p["rate"]
        return torch.sqrt(mu) * torch.sqrt(1 + mu / p["concentration"])

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        """Quantiles at levels ``q`` that broadcast against ``p[..., None]`` (design 0024).

        ``z``, the normal quantiles of ``q``, is computed in the graph unless given.
        """
        zero = torch.zeros_like(q)
        mu, r = p["rate"][..., None] + zero, p["concentration"][..., None] + zero
        prob, prob1 = r / (r + mu), mu / (r + mu)
        # Integer quantiles have no gradient: no implicit gradient for the gamma quantile.
        x_gamma = gamma_quantile_at(r.detach(), (mu / r).detach(), q, z)
        m = _math.negative_binomial_signed_root(mu, r, x_gamma)
        return _math.count_quantile_pick(lambda k: self._cdf_at(r, prob, prob1, k), m, q)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["rate"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["rate"])

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return _math.open_uniform(shape, dtype, device, generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return _math.levels_last(self._quantile_at, p, p["rate"], noise)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        mu, r = p["rate"], p["concentration"]
        lam = torch.distributions.Gamma(r, r / mu).rsample(torch.Size(sample_shape), generator)
        return torch.poisson(lam, generator=generator)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        mu, r = p["rate"], p["concentration"]
        return torch.distributions.NegativeBinomial(
            total_count=r, logits=torch.log(mu) - torch.log(r)
        )
