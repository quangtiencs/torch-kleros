"""Beta distribution head for proportions."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentBeta"]


# Safeguarded Halley steps of the quantiles: the first count with the accuracy of ten Newton
# steps in float32 as in float64, below the smallest subnormal included (design 0009, D8).
QUANTILE_STEPS = 7


def _log1mexp(x: Tensor) -> Tensor:
    """Return ``log(1 - exp(x))`` for ``x < 0``, ONNX-safe."""
    return torch.log(-_math.expm1(x))


def beta_quantile_start(a: Tensor, b: Tensor, q: Tensor, z: Tensor | None = None) -> Tensor:
    """Return a start in ``logit y`` for the quantile at level ``q`` of ``Beta(a, b)``.

    The start of Numerical Recipes' ``invbetai`` (design 0009, D2): for ``a, b >= 1``,
    Abramowitz and Stegun 26.5.22 with the normal quantile; otherwise the tail power laws
    ``y ~ (a w q)^(1/a)`` and ``1 - y ~ (b w (1 - q))^(1/b)``, ``w = t + u``,
    ``t = (a / (a + b))^a / a``, ``u = (b / (a + b))^b / b``, on the side of ``t / w`` where
    the level falls. Every branch in logs, so starts far in a tail keep their digits.
    ``z``, the upper-tail normal quantile of ``q`` (A&S's), is computed unless given.
    """
    if z is None:
        z = -_math.ndtri(q, 1 - q)
    big = (a >= 1) & (b >= 1)
    two = torch.full_like(a, 2.0)
    ab, bb = torch.where(big, a, two), torch.where(big, b, two)  # 2a - 1, 2b - 1 > 0
    inv_a, inv_b = 1 / (2 * ab - 1), 1 / (2 * bb - 1)
    lam = (z * z - 3) / 6
    h = 2 / (inv_a + inv_b)
    w = z * torch.sqrt(h + lam) / h - (inv_b - inv_a) * (lam + 5 / 6 - 2 / (3 * h))
    normal = torch.log(ab) - torch.log(bb) - 2 * w  # y = a / (a + b e^{2w})
    log_s = torch.log(a + b)
    log_t = a * (torch.log(a) - log_s) - torch.log(a)
    log_u = b * (torch.log(b) - log_s) - torch.log(b)
    m = torch.maximum(log_t, log_u)
    log_w = m + _math.log1p(torch.exp(-torch.abs(log_t - log_u)))
    lower = torch.log(q) < log_t - log_w
    eps = torch.finfo(a.dtype).eps
    log_y = ((torch.log(a) + log_w + torch.log(q)) / a).clamp(max=-eps)  # lower tail
    log_ym = ((torch.log(b) + log_w + _math.log1p(-q)) / b).clamp(max=-eps)  # upper tail
    tails = torch.where(lower, log_y - _log1mexp(log_y), _log1mexp(log_ym) - log_ym)
    return torch.where(big, normal, tails)


def beta_quantile(
    a: Tensor, b: Tensor, q: Tensor, z: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Return the beta quantile ``y`` at levels ``q`` and its complement ``1 - y``.

    Solves the cdf in ``logit y`` by safeguarded Halley from :func:`beta_quantile_start`;
    ``a``, ``b`` and ``q`` have the same shape. ``z``, the normal quantiles of ``q`` for the
    start (broadcasting against ``q``), is computed in the graph unless given. Both outputs
    keep their relative accuracy, also where ``y`` rounds to 0 or 1.

    The steps work on the smaller tail, ``log F - log q`` for ``q <= 1/2`` and, through
    ``Q(a, b, q) = 1 - Q(b, a, 1 - q)``, the same for ``1 - q`` above: in ``logit y`` the log
    of a tail is concave and linear far out, where ``F`` grows like ``y^a``, so the steps
    converge from any start and reach a quantile below the smallest float, whose nearest
    representable value is the bracket's end. On ``F - q`` there, each step would move
    ``logit y`` by only ``1 / a``. Both derivatives of ``g = log F - log q`` come without
    another special function: ``g' = p / F`` with the density ``p = y^a (1 - y)^b / B(a, b)``
    in ``logit y``, and ``g'' = g' (a (1 - y) - b y - g')`` (design 0009, D8).
    """
    mirror = q > 0.5
    aa, bb = torch.where(mirror, b, a), torch.where(mirror, a, b)
    tail = torch.where(mirror, 1 - q, q)  # exact for q >= 1/2
    betainc = _math.betainc_at(aa, bb)  # hoisted out of the loop
    log_tail = torch.log(tail)
    # The terms of log B(a, b) in the centred density, computed once (log_beta_prefactor),
    # with the remainder of the series (design 0024, Q4).
    rem = _math._stirling_rem_lanczos
    s = aa + bb
    ra, rb = aa / s, bb / s
    log_norm = (
        0.5 * (torch.log(aa) + torch.log(bb) - torch.log(s))
        - _math.LOG_SQRT_2PI
        - (rem(aa) + rem(bb) - rem(s))
    )

    def cdf(t: Tensor) -> Tensor:
        return betainc(torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t)))

    def fn(t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # d log F / d logit y = y (1 - y) f(y) / F, from the centred prefactor of the series.
        y, ym = torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t))
        log_f = torch.log(betainc(y, ym))
        log_p = log_norm - (aa * _math.phi_ratio(y, ra) + bb * _math.phi_ratio(ym, rb))
        slope = torch.exp(log_p - log_f)
        return log_f - log_tail, slope, slope * (aa * ym - bb * y - slope)

    # Bracket in logit(y) from the least subnormal of the dtype to its mirror; the cdf
    # receives y and 1 - y separately, so it stays exact where y itself rounds to 1. At the
    # ends g is finite: below them y would round to 0 and g to -inf, which tells the steps
    # nothing. A quantile below every float becomes the least subnormal, the positive float
    # whose cdf is nearest the level, rather than 0, whose log density is -inf.
    info = torch.finfo(a.dtype)
    lo = torch.full_like(a, math.log(info.tiny * info.eps))
    # The upper-tail normal quantile of the smaller tail is |Phi^-1(q)|.
    z_tail = None if z is None else torch.abs(z).expand_as(tail)
    start = beta_quantile_start(aa, bb, tail, z_tail)
    t = _math.halley_root(fn, cdf, lo, -lo, tail, start, QUANTILE_STEPS)
    t = torch.where(mirror, -t, t)  # back from the mirrored problem
    # 1 - exp(-softplus(t)) rounds correctly near 1, where sigmoid can be one ulp off and
    # one float32 ulp can move the cdf of a concentrated beta by more than 1e-3.
    upper, lower = torch.exp(-F.softplus(t)), torch.exp(-F.softplus(-t))
    y = torch.where(t > 0, 1 - upper, lower)
    return y, torch.where(t > 0, upper, 1 - lower)


class IndependentBeta(DistributionHead):
    r"""Beta distribution head for proportions in ``(0, 1)``.

    Maps the network output to the mean proportion and the concentration of an independent
    beta distribution for every element of the target: beta regression. It suits rates,
    shares and fractions, whose spread shrinks near 0 and 1.

    Read more in the :ref:`User Guide <heads-beta>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    min_positive : float, default=1e-6
        Distance of ``proportion`` from 0 and 1, and floor of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` or ``target_scale`` is passed: proportions are not standardised.
    ValueError
        If an argument is invalid.

    See Also
    --------
    IndependentBernoulli : For outcomes that are exactly 0 or 1.

    Notes
    -----
    The support is :math:`0 < y < 1`. With :math:`\mu` = ``proportion`` (``"unit_interval"``,
    no role) and :math:`\phi` = ``concentration`` (``"positive_exp"``, no role), the shape
    values are :math:`\alpha = \mu \phi` and :math:`\beta = (1 - \mu) \phi`
    (mean-precision beta regression [1]_), and the density is

    .. math::

        p(y) = \frac{y^{\alpha - 1} (1 - y)^{\beta - 1}}{B(\alpha, \beta)}.

    The mean is ``proportion`` and the standard deviation
    :math:`\sqrt{\mu (1 - \mu) / (1 + \phi)}`. ``log_prob`` uses a centred form of
    :math:`\log(y^\alpha (1 - y)^\beta / B(\alpha, \beta))`, so it keeps its precision for
    large concentrations where ``lgamma`` differences cancel. A log link for
    ``concentration`` trains better than softplus when it spans orders of magnitude
    (design 0001, Q1). ``y`` equal to 0 or 1 has ``log_prob = -inf``; squeeze such data,
    e.g. ``(y * (n - 1) + 0.5) / n``.

    The cdf is the ONNX-safe regularised incomplete beta function, given ``y`` and
    ``1 - y`` separately. Quantiles solve :math:`F(y) = q` in ``logit(y)`` by seven
    steps of safeguarded Halley from the start of Numerical Recipes' ``invbetai`` [2]_,
    inside a bracket down to the smallest subnormal of the dtype; each step costs one
    evaluation of the cdf, and the gradients follow the implicit function theorem. They meet
    :math:`|F(Q(q)) - q| \le 10^{-4}` (the "special" tier) wherever the quantile is
    representable. Float32 cannot resolve ``y`` within ``6e-8`` of 1, and tiny shape values
    put low quantiles below the dtype's range, so quantiles there are rounding-limited.
    ``sample`` and ``rsample`` build the draw from two log-space gamma draws,
    :math:`\operatorname{sigmoid}(\log G_\alpha - \log G_\beta)`, which neither underflows
    for small concentrations nor loses gradients; ``transform_noise`` is the ONNX-safe
    inverse cdf of ``U(0, 1)`` noise and agrees with them in distribution.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    References
    ----------
    .. [1] Ferrari, S. and Cribari-Neto, F. (2004). Beta regression for modelling rates
       and proportions. *Journal of Applied Statistics* 31(7), 799-815.
       :doi:`10.1080/0266476042000214501`
    .. [2] Press, W. H., Teukolsky, S. A., Vetterling, W. T. and Flannery, B. P. (2007).
       *Numerical Recipes: The Art of Scientific Computing*, 3rd ed., section 6.4.
       Cambridge University Press. ISBN 978-0-521-88068-8.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentBeta(event_shape=1)
    >>> proj = torch.nn.Linear(4, head.input_size)
    >>> head.init_bias_(proj, zero_weight=True, proportion=0.3, concentration=20.0)
    >>> # raw is unconstrained; the head keeps proportion in (0, 1) and concentration > 0
    >>> params = head(proj(torch.randn(2, 4)))
    >>> head.mean(params).detach()
    tensor([[0.3000],
            [0.3000]])
    """

    has_kl = True

    has_rsample = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``proportion`` and ``concentration``, both of shape ``event_shape``.

        Neither has a role, so the head owns no standardisation buffers: proportions
        already lie in ``(0, 1)``.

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
        >>> kleros.layers.IndependentBeta().param_specs()["proportion"]
        ParamSpec(shape=(), constraint='unit_interval', role=None)
        """
        e = self.event_shape
        return {
            "proportion": ParamSpec(e, "unit_interval"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    @staticmethod
    def _shapes(p: Params) -> tuple[Tensor, Tensor]:
        mu, phi = p["proportion"], p["concentration"]
        return mu * phi, (1 - mu) * phi

    def _in_support(self, y: Tensor) -> Tensor:
        return (y > 0) & (y < 1)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        a, b = self._shapes(p)
        inside = self._in_support(y)
        y_safe = torch.where(inside, y, p["proportion"])
        y1 = 1 - y_safe
        lp = _math.log_beta_prefactor(a, b, y_safe, y1) - torch.log(y_safe) - torch.log(y1)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        a, b = self._shapes(p)
        x = y.clamp(0.0, 1.0)
        return _math.betainc(a, b, x, 1 - x)

    def _mean(self, p: Params) -> Tensor:
        return p["proportion"]

    def _stddev(self, p: Params) -> Tensor:
        mu = p["proportion"]
        # Two square roots: mu (1 - mu) / (1 + phi) underflows float32 into subnormals for
        # large concentrations, which onnxruntime turns into NaN.
        return torch.sqrt(mu * (1 - mu)) * torch.rsqrt(1 + p["concentration"])

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        """Solve the cdf in ``logit y`` at levels ``q`` that broadcast against ``p[..., None]``."""
        zero = torch.zeros_like(q)
        a, b = (t[..., None] + zero for t in self._shapes(p))  # the shape of the levels
        return beta_quantile(a, b, q + torch.zeros_like(a), z)[0]

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["proportion"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

    def _safe_value(self, p: Params) -> Tensor:
        return p["proportion"]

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
        return _math.levels_last(self._quantile_at, p, p["proportion"], noise)

    @staticmethod
    def _log_gamma(
        conc: Tensor, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor:
        """Draw ``log G(conc)`` as ``log G(conc + 1) + log(U) / conc`` (no underflow)."""
        shape = torch.Size(sample_shape)
        g = torch.distributions.Gamma(conc + 1, torch.ones_like(conc)).rsample(
            shape, generator=generator
        )
        u = _math.open_uniform(tuple(shape) + tuple(conc.shape), conc.dtype, conc.device, generator)
        return torch.log(g) + torch.log(u) / conc

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        a, b = self._shapes(p)
        diff = self._log_gamma(a, sample_shape, generator) - self._log_gamma(
            b, sample_shape, generator
        )
        return torch.sigmoid(diff)

    def _to_support(self, y: Tensor) -> Tensor:
        # (0, 1): draws that round to 0 or 1 stay inside.
        return _math.clamp_open_unit(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        a, b = self._shapes(p)
        return torch.distributions.Beta(a, b)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # The Dirichlet divergence of (a, b): sum_i B(b_i, a_i) - B(b_0, a_0), with B the
        # centred Bregman divergence of lgamma.
        a1, b1 = self._shapes(p)
        a2, b2 = self._shapes(q)
        return (
            _math.lgamma_bregman(a2, a1)
            + _math.lgamma_bregman(b2, b1)
            - _math.lgamma_bregman(q["concentration"], p["concentration"])
        )
