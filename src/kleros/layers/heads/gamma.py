"""Gamma distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentGamma"]


SCORE_STEPS = 8
# Safeguarded Newton steps of the quantiles: five reach the accuracy of the cdf from the
# Wilson-Hilferty start, in float64 too, plus one (design 0009, D3).
QUANTILE_STEPS = 6


def gamma_quantile_start(k: Tensor, q: Tensor, z: Tensor | None = None) -> Tensor:
    """Return a start in ``log x`` for the quantile at level ``q`` of ``Gamma(k, 1)``.

    Wilson-Hilferty, ``k (1 - 1/(9k) + z / (3 sqrt k))^3`` with the normal quantile ``z``
    of ``q``, and the left-tail asymptote ``(q Gamma(k + 1))^(1/k)`` where the cube is not
    positive (design 0009, D2). ``z`` is computed from ``q`` unless given.
    """
    if z is None:
        z = _math.ndtri(q, 1 - q)
    cube = 1 - 1 / (9 * k) + z / (3 * torch.sqrt(k))
    positive = cube > 0
    wh = torch.log(k) + 3 * torch.log(torch.where(positive, cube, torch.ones_like(cube)))
    return torch.where(positive, wh, (torch.log(q) + _math.lgamma(k + 1)) / k)


class IndependentGamma(DistributionHead):
    r"""Gamma distribution head for positive targets.

    Maps the network output to the shape and scale of an independent gamma distribution
    for every element of the target. It suits positive, right-skewed quantities whose
    spread grows with their level, such as amounts, durations and rainfall, and it is the
    usual GLM family for them.

    Read more in the :ref:`User Guide <heads-gamma>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the mean
        of ``y``.
    min_positive : float, default=1e-6
        Floor of ``scale`` (relative to ``target_scale``) and of ``concentration``.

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
    IndependentWeibull : Closed-form quantiles for positive targets.
    IndependentLogNormal : Heavier right tail.

    Notes
    -----
    The support is :math:`y > 0`. The density of one element is

    .. math::

        p(y) = \frac{y^{k - 1} e^{-y / \theta}}{\Gamma(k) \, \theta^k}

    with :math:`k` = ``concentration`` (``"positive_exp"``, no role) and :math:`\theta` =
    ``scale`` (``"positive"``, role ``"scale"``); ``to_torch`` passes ``rate = 1/scale``.
    Standardisation is scale-only. ``log_prob`` uses the centred form
    :math:`-\log y - k\,\varphi(z/k) + \tfrac12 \log(k / 2\pi) - r(k)` with
    :math:`z = y/\theta`, :math:`\varphi(r) = r - 1 - \log r` and the Stirling remainder
    :math:`r`, so no large terms cancel for large ``k``. The mean is :math:`k\theta` and
    the standard deviation :math:`\sqrt{k}\,\theta`.

    The cdf is the ONNX-safe regularised incomplete gamma function. Quantiles solve
    :math:`F(y) = q` in ``log y`` by six steps of safeguarded Newton from the
    Wilson-Hilferty approximation, inside the bracket from
    :math:`\theta (q\,\Gamma(k + 1))^{1/k}` (from :math:`P(k, x) \le x^k / \Gamma(k + 1)`)
    to the Cantelli bound :math:`\theta (k + \sqrt{k}\sqrt{q / (1 - q)})`; each step costs
    one evaluation of the cdf. They reach the accuracy of the cdf, so they meet
    :math:`|F(Q(q)) - q| \le 10^{-4}` (the "special" accuracy tier), and their gradients
    follow the implicit function theorem. Levels below
    ``Q(1e-4)`` underflow float32 when ``concentration < 0.1``.

    ``rsample`` uses torch's implicit reparameterisation, so ``sample`` and ``rsample``
    draw directly; ``transform_noise`` is the ONNX-safe inverse cdf of ``U(0, 1)`` noise
    and agrees with them in distribution, not draw by draw.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> y = torch.tensor([[1.0], [2.0], [6.0]])
    >>> head = kleros.layers.IndependentGamma(event_shape=1).estimate_target_stats_(y)
    >>> head.target_scale
    tensor([3.])
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantiles(params, (0.1, 0.9)).shape
    torch.Size([3, 1, 2])
    """

    has_kl = True

    has_rsample = True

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
        """Declare ``concentration`` and ``scale``, both of shape ``event_shape``.

        ``scale`` (not ``rate``) carries the role ``"scale"``, so standardisation is
        scale-only; ``concentration`` is unitless and uses the log link ``"positive_exp"``.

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
        >>> list(kleros.layers.IndependentGamma().param_specs())
        ['concentration', 'scale']
        """
        e = self.event_shape
        return {
            "concentration": ParamSpec(e, "positive_exp"),
            "scale": ParamSpec(e, "positive", role="scale"),
        }

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        k, scale = p["concentration"], p["scale"]
        positive = y > 0
        y_safe = torch.where(positive, y, scale)
        # phi(y / (scale k)) from y and scale k directly: y / scale underflows to 0 for a
        # subnormal y, while log y - log(scale k) stays finite.
        lp = (
            -torch.log(y_safe)
            - k * _math.phi_ratio(y_safe, scale * k)
            + 0.5 * torch.log(k / (2 * math.pi))
            - _math.stirling_rem(k)
        )
        return torch.where(positive, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        k, scale = p["concentration"], p["scale"]
        return _math.gammainc(k, y.clamp(min=0) / scale)

    def _normal_score(self, p: Params, y: Tensor) -> Tensor:
        k, scale = p["concentration"], p["scale"]
        positive = y > 0
        x = torch.where(positive, y, scale) / scale
        log_f, log_s = _math.log_gammainc_pair(k, x)
        z = _math.ndtri_log(log_f, log_s)
        return torch.where(positive, z, torch.full_like(z, -torch.inf))

    def _from_normal_score(self, p: Params, w: Tensor) -> Tensor:
        # Safeguarded Newton on u = log x, between P(x) <= x^k / Gamma(k + 1) below and the
        # sub-gamma bound Q(k + sqrt(2 k t) + t) <= exp(-t) above. g compares the smaller
        # tail of the target, log Phi(w) or log Phi(-w), so both tails keep their digits;
        # its slope is x f(x) / F(x) (or / (1 - F(x))), from the log density.
        k, scale = p["concentration"], p["scale"]
        log_q, log_r = _math.log_ndtr_safe(w), _math.log_ndtr_safe(-w)
        lower = w < 0
        tiny = math.log(torch.finfo(w.dtype).tiny)
        lgk = _math.lgamma(k)
        log_lo = ((log_q + lgk + torch.log(k)) / k).clamp(min=tiny)
        t = -log_r
        log_hi = torch.log(k + torch.sqrt(2 * k * t) + t)
        log_lo = torch.minimum(log_lo, log_hi)
        # Start: Wilson-Hilferty, or the lower bound where that is not positive.
        c = 1 - 1 / (9 * k) + w / (3 * torch.sqrt(k))
        start = torch.where(c > 0, torch.log(k) + 3 * torch.log(c.clamp(min=1e-30)), log_lo)

        def fn(u: Tensor) -> tuple[Tensor, Tensor]:
            x = torch.exp(u)
            log_f, log_s = _math.log_gammainc_pair(k, x)
            log_xf = k * u - x - lgk  # log(x f(x))
            g = torch.where(lower, log_f - log_q, log_r - log_s)
            slope = torch.exp(log_xf - torch.where(lower, log_f, log_s))
            return g, slope

        log_x = _math.newton_bisect(fn, log_lo, log_hi, start, SCORE_STEPS)
        return scale * torch.exp(log_x)

    def _mean(self, p: Params) -> Tensor:
        return p["concentration"] * p["scale"]

    def _stddev(self, p: Params) -> Tensor:
        return torch.sqrt(p["concentration"]) * p["scale"]

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        """Solve the cdf in ``log y`` at levels ``q`` that broadcast against ``p[..., None]``.

        ``z``, the normal quantiles of ``q`` for the start, is computed in the graph unless
        given.
        """
        k, scale = p["concentration"][..., None], p["scale"][..., None]
        log_scale = torch.log(scale)
        log_lo = log_scale + (torch.log(q) + _math.lgamma(k + 1)) / k + math.log1p(-1e-6)
        spread = torch.sqrt(k) * torch.sqrt(q / (1 - q))
        log_hi = log_scale + torch.log(k + spread)
        log_lo = torch.minimum(log_lo, log_hi)  # both have the shape of the levels
        k = k.expand_as(log_hi)
        gammainc = _math.gammainc_at(k)  # hoisted out of the loop
        # d F / d log y = x f(x) with x = y / scale, centred as the prefactor of the series.
        log_norm = 0.5 * torch.log(k) - _math.LOG_SQRT_2PI - _math.stirling_rem(k)

        def cdf(t: Tensor) -> Tensor:
            return gammainc(torch.exp(t - log_scale))

        def fn(t: Tensor) -> tuple[Tensor, Tensor]:
            x = torch.exp(t - log_scale)
            return gammainc(x) - q, torch.exp(log_norm - k * _math.phi_ratio(x, k))

        start = log_scale + gamma_quantile_start(k, q, z)
        log_y = _math.newton_root(fn, cdf, log_lo, log_hi, q, start, QUANTILE_STEPS)
        return torch.exp(log_y)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["scale"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

    def _safe_value(self, p: Params) -> Tensor:
        return p["concentration"] * p["scale"]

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
        return _math.levels_last(self._quantile_at, p, p["scale"], noise)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        gamma = torch.distributions.Gamma(p["concentration"], 1 / p["scale"])
        return gamma.rsample(torch.Size(sample_shape), generator=generator)

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Gamma(p["concentration"], 1 / p["scale"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # B(a2, a1) + a1 phi(t1 / t2) + (a1 - a2) log(t1 / t2), with B the centred Bregman
        # divergence of lgamma: no difference of large lgamma terms.
        a1, a2 = p["concentration"], q["concentration"]
        t1, t2 = p["scale"], q["scale"]
        log_r = torch.log(t1) - torch.log(t2)
        return _math.lgamma_bregman(a2, a1) + a1 * _math.phi_ratio(t1, t2) + (a1 - a2) * log_r
