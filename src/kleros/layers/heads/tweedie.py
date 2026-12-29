"""Tweedie (compound Poisson-gamma) distribution head."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentTweedie"]

# Terms of the series over the number of events j that log_prob and cdf sum (design 0031,
# D7). Where the series spans more than SERIES_TERMS integers, the window steps by h > 1
# and the sum is h times the sum of the sampled terms: the terms vary smoothly in j there.
SERIES_TERMS = 128
# Half-width of the window of log_prob, in standard deviations sqrt(j* / (1 + alpha)) of
# the terms around their mode j*: the terms left out are below e^-36 of the largest. With
# 64 terms the window strides already where j = 1 lies 4 standard deviations below the
# mode, and the sum then loses 1e-7 (power 1.95); with 128, 7 (design 0031, D7).
_WINDOW_SD = 8.5
# Terms of the cdf below e^-40 of the largest are left out of its second pass.
_CDF_DROP = 40.0


def _log_poisson(rate: Tensor, j: Tensor) -> Tensor:
    """Return ``log Pois(j; rate)`` for ``j >= 1``, centred: ``-j phi(rate / j) - ...``."""
    return -j * _math.phi_ratio(rate, j) - 0.5 * torch.log(2 * math.pi * j) - _math.stirling_rem(j)


class IndependentTweedie(DistributionHead):
    r"""Tweedie distribution head: exact zeros plus a continuous positive part.

    Maps the network output to the mean and the expected number of events of a
    compound Poisson-gamma distribution for every element of the target: the sum of a
    Poisson number of gamma amounts, 0 when no event occurs. It suits totals such as
    insurance claims or rainfall, which are often exactly 0 and otherwise positive.

    Read more in the :ref:`User Guide <heads-tweedie>`.

    Parameters
    ----------
    power : float
        Tweedie power :math:`p \in (1, 2)`: the variance is proportional to
        :math:`\mu^p`. Fixed, not learned.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``rate`` (relative to ``target_scale``) and of ``event_rate``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects.
    power : float
        The Tweedie power.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If ``power`` is not in ``(1, 2)``, or another argument is invalid.

    See Also
    --------
    IndependentHurdleGamma : Zeros from a separate gate, with any gamma shape.
    IndependentGamma : No zeros; the limit as ``power`` goes to 2.
    IndependentPoisson : Counts; the limit as ``power`` goes to 1, for unit amounts.

    Notes
    -----
    With :math:`\mu` = ``rate`` (the mean, in the units of ``y``) and :math:`\lambda`
    = ``event_rate`` (the expected number of events, unitless),
    :math:`Y = \sum_{i \le N} G_i` with :math:`N \sim \mathrm{Poisson}(\lambda)` and
    :math:`G_i` gamma of shape :math:`\alpha = (2 - p) / (p - 1)` and scale
    :math:`\gamma = \mu / (\lambda \alpha)`. The mass at 0 is :math:`e^{-\lambda}`
    and the density above is

    .. math::

        f(y) = \sum_{j \ge 1} \frac{e^{-\lambda} \lambda^j}{j!}
               \frac{y^{j\alpha - 1} e^{-y/\gamma}}{\Gamma(j\alpha)\, \gamma^{j\alpha}}.

    The usual dispersion is :math:`\phi = \mu^{2-p} / (\lambda (2 - p))`, with
    variance :math:`\phi \mu^p`. Parameterising by :math:`\lambda` instead keeps the
    standardisation scale-only: :math:`\phi` changes with the units of ``y`` as
    ``target_scale ** (2 - p)``, which no role expresses. ``estimate_target_stats_``
    sets ``target_scale`` to the mean of ``y``, zeros included.

    ``log_prob`` is :math:`-\lambda` at 0 and, above, the log-sum of the terms over a
    window of 128 values of :math:`j` around the mode
    :math:`j^* = \lambda (y / \mu)^{2 - p}` of the series [1]_, each written with
    centred Poisson and gamma terms. Where the terms spread over more than 128
    integers (beyond :math:`\pm 8.5` standard deviations of the terms), the window
    steps by :math:`h > 1` and the sum is :math:`h` times the sum of its terms. Error
    below 1e-12 (float64) and 1e-4 (float32) relative to :math:`\max(1, |\log f|)`, for
    :math:`p` from 1.05 to 1.95 and :math:`\lambda` from 0.05 to 1e6, with ``y`` from
    1e-6 to 20 times the mean.

    ``mean`` is :math:`\mu` and ``stddev`` is :math:`\mu / \sqrt{\lambda (2 - p)}`.
    The cdf is :math:`e^{-\lambda} + \sum_j \mathrm{Pois}(j; \lambda)\,
    P(j\alpha, y / \gamma)`, with :math:`P` the regularised incomplete gamma function,
    over 128 terms that a first pass places where they exceed :math:`e^{-40}` of the
    largest; error below 1e-12 (float64) and 1e-4 (float32) relative, over the same
    range with :math:`\lambda` up to 1e4. It evaluates 256 incomplete gamma functions
    per element.

    No quantiles: they would invert this cdf by a root finder, which multiplies its
    graph by the number of steps. ``quantile``, ``quantiles``, ``base_noise`` and
    ``transform_noise`` raise ``NotImplementedError``, so an exported graph serves
    ``mean``, ``stddev`` and the distribution parameters, but no quantiles or samples.
    ``sample`` draws :math:`N` and the gamma sum
    :math:`\mathrm{Gamma}(N\alpha, \gamma)` directly; ``rsample`` does not exist,
    because :math:`N` is discrete. There is no entropy, which the atom at 0 leaves
    undefined, no tail risk (``expected_excess``, ``upper_cvar``, ``lower_cvar``), whose
    expected excess is a series of incomplete gamma functions with no closed form and
    whose conditional values at risk would need quantiles, and no CRPS or KL divergence
    (``SPEC.md`` §9.17). ``to_torch`` raises ``NotImplementedError``.

    The evaluation (:ref:`evaluation`) rates the head stable to raw outputs of scale 10:
    at scale 30, one row in a hundred has a gradient that is not finite and three in a
    thousand a loss, where ``event_rate`` reaches 1e23 or more next to ``rate`` at its
    floor, or ``rate`` reaches 1e33 next to ``event_rate`` at its floor. There
    :math:`\lambda y / \mu` leaves the range of float32, and the loss, about
    :math:`\lambda`, exceeds 1e30. At ``y = 0`` the series is not evaluated, so a large
    ``event_rate`` keeps the finite gradient of :math:`-\lambda`.

    References
    ----------
    .. [1] Dunn, P. K. and Smyth, G. K. (2005). Series evaluation of Tweedie
       exponential dispersion model densities. Statistics and Computing, 15(4),
       267-280. :doi:`10.1007/s11222-005-4070-y`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentTweedie(event_shape=1, power=1.5)
    >>> head.input_size
    2
    >>> params = head(torch.zeros(2, head.input_size))
    >>> head.cdf(params, torch.zeros(2, 1))  # the mass at 0, exp(-1)
    tensor([[0.3679],
            [0.3679]])
    >>> head.log_prob(params, torch.ones(2, 1)).shape
    torch.Size([2, 1])
    """

    _quantile_error = (
        "its cdf is a series of incomplete gamma functions, and a root finder over it "
        "would multiply that graph by its number of steps. Use head.cdf(p, y) for "
        "probabilities, head.mean(p) and head.stddev(p), or quantiles of "
        "head.sample(p, (n,)) along dim 0"
    )

    def __init__(
        self,
        *,
        power: float,
        event_shape: int | Sequence[int] = (),
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        power = float(power)
        if not (1.0 < power < 2.0):
            raise ValueError(
                f"IndependentTweedie needs a power in (1, 2), got power={power!r}; use "
                "IndependentPoisson for power=1 and IndependentGamma for power=2"
            )
        self.power = power
        self._alpha = (2.0 - power) / (power - 1.0)
        super().__init__(
            event_shape=event_shape, target_scale=target_scale, min_positive=min_positive
        )

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "power": self.power}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``rate`` and ``event_rate``, both of shape ``event_shape``.

        ``rate`` is the mean, with role ``"scale"``, so standardisation is scale-only;
        ``event_rate`` is the expected number of events, unitless. Both use the log
        link ``"positive_exp"``.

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
        >>> list(kleros.layers.IndependentTweedie(power=1.5).param_specs())
        ['rate', 'event_rate']
        """
        e = self.event_shape
        return {
            "rate": ParamSpec(e, "positive_exp", role="scale"),
            "event_rate": ParamSpec(e, "positive_exp"),
        }

    def default_quantiles(self) -> tuple[float, ...]:
        """Return no quantile levels: the head has no quantiles.

        Asking ``export_onnx`` for quantiles raises ``NotImplementedError``.

        Returns
        -------
        tuple of float
            ``()``.

        See Also
        --------
        default_summaries : The summaries served by default, ``mean`` and ``stddev``.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentTweedie(power=1.5).default_quantiles()
        ()
        """
        return ()

    # ------------------------------------------------------------------ support

    def _in_support(self, y: Tensor) -> Tensor:
        return y >= 0

    def _safe_value(self, p: Params) -> Tensor:
        return p["rate"]

    # ------------------------------------------------------------------ densities

    def _log_terms_density(self, mu: Tensor, lam: Tensor, y: Tensor) -> Tensor:
        """Return ``log f(y)`` for ``y > 0`` by the windowed series."""
        alpha, k = self._alpha, torch.arange(SERIES_TERMS, dtype=y.dtype, device=y.device)
        with torch.no_grad():
            mode = lam * torch.exp((2 - self.power) * (torch.log(y) - torch.log(mu)))
            spread = torch.sqrt(mode / (1 + alpha))
            step = (2 * _WINDOW_SD * spread / SERIES_TERMS).clamp(min=1.0)
            start = (torch.round(mode) - SERIES_TERMS // 2).clamp(min=1.0)
            integer = start[..., None] + k
            strided = mode[..., None] + step[..., None] * (k - (SERIES_TERMS - 1) / 2)
            j = torch.where((step > 1)[..., None], strided, integer)
            inside = j >= 1
            j = torch.where(inside, j, torch.ones_like(j))
        lam_, z = lam[..., None], (lam * y / mu)[..., None]
        log_t = (
            -j * _math.phi_ratio(lam_.expand_as(j), j)
            - j * alpha * _math.phi_ratio(z.expand_as(j), j)
            - _math.stirling_rem(j)
            - _math.stirling_rem(j * alpha)
            - math.log(2 * math.pi)
            + 0.5 * math.log(alpha)
        )
        log_t = torch.where(inside, log_t, torch.full_like(log_t, -torch.inf))
        return torch.logsumexp(log_t, -1) + torch.log(step) - torch.log(y)

    def _stand_ins(self, p: Params, y: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return ``y > 0`` and ``mu``, ``lambda``, ``y`` for the series, harmless elsewhere.

        At ``y <= 0`` the series is not used; with ``y = mu`` and ``lambda = 1`` there, its
        terms stay finite, so that no ``0 * inf`` reaches the gradient of a large
        ``event_rate`` through the branch not taken.
        """
        mu, lam = p["rate"], p["event_rate"]
        positive = y > 0
        y_safe = torch.where(positive, y, mu)
        lam_safe = torch.where(positive, lam, torch.ones_like(lam))
        return positive, mu, lam_safe, y_safe

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        positive, mu, lam_safe, y_safe = self._stand_ins(p, y)
        lam = p["event_rate"]
        lp = torch.where(positive, self._log_terms_density(mu, lam_safe, y_safe), -lam)
        return torch.where(self._in_support(y), lp, torch.full_like(lp, -torch.inf))

    def _log_cdf_positive(self, mu: Tensor, lam: Tensor, y: Tensor) -> Tensor:
        """Return ``log (F(y) - e^-lambda)`` for ``y > 0``: the sum over ``j >= 1``."""
        alpha = self._alpha
        k = torch.arange(SERIES_TERMS, dtype=y.dtype, device=y.device)
        lam_, z = lam[..., None], (lam * y * alpha / mu)[..., None]

        def log_terms(j: Tensor) -> Tensor:
            log_p, _ = _math.log_gammainc_pair(j * alpha, z.expand_as(j))
            return _log_poisson(lam_.expand_as(j), j) + log_p

        with torch.no_grad():
            # The terms rise with the Poisson weights around lambda and fall with P(j alpha,
            # z) beyond the density's mode j*: a first pass over both finds where they
            # matter, a second puts the SERIES_TERMS terms there.
            mode = lam * torch.exp((2 - self.power) * (torch.log(y) - torch.log(mu)))
            top, bottom = torch.maximum(mode, lam), torch.minimum(mode, lam)
            width = _WINDOW_SD * (torch.sqrt(top) + 1)
            lo = (bottom - width).clamp(min=1.0)
            step = (top + width - lo) / (SERIES_TERMS - 1)
            pilot = log_terms(lo[..., None] + step[..., None] * k)
            keep = pilot >= pilot.max(-1, keepdim=True).values - _CDF_DROP
            last_k = torch.full_like(k, SERIES_TERMS - 1)
            first = torch.where(keep, k, last_k).amin(-1)
            last = torch.where(keep, k, torch.zeros_like(k)).amax(-1)
            lo2 = (lo + step * (first - 1)).clamp(min=1.0)
            hi2 = lo + step * (last + 1)
            step2 = ((hi2 - lo2) / (SERIES_TERMS - 1)).clamp(min=1.0)
            integer = torch.floor(lo2)[..., None] + k
            strided = lo2[..., None] + step2[..., None] * k
            j = torch.where((step2 > 1)[..., None], strided, integer)
        return torch.logsumexp(log_terms(j), -1) + torch.log(step2)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        positive, mu, lam_safe, y_safe = self._stand_ins(p, y)
        lam = p["event_rate"]
        above = torch.exp(self._log_cdf_positive(mu, lam_safe, y_safe))
        c = torch.exp(-lam) + torch.where(positive, above, torch.zeros_like(above))
        return torch.where(y < 0, torch.zeros_like(c), c.clamp(max=1.0))

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # The atom e^-lambda at 0 counts only above 0; the rest is continuous.
        c = self._cdf(p, y)
        return torch.where(y <= 0, torch.zeros_like(c), c)

    # ------------------------------------------------------------------ summaries

    def _mean(self, p: Params) -> Tensor:
        return p["rate"]

    def _stddev(self, p: Params) -> Tensor:
        return p["rate"] / torch.sqrt(p["event_rate"] * (2 - self.power))

    # ------------------------------------------------------------------ sampling

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, batch = self._check_params(p)
        mu, lam = p["rate"], p["event_rate"]
        shape = tuple(int(s) for s in sample_shape) + batch + self.event_shape
        count = torch.poisson(lam.expand(shape), generator=generator)
        events = count > 0
        concentration = torch.where(events, count * self._alpha, torch.ones_like(count))
        scale = (mu / (lam * self._alpha)).expand(shape)
        amount = torch.distributions.Gamma(concentration, 1 / scale).sample(generator=generator)
        return torch.where(events, amount, torch.zeros_like(amount))
