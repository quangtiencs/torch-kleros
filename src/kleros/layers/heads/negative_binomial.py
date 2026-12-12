"""Negative binomial distribution head for overdispersed counts."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads import _count
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.poisson import _is_count

__all__ = ["IndependentNegativeBinomial"]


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
    bisection_steps : int, default=None
        Integer bisection iterations of the quantiles and of ``transform_noise``. The
        quantiles at levels in ``[1e-3, 1 - 1e-3]`` are exact with
        ``ceil(log2(32 * stddev + 2))`` steps. ``None`` means 30, which covers a standard
        deviation up to about 3e7, or the steps derived from ``max_stddev``.
    max_stddev : float, default=None
        Largest standard deviation of the counts the head will serve. When given, every
        call bisects in just enough steps for its levels at that standard deviation, for
        example 7 instead of 30 for the levels 0.05 to 0.95 at ``max_stddev=10``;
        samples use the widest levels of the noise's dtype (16 steps in float32). Params
        with a larger standard deviation warn in losses and on export. Pass it or
        ``bisection_steps``, not both.

    Attributes
    ----------
    bisection_steps : int or None
        Integer bisection iterations of the quantiles, as given.
    max_stddev : float or None
        Largest standard deviation the derived steps cover, as given.
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If ``bisection_steps < 1``, ``max_stddev <= 0``, both are given, or another
        argument is invalid.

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
    are integers from integer bisection between Cantelli brackets; when ``q`` lies within
    1e-4 of a jump of ``F`` they may be off by one. ``sample`` draws a gamma rate and then
    a Poisson count; ``transform_noise`` is the ONNX-safe inverse cdf of ``U(0, 1)`` noise.
    ``rsample`` does not exist.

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

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
        bisection_steps: int | None = None,
        max_stddev: float | None = None,
    ) -> None:
        _count.check_count_steps(bisection_steps, max_stddev)
        self.bisection_steps = bisection_steps
        self.max_stddev = max_stddev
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

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            **super()._constructor_kwargs(),
            "bisection_steps": self.bisection_steps,
            "max_stddev": self.max_stddev,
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
        c = _math.betainc(r.expand_as(kk), kk.clamp(min=0.0) + 1, prob, prob1)
        return torch.where(kk < 0, torch.zeros_like(c), c)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        prob, prob1 = self._probs(p)
        return self._cdf_at(p["concentration"], prob, prob1, y)

    def _mean(self, p: Params) -> Tensor:
        return p["rate"]

    def _stddev(self, p: Params) -> Tensor:
        mu = p["rate"]
        return torch.sqrt(mu) * torch.sqrt(1 + mu / p["concentration"])

    def _steps(self, q_low: float, q_high: float) -> int:
        return _count.count_steps(self.bisection_steps, self.max_stddev, q_low, q_high)

    def _steps_warning(self, p: Params) -> list[str]:
        if self.bisection_steps is not None:
            return []
        stddev = torch.sqrt(p["rate"]) * torch.sqrt(1 + p["rate"] / p["concentration"])
        return _count.count_steps_warning(type(self).__name__, self.max_stddev, stddev)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return self._steps_warning(p)

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        return self._steps_warning(p)

    def _quantile_at(self, p: Params, q: Tensor, steps: int | None = None) -> Tensor:
        """Quantiles at levels ``q``; ``steps=None`` covers every level of the dtype."""
        if steps is None:
            steps = self._steps(*_count.noise_levels(q.dtype))
        zero = torch.zeros_like(q)
        mu, r = p["rate"][..., None] + zero, p["concentration"][..., None] + zero
        prob, prob1 = r / (r + mu), mu / (r + mu)
        lo, hi = _math.count_bracket(mu, torch.sqrt(mu) * torch.sqrt(1 + mu / r), q)
        return _math.integer_bisect(lambda k: self._cdf_at(r, prob, prob1, k), lo, hi, q, steps)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["rate"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, self._steps(min(levels), max(levels)))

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
