"""Poisson distribution head for counts."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads import _count
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentPoisson"]


def _is_count(y: Tensor) -> Tensor:
    return torch.isfinite(y) & (y >= 0) & (y == torch.floor(y))


class IndependentPoisson(DistributionHead):
    r"""Poisson distribution head for counts.

    Maps the network output to the mean count of an independent Poisson distribution for
    every element of the target: Poisson regression. It suits counts whose variance equals
    their mean, such as arrivals in a fixed window.

    Read more in the :ref:`User Guide <heads-poisson>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the mean
        count.
    min_positive : float, default=1e-6
        Floor of ``rate``, relative to ``target_scale``.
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
        Number of raw features the head expects, ``prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If ``bisection_steps < 1``, ``max_stddev <= 0``, both are given, or another
        argument is invalid.

    See Also
    --------
    IndependentNegativeBinomial : Overdispersed counts, variance above the mean.

    Notes
    -----
    The support is the non-negative integers; ``y`` may have any real or integer dtype, and
    non-integer or negative values have ``log_prob = -inf``. The mass function is

    .. math::

        P(y = k) = \frac{\lambda^k e^{-\lambda}}{k!}

    with :math:`\lambda` = ``rate`` (``"positive_exp"``, role ``"scale"``), the mean count.
    Standardisation is scale-only on ``rate``: ``estimate_target_stats_`` sets ``target_scale`` to
    the mean count, ``rate = target_scale * v``, and ``y`` is never transformed, so there is
    no NLL offset. ``log_prob`` uses the centred form
    :math:`-k\,\varphi(\lambda / k) - \tfrac12 \log(2 \pi k) - r(k)` with
    :math:`\varphi(r) = r - 1 - \log r` and the Stirling remainder :math:`r`; the direct
    :math:`k \log \lambda - \lambda - \log k!` loses about 0.6 nats in float32 for counts near
    1e6. The mean is :math:`\lambda` and the standard deviation :math:`\sqrt{\lambda}`.

    The cdf is :math:`1 - P(\lfloor y \rfloor + 1, \lambda)` with the ONNX-safe incomplete
    gamma function. Quantiles are integers, :math:`\min\{k : F(k) \ge q\}`, found by
    integer bisection between Cantelli brackets; when ``q`` lies within 1e-4 of a jump of
    ``F`` they may be off by one. Float32 represents counts exactly only up to
    :math:`2^{24}`. ``sample`` draws with ``torch.poisson``; ``transform_noise`` is the
    ONNX-safe inverse cdf of ``U(0, 1)`` noise. ``rsample`` does not exist.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> counts = torch.tensor([[0.0], [3.0], [6.0]])
    >>> head = kleros.layers.IndependentPoisson(event_shape=1)
    >>> head = head.estimate_target_stats_(counts)
    >>> head.target_scale
    tensor([3.])
    >>> # raw is unconstrained; the head keeps rate > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.quantiles(params, (0.5, 0.9))[0]
    tensor([[3., 5.]])
    """

    has_kl = True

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
        """Declare ``rate``, the mean count, of shape ``event_shape``.

        ``rate`` uses the log link ``"positive_exp"``, which trains count rates better than
        softplus at large counts (design 0001, Q2), and the role ``"scale"``, so
        standardisation multiplies it by the mean count.

        Returns
        -------
        dict of str to ParamSpec
            The one distribution parameter.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentPoisson().param_specs()
        {'rate': ParamSpec(shape=(), constraint='positive_exp', role='scale')}
        """
        return {"rate": ParamSpec(self.event_shape, "positive_exp", role="scale")}

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            **super()._constructor_kwargs(),
            "bisection_steps": self.bisection_steps,
            "max_stddev": self.max_stddev,
        }

    def _in_support(self, y: Tensor) -> Tensor:
        return _is_count(y)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        rate = p["rate"]
        count = _is_count(y)
        k = torch.where(count, y, torch.ones_like(y)).clamp(min=1.0)
        centred = (
            -k * _math.phi_ratio(rate, k) - 0.5 * torch.log(2 * math.pi * k) - _math.stirling_rem(k)
        )
        lp = torch.where(y == 0, -rate, centred)
        return torch.where(count, lp, torch.full_like(lp, -torch.inf))

    def _cdf_at(self, rate: Tensor, k: Tensor) -> Tensor:
        """``P(Y <= k)`` for integer-valued ``k`` (0 below 0)."""
        kk = torch.floor(k).clamp(min=-1.0)
        upper = 1 - _math.gammainc(kk.clamp(min=0.0) + 1, rate.expand_as(kk))
        return torch.where(kk < 0, torch.zeros_like(upper), upper)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return self._cdf_at(p["rate"], y)

    def _mean(self, p: Params) -> Tensor:
        return p["rate"]

    def _stddev(self, p: Params) -> Tensor:
        return torch.sqrt(p["rate"])

    def _steps(self, q_low: float, q_high: float) -> int:
        return _count.count_steps(self.bisection_steps, self.max_stddev, q_low, q_high)

    def _steps_warning(self, p: Params) -> list[str]:
        if self.bisection_steps is not None:
            return []
        stddev = torch.sqrt(p["rate"])
        return _count.count_steps_warning(type(self).__name__, self.max_stddev, stddev)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return self._steps_warning(p)

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        return self._steps_warning(p)

    def _quantile_at(self, p: Params, q: Tensor, steps: int | None = None) -> Tensor:
        """Quantiles at levels ``q``; ``steps=None`` covers every level of the dtype."""
        if steps is None:
            steps = self._steps(*_count.noise_levels(q.dtype))
        rate = p["rate"][..., None] + torch.zeros_like(q)
        lo, hi = _math.count_bracket(rate, torch.sqrt(rate), q)
        return _math.integer_bisect(lambda k: self._cdf_at(rate, k), lo, hi, q, steps)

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
        rate = p["rate"].expand(*sample_shape, *p["rate"].shape)
        return torch.poisson(rate, generator=generator)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Poisson(p["rate"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # l1 log(l1 / l2) - l1 + l2 = l1 phi(l2 / l1), non-negative and centred.
        return p["rate"] * _math.phi_ratio(q["rate"], p["rate"])
