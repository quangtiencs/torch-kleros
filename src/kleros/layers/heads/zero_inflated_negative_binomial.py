"""Zero-inflated negative binomial head: extra zeros on overdispersed counts."""

from collections.abc import Sequence

from torch import Tensor

from kleros._typing import Params
from kleros.layers.heads import _count
from kleros.layers.heads._base import DistributionHead
from kleros.layers.heads._zero import _ZeroHead
from kleros.layers.heads.negative_binomial import IndependentNegativeBinomial

__all__ = ["IndependentZeroInflatedNegativeBinomial"]


class IndependentZeroInflatedNegativeBinomial(_ZeroHead):
    r"""Zero-inflated negative binomial head: extra zeros on overdispersed counts.

    Maps the network output to the probability of a structural zero and the mean count
    and concentration of a negative binomial distribution, for every element of the
    target. It suits overdispersed counts with excess zeros, such as intermittent demand
    or claims.

    Read more in the :ref:`User Guide <heads-zeros>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic on ``rate``. ``None`` means 1.
    min_positive : float, default=1e-6
        Floor of the positive distribution parameters (scales relative to
        ``target_scale``).
    bisection_steps : int, default=None
        Integer bisection iterations of the quantiles and of ``transform_noise``.
        ``None`` means 30, or the steps derived from ``max_stddev``.
    max_stddev : float, default=None
        Largest standard deviation of the count component the head will serve, as for
        :class:`IndependentNegativeBinomial`. The level of the count component is at
        most the level asked for, so the steps follow the largest level. Pass it or
        ``bisection_steps``, not both.

    Attributes
    ----------
    bisection_steps : int or None
        Integer bisection iterations of the quantiles, as given.
    max_stddev : float or None
        Largest standard deviation the derived steps cover, as given.
    input_size : int
        Number of raw features the head expects.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If ``bisection_steps < 1``, ``max_stddev <= 0``, both are given, or another
        argument is invalid.

    See Also
    --------
    IndependentZeroInflatedPoisson : Variance equal to the mean of the base.
    IndependentNegativeBinomial : No extra zeros.

    Notes
    -----
    The support is the non-negative integers, in any real or integer dtype. Zeros come
    from the gate and from the base. With :math:`\pi =
    \operatorname{sigmoid}(\text{gate\_logits})`,

    .. math::

        P(y = 0) = \pi + (1 - \pi) P_c(0), \qquad P(y = k) = (1 - \pi) P_c(k), \; k \ge 1

    with :math:`P_c` the mass function of :class:`IndependentNegativeBinomial`, whose
    distribution parameters follow ``gate_logits`` (``"logits_sigmoid"``, no role) in
    the raw layout. The zero term is a ``logaddexp``. Standardisation is scale-only on
    ``rate``, over all targets, as for the base head. The mean is :math:`(1 - \pi) \mu`
    and the variance the centred :math:`(1 - \pi) \operatorname{Var}[Y_c] + \pi (1 -
    \pi) \mu^2`. Quantiles are 0 for :math:`q \le \pi`, and otherwise the base
    head's integer quantile at :math:`(q - \pi) / (1 - \pi)`, one integer bisection;
    they may be off by one where ``q`` sits on a jump.
    ``sample`` draws the gate and the base directly; ``transform_noise`` is the
    ONNX-safe inverse cdf of ``U(0, 1)`` noise. ``rsample`` does not exist.
    ``init_bias_`` accepts ``gate_probs=`` for ``gate_logits``. ``to_torch`` raises
    ``NotImplementedError``.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentZeroInflatedNegativeBinomial(event_shape=1)
    >>> head.input_size
    3
    >>> # raw is unconstrained; the head keeps the gate in (0, 1) and rate, concentration > 0
    >>> params = head(torch.zeros(2, head.input_size))
    >>> sorted(params)
    ['concentration', 'gate_logits', 'rate']
    """

    _continuous_base = False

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

    def _make_base(self, event_shape: int | Sequence[int], min_positive: float) -> DistributionHead:
        return IndependentNegativeBinomial(
            event_shape=event_shape,
            min_positive=min_positive,
            bisection_steps=self.bisection_steps,
            max_stddev=self.max_stddev,
        )

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            **super()._constructor_kwargs(),
            "bisection_steps": self.bisection_steps,
            "max_stddev": self.max_stddev,
        }

    def _base_quantile_at(
        self, base: Params, q: Tensor, q_upper: Tensor, q_high: float | None = None
    ) -> Tensor:
        assert isinstance(self._base, IndependentNegativeBinomial)
        low, high = _count.noise_levels(q.dtype)
        steps = self._base._steps(low, high if q_high is None else q_high)
        return self._base._quantile_at(base, q, steps)

    def _steps_warning(self, p: Params) -> list[str]:
        assert isinstance(self._base, IndependentNegativeBinomial)
        if self.bisection_steps is not None:
            return []
        stddev = self._base._stddev(self._split(p)[2])
        return _count.count_steps_warning(type(self).__name__, self.max_stddev, stddev)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return self._steps_warning(p)

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        return self._steps_warning(p)
