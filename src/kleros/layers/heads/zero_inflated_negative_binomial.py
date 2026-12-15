"""Zero-inflated negative binomial head: extra zeros on overdispersed counts."""

from collections.abc import Sequence

from torch import Tensor

from kleros import _math
from kleros._typing import Params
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

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If an argument is invalid.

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
    head's integer quantile at :math:`(q - \pi) / (1 - \pi)`, from the gamma quantile, a
    signed root and two integer bisection steps (design 0024), with the normal quantile
    of that level taken from both of its tails so that levels near 1 keep their digits.
    ``sample`` draws the gate and the base directly; ``transform_noise`` is the
    ONNX-safe inverse cdf of ``U(0, 1)`` noise. ``rsample`` does not exist.
    ``init_bias_`` accepts ``gate_probs=`` for ``gate_logits``. ``to_torch`` raises
    ``NotImplementedError``.

    :meth:`~kleros.layers.DistributionHead.crps` composes the score of
    :class:`IndependentNegativeBinomial` with the mass at 0: with :math:`Y_c` the base,

    .. math::

        \mathrm{CRPS}(y) = \pi y + (1 - \pi)^2\, \mathrm{CRPS}_c(0)
            + (1 - \pi) \bigl(\mathrm{CRPS}_c(y) - \mathrm{CRPS}_c(0)\bigr),

    which follows from :math:`E|X - y| - \tfrac12 E|X - X'|` and is exact at
    :math:`y = 0` for any :math:`\pi`. Its float32 error is the base's, plus a
    cancellation of order :math:`\epsilon\, E[Y_c] / \mathrm{CRPS}` where the
    base is narrow far from 0; within 3e-5 relative where measured. It costs twice
    the base's score.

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

    has_crps = True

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

    def _make_base(self, event_shape: int | Sequence[int], min_positive: float) -> DistributionHead:
        return IndependentNegativeBinomial(event_shape=event_shape, min_positive=min_positive)

    def _base_quantile_at(self, base: Params, q: Tensor, q_upper: Tensor) -> Tensor:
        assert isinstance(self._base, IndependentNegativeBinomial)
        return self._base._quantile_at(base, q, _math.ndtri(q, q_upper))
