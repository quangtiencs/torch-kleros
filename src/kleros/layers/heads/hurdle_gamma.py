"""Hurdle gamma head: exact zeros plus gamma-distributed positive values."""

from collections.abc import Sequence

from torch import Tensor

from kleros._typing import Params
from kleros.layers.heads._base import DistributionHead
from kleros.layers.heads._zero import _ZeroHead
from kleros.layers.heads.gamma import IndependentGamma

__all__ = ["IndependentHurdleGamma"]


class IndependentHurdleGamma(_ZeroHead):
    r"""Hurdle gamma head: exact zeros plus gamma-distributed positive values.

    Maps the network output to the probability of a zero and the shape and scale of a
    gamma distribution for the positive values, for every element of the target. It
    suits amounts that are often exactly 0 and otherwise positive with a spread that
    grows with the level.

    Read more in the :ref:`User Guide <heads-zeros>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1.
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
    IndependentHurdleLogNormal : Log-normal positive values.
    IndependentGamma : No zeros.

    Notes
    -----
    With a continuous base the support is :math:`y \ge 0` with an atom at 0: zeros come
    from the gate only (a hurdle model; for continuous bases hurdle and zero inflation
    coincide).
    With :math:`\pi = \operatorname{sigmoid}(\text{gate\_logits})` = ``P(y = 0)``,

    .. math::

        p(y) = \begin{cases} \pi & y = 0 \\ (1 - \pi)\, f(y) & y > 0 \end{cases}

    with :math:`f` the density of :class:`IndependentGamma`, whose distribution
    parameters follow ``gate_logits`` (``"logits_sigmoid"``, no role) in the raw layout.
    ``log_prob`` mixes a mass at 0 with a density above, the standard likelihood of
    these models. Standardisation uses the positive targets only:
    ``estimate_target_stats_`` sets ``target_scale`` to the mean of ``y`` over
    ``y > 0``. The mean is :math:`(1 - \pi)\, E[Y_c]` and the variance is the centred
    :math:`(1 - \pi) \operatorname{Var}[Y_c] + \pi (1 - \pi) E[Y_c]^2`.

    The quantile is 0 for :math:`q \le \pi`, otherwise the base quantile at
    :math:`(q - \pi) / (1 - \pi)`, which solves the incomplete gamma function by
    safeguarded Newton, as :class:`IndependentGamma` does ("special" tier).
    ``sample`` draws the gate and the base directly; ``transform_noise`` is the
    ONNX-safe inverse cdf of ``U(0, 1)`` noise. ``rsample`` does not exist, because the
    gate is discrete. ``init_bias_`` accepts ``gate_probs=`` for ``gate_logits``.
    ``to_torch`` raises ``NotImplementedError``.

    :meth:`~kleros.layers.DistributionHead.crps` composes the score of
    :class:`IndependentGamma` with the mass at 0: with :math:`Y_c > 0` the base,

    .. math::

        \mathrm{CRPS}(y) = \pi |y| + (1 - \pi)^2\, \mathrm{CRPS}_c(0)
            + (1 - \pi) \bigl(\mathrm{CRPS}_c(y) - \mathrm{CRPS}_c(0)\bigr),

    which follows from :math:`E|X - y| - \tfrac12 E|X - X'|` and is exact at
    :math:`y = 0` for any :math:`\pi`. Its float32 error is the base's, plus a
    cancellation of order :math:`\epsilon\, E[Y_c] / \mathrm{CRPS}` where the base
    is narrow far from 0. :class:`~kleros.losses.CRPSLoss` divides it by the base's
    unit.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is
    :math:`\pi (-k)_+ + (1 - \pi) E[(B - k)_+]` with the base :math:`B`'s closed form,
    two non-negative terms. ``upper_cvar`` and ``lower_cvar`` apply Rockafellar and
    Uryasev at the quantile; the lower tail mean is 0 at levels up to :math:`\pi`.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentHurdleGamma(event_shape=1, target_scale=50.0)
    >>> # raw is unconstrained; the head keeps the gate in (0, 1) and the scale > 0
    >>> params = head(torch.zeros(2, head.input_size))
    >>> head.cdf(params, torch.zeros(2, 1))
    tensor([[0.5000],
            [0.5000]])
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

    def _make_base(self, event_shape: int | Sequence[int], min_positive: float) -> DistributionHead:
        return IndependentGamma(event_shape=event_shape, min_positive=min_positive)

    def _base_quantile_at(self, base: Params, q: Tensor, q_upper: Tensor) -> Tensor:
        assert isinstance(self._base, IndependentGamma)
        return self._base._quantile_at(base, q)
