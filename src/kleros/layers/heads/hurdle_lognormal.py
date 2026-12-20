"""Hurdle log-normal head: exact zeros plus log-normal positive values."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Params
from kleros.layers.heads._base import DistributionHead
from kleros.layers.heads._zero import _ZeroHead
from kleros.layers.heads.lognormal import IndependentLogNormal

__all__ = ["IndependentHurdleLogNormal"]


class IndependentHurdleLogNormal(_ZeroHead):
    r"""Hurdle log-normal head: exact zeros plus log-normal positive values.

    Maps the network output to the probability of a zero and the location and scale of
    ``log y`` for the positive values, for every element of the target. It suits amounts
    that are often exactly 0 and otherwise right-skewed: rainfall, insurance claims,
    spend.

    Read more in the :ref:`User Guide <heads-zeros>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics of ``log y`` for ``y > 0``. ``None`` means 0 and 1.
    min_positive : float, default=1e-6
        Floor of the positive distribution parameters (scales relative to
        ``target_scale``).

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects.

    Raises
    ------
    ValueError
        If ``event_shape``, ``min_positive`` or the statistics are invalid.

    See Also
    --------
    IndependentHurdleGamma : Gamma-distributed positive values.
    IndependentLogNormal : No zeros.

    Notes
    -----
    With a continuous base the support is :math:`y \ge 0` with an atom at 0: zeros come
    from the gate only (a hurdle model; for continuous bases hurdle and zero inflation
    coincide).
    With :math:`\pi = \operatorname{sigmoid}(\text{gate\_logits})` = ``P(y = 0)``,

    .. math::

        p(y) = \begin{cases} \pi & y = 0 \\ (1 - \pi)\, f(y) & y > 0 \end{cases}

    with :math:`f` the density of :class:`IndependentLogNormal`, whose distribution
    parameters follow ``gate_logits`` (``"logits_sigmoid"``, no role) in the raw layout.
    ``log_prob`` mixes a mass at 0 with a density above, the standard likelihood of
    these models. Standardisation uses the positive targets only:
    ``estimate_target_stats_`` estimates the mean and standard deviation of ``log y``
    over ``y > 0``. The mean is :math:`(1 - \pi)\, E[Y_c]` and the variance is the
    centred :math:`(1 - \pi) \operatorname{Var}[Y_c] + \pi (1 - \pi) E[Y_c]^2`.

    The quantile is 0 for :math:`q \le \pi`, otherwise the base quantile at
    :math:`(q - \pi) / (1 - \pi)`, given with its complement :math:`(1 - q) / (1 -
    \pi)`; the base quantile is closed form, ``exp(loc + scale * ndtri(...))`` ("erf"
    tier). ``sample`` draws the gate and the base directly; ``transform_noise`` is the
    ONNX-safe inverse cdf of ``U(0, 1)`` noise. ``rsample`` does not exist, because the
    gate is discrete. ``init_bias_`` accepts ``gate_probs=`` for ``gate_logits``.
    ``to_torch`` raises ``NotImplementedError``.

    :meth:`~kleros.layers.DistributionHead.crps` composes the score of
    :class:`IndependentLogNormal` with the mass at 0: with :math:`Y_c > 0` the base,

    .. math::

        \mathrm{CRPS}(y) = \pi |y| + (1 - \pi)^2\, \mathrm{CRPS}_c(0)
            + (1 - \pi) \bigl(\mathrm{CRPS}_c(y) - \mathrm{CRPS}_c(0)\bigr),

    which follows from :math:`E|X - y| - \tfrac12 E|X - X'|` and is exact at
    :math:`y = 0` for any :math:`\pi`. Its float32 error is the base's, plus a
    cancellation of order :math:`\epsilon\, E[Y_c] / \mathrm{CRPS}` where the base
    is narrow far from 0. :class:`~kleros.losses.CRPSLoss` divides it by the base's
    unit. The weight :math:`1 - \pi` enters the log-normal score as a
    shift of ``loc``, so the score stays finite where the base's mean overflows but
    the weighted one does not.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is
    :math:`\pi (-k)_+ + (1 - \pi) E[(B - k)_+]` with the base :math:`B`'s closed form,
    two non-negative terms. ``upper_cvar`` and ``lower_cvar`` apply Rockafellar and
    Uryasev at the quantile; the lower tail mean is 0 at levels up to :math:`\pi`.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentHurdleLogNormal(event_shape=1)
    >>> proj = torch.nn.Linear(4, head.input_size)
    >>> head.init_bias_(proj, zero_weight=True, gate_probs=0.3, loc=0.0, scale=1.0)
    >>> # raw is unconstrained; quantiles at or below P(y = 0) = 0.3 are 0
    >>> q = head.quantiles(head(proj(torch.randn(2, 4))), (0.2, 0.65)).detach()
    >>> q[..., 0]
    tensor([[0.],
            [0.]])
    >>> # 0.65 is the median of the positive part: exp(loc) = 1
    >>> torch.allclose(q[..., 1], torch.ones(2, 1))
    True
    """

    has_crps = True
    has_cvar = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _weighted_base_crps(self, base: Params, y: Tensor, log_w: Tensor) -> Tensor:
        # w CRPS(y; loc, scale) = CRPS(w y; loc + log w, scale): w X is log-normal too, so
        # the weighted score stays finite where the base's mean alone would overflow.
        return self._base._crps(
            {"loc": base["loc"] + log_w, "scale": base["scale"]}, y * torch.exp(log_w)
        )

    def _make_base(self, event_shape: int | Sequence[int], min_positive: float) -> DistributionHead:
        return IndependentLogNormal(event_shape=event_shape, min_positive=min_positive)

    def _base_quantile_at(self, base: Params, q: Tensor, q_upper: Tensor) -> Tensor:
        z = _math.ndtri(q, q_upper)
        return torch.exp(base["loc"][..., None] + base["scale"][..., None] * z)
