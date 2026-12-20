"""Mixture of Student's t distributions per element."""

import math
from collections.abc import Sequence

from torch import Tensor

from kleros import _math
from kleros.layers.heads._location_scale import _LocationScaleHead
from kleros.layers.heads._mixture import _MixtureHead
from kleros.layers.heads.student_t import IndependentStudentT

__all__ = ["IndependentMixtureStudentT"]


class IndependentMixtureStudentT(_MixtureHead):
    r"""Mixture of Student's t distributions, one mixture per target element.

    Maps the network output to the weights, locations and scales of ``K`` Student's t
    components for every element of the target. Its components have heavy tails with a
    shared, fixed number of degrees of freedom, so it fits multimodal targets with
    outliers in each mode.

    Read more in the :ref:`User Guide <heads-mixture-normal>`.

    Parameters
    ----------
    df : float
        Degrees of freedom :math:`\nu > 0` of every component. Fixed, not learned.
    num_components : int
        Number of components ``K >= 1``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.
    bisection_steps : int, default=30
        Bisection iterations of the quantiles, unrolled in exported graphs.

    Attributes
    ----------
    df : float
        Degrees of freedom.
    num_components : int
        Number of components.
    bisection_steps : int
        Bisection iterations of the quantiles.
    input_size : int
        Number of raw features the head expects, ``3 * K * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``num_components < 1``, ``bisection_steps < 1``, ``df <= 0``, or another argument
        is invalid.

    See Also
    --------
    IndependentMixtureNormal : Normal components.
    IndependentStudentT : One component; closed-form quantiles.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \sum_{k=1}^{K} \pi_k \, f(y \mid \mu_k, \sigma_k),
        \qquad \pi = \operatorname{softmax}(\text{logits})

    with :math:`f` the Student's t density of :class:`IndependentStudentT`, ``logits``
    (``"logits_softmax"``, no role), ``loc`` :math:`\mu_k` (``"real"``, role
    ``"location"``) and ``scale`` :math:`\sigma_k` (``"positive"``, role ``"scale"``),
    each of shape ``(*event_shape, K)``. It is a mixture per element, not over the whole
    target vector. The mean exists for ``df > 1`` and the standard deviation for ``df >
    2``; otherwise they raise ``ValueError`` and are not served. The standard deviation
    uses the centred form :math:`\sqrt{\sum_k \pi_k (s_k^2 + (m_k - \text{mean})^2)}`
    with the component means :math:`m_k` and standard deviations :math:`s_k`.

    Quantiles bisect the ONNX-safe cdf for ``bisection_steps`` steps between the exact
    bracket ``min_k`` and ``max_k`` of the component quantiles. Inside the bisection the
    component cdf is a Chebyshev series fitted once for ``df`` (design 0021): with
    :math:`w = \nu / (\nu + z^2)`, :math:`F(z) = w^{\nu/2} h(u)` for :math:`z \le 0`,
    where :math:`h` is analytic in :math:`u = -|z| / \sqrt{\nu + z^2} \in [-1, 0]`. Its
    series meets 1e-8 in float32 (8 to 40 terms, up to ``df`` of about 1900; the float32
    evaluation adds rounding of up to 4e-7) and 1e-14 in float64 (15 to 41 terms, up to
    ``df`` of about 270); where it would need more than 41 terms, the
    cdf of :class:`IndependentStudentT` is used, as by :meth:`cdf`. Every step adds one
    cdf evaluation to an exported graph. In float64, two safeguarded Newton steps follow
    the bisection, which brings the level error from up to 3e-5 (components far apart)
    to about 1e-12; float32 is at its rounding after the bisection and skips them.
    ``rsample`` does not exist, because the component choice is discrete.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is the weighted sum of the
    components' own closed forms, non-negative terms. ``upper_cvar`` and ``lower_cvar``
    apply Rockafellar and Uryasev at the bisected quantile: an error of the quantile
    enters to second order.
    They exist for ``df > 1`` and raise ``ValueError`` otherwise.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentMixtureStudentT(df=4.0, num_components=3, event_shape=1)
    >>> head.input_size
    9
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.quantiles(params, (0.1, 0.9)).shape
    torch.Size([4, 1, 2])
    """

    def __init__(
        self,
        *,
        df: float,
        num_components: int,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
        bisection_steps: int = 30,
    ) -> None:
        df = float(df)
        if not (math.isfinite(df) and df > 0):
            raise ValueError(f"IndependentMixtureStudentT needs a finite df > 0, got df={df!r}")
        self.df = df
        super().__init__(
            num_components=num_components,
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
            bisection_steps=bisection_steps,
        )

    def _bisection_cdf(self, z: Tensor) -> Tensor:
        coeffs = _math.student_t_cdf_chebyshev(self.df, z.dtype)  # a choice on the dtype
        if coeffs is None:
            return super()._bisection_cdf(z)
        return _math.student_t_cdf_cheb(z, self.df, coeffs)

    def _make_component(self) -> tuple[_LocationScaleHead, _LocationScaleHead]:
        student = IndependentStudentT(df=self.df)
        return student, student

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "df": self.df}
