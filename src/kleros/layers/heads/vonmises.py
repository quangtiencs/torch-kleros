"""Von Mises distribution head for angles."""

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec, _no_autocast

__all__ = ["IndependentVonMises"]


class IndependentVonMises(DistributionHead):
    r"""Von Mises distribution head for angles, such as wind or wave directions.

    Maps the network output to the mean direction and the concentration of an
    independent von Mises distribution, the circular analogue of the normal, for every
    element of the target. Angles wrap around: 359 degrees is close to 1 degree, which a
    normal head on the raw angle cannot know.

    Read more in the :ref:`User Guide <heads-vonmises>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    min_positive : float, default=1e-6
        Floor of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If an argument is invalid.

    See Also
    --------
    IndependentNormal : For angles that never come near the cut, or unwrapped angles.

    Notes
    -----
    Angles are in radians. With :math:`\mu` = ``loc`` (``"real"``, no role) and
    :math:`\kappa` = ``concentration`` (``"positive_exp"``, no role), the density is

    .. math::

        p(y) = \frac{\exp(\kappa \cos(y - \mu))}{2 \pi I_0(\kappa)},

    computed as
    :math:`-2\kappa \sin^2((y - \mu)/2) - \log(2\pi\, I_0(\kappa) e^{-\kappa})`
    with ``i0e``: large concentrations neither overflow nor cancel near the mean. It is
    periodic, so every finite angle is in the support; ``loc`` is unconstrained and only
    matters modulo :math:`2\pi`.

    The summaries are circular: ``mean`` is the mean direction, ``loc`` wrapped to
    :math:`[-\pi, \pi)`, and ``circular_stddev`` is
    :math:`\sqrt{-2 \log(I_1(\kappa) / I_0(\kappa))}`. ``stddev`` does not exist and
    raises ``ValueError``. The cdf, the quantiles and the samples measure angles on the
    circle cut opposite the mean direction :math:`m`, as ``scipy.stats.vonmises`` does:
    quantiles and samples lie in :math:`(m - \pi, m + \pi]`, and ``cdf(m) = 1/2``. So a
    central interval never wraps; wrap a result to :math:`[-\pi, \pi)` with
    ``torch.remainder(y + pi, 2 * pi) - pi`` when needed.

    The cdf uses the algorithm of Hill [1]_, ONNX-safe: for :math:`\kappa < 50` a series
    of 52 terms in :math:`\sin(n x)` with Bessel ratios from a backward recurrence, and
    above a normal approximation in :math:`\sin(x / 2)`. Its error is at most
    :math:`3 \cdot 10^{-6}` ("erf" tier). Above the switch the quantile inverts the
    normal approximation in closed form; below, six evaluations of safeguarded Newton
    on the series reach its rounding, about :math:`10^{-15}` in float64 and
    :math:`2 \cdot 10^{-7}` in float32.
    ``sample`` uses the rejection sampler of ``torch.distributions.VonMises``.
    ``transform_noise`` inverts the cdf on ``U(0, 1)`` noise, and so does ``sample``
    when it is given a ``generator``, which that sampler does not take. ``rsample``
    does not exist.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps` is the circular CRPS [2]_,

    .. math::

        \mathrm{CRPS}(y) = E\, d(X, y) - \tfrac12 E\, d(X, X'),

    with :math:`d` the arc distance, in radians: the CRPS of the real line with
    :math:`|x - y|` replaced by the distance along the circle. It is not the integral
    of :math:`(F - \mathbf{1})^2`, and its derivative in ``y`` is not :math:`2F - 1`
    but :math:`2 P(X \in (y - \pi, y)) - 1`, the mass of the half circle behind ``y``
    minus that of the half circle ahead. Below :math:`\kappa = 50` it is the Fourier
    series of the arc distance, 26 non-negative terms with the Bessel ratios of the
    cdf; above, expansions in :math:`1/\kappa` with exact coefficients. Its float32
    error is about 1e-6 for targets within half a turn of ``loc``; a target several
    turns away carries the float32 rounding of the angle, as ``log_prob`` does. The
    score is proper, and strictly proper within the von Mises family, but not over all
    distributions on the circle: it ignores the even harmonics, so a uniform forecast
    and a mixture of two opposite modes score alike. :class:`~kleros.losses.CRPSLoss`
    trains the head with it, at about 40 times the cost of the NLL.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log(2\pi I_0(\kappa)) - \kappa A(\kappa)` with :math:`A = I_1 / I_0`,
    formed as :math:`\log 2\pi + (\log I_0(\kappa) - \kappa) + \kappa (1 - A)` from
    ONNX-safe helpers, so that neither :math:`\kappa` nor :math:`I_0(\kappa)` overflows.

    References
    ----------
    .. [1] Hill, G. W. (1977). Algorithm 518: Incomplete Bessel function I0. The von
       Mises distribution. ACM Transactions on Mathematical Software, 3(3), 279-284.
       :doi:`10.1145/355744.355753`
    .. [2] Grimit, E. P., Gneiting, T., Berrocal, V. J. and Johnson, N. A. (2006). The
       continuous ranked probability score for circular variables and its application
       to mesoscale forecast ensemble verification. *Quarterly Journal of the Royal
       Meteorological Society* 132(621C), 2925–2942. :doi:`10.1256/qj.05.235`

    Examples
    --------
    >>> import math
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentVonMises(event_shape=1)
    >>> head.input_size
    2
    >>> # raw is unconstrained; the head keeps the concentration positive
    >>> params = {"loc": torch.tensor([[3.0]]), "concentration": torch.tensor([[50.0]])}
    >>> # 3.0 and -3.0 radians are only 0.28 apart on the circle
    >>> head.log_prob(params, torch.tensor([[-3.0]])) > head.log_prob(
    ...     params, torch.tensor([[2.0]])
    ... )
    tensor([[True]])
    >>> q = head.quantiles(params, (0.05, 0.95))
    >>> bool(q[0, 0, 0] < 3.0 < q[0, 0, 1])  # the interval does not wrap
    True
    >>> round(float(head.circular_stddev(params)), 4)
    0.1421
    """

    has_kl = True
    has_entropy = True
    _tail_error = (
        "angles on the circle have no order: where a tail starts depends on where the "
        "circle is cut. Use head.mean(p) and head.circular_stddev(p), or head.entropy(p) "
        "for the spread"
    )

    has_crps = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` (``"real"``) and ``concentration`` (``"positive_exp"``).

        Neither has a role: angles are not standardised.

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
        >>> list(kleros.layers.IndependentVonMises().param_specs())
        ['loc', 'concentration']
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    def supported_summaries(self) -> tuple[str, ...]:
        r"""Return ``("mean", "circular_stddev", "entropy")``: an angle has no variance.

        ``mean`` is the mean direction in :math:`[-\pi, \pi)`.

        Returns
        -------
        tuple of str
            The summaries that ``export_onnx`` can serve.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentVonMises().supported_summaries()
        ('mean', 'circular_stddev', 'entropy')
        """
        return ("mean", "circular_stddev") + self._entropy_summary()

    @_no_autocast
    def circular_stddev(self, p: Params) -> Tensor:
        r"""Compute the circular standard deviation per element.

        :math:`\sqrt{-2 \log R}` with the mean resultant length
        :math:`R = I_1(\kappa) / I_0(\kappa)`, in radians; ONNX-safe, and a served summary.
        It is close to :math:`1 / \sqrt{\kappa}` for large concentrations.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Circular standard deviation in radians.

        See Also
        --------
        mean : The mean direction.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentVonMises()
        >>> p = {"loc": torch.zeros(1), "concentration": torch.tensor([1e4])}
        >>> round(float(head.circular_stddev(p)), 5)
        0.01
        """
        p, _ = self._check_params(p)
        return torch.sqrt(-2 * _math.log_bessel_ratio(p["concentration"]))

    # ------------------------------------------------------------------ hooks

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        k = p["concentration"]
        log_norm = math.log(2 * math.pi) + torch.log(torch.special.i0e(k))
        # Centred: cos(d) - 1 = -2 sin^2(d / 2), which does not cancel for small d (in
        # float32, cos(1e-3) - 1 keeps one digit, and kappa = 1e6 magnifies the loss).
        half = torch.sin((y - p["loc"]) / 2)
        return -2 * k * half * half - log_norm

    def _centre(self, p: Params) -> Tensor:
        return _math.wrap_angle(p["loc"])

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # The circular CRPS, E d(X, y) - E d(X, X') / 2 with the arc distance d.
        a = _math.wrap_angle(y - p["loc"]).abs()
        return _math.vonmises_crps(a, p["concentration"])

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        m = self._centre(p)
        d = -_math.wrap_angle(m - y)  # in (-pi, pi]
        return _math.vonmises_cdf_at(p["concentration"])(d)

    def _mean(self, p: Params) -> Tensor:
        return self._centre(p)

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        # z: the normal quantile of q, from Python for served levels (design 0009, D2).
        if z is None:
            z = _math.ndtri(q, 1 - q)
        zero = torch.zeros_like(q)
        k = p["concentration"][..., None] + zero
        d = _math.vonmises_quantile(k, q + zero, z + zero)
        return self._centre(p)[..., None] + d

    def _quantile_frame(self, p: Params, y: Tensor) -> Tensor:
        # Quantiles lie in (m - pi, m + pi]: the same angle as y, on that branch.
        m = self._centre(p)
        return m - _math.wrap_angle(m - y)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["loc"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

    def _safe_value(self, p: Params) -> Tensor:
        return self._centre(p)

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
        return _math.levels_last(self._quantile_at, p, p["loc"], noise)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        if generator is not None:
            return None  # torch's rejection sampler takes no generator: invert the cdf
        p, _ = self._check_params(p)
        m = self._centre(p)
        draw: Callable[[torch.Size], Tensor] = torch.distributions.VonMises(
            m, p["concentration"]
        ).sample
        s = draw(torch.Size(sample_shape))
        return m - _math.wrap_angle(m - s)  # in (m - pi, m + pi]

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.VonMises(p["loc"], p["concentration"])

    def _entropy(self, p: Params) -> Tensor:
        # log(2 pi I0(k)) - k A(k) = log 2 pi + log i0e(k) + k (1 - A): the scaled log I0
        # and 1 - A from expm1 of log A, so that neither k nor I0(k) overflows and nothing
        # cancels. Both ONNX-safe: torch.special.i0e has no ONNX function, and ONNX writes
        # torch.expm1 as exp - 1.
        k = p["concentration"]
        log_a = _math.log_bessel_ratio(k)
        log_i0e = _math.log_bessel_iv_scaled(0.0, k)
        return math.log(2 * math.pi) + log_i0e - k * _math.expm1(log_a)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # log I0(k2) - log I0(k1) - A(k1) (k2 - k1) + 2 A(k1) k2 sin^2(d / 2), A = I1 / I0:
        # the Bregman divergence of log I0 (with i0e, so no overflow) plus a centred cosine.
        k1, k2 = p["concentration"], q["concentration"]
        log_a = _math.log_bessel_ratio(k1)
        bregman = (
            (k2 - k1) * -torch.expm1(log_a)
            + torch.log(torch.special.i0e(k2))
            - torch.log(torch.special.i0e(k1))
        )
        half = torch.sin((p["loc"] - q["loc"]) / 2)
        return bregman + 2 * torch.exp(log_a) * k2 * half * half
