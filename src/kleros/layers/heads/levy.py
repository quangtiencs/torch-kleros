"""Lévy distribution head."""

import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import NoReturn

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentLevy"]

_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
# (1 + 3 gamma + log(16 pi)) / 2, the entropy of the standard Lévy distribution.
_ENTROPY = 0.5 * (1 + 3 * _math.EULER_GAMMA + math.log(16 * math.pi))
# Below a = 1, T1(a) = phi(a) / Q(a) - a has a relative error below 1.2e-15; from a = 1,
# the continued fraction of the Mills ratio, to this depth, below 3e-16 (against mpmath).
_T1_SWITCH = 1.0
_T1_TERMS = 400


def _normal_root(level: float) -> float:
    """Return ``a > 0`` with ``erfc(a / sqrt(2)) = level``, the root of ``F(x) = level``.

    ``level / 2`` rounds to 0 only at the least subnormal level, which carries a single
    bit; the least subnormal stands in for it there.
    """
    return -NormalDist().inv_cdf(max(level / 2, math.ulp(0.0)))


def _t1_float(a: float) -> float:
    """Return ``T1(a) = 1 / M(a) - a > 0``, ``M = Q / phi`` the Mills ratio, for ``a > 0``.

    ``1 / M(a) = a + 1 / (a + 2 / (a + 3 / (a + ...)))``, so ``T1`` is the tail of that
    continued fraction, evaluated backwards from ``a = 1``; below, the difference itself.
    """
    if a < _T1_SWITCH:
        phi = math.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)
        return phi / (0.5 * math.erfc(a / math.sqrt(2))) - a
    t = a
    for n in range(_T1_TERMS, 1, -1):
        t = a + n / t
    return 1 / t


class IndependentLevy(DistributionHead):
    r"""Lévy distribution head for positive, extremely heavy-tailed targets.

    Maps the network output to the scale of an independent Lévy distribution for every
    element of the target. It is the distribution of the first time a Brownian motion
    without drift reaches a level, and of :math:`c / Z^2` for a standard normal
    :math:`Z`: most values lie near the scale, and a few are orders of magnitude larger.
    Its mean and variance do not exist, so quantiles summarise it instead.

    Read more in the :ref:`User Guide <heads-levy>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the
        harmonic mean of ``y``, the maximum-likelihood scale.
    min_positive : float, default=1e-6
        Floor of ``scale``, relative to ``target_scale``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If ``event_shape``, ``min_positive`` or ``target_scale`` is invalid.

    See Also
    --------
    IndependentLogNormal : Positive and skewed, with all moments.
    IndependentWeibull : Positive, with a learned shape and a mean.
    IndependentCauchy : Heavy tails on the real line, also without a mean.

    Notes
    -----
    The support is :math:`y > 0`. The density of one element is

    .. math::

        p(y) = \sqrt{\frac{c}{2 \pi}} \, \frac{e^{-c / (2 y)}}{y^{3/2}}

    with :math:`c` = ``scale`` (``"positive"``, role ``"scale"``). It is the
    :math:`\alpha`-stable distribution with :math:`\alpha = 1/2` and skewness 1 [1]_, and
    the inverse gamma distribution with shape 1/2 and scale :math:`c/2`. Standardisation is
    scale-only: ``y`` and ``scale`` are divided by ``target_scale``, which
    :meth:`~kleros.layers.DistributionHead.estimate_target_stats_` sets to the harmonic
    mean :math:`n / \sum_i 1/y_i`, the maximum-likelihood scale; the mean of ``y``, the
    statistic of the other scale-only heads, does not converge.

    ``mean`` and ``stddev`` do not exist: they raise ``ValueError`` and are not served,
    so the default summaries are the quantiles ``p50`` and ``p90`` only. The density
    vanishes faster than any power at 0 and decays as :math:`y^{-3/2}`, so
    :math:`\mathbb{E}[Y^s]` is finite only for :math:`s < 1/2`.

    The cdf is :math:`F(y) = \operatorname{erfc}\big(\sqrt{c / (2y)}\big) =
    2\Phi(-\sqrt{c/y})`, with relative accuracy in the lower tail. Quantiles are closed
    form, exact up to rounding: :math:`Q(q) = c / a_q^2` with
    :math:`a_q = -\Phi^{-1}(q/2)` computed in Python, so no extra is needed. Samples are
    :math:`c / Z^2` with a standard normal :math:`Z`, so ``rsample`` is available.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has the closed form
    :math:`\tfrac12 (r - 1 - \log r)`, :math:`r = c_q / c_p`, centred so that it stays
    accurate when the two scales are close.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log c + \tfrac12 (1 + 3\gamma + \log 16\pi)`, with :math:`\gamma` the
    Euler–Mascheroni constant.

    ``has_crps`` is ``False``: the score is infinite, because :math:`1 - F(x)` decays
    as :math:`x^{-1/2}`, so the integral of its square diverges.

    Without a mean, :meth:`~kleros.layers.DistributionHead.expected_excess` and
    :meth:`~kleros.layers.DistributionHead.upper_cvar` are infinite and raise
    ``ValueError``. The lower tail is bounded by 0, so
    :meth:`~kleros.layers.DistributionHead.lower_cvar` is finite:

    .. math::

        \mathrm{CVaR}^-_\alpha = c \, \frac{T_1(a_\alpha)}{a_\alpha}, \qquad
        T_1(a) = \frac{\varphi(a)}{1 - \Phi(a)} - a

    a constant per level computed in Python, :math:`T_1` from the continued fraction of
    the Mills ratio from :math:`a = 1`, so that nothing cancels for small levels.

    References
    ----------
    .. [1] Nolan, J. P. (2020). Univariate stable distributions: models for heavy tailed
       data. Springer. :doi:`10.1007/978-3-030-52915-4`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> y = torch.tensor([[1.0], [2.0], [4.0]])
    >>> head = kleros.layers.IndependentLevy(event_shape=1).estimate_target_stats_(y)
    >>> head.target_scale  # the harmonic mean, 3 / (1 + 1/2 + 1/4)
    tensor([1.7143])
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.supported_summaries()
    ('entropy',)
    >>> head.quantiles(params, (0.5, 0.9)).shape
    torch.Size([3, 1, 2])
    """

    has_kl = True
    has_entropy = True
    has_cvar = True
    has_rsample = True
    _scale_statistic = "the harmonic mean of y"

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
        """Declare ``scale``, of shape ``event_shape``, with role ``"scale"``.

        Standardisation is therefore scale-only.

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
        >>> list(kleros.layers.IndependentLevy().param_specs())
        ['scale']
        """
        return {"scale": ParamSpec(self.event_shape, "positive", role="scale")}

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("entropy",)``: the Lévy distribution has no mean and no variance.

        Quantiles, including the median ``p50``, exist and are served instead, and the
        entropy measures the spread.

        Returns
        -------
        tuple of str
            ``("entropy",)``.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentLevy().supported_summaries()
        ('entropy',)
        """
        return self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return no summaries; the default quantiles ``p50`` and ``p90`` are still served.

        ``export_onnx`` adds the levels of :meth:`default_quantiles` as outputs.

        Returns
        -------
        tuple of str
            The empty tuple.

        See Also
        --------
        DistributionHead.default_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentLevy().default_summaries()
        ()
        """
        return ()

    def _target_moments(self, y64: Tensor, observed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # The harmonic mean in place of the mean: the maximum-likelihood scale, while the
        # mean of y grows with the number of values. Only the centre is read (scale-only).
        observed = observed & self._stats_mask(y64)
        dims = tuple(range(y64.ndim - len(self.event_shape)))
        n = observed.sum(dims)
        inverse = torch.where(observed, 1 / y64, torch.zeros_like(y64)).sum(dims)
        harmonic = n / inverse
        return n, harmonic, harmonic

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y > 0)

    @staticmethod
    def _ratio(scale: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``r = scale / y`` and ``log r``, the log finite where ``r`` is not.

        The ratio is more accurate; ``log scale - log y`` takes over where it rounds to 0
        or infinity.
        """
        r = scale / y
        info = torch.finfo(r.dtype)
        representable = (r > info.tiny) & (r < info.max)
        safe = torch.where(representable, r, torch.ones_like(r))
        log_r = torch.where(representable, torch.log(safe), torch.log(scale) - torch.log(y))
        return r, log_r

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        # log p = -(r - log r) / 2 - log y - log sqrt(2 pi), r = c / y: r - log r >= 1,
        # infinite (not nan) where r overflows.
        scale = p["scale"]
        positive = y > 0
        y_safe = torch.where(positive, y, scale)
        r, log_r = self._ratio(scale, y_safe)
        lp = -0.5 * (r - log_r) - torch.log(y_safe) - _LOG_SQRT_2PI
        return torch.where(positive, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        scale = p["scale"]
        positive = y > 0
        r, _ = self._ratio(scale, torch.where(positive, y, scale))
        c = 2 * _math.ndtr(-torch.sqrt(r))
        return torch.where(positive, c, torch.zeros_like(c))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        scale = p["scale"][..., None]
        c = [_normal_root(q) ** -2 for q in levels]
        return scale * torch.tensor(c, dtype=scale.dtype, device=scale.device)

    def _entropy(self, p: Params) -> Tensor:
        return torch.log(p["scale"]) + _ENTROPY

    def _check_upper(self) -> NoReturn:
        raise ValueError(
            "IndependentLevy has no mean, so its expected excess and its upper conditional "
            "value at risk are infinite; lower_cvar is finite, and quantile gives the upper "
            "tail, e.g. head.quantile(p, 0.99)"
        )

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        self._check_upper()

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        if upper:
            self._check_upper()
        # scale * T1(a) / a, with erfc(a / sqrt(2)) = level, in Python.
        scale = p["scale"][..., None]
        c = [_t1_float(a) / a for a in map(_normal_root, levels)]
        return scale * torch.tensor(c, dtype=scale.dtype, device=scale.device)

    def _safe_value(self, p: Params) -> Tensor:
        return p["scale"]

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return p["scale"] / (noise * noise)

    def _to_support(self, y: Tensor) -> Tensor:
        # A positive support: draws that round to 0 or overflow stay inside.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        half = torch.full_like(p["scale"], 0.5)
        return torch.distributions.InverseGamma(half, p["scale"] / 2)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # The KL of the gamma distributions of 1 / Y with shape 1/2: (r - 1 - log r) / 2,
        # with log r = log1p((c_q - c_p) / c_p), whose difference is exact near r = 1.
        c_p = p["scale"]
        return 0.5 * _math.expm1_minus(torch.log1p((q["scale"] - c_p) / c_p))
