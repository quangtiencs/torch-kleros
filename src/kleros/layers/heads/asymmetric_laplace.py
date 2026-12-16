"""Asymmetric Laplace distribution head."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentAsymmetricLaplace"]


def _exp_minus_one_plus(x: Tensor) -> Tensor:
    """Return ``exp(-x) - 1 + x >= 0`` for ``x >= 0``, ONNX-safe and without cancellation."""
    small = x < 0.1
    t = torch.where(small, x, torch.zeros_like(x))
    series = 0.5 * t * t * (1 - t / 3 * (1 - t / 4 * (1 - t / 5 * (1 - t / 6 * (1 - t / 7)))))
    big = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, series, _math.expm1(-big) + big)


class IndependentAsymmetricLaplace(DistributionHead):
    r"""Asymmetric Laplace distribution head.

    Maps the network output to the location, scale and asymmetry of an independent
    asymmetric Laplace distribution for every element of the target. Its two exponential
    tails decay at different rates, so it fits skewed residuals while keeping every
    quantity closed form.

    Read more in the :ref:`User Guide <heads-asymmetric-laplace>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale`` (relative to ``target_scale``) and of ``asymmetry``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``3 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``event_shape``, ``min_positive`` or the statistics are invalid.

    See Also
    --------
    IndependentLaplace : The symmetric case, ``asymmetry = 1``.
    IndependentJohnsonSU : Skewness and tail weight learned separately.

    Notes
    -----
    The density of one element is

    .. math::

        p(y) = \frac{1}{b} \frac{\kappa}{1 + \kappa^2}
        \begin{cases}
            \exp(-\kappa z) & z \ge 0 \\
            \exp(z / \kappa) & z < 0
        \end{cases}, \qquad z = \frac{y - \mu}{b}

    with :math:`\mu` = ``loc`` (``"real"``, role ``"location"``), :math:`b` = ``scale``
    (``"positive"``, role ``"scale"``) and :math:`\kappa` = ``asymmetry``
    (``"positive_exp"``, no role). This is ``scipy.stats.laplace_asymmetric`` with
    ``kappa = asymmetry``. :math:`\kappa > 1` gives a heavier left tail. ``loc`` is the
    :math:`p_0`-quantile with :math:`p_0 = \kappa^2 / (1 + \kappa^2)`, not the median. The
    mean is :math:`\mu + b (1/\kappa - \kappa)` and the standard deviation
    :math:`b \sqrt{\kappa^{-2} + \kappa^2}`.

    Quantiles are closed form and piecewise: :math:`\mu + b \kappa \log(q / p_0)` for
    :math:`q \le p_0` and :math:`\mu - (b / \kappa) \log((1 - q) / (1 - p_0))` above, with
    :math:`\log p_0 = -\operatorname{softplus}(-2 \log \kappa)` so that nothing overflows.
    Samples are :math:`\mu + b (E_1 / \kappa - \kappa E_2)` with two standard
    exponentials, so ``rsample`` is available. ``to_torch`` raises
    ``NotImplementedError``: torch has no asymmetric Laplace distribution.

    :meth:`~kleros.layers.DistributionHead.crps` has the closed form of a two-piece
    exponential distribution [1]_: with :math:`s_1 = b \kappa` below ``loc``,
    :math:`s_2 = b / \kappa` above, and :math:`s`, :math:`w` the scale and the
    probability of the side of :math:`y`,

    .. math::

        \mathrm{CRPS} = |y - \mu| + 2 w s \, (e^{-|y - \mu| / s} - 1)
            + \tfrac12 \left( s_1 p_0^2 + s_2 (1 - p_0)^2 \right)

    :class:`~kleros.losses.CRPSLoss` trains the head with it, as an alternative to the
    likelihood; the gradient of the score in ``y`` is bounded by 1.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`1 + \log(\sigma (\kappa + 1/\kappa))`. The excess over :math:`k` is exponential
    above ``loc``, :math:`(1 - p_0) \frac{\sigma}{\kappa} e^{-\kappa d / \sigma}`, and a sum
    of non-negative terms below it; the conditional values at risk follow from it at the
    closed-form quantile (Rockafellar and Uryasev).

    References
    ----------
    .. [1] Jordan, A., Krueger, F. and Lerch, S. (2019). Evaluating probabilistic
       forecasts with scoringRules. Journal of Statistical Software, 90(12), 1-37.
       :doi:`10.18637/jss.v090.i12`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentAsymmetricLaplace(event_shape=1)
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> sorted(params)
    ['asymmetry', 'loc', 'scale']
    >>> head.quantile(params, 0.5)[0]
    tensor([0.])
    """

    has_rsample = True
    has_crps = True
    has_entropy = True
    has_cvar = True
    _noise_names = ("neg", "pos")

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

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc``, ``scale`` and ``asymmetry``, each of shape ``event_shape``.

        ``asymmetry`` is unitless and spans orders of magnitude, so it uses the log link
        ``"positive_exp"`` and has no role.

        Returns
        -------
        dict of str to ParamSpec
            The three distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.IndependentAsymmetricLaplace()
        >>> head.param_specs()["asymmetry"]
        ParamSpec(shape=(), constraint='positive_exp', role=None)
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "scale": ParamSpec(e, "positive", role="scale"),
            "asymmetry": ParamSpec(e, "positive_exp"),
        }

    @staticmethod
    def _log_p0(log_k: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``log p0`` and ``log(1 - p0)`` with ``p0 = k^2 / (1 + k^2)``."""
        return -F.softplus(-2 * log_k), -F.softplus(2 * log_k)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale, k = p["scale"], p["asymmetry"]
        log_k = torch.log(k)
        z = (y - p["loc"]) / scale
        tail = torch.where(z >= 0, z * k, -z / k)
        return log_k - F.softplus(2 * log_k) - torch.log(scale) - tail

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        k = p["asymmetry"]
        log_p0, log_1mp0 = self._log_p0(torch.log(k))
        z = (y - p["loc"]) / p["scale"]
        lower = torch.exp(log_p0 + z.clamp(max=0) / k)
        upper = 1 - torch.exp(log_1mp0 - k * z.clamp(min=0))
        return torch.where(z < 0, lower, upper)

    def _mean(self, p: Params) -> Tensor:
        k = p["asymmetry"]
        return p["loc"] + p["scale"] * (1 / k - k)

    def _stddev(self, p: Params) -> Tensor:
        k = p["asymmetry"]
        return p["scale"] * torch.sqrt(k**-2 + k**2)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc, scale, k = (p[n][..., None] for n in ("loc", "scale", "asymmetry"))
        log_p0, log_1mp0 = self._log_p0(torch.log(k))
        log_q = torch.tensor([math.log(q) for q in levels], dtype=loc.dtype, device=loc.device)
        log_1mq = torch.tensor([math.log1p(-q) for q in levels], dtype=loc.dtype, device=loc.device)
        lower = loc + scale * k * (log_q - log_p0)
        upper = loc - scale / k * (log_1mq - log_1mp0)
        return torch.where(log_q <= log_p0, lower, upper)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # The two-piece exponential with scales s1 = scale k below loc (probability p0)
        # and s2 = scale / k above: |d| + 2 w s expm1(-|d| / s) on the side of y, with w
        # its probability, plus (s1 p0^2 + s2 (1 - p0)^2) / 2, the score at loc.
        scale, k = p["scale"], p["asymmetry"]
        log_k = torch.log(k)
        p0, q0 = torch.sigmoid(2 * log_k), torch.sigmoid(-2 * log_k)
        left, right = scale * k, scale / k
        d = y - p["loc"]
        below = d < 0
        side = torch.where(below, left, right)
        weight = torch.where(below, p0, q0)
        a = d.abs()
        at_loc = 0.5 * (left * p0 * p0 + right * q0 * q0)
        return a + 2 * weight * side * torch.expm1(-a / side) + at_loc

    def _entropy(self, p: Params) -> Tensor:
        # 1 + log(scale (k + 1/k)), with log(k + 1/k) = softplus(2 log k) - log k.
        log_k = torch.log(p["asymmetry"])
        return 1 + torch.log(p["scale"]) + F.softplus(2 * log_k) - log_k

    def _sides(self, p: Params) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return the scales below and above ``loc`` and their probabilities ``p0``, ``1 - p0``."""
        scale, k = p["scale"], p["asymmetry"]
        log_k = torch.log(k)
        return scale * k, scale / k, torch.sigmoid(2 * log_k), torch.sigmoid(-2 * log_k)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # Above loc the tail is exponential: q0 s2 exp(-d / s2). Below, with a = loc - k:
        # q0 a + p0 s1 (exp(-a/s1) - 1 + a/s1) + q0 s2, non-negative terms only.
        left, right, p0, q0 = self._sides(p)
        d = k - p["loc"]
        # |d| as a where that picks the branch at d = 0, so the slope there is -P(Y > loc).
        a = torch.where(d >= 0, d, -d)
        above = q0 * right * torch.exp(-a / right)
        below = q0 * a + p0 * left * _exp_minus_one_plus(a / left) + q0 * right
        return torch.where(d >= 0, above, below)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        left, right, p0, q0 = self._sides(p)
        d = k - p["loc"]
        a = torch.where(d <= 0, -d, d)  # slope P(Y < loc) at d = 0
        below = p0 * left * torch.exp(-a / left)
        above = p0 * a + q0 * right * _exp_minus_one_plus(a / right) + p0 * left
        return torch.where(d <= 0, below, above)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        neg, pos = torch.empty((2, *shape), dtype=dtype, device=device).exponential_(
            generator=generator
        )
        return {"neg": neg, "pos": pos}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        k = p["asymmetry"]
        return p["loc"] + p["scale"] * (noise["pos"] / k - k * noise["neg"])
