"""Poisson distribution head for counts."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.gamma import gamma_deficit, gamma_excess

__all__ = ["IndependentPoisson"]


def _is_count(y: Tensor) -> Tensor:
    return torch.isfinite(y) & (y >= 0) & (y == torch.floor(y))


# The ranked probability score by Parseval's identity (design 0026), as for the binomial.
_CRPS_NODES = {torch.float32: 24, torch.float64: 40}
_CRPS_TAIL = {torch.float32: 20.0, torch.float64: 37.0}


def poisson_crps(rate: Tensor, y: Tensor) -> Tensor:
    """Return the ranked probability score of a Poisson distribution at ``y``.

    :func:`kleros._math.parseval_rps` with ``log rho = -2 lam sin^2(theta/2)``, the offset
    ``lam - m`` and the residual phase ``lam (sin theta - theta)``.
    """
    lam = rate[..., None]
    return _math.parseval_rps(
        y,
        rate.detach(),
        rate.detach(),
        lambda m: rate - m,
        lambda s2: -2 * lam * s2,
        lambda theta: lam * _math.sin_minus_x(theta),
        nodes=_CRPS_NODES.get(rate.dtype, 24),
        tail=_CRPS_TAIL.get(rate.dtype, 20.0),
        tail_scale=1 / 3,
    )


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

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If an argument is invalid.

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
    gamma function. Quantiles are integers, :math:`\min\{k : F(k) \ge q\}`. With
    :math:`x` the root of :math:`G(x) = \Phi^{-1}(q)`, where
    :math:`G(x) = \operatorname{sgn}(x - \lambda) \sqrt{2 (x \log(x / \lambda) - x +
    \lambda)}`, the quantile is :math:`\lceil x \rceil - 1` or :math:`\lceil x \rceil`,
    since :math:`F(k - 1) \le \Phi(G(k)) \le F(k)` for every integer :math:`k` [1]_:
    four safeguarded Newton steps find :math:`x`, and two steps of integer bisection
    with the cdf pick the quantile, at any ``rate`` (design 0024). They are exact up to
    the accuracy of the cdf: when ``q`` lies within it of a jump of :math:`F`, the
    neighbouring count can come out. Float32 represents counts exactly only up to
    :math:`2^{24}`. ``sample`` draws with ``torch.poisson``; ``transform_noise`` is the
    ONNX-safe inverse cdf of ``U(0, 1)`` noise. ``rsample`` does not exist.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.crps`, the ranked probability score
    :math:`\sum_{k \ge 0} (F(k) - \mathbf{1}\{y \le k\})^2`, is an integral of the
    characteristic function by Parseval's identity, as for
    :class:`IndependentBinomial`: the phase is :math:`(\lambda - m)\theta +
    \lambda(\sin\theta - \theta)`, and 24 nodes in float32 (40 in float64) give
    3e-7 relative, or relative to 1e-3 standard deviations, at any rate, at 4 times
    the cost of the NLL. A target beyond the window where each tail is below
    :math:`e^{-20}` (:math:`e^{-37}` in float64) scores the window's edge plus its
    distance.

    :meth:`~kleros.layers.DistributionHead.expected_excess` uses the gamma dual of the
    Poisson cdf, :math:`P(Y \ge n + 1) = P(G \le \lambda)` for
    :math:`G \sim \mathrm{Gamma}(n + 1, 1)`: with :math:`n = \lfloor k \rfloor`, it is
    :math:`E[(\lambda - G)_+] + (n + 1 - k) P(Y \ge n + 1)`, and the deficit
    :math:`E[(G' - \lambda)_+] + (k - m) P(Y \le m)` with
    :math:`G' \sim \mathrm{Gamma}(m, 1)`, :math:`m = \lfloor k \rfloor`: non-negative
    terms. :math:`E[(\lambda - G)_+]` below the mean of :math:`G` is the positive
    series :math:`\sum_i i\,P(Y = n + 1 + i)` where it converges within 80 terms
    (150 in float64); within a few standard deviations of the mean of a large ``rate`` it
    is a difference whose terms are about :math:`z^2` times the result, so in float32 the
    excess at a threshold 4 standard deviations above a ``rate`` of 1e5 is within 2e-3,
    the cdf's error amplified. ``upper_cvar`` and ``lower_cvar`` are the integer quantile
    plus the excess over the tail mass (Rockafellar and Uryasev).

    References
    ----------
    .. [1] Harremoës, P. (2016). Bounds on tail probabilities for negative binomial
       distributions. *Kybernetika* 52(6), 943–966. :arxiv:`1601.05179`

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

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        return poisson_crps(p["rate"], y)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # With n = floor(k) and the dual G ~ Gamma(n + 1, 1), P(G <= rate) = P(Y >= n + 1):
        # E[(Y - n)+] = E[(rate - G)+] + P(Y >= n + 1), and between counts the excess is
        # linear, so E[(Y - k)+] = E[(rate - G)+] + (n + 1 - k) P(n + 1, rate): positive.
        rate = p["rate"].expand_as(k)
        inside = k >= 0
        n = torch.floor(torch.where(inside, k, torch.zeros_like(k)))
        a = n + 1
        above = torch.exp(_math.log_gammainc_pair(a, rate)[0])  # P(Y >= n + 1)
        excess = gamma_deficit(a, rate) + (a - torch.where(inside, k, n)) * above
        return torch.where(inside, excess, rate - k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        # With m = floor(k) >= 1: E[(m - Y)+] = E[(G - rate)+], G ~ Gamma(m, 1), and
        # between counts E[(k - Y)+] adds (k - m) P(Y <= m) = (k - m) Q(m + 1, rate).
        rate = p["rate"].expand_as(k)
        m = torch.floor(k.clamp(min=0.0))
        a = m.clamp(min=1.0)
        at_or_below = torch.exp(_math.log_gammainc_pair(m + 1, rate)[1])  # P(Y <= m)
        whole = torch.where(m >= 1, gamma_excess(a, rate), torch.zeros_like(k))
        deficit = whole + (k - m) * at_or_below
        return torch.where(k >= 0, deficit, torch.zeros_like(k))

    def _mean(self, p: Params) -> Tensor:
        return p["rate"]

    def _stddev(self, p: Params) -> Tensor:
        return torch.sqrt(p["rate"])

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        """Quantiles at levels ``q`` that broadcast against ``p[..., None]`` (design 0024).

        ``z``, the normal quantiles of ``q``, is computed in the graph unless given.
        """
        rate = p["rate"][..., None] + torch.zeros_like(q)
        if z is None:
            z = _math.ndtri(q, 1 - q)
        x = _math.poisson_signed_root(rate, z)
        return _math.count_quantile_pick(lambda k: self._cdf_at(rate, k), x, q)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["rate"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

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
