"""Negative binomial distribution head for overdispersed counts."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.gamma import gamma_quantile_at
from kleros.layers.heads.poisson import _is_count

__all__ = ["IndependentNegativeBinomial"]


class IndependentNegativeBinomial(DistributionHead):
    r"""Negative binomial distribution head for overdispersed counts.

    Maps the network output to the mean count and the concentration of an independent
    negative binomial distribution (NB2) for every element of the target. Its variance
    exceeds its mean, as with demand, clicks or claims, where a Poisson head would be
    overconfident.

    Read more in the :ref:`User Guide <heads-negative-binomial>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_scale : float or Tensor of shape event_shape, default=None
        Scale-only standardisation statistic. ``None`` means 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`, which sets it to the mean
        count.
    min_positive : float, default=1e-6
        Floor of ``rate`` (relative to ``target_scale``) and of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` is passed: the head is scale-only.
    ValueError
        If an argument is invalid.

    See Also
    --------
    IndependentPoisson : The limit of large ``concentration``, variance equal to the mean.

    Notes
    -----
    The support is the non-negative integers, in any real or integer dtype. With
    :math:`\mu` = ``rate`` (``"positive_exp"``, role ``"scale"``), the mean count, and
    :math:`r` = ``concentration`` (``"positive_exp"``, no role), the mass function is

    .. math::

        P(y = k) = \frac{\Gamma(k + r)}{k!\,\Gamma(r)} p^r (1 - p)^k, \qquad
        p = \frac{r}{r + \mu},

    the mean is :math:`\mu` and the variance :math:`\mu + \mu^2 / r`. This is NumPyro's
    ``NegativeBinomial2``; ``rate`` here is the mean count, not the rate of NumPyro's
    ``GammaPoisson``. ``to_torch`` passes ``total_count = r`` and ``logits = log(mu / r)``.
    Standardisation is scale-only on ``rate``, as for the Poisson head. ``log_prob`` is
    :math:`\log(p^r (1 - p)^{k + 1} / B(r, k + 1)) - \log(k + r) - \log(1 - p)` with the
    centred beta prefactor, so no ``lgamma`` differences cancel for large counts.

    The cdf is :math:`I_p(r, \lfloor y \rfloor + 1)` with the ONNX-safe incomplete beta
    function, given :math:`p` and :math:`1 - p = \mu / (r + \mu)` separately. Quantiles
    are integers, :math:`\min\{k : F(k) \ge q\}`. With :math:`x_q` the quantile of the
    gamma distribution with shape :math:`r` and mean :math:`\mu`, and :math:`m` the root of
    :math:`G(m) = G_\Gamma(x_q)`, where :math:`G` and :math:`G_\Gamma` are the signed
    roots of twice the divergences of the two families from their member with mean
    :math:`\mu`: for every integer :math:`k`, :math:`F(k - 1) \le F_\Gamma(x_k) \le F(k)`
    with :math:`G_\Gamma(x_k) = G(k)` and :math:`F_\Gamma` the gamma cdf [1]_. Both
    signed roots increase, so
    :math:`F(\lceil m \rceil) \ge q > F(\lceil m \rceil - 2)`: the quantile is
    :math:`\lceil m \rceil - 1` or :math:`\lceil m \rceil`. Six Newton steps give
    :math:`x_q`, four give :math:`m`, and two steps of integer bisection with the cdf pick
    the quantile, at any mean and concentration (design 0024). Where ``q`` lies within the
    accuracy of the cdf of a jump of :math:`F`, the neighbouring count can come out; for
    heavy tails (``concentration`` below 0.1) in float32 that can be far, while the level
    stays within the special tier. ``sample`` draws a gamma rate and then
    a Poisson count; ``transform_noise`` is the ONNX-safe inverse cdf of ``U(0, 1)`` noise.
    ``rsample`` does not exist.

    References
    ----------
    .. [1] Harremoës, P. (2016). Bounds on tail probabilities for negative binomial
       distributions. *Kybernetika* 52(6), 943–966. :arxiv:`1601.05179`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNegativeBinomial(event_shape=1, target_scale=20.0)
    >>> # raw is unconstrained; the head keeps rate and concentration > 0
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.mean(params)[0], head.stddev(params)[0]
    (tensor([20.]), tensor([20.4939]))
    """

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
        """Declare ``rate`` and ``concentration``, both of shape ``event_shape``.

        ``rate`` is the mean count with the role ``"scale"``; ``concentration`` is
        unitless. Both use the log link ``"positive_exp"``.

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
        >>> list(kleros.layers.IndependentNegativeBinomial().param_specs())
        ['rate', 'concentration']
        """
        e = self.event_shape
        return {
            "rate": ParamSpec(e, "positive_exp", role="scale"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    @staticmethod
    def _probs(p: Params) -> tuple[Tensor, Tensor]:
        """Return ``p = r / (r + mu)`` and ``1 - p = mu / (r + mu)``, each without rounding."""
        mu, r = p["rate"], p["concentration"]
        return r / (r + mu), mu / (r + mu)

    def _in_support(self, y: Tensor) -> Tensor:
        return _is_count(y)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        r = p["concentration"]
        prob, prob1 = self._probs(p)
        count = _is_count(y)
        k = torch.where(count, y, torch.zeros_like(y))
        lp = _math.log_beta_prefactor(r, k + 1, prob, prob1) - torch.log(k + r) - torch.log(prob1)
        return torch.where(count, lp, torch.full_like(lp, -torch.inf))

    def _cdf_at(self, r: Tensor, prob: Tensor, prob1: Tensor, k: Tensor) -> Tensor:
        """``P(Y <= k)`` for integer-valued ``k`` (0 below 0)."""
        kk = torch.floor(k).clamp(min=-1.0)
        c = _math.betainc(r.expand_as(kk), kk.clamp(min=0.0) + 1, prob, prob1)
        return torch.where(kk < 0, torch.zeros_like(c), c)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        prob, prob1 = self._probs(p)
        return self._cdf_at(p["concentration"], prob, prob1, y)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

    def _mean(self, p: Params) -> Tensor:
        return p["rate"]

    def _stddev(self, p: Params) -> Tensor:
        mu = p["rate"]
        return torch.sqrt(mu) * torch.sqrt(1 + mu / p["concentration"])

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        """Quantiles at levels ``q`` that broadcast against ``p[..., None]`` (design 0024).

        ``z``, the normal quantiles of ``q``, is computed in the graph unless given.
        """
        zero = torch.zeros_like(q)
        mu, r = p["rate"][..., None] + zero, p["concentration"][..., None] + zero
        prob, prob1 = r / (r + mu), mu / (r + mu)
        # Integer quantiles have no gradient: no implicit gradient for the gamma quantile.
        x_gamma = gamma_quantile_at(r.detach(), (mu / r).detach(), q, z)
        m = _math.negative_binomial_signed_root(mu, r, x_gamma)
        return _math.count_quantile_pick(lambda k: self._cdf_at(r, prob, prob1, k), m, q)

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
        mu, r = p["rate"], p["concentration"]
        lam = torch.distributions.Gamma(r, r / mu).rsample(torch.Size(sample_shape), generator)
        return torch.poisson(lam, generator=generator)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        mu, r = p["rate"], p["concentration"]
        return torch.distributions.NegativeBinomial(
            total_count=r, logits=torch.log(mu) - torch.log(r)
        )
