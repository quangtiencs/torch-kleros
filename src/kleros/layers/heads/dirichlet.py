"""Dirichlet distribution head for compositions."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.beta import (
    IndependentBeta,
    beta_excess,
    beta_lower_tail_means,
    beta_quantile,
    dirichlet_entropy,
)

__all__ = ["Dirichlet"]

# Largest |sum(y) - 1| of a target in the support, per element of the vector.
SUM_TOLERANCE = 1e-6


class Dirichlet(DistributionHead):
    r"""Dirichlet distribution head for compositions: positive shares that sum to 1.

    Maps the network output to the concentrations of a Dirichlet distribution over the
    target vector. It suits proportions of a whole, such as the land-use shares of a
    region, a budget split, or the vote shares of the parties in an election, where the
    shares are positive, sum to 1 and compete with each other.

    Read more in the :ref:`User Guide <heads-dirichlet>`.

    Parameters
    ----------
    event_shape : int or tuple of int
        Shape of one target. The last dim holds the ``E >= 2`` shares of a composition;
        leading dims, if any, index independent compositions.
    min_positive : float, default=1e-6
        Floor of ``concentration``.

    Attributes
    ----------
    joint_ndims : int
        1: ``log_prob`` is the joint density of the composition.
    input_size : int
        Number of raw features the head expects, ``prod(event_shape)``.

    Raises
    ------
    ValueError
        If the last dim of ``event_shape`` is not at least 2, or another argument is
        invalid.

    See Also
    --------
    IndependentBeta : One share and its complement (``E = 2``), or shares that need not sum
        to 1.
    IndependentCategorical : One category per sample instead of a share of each.

    Notes
    -----
    With :math:`\alpha` = ``concentration`` (shape ``(E,)``, ``"positive_exp"``, no role)
    and :math:`\alpha_0 = \sum_i \alpha_i`, the density on the simplex is

    .. math::

        p(y) = \frac{\Gamma(\alpha_0)}{\prod_i \Gamma(\alpha_i)}
               \prod_{i=1}^{E} y_i^{\alpha_i - 1}.

    It is evaluated in a centred form, with :math:`m_i = \alpha_i / \alpha_0` and the
    Stirling remainders of the gamma functions, so that the large terms of
    :math:`\log\Gamma` do not cancel for large concentrations. A target is in the support
    when every share is in :math:`(0, 1]` and the shares sum to 1 within ``1e-6 * E``; a
    share of 1 occurs in float32, where it rounds next to tiny positive shares.
    ``log_prob`` is joint, of shape ``batch_shape``. With a per-element mask the loss uses
    the exact marginal of the observed shares: by the aggregation property, the observed
    shares and their remainder :math:`1 - \sum_{i \in O} y_i` follow a Dirichlet
    distribution with concentrations :math:`\alpha_O` and the sum of the others.

    Share ``i`` alone follows :math:`\mathrm{Beta}(\alpha_i, \alpha_0 - \alpha_i)`:
    ``mean`` is :math:`m_i`, ``stddev`` is
    :math:`\sqrt{m_i (1 - m_i) / (1 + \alpha_0)}`, and ``cdf`` and quantiles are those of
    :class:`IndependentBeta` ("special" tier). ``transform_noise`` breaks the stick: it
    maps ``E - 1`` uniforms through the beta quantiles of
    :math:`\mathrm{Beta}(\alpha_i, \sum_{j > i} \alpha_j)`, so an exported graph holds
    ``E - 1`` beta quantiles, each seven Halley steps. ``sample`` and ``rsample`` normalise
    gamma draws in log space (implicit reparameterisation), so small concentrations do not
    underflow.
    No standardisation applies. ``safe_value`` is the mean.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.entropy` is joint,
    :math:`\log B(\alpha) + (\alpha_0 - E)\psi(\alpha_0)
    - \sum_i (\alpha_i - 1)\psi(\alpha_i)`, written with Stirling's formula as for
    :class:`IndependentBeta`, with the same accuracy.

    :meth:`~kleros.layers.DistributionHead.expected_excess`, ``upper_cvar`` and
    ``lower_cvar`` are those of each element's beta marginal
    :math:`\mathrm{Beta}(\alpha_i, \alpha_0 - \alpha_i)`, as in
    :class:`IndependentBeta`, with the same accuracy.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.Dirichlet(event_shape=3)
    >>> head.input_size
    3
    >>> # raw is unconstrained; the head keeps the concentrations positive
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.mean(params)[0]
    tensor([0.3333, 0.3333, 0.3333])
    >>> samples = head.sample(params, (10,))
    >>> torch.allclose(samples.sum(-1), torch.ones(10, 4))
    True
    """

    has_kl = True
    has_entropy = True
    has_cvar = True

    joint_ndims = 1
    has_rsample = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int],
        min_positive: float = 1e-6,
    ) -> None:
        shape = (event_shape,) if isinstance(event_shape, int) else tuple(event_shape)
        if not shape or not isinstance(shape[-1], int) or shape[-1] < 2:
            raise ValueError(
                "Dirichlet models compositions along the last dim: event_shape must end in "
                f"E >= 2 shares, got {event_shape!r}"
            )
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``concentration`` of shape ``(E,)``, with the ``"positive_exp"`` constraint.

        It has no role, so no standardisation applies: shares are already on a fixed scale.

        Returns
        -------
        dict of str to ParamSpec
            The distribution parameter.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.Dirichlet(event_shape=3).param_specs()
        {'concentration': ParamSpec(shape=(3,), constraint='positive_exp', role=None)}
        """
        return {"concentration": ParamSpec(self.event_shape, "positive_exp")}

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _total(alpha: Tensor) -> Tensor:
        return alpha.sum(-1, keepdim=True)

    @staticmethod
    def _others(alpha: Tensor) -> Tensor:
        """``alpha_0 - alpha_i`` as a sum of positive terms: no cancellation."""
        e = alpha.shape[-1]
        off = 1 - torch.eye(e, dtype=alpha.dtype, device=alpha.device)
        return (alpha[..., None, :] * off).sum(-1)

    def _in_support(self, y: Tensor) -> Tensor:
        return self._in_support_observed(y, torch.ones_like(y, dtype=torch.bool))

    def _in_support_observed(self, y: Tensor, observed: Tensor) -> Tensor:
        # y_i = 1 is allowed: in float32 a dominant share rounds to 1 next to tiny ones.
        inside = torch.isfinite(y) & (y > 0) & (y <= 1)
        tol = SUM_TOLERANCE * y.shape[-1]
        total = torch.where(observed, y, torch.zeros_like(y)).sum(-1, keepdim=True)
        # Every share observed: they sum to 1. Otherwise the observed ones leave a remainder.
        sums = torch.where(
            observed.all(-1, keepdim=True), (total - 1).abs() <= tol, total <= 1 + tol
        )
        return inside & sums

    @staticmethod
    def _centred_terms(alpha: Tensor, y: Tensor, total: Tensor) -> Tensor:
        """Per-share terms of ``log p``: ``-a phi(r) + log(a) / 2 - rem(a) - c - log y``.

        ``r = y / m`` with ``m = a / total``, and ``phi(r) = r - 1 - log r``.
        """
        log_r = torch.log(y) + torch.log(total) - torch.log(alpha)
        # Far from the mean, r > 2 or r < 1/2, nothing cancels, and the direct form
        # a phi(r) = y total - a - a log r avoids both an overflowing r (m subnormal next to
        # a huge total) and the derivative 1 / (y total) of phi_ratio, which overflows for a
        # subnormal share y. Near it, phi_ratio is centred; its input is made harmless
        # elsewhere so that the gradient stays finite.
        far = log_r.abs() > math.log(2.0)
        # r = (y total) / a: a >= min_positive is never subnormal, while m = a / total can
        # be, and 1 / m**2 would overflow the gradient. Same rounding as y / m.
        one = torch.ones_like(log_r)
        num = torch.where(far, one, y * total)
        near = alpha * _math.phi_ratio(num, torch.where(far, one, alpha))
        a_phi = torch.where(far, y * total - alpha - alpha * log_r, near)
        return (
            -a_phi
            + 0.5 * torch.log(alpha)
            - _math.stirling_rem(alpha)
            - _math.LOG_SQRT_2PI
            - torch.log(y)
        )

    @staticmethod
    def _total_terms(total: Tensor) -> Tensor:
        """Terms of ``log p`` from ``Gamma(alpha_0)``."""
        return -0.5 * torch.log(total) + _math.stirling_rem(total) + _math.LOG_SQRT_2PI

    # ------------------------------------------------------------------ hooks

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        alpha = p["concentration"]
        total = self._total(alpha)
        mean = alpha / total
        inside = self._in_support(y).all(-1)
        y_safe = torch.where(inside[..., None], y, mean)
        # sum_i a_i phi(y_i / m_i) = -sum_i a_i log(y_i / m_i) + a_0 (sum_i y_i - 1)
        lp = (
            self._centred_terms(alpha, y_safe, total).sum(-1)
            + self._total_terms(total[..., 0])
            + total[..., 0] * (y_safe.sum(-1) - 1)
        )
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        # Aggregation: (y_O, 1 - sum y_O) ~ Dirichlet(alpha_O, sum of the other alphas).
        alpha = p["concentration"]
        total = self._total(alpha)[..., 0]
        mean = alpha / total[..., None]
        inside = (y > 0) & (y <= 1)
        y_obs = torch.where(observed & inside, y, mean)
        zero, one_e = torch.zeros_like(y), torch.ones_like(y)
        # Unobserved shares get harmless inputs, so that their gradient is 0, not NaN.
        harmless = self._centred_terms(
            torch.where(observed, alpha, one_e),
            torch.where(observed, y_obs, one_e),
            torch.where(observed, total[..., None], one_e),
        )
        terms = torch.where(observed, harmless, zero)
        rest_alpha = torch.where(observed, zero, alpha).sum(-1)
        rest_mean = torch.where(observed, zero, mean).sum(-1)
        rest_y = 1 - torch.where(observed, y_obs, zero).sum(-1)
        has_rest = rest_alpha > 0
        valid = has_rest & (rest_y > 0)
        one = torch.ones_like(rest_alpha)
        rest = self._centred_terms(
            torch.where(has_rest, rest_alpha, one),
            torch.where(valid, rest_y, torch.where(has_rest, rest_mean, one)),
            torch.where(has_rest, total, one),
        )
        full = self._log_prob(p, y_obs)  # every share observed
        lp = terms.sum(-1) + rest + self._total_terms(total)
        lp = torch.where(has_rest, lp, full)
        ok = (observed <= inside).all(-1) & (valid | ~has_rest)
        return torch.where(ok, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        alpha = p["concentration"]
        x = y.clamp(0.0, 1.0)
        return _math.betainc(alpha, self._others(alpha), x, 1 - x)

    def _mean(self, p: Params) -> Tensor:
        alpha = p["concentration"]
        return alpha / self._total(alpha)

    def _stddev(self, p: Params) -> Tensor:
        alpha = p["concentration"]
        total = self._total(alpha)
        m, rest = alpha / total, self._others(alpha) / total
        # Two square roots, as for IndependentBeta: the product underflows float32.
        return torch.sqrt(m * rest) * torch.rsqrt(1 + total)

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        alpha = p["concentration"]
        zero = torch.zeros_like(q)
        a, b = alpha[..., None] + zero, self._others(alpha)[..., None] + zero
        return beta_quantile(a, b, q + torch.zeros_like(a), z)[0]

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["concentration"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        alpha = p["concentration"]
        return beta_excess(alpha, self._others(alpha), k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        alpha = p["concentration"]
        return beta_excess(self._others(alpha), alpha, 1 - k, k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Those of the beta marginals: the upper one is Rockafellar and Uryasev at the
        # quantile, positive terms; the lower one as IndependentBeta's.
        alpha = p["concentration"]
        lv = torch.zeros(len(levels), dtype=alpha.dtype, device=alpha.device)
        a, b = alpha[..., None] + lv, self._others(alpha)[..., None] + lv
        z = _math.normal_quantiles(levels, alpha)
        if not upper:
            return beta_lower_tail_means(a, b, levels, z)
        levels_t = torch.tensor(levels, dtype=a.dtype, device=a.device) + torch.zeros_like(a)
        q, qc = beta_quantile(a, b, levels_t, z)
        inv = torch.tensor([1 / (1 - v) for v in levels], dtype=a.dtype, device=a.device)
        return q + beta_excess(a, b, q, qc) * inv

    def _safe_value(self, p: Params) -> Tensor:
        mean = self._mean(p)
        return mean.clamp(min=torch.finfo(mean.dtype).tiny)  # a tiny share can underflow

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        return self.event_shape[:-1] + (self.event_shape[-1] - 1,)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return _math.open_uniform(shape[:-1] + (shape[-1] - 1,), dtype, device, generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        alpha = p["concentration"]
        e = alpha.shape[-1]
        # Suffix sums sum_{j > i} alpha_j, each a sum of positive terms.
        upper = torch.triu(torch.ones(e, e, dtype=alpha.dtype, device=alpha.device), 1)
        after = (alpha[..., None, :] * upper).sum(-1)
        shape = noise.shape[:-1] + (e,)
        alpha, after = alpha.expand(shape), after.expand(shape)
        rest = torch.ones_like(noise[..., 0])
        shares = []
        for i in range(e - 1):
            v, v_rest = beta_quantile(alpha[..., i], after[..., i], noise[..., i])
            shares.append(rest * v)
            rest = rest * v_rest
        shares.append(rest)
        return torch.stack(shares, -1)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        log_g = IndependentBeta._log_gamma(p["concentration"], sample_shape, generator)
        return torch.softmax(log_g, -1)

    def _to_support(self, y: Tensor) -> Tensor:
        # Shares that round to 0 stay positive; their sum moves by at most k * tiny.
        return _math.clamp_positive(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Dirichlet(p["concentration"])

    def _entropy(self, p: Params) -> Tensor:
        alpha = p["concentration"]
        return dirichlet_entropy(alpha, self._total(alpha)[..., 0])

    def _kl(self, p: Params, q: Params) -> Tensor:
        # sum_i B(b_i, a_i) - B(b_0, a_0), with B the centred Bregman divergence of lgamma.
        a, b = p["concentration"], q["concentration"]
        parts = _math.lgamma_bregman(b, a).sum(-1)
        return parts - _math.lgamma_bregman(b.sum(-1), a.sum(-1))
