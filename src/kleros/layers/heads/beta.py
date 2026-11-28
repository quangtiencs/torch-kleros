"""Beta distribution head for proportions."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentBeta"]


def beta_quantile(a: Tensor, b: Tensor, q: Tensor, steps: int) -> tuple[Tensor, Tensor]:
    """Return the beta quantile ``y`` at levels ``q`` and its complement ``1 - y``.

    Bisects the cdf in ``logit y``; ``a``, ``b`` and ``q`` have the same shape. Both
    outputs keep their relative accuracy, also where ``y`` rounds to 0 or 1.
    """
    betainc = _math.betainc_at(a, b)  # hoisted out of the loop

    def cdf(t: Tensor) -> Tensor:
        return betainc(torch.exp(-F.softplus(-t)), torch.exp(-F.softplus(t)))

    # Bracket in logit(y) down to the smallest subnormal of the dtype; the cdf receives
    # y and 1 - y separately, so it stays exact where y itself rounds to 0 or 1.
    info = torch.finfo(a.dtype)
    lo = torch.full_like(a, math.log(info.tiny * info.eps) - 2)  # below the least subnormal
    t = _math.bisect(cdf, lo, -lo, q, steps)
    # 1 - exp(-softplus(t)) rounds correctly near 1, where sigmoid can be one ulp off and
    # one float32 ulp can move the cdf of a concentrated beta by more than 1e-3.
    upper, lower = torch.exp(-F.softplus(t)), torch.exp(-F.softplus(-t))
    y = torch.where(t > 0, 1 - upper, lower)
    return y, torch.where(t > 0, upper, 1 - lower)


class IndependentBeta(DistributionHead):
    r"""Beta distribution head for proportions in ``(0, 1)``.

    Maps the network output to the mean proportion and the concentration of an independent
    beta distribution for every element of the target: beta regression. It suits rates,
    shares and fractions, whose spread shrinks near 0 and 1.

    Read more in the :ref:`User Guide <heads-beta>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    min_positive : float, default=1e-6
        Distance of ``proportion`` from 0 and 1, and floor of ``concentration``.
    bisection_steps : int, default=30
        Bisection iterations of the quantiles and of ``transform_noise``, unrolled in
        exported graphs.

    Attributes
    ----------
    bisection_steps : int
        Bisection iterations of the quantiles.
    input_size : int
        Number of raw features the head expects, ``2 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` or ``target_scale`` is passed: proportions are not standardised.
    ValueError
        If ``bisection_steps < 1``, or another argument is invalid.

    See Also
    --------
    IndependentBernoulli : For outcomes that are exactly 0 or 1.

    Notes
    -----
    The support is :math:`0 < y < 1`. With :math:`\mu` = ``proportion`` (``"unit_interval"``,
    no role) and :math:`\phi` = ``concentration`` (``"positive_exp"``, no role), the shape
    values are :math:`\alpha = \mu \phi` and :math:`\beta = (1 - \mu) \phi`
    (mean-precision beta regression [1]_), and the density is

    .. math::

        p(y) = \frac{y^{\alpha - 1} (1 - y)^{\beta - 1}}{B(\alpha, \beta)}.

    The mean is ``proportion`` and the standard deviation
    :math:`\sqrt{\mu (1 - \mu) / (1 + \phi)}`. ``log_prob`` uses a centred form of
    :math:`\log(y^\alpha (1 - y)^\beta / B(\alpha, \beta))`, so it keeps its precision for
    large concentrations where ``lgamma`` differences cancel. A log link for
    ``concentration`` trains better than softplus when it spans orders of magnitude
    (design 0001, Q1). ``y`` equal to 0 or 1 has ``log_prob = -inf``; squeeze such data,
    e.g. ``(y * (n - 1) + 0.5) / n``.

    The cdf is the ONNX-safe regularised incomplete beta function, given ``y`` and
    ``1 - y`` separately. Quantiles bisect it in ``logit(y)`` for ``bisection_steps``
    steps, down to the smallest subnormal of the dtype; they meet
    :math:`|F(Q(q)) - q| \le 10^{-4}` (the "special" tier) wherever the quantile is
    representable. Float32 cannot resolve ``y`` within ``6e-8`` of 1, and tiny shape values
    put low quantiles below the dtype's range, so quantiles there are rounding-limited.
    ``sample`` and ``rsample`` build the draw from two log-space gamma draws,
    :math:`\operatorname{sigmoid}(\log G_\alpha - \log G_\beta)`, which neither underflows
    for small concentrations nor loses gradients; ``transform_noise`` is the ONNX-safe
    inverse cdf of ``U(0, 1)`` noise and agrees with them in distribution.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    References
    ----------
    .. [1] Ferrari, S. and Cribari-Neto, F. (2004). Beta regression for modelling rates
       and proportions. *Journal of Applied Statistics* 31(7), 799-815.
       :doi:`10.1080/0266476042000214501`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentBeta(event_shape=1)
    >>> proj = torch.nn.Linear(4, head.input_size)
    >>> head.init_bias_(proj, zero_weight=True, proportion=0.3, concentration=20.0)
    >>> # raw is unconstrained; the head keeps proportion in (0, 1) and concentration > 0
    >>> params = head(proj(torch.randn(2, 4)))
    >>> head.mean(params).detach()
    tensor([[0.3000],
            [0.3000]])
    """

    has_kl = True

    has_rsample = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        min_positive: float = 1e-6,
        bisection_steps: int = 30,
    ) -> None:
        if (
            isinstance(bisection_steps, bool)
            or not isinstance(bisection_steps, int)
            or (bisection_steps < 1)
        ):
            raise ValueError(f"bisection_steps must be an int >= 1, got {bisection_steps!r}")
        self.bisection_steps = bisection_steps
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``proportion`` and ``concentration``, both of shape ``event_shape``.

        Neither has a role, so the head owns no standardisation buffers: proportions
        already lie in ``(0, 1)``.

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
        >>> kleros.layers.IndependentBeta().param_specs()["proportion"]
        ParamSpec(shape=(), constraint='unit_interval', role=None)
        """
        e = self.event_shape
        return {
            "proportion": ParamSpec(e, "unit_interval"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    def _constructor_kwargs(self) -> dict[str, object]:
        return {**super()._constructor_kwargs(), "bisection_steps": self.bisection_steps}

    @staticmethod
    def _shapes(p: Params) -> tuple[Tensor, Tensor]:
        mu, phi = p["proportion"], p["concentration"]
        return mu * phi, (1 - mu) * phi

    def _in_support(self, y: Tensor) -> Tensor:
        return (y > 0) & (y < 1)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        a, b = self._shapes(p)
        inside = self._in_support(y)
        y_safe = torch.where(inside, y, p["proportion"])
        y1 = 1 - y_safe
        lp = _math.log_beta_prefactor(a, b, y_safe, y1) - torch.log(y_safe) - torch.log(y1)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        a, b = self._shapes(p)
        x = y.clamp(0.0, 1.0)
        return _math.betainc(a, b, x, 1 - x)

    def _mean(self, p: Params) -> Tensor:
        return p["proportion"]

    def _stddev(self, p: Params) -> Tensor:
        mu = p["proportion"]
        # Two square roots: mu (1 - mu) / (1 + phi) underflows float32 into subnormals for
        # large concentrations, which onnxruntime turns into NaN.
        return torch.sqrt(mu * (1 - mu)) * torch.rsqrt(1 + p["concentration"])

    def _quantile_at(self, p: Params, q: Tensor) -> Tensor:
        """Bisect the cdf in ``logit y`` at levels ``q`` that broadcast against ``p[..., None]``."""
        zero = torch.zeros_like(q)
        a, b = (t[..., None] + zero for t in self._shapes(p))  # the shape of the levels
        return beta_quantile(a, b, q, self.bisection_steps)[0]

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["proportion"]
        return self._quantile_at(p, torch.tensor(levels, dtype=ref.dtype, device=ref.device))

    def _safe_value(self, p: Params) -> Tensor:
        return p["proportion"]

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
        return _math.levels_last(self._quantile_at, p, p["proportion"], noise)

    @staticmethod
    def _log_gamma(
        conc: Tensor, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor:
        """Draw ``log G(conc)`` as ``log G(conc + 1) + log(U) / conc`` (no underflow)."""
        shape = torch.Size(sample_shape)
        g = torch.distributions.Gamma(conc + 1, torch.ones_like(conc)).rsample(
            shape, generator=generator
        )
        u = _math.open_uniform(tuple(shape) + tuple(conc.shape), conc.dtype, conc.device, generator)
        return torch.log(g) + torch.log(u) / conc

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        a, b = self._shapes(p)
        diff = self._log_gamma(a, sample_shape, generator) - self._log_gamma(
            b, sample_shape, generator
        )
        return torch.sigmoid(diff)

    def _to_support(self, y: Tensor) -> Tensor:
        # (0, 1): draws that round to 0 or 1 stay inside.
        return _math.clamp_open_unit(y)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        a, b = self._shapes(p)
        return torch.distributions.Beta(a, b)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # The Dirichlet divergence of (a, b): sum_i B(b_i, a_i) - B(b_0, a_0), with B the
        # centred Bregman divergence of lgamma.
        a1, b1 = self._shapes(p)
        a2, b2 = self._shapes(q)
        return (
            _math.lgamma_bregman(a2, a1)
            + _math.lgamma_bregman(b2, b1)
            - _math.lgamma_bregman(q["concentration"], p["concentration"])
        )
