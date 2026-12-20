"""Zero-one-inflated beta distribution head for proportions in [0, 1]."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.beta import (
    IndependentBeta,
    _beta_crps_inside,
    _beta_crps_parts,
    _floor_subnormal,
    beta_excess,
    beta_quantile,
)

__all__ = ["IndependentZeroOneInflatedBeta"]


def _zoib_crps(logits: Tensor, mu: Tensor, phi: Tensor, y: Tensor) -> Tensor:
    """Return the CRPS of atoms at 0 and 1 plus a beta, as five non-negative terms.

    With ``(p0, pm, p1) = softmax(logits)``, ``A = E(y - X)_+`` and ``B = E(X - y)_+`` of
    the beta ``X``, for ``0 <= y <= 1``:
    ``pm^2 CRPS_beta(y) + p0^2 y + p1^2 (1 - y) + 2 p0 pm A + 2 pm p1 B``, the integral of
    the squared difference of cdfs split by the parts of the mixture. ``A`` and ``B`` are
    ``(y - mu) F + g / phi`` and ``(mu - y)(1 - F) + g / phi``; near a bound the small one
    comes from its positive series and the other is it plus ``B - A = mu - y``. Beyond
    ``[0, 1]`` the score at the bound plus the distance to it.
    """
    y = _floor_subnormal(y)
    probs = F.softmax(logits, dim=-1)
    p0, pm, p1 = probs[..., 0], probs[..., 1], probs[..., 2]
    parts = _beta_crps_parts(mu, phi, y)
    ys, f, g = parts.ys, parts.cdf, parts.g
    beta = _beta_crps_inside(mu, phi, parts)
    below = (ys - mu) * f + g / phi
    above = (mu - ys) * (1 - f) + g / phi
    below = torch.where(
        parts.lower, parts.below, torch.where(parts.upper, parts.above - (mu - ys), below)
    ).clamp(min=0)
    above = torch.where(
        parts.upper, parts.above, torch.where(parts.lower, parts.below + (mu - ys), above)
    ).clamp(min=0)
    inner = pm * pm * beta + p0 * p0 * ys + p1 * p1 * (1 - ys) + 2 * pm * (p0 * below + p1 * above)
    at0 = pm * pm * parts.at0.clamp(min=0) + p1 * p1 + 2 * pm * p1 * mu
    at1 = pm * pm * parts.at1.clamp(min=0) + p0 * p0 + 2 * pm * p0 * (1 - mu)
    return torch.where(parts.inside, inner, torch.where(y <= 0, at0 - y, at1 + (y - 1)))


class IndependentZeroOneInflatedBeta(DistributionHead):
    r"""Zero-one-inflated beta distribution head for proportions in ``[0, 1]``.

    Maps the network output to a three-way gate over ``{0, (0, 1), 1}`` and the mean
    proportion and concentration of a beta distribution on ``(0, 1)``, for every element
    of the target [1]_. Unlike :class:`IndependentBeta`, targets that are exactly 0 or 1
    have positive probability mass instead of ``log_prob = -inf``.

    Read more in the :ref:`User Guide <heads-zoib>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    min_positive : float, default=1e-6
        Distance of ``proportion`` from 0 and 1, and floor of ``concentration``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``5 * prod(event_shape)``.

    Raises
    ------
    TypeError
        If ``target_loc`` or ``target_scale`` is passed: proportions are not
        standardised.
    ValueError
        If ``event_shape`` or ``min_positive`` is invalid.

    See Also
    --------
    IndependentBeta : Proportions strictly inside ``(0, 1)``.
    IndependentBernoulli : Outcomes that are only 0 or 1.

    Notes
    -----
    The support is the closed interval :math:`[0, 1]`. With
    :math:`(p_0, p_{\mathrm{mid}}, p_1) = \operatorname{softmax}(\text{gate\_logits})`
    (``"logits_softmax"``, shape ``(*event_shape, 3)``), :math:`\mu` = ``proportion``
    (``"unit_interval"``) and :math:`\phi` = ``concentration`` (``"positive_exp"``),
    :math:`\alpha = \mu \phi` and :math:`\beta = (1 - \mu) \phi`, the likelihood mixes
    atoms at 0 and 1 with the beta density on :math:`(0, 1)`:

    .. math::

        p(y) =
        \begin{cases}
            p_0 & y = 0 \\
            p_{\mathrm{mid}} \, \frac{y^{\alpha - 1} (1 - y)^{\beta - 1}}{B(\alpha, \beta)}
                & 0 < y < 1 \\
            p_1 & y = 1
        \end{cases}

    The mean is :math:`m = p_1 + p_{\mathrm{mid}} \mu` and the variance is centred:
    :math:`p_0 m^2 + p_1 (1 - m)^2 + p_{\mathrm{mid}} (\mu(1 - \mu)/(1 + \phi) + (\mu - m)^2)`.
    The cdf is :math:`p_0 + p_{\mathrm{mid}} I_y(\alpha, \beta)` on :math:`[0, 1)` and 1
    from 1. Quantiles return 0 for :math:`q \le p_0`, 1 for
    :math:`q \ge p_0 + p_{\mathrm{mid}}`, and the beta quantile (safeguarded Halley,
    special tier) at :math:`(q - p_0) / p_{\mathrm{mid}}` in between. ``sample`` draws
    from the gate and log-space gammas; ``transform_noise`` applies the ONNX-safe
    inverse cdf to ``U(0, 1)`` noise. ``rsample`` does not exist and ``to_torch`` raises
    ``NotImplementedError``. ``init_bias_(proj, gate_probs=...)`` sets the starting gate
    probabilities.

    :meth:`~kleros.layers.DistributionHead.crps` splits the integral by the parts
    of the mixture: for :math:`0 \le y \le 1`

    .. math::

        \mathrm{CRPS} = p_\mathrm{mid}^2 \, \mathrm{CRPS}_\beta(y) + p_0^2 \, y
            + p_1^2 (1 - y) + 2 p_0 p_\mathrm{mid} \, \mathbb{E}(y - X)_+
            + 2 p_\mathrm{mid} p_1 \, \mathbb{E}(X - y)_+

    with :math:`X` the beta part and :math:`\mathrm{CRPS}_\beta` the score of
    :class:`IndependentBeta`: five non-negative terms, so no part cancels another
    when an atom or the beta dominates. A target outside ``[0, 1]`` adds its
    distance to the bound. The float32 error is below 1e-5 of the score up to
    ``concentration = 10`` and 2.4e-5 at 1e3; above, it is the floor of the
    incomplete beta function as for :class:`IndependentBeta` (4e-4 at 1e6 when the
    beta part carries the mass). The score costs about 20 times the NLL.

    :meth:`~kleros.layers.DistributionHead.expected_excess` is
    :math:`p_1 (1 - k)_+ + p_0 (-k)_+ + p_{mid} E[(X - k)_+]`, with the excess of the beta
    part from :class:`IndependentBeta`; the deficit is the mirror. ``upper_cvar`` and
    ``lower_cvar`` are the quantile plus the excess over the tail mass (Rockafellar and
    Uryasev), which holds with the atoms too.

    References
    ----------
    .. [1] Ospina, R. and Ferrari, S. L. P. (2010). Inflated beta distributions.
       *Statistical Papers* 51(1), 111-126.
       :doi:`10.1007/s00362-008-0125-4`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentZeroOneInflatedBeta(event_shape=1)
    >>> head.input_size
    5
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.log_prob(params, torch.tensor([[0.0], [0.5], [1.0]])).shape
    torch.Size([3, 1])
    """

    has_crps = True
    has_cvar = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``gate_logits``, ``proportion`` and ``concentration``.

        ``gate_logits`` has shape ``(*event_shape, 3)`` for ``(y == 0, 0 < y < 1, y == 1)``;
        ``proportion`` and ``concentration`` have shape ``event_shape``.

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
        >>> list(kleros.layers.IndependentZeroOneInflatedBeta().param_specs())
        ['gate_logits', 'proportion', 'concentration']
        """
        e = self.event_shape
        return {
            "gate_logits": ParamSpec((*e, 3), "logits_softmax"),
            "proportion": ParamSpec(e, "unit_interval"),
            "concentration": ParamSpec(e, "positive_exp"),
        }

    @staticmethod
    def _shapes(p: Params) -> tuple[Tensor, Tensor]:
        mu, phi = p["proportion"], p["concentration"]
        return mu * phi, (1 - mu) * phi

    def _in_support(self, y: Tensor) -> Tensor:
        return (y >= 0) & (y <= 1)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        log_g = F.log_softmax(p["gate_logits"], dim=-1)
        log_p0, log_pm, log_p1 = log_g[..., 0], log_g[..., 1], log_g[..., 2]
        a, b = self._shapes(p)
        interior = (y > 0) & (y < 1)
        y_safe = torch.where(interior, y, p["proportion"])
        y1 = 1 - y_safe
        lp_beta = _math.log_beta_prefactor(a, b, y_safe, y1) - torch.log(y_safe) - torch.log(y1)
        lp = torch.where(y == 0, log_p0, torch.where(y == 1, log_p1, log_pm + lp_beta))
        return torch.where(self._in_support(y), lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        probs = F.softmax(p["gate_logits"], dim=-1)
        p0, pm = probs[..., 0], probs[..., 1]
        a, b = self._shapes(p)
        x = y.clamp(0.0, 1.0)
        c = p0 + pm * _math.betainc(a, b, x, 1 - x)
        return torch.where(y < 0, torch.zeros_like(c), torch.where(y >= 1, torch.ones_like(c), c))

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Atoms at 0 and 1: P(Y < 0) = 0 and P(Y < 1) excludes the mass at 1.
        probs = F.softmax(p["gate_logits"], dim=-1)
        p0, pm = probs[..., 0], probs[..., 1]
        a, b = self._shapes(p)
        x = y.clamp(0.0, 1.0)
        c = p0 + pm * _math.betainc(a, b, x, 1 - x)
        return torch.where(y <= 0, torch.zeros_like(c), torch.where(y > 1, torch.ones_like(c), c))

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        return _zoib_crps(p["gate_logits"], p["proportion"], p["concentration"], y)

    def _mean(self, p: Params) -> Tensor:
        probs = F.softmax(p["gate_logits"], dim=-1)
        return probs[..., 2] + probs[..., 1] * p["proportion"]

    def _stddev(self, p: Params) -> Tensor:
        probs = F.softmax(p["gate_logits"], dim=-1)
        p0, pm, p1 = probs[..., 0], probs[..., 1], probs[..., 2]
        mu, phi = p["proportion"], p["concentration"]
        m = p1 + pm * mu
        v_beta = mu * (1 - mu) / (1 + phi)
        var = p0 * m * m + p1 * (1 - m) ** 2 + pm * (v_beta + (mu - m) ** 2)
        return torch.sqrt(var)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # The atoms add their distances above k: p1 (1 - k)+ and p0 (-k)+.
        probs = F.softmax(p["gate_logits"], dim=-1)
        p0, pm, p1 = probs[..., 0], probs[..., 1], probs[..., 2]
        a, b = self._shapes(p)
        return p1 * torch.relu(1 - k) + p0 * torch.relu(-k) + pm * beta_excess(a, b, k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        probs = F.softmax(p["gate_logits"], dim=-1)
        p0, pm, p1 = probs[..., 0], probs[..., 1], probs[..., 2]
        a, b = self._shapes(p)
        return p0 * torch.relu(k) + p1 * torch.relu(k - 1) + pm * beta_excess(b, a, 1 - k, k)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Rockafellar and Uryasev at the quantile, as the default, with the gate's class
        # axis kept last.
        q = self._quantiles(p, levels)
        expand = {
            "gate_logits": p["gate_logits"][..., None, :],
            "proportion": p["proportion"][..., None],
            "concentration": p["concentration"][..., None],
        }
        inv = [1 / (1 - lv) if upper else 1 / lv for lv in levels]
        mass = torch.tensor(inv, dtype=q.dtype, device=q.device)
        if upper:
            return q + self._expected_excess(expand, q) * mass
        return q - self._expected_deficit(expand, q) * mass

    def _quantile_at(self, p: Params, q: Tensor) -> Tensor:
        probs = F.softmax(p["gate_logits"], dim=-1)
        p0, pm = probs[..., 0][..., None], probs[..., 1][..., None]
        p_upper = p0 + pm
        in_mid = (q > p0) & (q < p_upper)
        info = torch.finfo(q.dtype)
        safe_pm = torch.where(in_mid, pm, torch.ones_like(pm))
        level = ((q - p0) / safe_pm).clamp(info.tiny, 1 - info.eps)
        level = torch.where(in_mid, level, torch.full_like(level, 0.5))
        zero = torch.zeros_like(q)
        a, b = (t[..., None] + zero for t in self._shapes(p))
        yq = beta_quantile(a, b, level + torch.zeros_like(a))[0]
        return torch.where(
            q <= p0, torch.zeros_like(yq), torch.where(q >= p_upper, torch.ones_like(yq), yq)
        )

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

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, batch = self._check_params(p)
        probs = F.softmax(p["gate_logits"], dim=-1)
        p0, pm = probs[..., 0], probs[..., 1]
        a, b = self._shapes(p)
        diff = IndependentBeta._log_gamma(a, sample_shape, generator) - IndependentBeta._log_gamma(
            b, sample_shape, generator
        )
        beta_draws = _math.clamp_open_unit(torch.sigmoid(diff))
        shape = tuple(int(s) for s in sample_shape) + batch + self.event_shape
        u = torch.rand(shape, dtype=p0.dtype, device=p0.device, generator=generator)
        return torch.where(
            u < p0,
            torch.zeros_like(beta_draws),
            torch.where(u >= p0 + pm, torch.ones_like(beta_draws), beta_draws),
        )
