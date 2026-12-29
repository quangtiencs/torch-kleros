"""Johnson's SU distribution head."""

import math
from collections.abc import Sequence
from statistics import NormalDist

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.lognormal import lognormal_excess_and_deficit

__all__ = ["IndependentJohnsonSU"]

_LOG_2 = math.log(2.0)
# Below this exponent the moments are formed directly; above, in log space, so that they
# overflow only where they leave the float range (exp(80) is finite in float32).
_MOMENT_SPLIT = 80.0
# Beyond |z| = 1e18, asinh z = log 2|z| and log(1 + z^2) = 2 log|z| hold to 1e-36.
_FAR = 1e18


def _scaled_sinh(scale: Tensor, w: Tensor) -> Tensor:
    """Return ``scale * sinh(w)`` without overflow where the product is finite.

    Beyond ``|w| = 20``, ``sinh w = sign(w) exp(|w| - log 2)`` to float64 rounding; adding
    ``log(scale)`` in the exponent keeps a small scale from meeting an overflowed ``sinh``.
    """
    big = w.abs() > 20
    far = torch.where(big, w.abs(), torch.full_like(w, 20.0))
    near = torch.where(big, torch.zeros_like(w), w)
    tail = torch.sign(w) * torch.exp(torch.log(scale) + far - math.log(2.0))
    return torch.where(big, tail, scale * torch.sinh(near))


def _log1p_square(z: Tensor) -> Tensor:
    """Return ``log(1 + z**2)`` without overflowing ``z**2`` for large ``|z|``."""
    big = z.abs() > 1
    safe = torch.where(big, z, torch.ones_like(z))
    large = 2 * torch.log(safe.abs()) + torch.log1p(1 / (safe * safe))
    return torch.where(big, large, torch.log1p(z * z))


class IndependentJohnsonSU(DistributionHead):
    r"""Johnson's SU distribution head: learned skewness and tail weight.

    Maps the network output to the location, scale, skewness and tail weight of an
    independent Johnson SU distribution for every element of the target. It is a normal
    distribution pushed through ``sinh``, so it covers skewed and heavy-tailed residuals
    with closed-form quantiles and exact samples.

    Read more in the :ref:`User Guide <heads-johnson-su>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``scale`` (relative to ``target_scale``) and of ``tailweight``.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``4 * prod(event_shape)``.

    Raises
    ------
    ValueError
        If ``event_shape``, ``min_positive`` or the statistics are invalid.

    See Also
    --------
    IndependentNormal : The limit of large ``tailweight`` with ``skewness = 0``.
    IndependentAsymmetricLaplace : Skewed with exponential tails, three parameters.

    Notes
    -----
    With :math:`Z \sim \mathcal{N}(0, 1)`, one element is

    .. math::

        Y = \xi + \lambda \sinh\left(\frac{Z - \gamma}{\delta}\right),

    so its density is

    .. math::

        p(y) = \frac{\delta}{\lambda \sqrt{2 \pi} \sqrt{1 + z^2}}
               \exp\left(-\tfrac12 \left(\gamma + \delta \operatorname{asinh} z\right)^2
               \right), \qquad z = \frac{y - \xi}{\lambda}

    with :math:`\xi` = ``loc`` (``"real"``, role ``"location"``), :math:`\lambda` =
    ``scale`` (``"positive"``, role ``"scale"``), :math:`\gamma` = ``skewness``
    (``"real"``, no role) and :math:`\delta` = ``tailweight`` (``"positive_exp"``, no
    role). This is ``scipy.stats.johnsonsu(a=skewness, b=tailweight)``. Positive
    ``skewness`` gives a longer left tail; small ``tailweight`` gives heavy tails. The cdf
    is :math:`\Phi(\gamma + \delta \operatorname{asinh} z)`.

    With :math:`w = \exp(1/\delta^2)`, the mean is
    :math:`\xi - \lambda \sqrt{w} \sinh(\gamma / \delta)` and the variance
    :math:`\tfrac12 \lambda^2 (w - 1)(w \cosh(2 \gamma / \delta) + 1)`, with ``w - 1``
    computed without cancellation. Both are formed in log space where a factor would
    overflow, so they overflow only where they leave the float range: in float32 the
    standard deviation for ``tailweight`` below about 0.106 at zero skewness. Quantiles
    likewise overflow only when the quantile itself exceeds the float32 range. Quantiles
    are closed form,
    :math:`\xi + \lambda \sinh((z_q - \gamma) / \delta)` with :math:`z_q` from
    :class:`statistics.NormalDist`, and need no extra. ``rsample`` is available.
    ``to_torch`` raises ``NotImplementedError``: torch has no Johnson SU distribution.

    The expected excess comes from two log-normal tails: with
    :math:`V = e^{(Z - \gamma)/\delta}` and
    :math:`u = \operatorname{asinh}((k - \xi)/\lambda)`,
    :math:`(Y - k)^+ = \tfrac{\lambda}{2}((V - e^u)^+ + (e^{-u} - V^{-1})^+)`, the excess of
    the log-normal :math:`\lambda V / 2` plus the deficit of :math:`\lambda V^{-1} / 2`, in
    the forms of :class:`IndependentLogNormal`, with their normal score
    :math:`\gamma + \delta u` given directly. The conditional values at risk are
    Rockafellar and Uryasev's at the quantile, or the closed form
    :math:`\xi + \tfrac{\lambda}{2}(A - B)` with
    :math:`A = e^{c^2/2 - \gamma c} Q(z_\alpha - c)/(1 - \alpha)`,
    :math:`B = e^{c^2/2 + \gamma c} Q(z_\alpha + c)/(1 - \alpha)` and :math:`c = 1/\delta`
    (:math:`\Phi` and :math:`\alpha` for the lower tail), in log space: per element the
    one that loses fewer digits, the second alone where the pieces of the first could
    leave the float range, and ``inf`` of its sign beyond it (design 0045). The exporters
    do not serve them: together the two forms multiply the size and the run time of the
    graph by tens, and no lighter one is known, so ``upper_cvar=`` and ``lower_cvar=``
    raise ``ValueError``. Against
    mpmath for ``tailweight`` from 0.08 to 1e4: the tail means within 1e-14 in float64
    and 5e-6 in float32 of their value plus the standard deviation, and for
    ``tailweight <= 1`` within 3e-13 and 1e-4 of their value; the excess and deficit
    within 2e-13 and 2e-5 relative, for thresholds from -1e6 to 1e8. The entropy is not
    computed: it has no closed form, since it needs
    :math:`E[\log\cosh((Z - \gamma)/\delta)]`.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentJohnsonSU(event_shape=1)
    >>> head.input_size
    4
    >>> # raw is unconstrained; the head applies each constraint, e.g. scale > 0
    >>> params = head(torch.zeros(8, head.input_size))
    >>> head.quantiles(params, (0.05, 0.5, 0.95)).shape
    torch.Size([8, 1, 3])
    """

    has_rsample = True
    has_cvar = True
    _serve_tail_error = (
        "no light enough graph for them is known yet: both of their forms are needed, and "
        "together they multiply the size and the run time of the head's graph by tens "
        "(design 0045). Drop upper_cvar= and lower_cvar=; compute them in PyTorch with "
        "head.upper_cvar and head.lower_cvar, or serve quantiles, or noise_input=True and "
        "estimate them from samples"
    )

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
        """Declare ``loc``, ``scale``, ``skewness`` and ``tailweight``, each of ``event_shape``.

        ``skewness`` is unitless and real; ``tailweight`` is unitless and positive, with the
        log link ``"positive_exp"``. Neither has a role, so standardisation leaves them
        unchanged.

        Returns
        -------
        dict of str to ParamSpec
            The four distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentJohnsonSU().param_specs())
        ['loc', 'scale', 'skewness', 'tailweight']
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "scale": ParamSpec(e, "positive", role="scale"),
            "skewness": ParamSpec(e, "real"),
            "tailweight": ParamSpec(e, "positive_exp"),
        }

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale, gamma, delta = p["scale"], p["skewness"], p["tailweight"]
        d = y - p["loc"]
        # Far out, z = d / scale overflows although asinh z ~ log 2|z| and log(1 + z^2) ~
        # 2 log|z| are moderate: take them from log|d| - log scale there.
        far = d.abs() > _FAR * scale
        z = torch.where(far, torch.zeros_like(d), d) / scale  # no inf, even unselected
        log_abs_z = torch.log(torch.where(far, d.abs(), scale)) - torch.log(scale)
        asinh_z = torch.where(far, torch.sign(d) * (log_abs_z + _LOG_2), torch.asinh(z))
        log1p_z2 = torch.where(far, 2 * log_abs_z, _log1p_square(z))
        a = gamma + delta * asinh_z
        return (
            torch.log(delta) - torch.log(scale) - _math.LOG_SQRT_2PI - 0.5 * log1p_z2 - 0.5 * a * a
        )

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        z = (y - p["loc"]) / p["scale"]
        return _math.ndtr(p["skewness"] + p["tailweight"] * torch.asinh(z))

    def _mean(self, p: Params) -> Tensor:
        # scale sqrt(w) sinh(g), g = skewness / tailweight. Where sqrt(w) or sinh would
        # overflow although the product need not (sqrt(w) * 0 at zero skewness), in log
        # space: |sinh g| = exp(|g| - log 2) (1 - exp(-2|g|)).
        delta = p["tailweight"]
        half_log_w = 0.5 / delta**2
        g = p["skewness"] / delta
        far = half_log_w + g.abs() > _MOMENT_SPLIT
        hw_near = torch.where(far, torch.zeros_like(g), half_log_w)
        g_near = torch.where(far, torch.zeros_like(g), g)
        near = p["scale"] * torch.exp(hw_near) * torch.sinh(g_near)
        a = torch.where(far, g.abs(), torch.ones_like(g))
        log_far = torch.log(p["scale"]) + half_log_w + a + _math.log1mexp(-2 * a) - _LOG_2
        return p["loc"] - torch.where(far, torch.sign(g) * torch.exp(log_far), near)

    def _stddev(self, p: Params) -> Tensor:
        # var = (w - 1)(w cosh(c) + 1) / 2 with w = exp(i), i = 1 / tailweight^2 and
        # c = 2 skewness / tailweight. Where w cosh(c) would overflow, in log space:
        # log var = i + log1mexp(-i) + log(exp(i + log cosh c) + 1) - log 2.
        gamma, delta = p["skewness"], p["tailweight"]
        inv2 = 1 / delta**2
        c = 2 * gamma / delta
        far = 2 * inv2 + c.abs() > _MOMENT_SPLIT  # var < exp(2 i + |c|)
        i_near = torch.where(far, torch.zeros_like(inv2), inv2)
        c_near = torch.where(far, torch.zeros_like(c), c)
        var = 0.5 * _math.expm1(i_near) * (torch.exp(i_near) * torch.cosh(c_near) + 1)
        near = p["scale"] * torch.sqrt(var)
        i_far = torch.where(far, inv2, torch.ones_like(inv2))
        abs_c = c.abs()
        log_cosh = abs_c + _math.log1p(torch.exp(-2 * abs_c)) - _LOG_2
        log_var = (
            i_far + _math.log1mexp(-i_far) + torch.nn.functional.softplus(i_far + log_cosh) - _LOG_2
        )
        return torch.where(far, torch.exp(torch.log(p["scale"]) + 0.5 * log_var), near)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"][..., None]
        z = torch.tensor(
            [NormalDist().inv_cdf(q) for q in levels], dtype=loc.dtype, device=loc.device
        )
        gamma, delta = p["skewness"][..., None], p["tailweight"][..., None]
        return loc + _scaled_sinh(p["scale"][..., None], (z - gamma) / delta)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Two forms, each taken where it loses fewer digits (design 0045):
        # - Rockafellar-Uryasev, q + E[(Y - q)+] / (1 - level) above and
        #   q - E[(q - Y)+] / level below, from the positive terms of _excess_and_deficit;
        #   it loses (|q - loc| + E / mass) / |result - loc|, much where a heavy tail
        #   pulls q far from the tail mean;
        # - the closed form loc + scale / 2 (A - B), A = exp(c^2/2 - skewness c)
        #   Q(z - c) / (1 - level) and B = exp(c^2/2 + skewness c) Q(z + c) / (1 - level)
        #   above (Phi and level below), c = 1/tailweight, in log space; it loses
        #   (A + B) / |A - B| = coth(|log A - log B| / 2), much for a small c.
        # Only the closed form is taken where the pieces of the other may leave the float
        # range: their largest exponent is at most log(scale) + c^2/2 + c(|skewness| +
        # |z|). There it gives the value, or inf of its sign. Each branch gets harmless
        # values where the other is used, so that no gradient is nan.
        loc, scale = p["loc"][..., None], p["scale"][..., None]
        gamma, delta = p["skewness"][..., None], p["tailweight"][..., None]
        c = 1 / delta
        nd = NormalDist()
        zs = [nd.inv_cdf(q) for q in levels]
        log_max = math.log(torch.finfo(loc.dtype).max)
        bound = torch.log(scale) + c * (0.5 * c + gamma.abs() + max(abs(z) for z in zs))
        wide = (bound > log_max - 10).any(-1)  # per element: all levels take one branch
        one = torch.ones_like(p["tailweight"])
        safe = {
            **p,
            "skewness": torch.where(wide, torch.zeros_like(one), p["skewness"]),
            "tailweight": torch.where(wide, one, p["tailweight"]),
        }
        q = self._quantiles(safe, levels)
        expand = {k: v[..., None] for k, v in safe.items()}
        tail = self._excess_and_deficit(expand, q)[0 if upper else 1]
        inv = [1 / (1 - lv) if upper else 1 / lv for lv in levels]
        per_mass = tail * torch.tensor(inv, dtype=q.dtype, device=q.device)
        plain = q + per_mass if upper else q - per_mass
        wide = wide[..., None]
        z = torch.tensor(zs, dtype=loc.dtype, device=loc.device)
        mass = [math.log1p(-lv) if upper else math.log(lv) for lv in levels]
        log_mass = torch.tensor(mass, dtype=loc.dtype, device=loc.device)
        sign = -1.0 if upper else 1.0
        base = torch.log(scale) - _LOG_2 + 0.5 * c * c - log_mass
        log_a = base - gamma * c + _math.log_ndtr_safe(sign * (z - c))
        log_b = base + gamma * c + _math.log_ndtr_safe(sign * (z + c))
        gap = (log_a - log_b).abs()
        apart = gap > 0
        gap_safe = torch.where(apart, gap, torch.ones_like(gap))
        log_spread = torch.maximum(log_a, log_b) + torch.log(-_math.expm1(-gap_safe))
        over = log_spread >= log_max
        size = torch.exp(torch.where(over, torch.zeros_like(log_spread), log_spread))
        size = torch.where(over, torch.full_like(size, torch.inf), size)
        spread = torch.where(log_a >= log_b, size, -size)
        closed = loc + torch.where(apart, spread, torch.zeros_like(spread))
        with torch.no_grad():
            lost_closed = 1 / torch.tanh(0.5 * gap_safe)
            lost_plain = ((q - loc).abs() + per_mass) / (plain - loc).abs()
            pick = wide | (apart & (lost_closed < lost_plain))
        return torch.where(pick, closed, plain)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self._excess_and_deficit(p, k)[0]

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return self._excess_and_deficit(p, k)[1]

    def _excess_and_deficit(self, p: Params, k: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``E[(Y - k)+]`` and ``E[(k - Y)+]`` from two log-normal tails.

        With ``V = exp((Z - skewness) / tailweight)`` and ``u = asinh((k - loc) / scale)``,
        ``Y - k = scale / 2 ((V - e^u) + (e^-u - 1/V))``, and both brackets have the sign
        of ``Z - z_k``. So the excess is that of the log-normal ``scale V / 2`` at
        ``scale e^u / 2`` plus the deficit of ``scale / (2 V)`` at ``scale e^-u / 2``,
        two positive terms; the deficit swaps the two. No ``exp(1 / (2 tailweight^2))``
        is formed alone, where it would overflow before the tail mass shrinks it.
        """
        scale, gamma = p["scale"], p["skewness"]
        c = 1 / p["tailweight"]
        d = k - p["loc"]
        # u = asinh(d / scale), from log|d| - log scale where d / scale overflows (_FAR).
        far = d.abs() > _FAR * scale
        z = torch.where(far, torch.zeros_like(d), d) / scale
        log_abs = torch.log(torch.where(far, d.abs(), scale)) - torch.log(scale)
        u = torch.where(far, torch.sign(d) * (log_abs + _LOG_2), torch.asinh(z))
        # The normal score of k, gamma + u / c, is the score of both log-normals (with
        # opposite signs): given directly, not as a difference of their logs, which would
        # lose it where c is small.
        half = torch.log(scale) - _LOG_2
        w = gamma + p["tailweight"] * u
        e_up, d_up = lognormal_excess_and_deficit(half - gamma * c, c, half + u, w)
        e_down, d_down = lognormal_excess_and_deficit(half + gamma * c, c, half - u, -w)
        return e_up + d_down, d_up + e_down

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
        return p["loc"] + _scaled_sinh(p["scale"], (noise - p["skewness"]) / p["tailweight"])
