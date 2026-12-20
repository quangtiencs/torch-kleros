"""Von Mises-Fisher distribution head for directions (design 0005)."""

import math

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._spherical import _SphericalHead, frame

__all__ = ["VonMisesFisher"]

# Candidates of Wood's rejection sampler in transform_noise. Its acceptance rate is at least
# 0.68 for every dimension and concentration (design 0005, P4), so all of them are rejected
# with probability below 0.32 ** 16 = 1.2e-8.
WOOD_CANDIDATES = 16


def _gauss_legendre(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the nodes and weights of ``n``-point Gauss-Legendre quadrature on [-1, 1]."""
    nodes, weights = [], []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):  # Newton on P_n, from the Chebyshev-like guess
            p0, p1 = 1.0, x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-16:
                break
        nodes.append(x)
        weights.append(2 / ((1 - x * x) * dp * dp))
    return tuple(nodes), tuple(weights)


# The Bregman divergence of the KL for close concentrations (|k2 - k1| <= k1 / 2), where its
# integrand A(s) - A(k1) is smooth: 8 nodes integrate it to rounding.
_GAUSS_NODES, _GAUSS_WEIGHTS = _gauss_legendre(8)


class VonMisesFisher(_SphericalHead):
    r"""Von Mises-Fisher distribution head for directions: unit vectors on the sphere.

    Maps the network output to the mean direction and the concentration of a von
    Mises-Fisher distribution over unit vectors of length ``E``, the analogue of the
    normal on the sphere. It suits observed directions, such as surface normals, 3-D
    wind or normalised embeddings: its density is positive everywhere, so a target
    opposite the predicted direction costs a finite loss.

    Read more in the :ref:`User Guide <heads-directions>`.

    Parameters
    ----------
    event_shape : int or tuple of int
        Shape of one target. The last dim holds the ``E >= 2`` coordinates of a unit
        vector; leading dims, if any, index independent directions.
    min_positive : float, default=1e-6
        Floor of ``concentration``.

    Attributes
    ----------
    joint_ndims : int
        1: ``log_prob`` is the joint density of the unit vector.
    input_size : int
        Number of raw features the head expects, ``prod(event_shape) +
        prod(event_shape[:-1])``.

    Raises
    ------
    ValueError
        If the last dim of ``event_shape`` is not at least 2, or another argument is
        invalid.

    See Also
    --------
    PowerSpherical : A latent direction with ``rsample``, without Bessel functions.
    IndependentVonMises : Angles on the circle (``E = 2``), one per element.

    Notes
    -----
    With :math:`\mu` = ``loc`` (shape ``(..., E)``, ``"unit_vector"``, no role),
    :math:`\kappa` = ``concentration`` (shape ``(...)``, ``"positive_exp"``, no role)
    and :math:`\nu = E/2 - 1`, the density on the sphere is

    .. math::

        p(y) = \frac{\kappa^\nu}{(2\pi)^{E/2} I_\nu(\kappa)}
               \exp(\kappa \mu^\top y),

    computed as
    :math:`-\kappa \lVert y - \mu \rVert^2 / 2 - (E/2) \log 2\pi - g_\nu(\kappa)` with
    :math:`g_\nu(\kappa) = \log I_\nu(\kappa) - \nu \log \kappa - \kappa`: a power series
    for :math:`\sqrt{\nu^2 + \kappa^2} < 15` and Debye's uniform expansion above [1]_,
    with a relative error near 1e-7 in float32 for every :math:`E` and :math:`\kappa`
    up to 1e6. Large concentrations neither overflow nor cancel near the mean direction.
    A target is in the support when it is finite and
    :math:`\lvert \lVert y \rVert^2 - 1 \rvert \le 10^{-6} E`. A direction is observed
    whole: a mask that keeps part of a vector puts it out of the support.

    ``mean`` is :math:`\mathrm{E}[y] = A_\nu(\kappa) \mu` with
    :math:`A_\nu = I_{\nu+1} / I_\nu`, inside the ball, and ``stddev`` the standard
    deviation of each coordinate, with :math:`\mathrm{Var}(\mu^\top y) = A_\nu'(\kappa)`
    from the derivative of the expansion (relative error below 3e-5 in float32), ONNX-safe.
    The cdf and the quantiles raise ``NotImplementedError``: directions have no order.
    ``transform_noise`` and ``sample`` run the rejection sampler of Wood [2]_ on 16
    candidates at once and keep the first accepted one: its acceptance rate is at least
    0.68, so all candidates fail with probability below 1.2e-8, and then the last one is
    kept. The map from noise is deterministic and exportable. ``rsample`` does not exist.
    ``to_torch`` raises ``NotImplementedError``.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, with ``concentration = 0`` for the uniform distribution,
    and :meth:`kl_divergence_uniform` gives the divergence from the uniform directly.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\log |S^{E-1}| - \mathrm{KL}(p \,\|\, \mathrm{uniform})`, from
    :meth:`kl_divergence_uniform`.

    References
    ----------
    .. [1] Olver, F. W. J. (1954). The asymptotic expansion of Bessel functions of large
       order. Philosophical Transactions of the Royal Society A, 247(930), 328-368.
       :doi:`10.1098/rsta.1954.0021`
    .. [2] Wood, A. T. A. (1994). Simulation of the von Mises Fisher distribution.
       Communications in Statistics - Simulation and Computation, 23(1), 157-164.
       :doi:`10.1080/03610919408813161`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.VonMisesFisher(event_shape=3)
    >>> head.input_size
    4
    >>> # raw is unconstrained; the head normalises loc and keeps concentration positive
    >>> params = head(torch.tensor([[0.0, 0.0, 2.0, 3.0]]))
    >>> params["loc"]
    tensor([[0., 0., 1.]])
    >>> # a target opposite the mean direction has a finite log density
    >>> bool(torch.isfinite(head.log_prob(params, torch.tensor([[0.0, 0.0, -1.0]]))))
    True
    >>> head.mean(params)
    tensor([[0.0000, 0.0000, 0.9502]])
    """

    has_kl = True
    _noise_names = ("z", "u", "v")

    @property
    def _nu(self) -> float:
        return 0.5 * self._dim - 1

    # ------------------------------------------------------------------ hooks

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        mu, k = p["loc"], p["concentration"]
        inside = self._in_support(y).all(-1)
        y = torch.where(inside[..., None], y, mu)
        d = y - mu
        lp = (
            -0.5 * k * (d * d).sum(-1)
            - 0.5 * self._dim * math.log(2 * math.pi)
            - _math.log_bessel_iv_scaled(self._nu, k)
        )
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _moments(self, p: Params) -> tuple[Tensor, Tensor, Tensor]:
        k = p["concentration"]
        log_a, var_t = _math.bessel_ratio_moments(self._nu, k)
        a = torch.exp(log_a)
        return a, var_t, (self._dim - 1) * a / k

    def _kl(self, p: Params, q: Params) -> Tensor:
        # B + A1 k2 ‖mu1 - mu2‖^2 / 2, with B the Bregman divergence of f = log I_nu - nu log k,
        # whose derivative is A: B = g(k2) - g(k1) + (k2 - k1)(1 - A1), g = f - k.
        k1, k2 = p["concentration"], q["concentration"]
        nu = self._nu
        log_a, _ = _math.bessel_ratio_moments(nu, k1)
        d = p["loc"] - q["loc"]
        far = (
            _math.log_bessel_iv_scaled(nu, k2)
            - _math.log_bessel_iv_scaled(nu, k1)
            - (k2 - k1) * torch.expm1(log_a)
        )
        # Close concentrations: the two first-order terms of far cancel. Then
        # B = int_{k1}^{k2} (A(s) - A1) ds, by Gauss-Legendre on log A(s) - log A1.
        near = (k2 - k1).abs() <= 0.5 * k1
        k2n = torch.where(near, k2, k1)
        half, mid = (k2n - k1) / 2, (k2n + k1) / 2
        nodes = torch.tensor(_GAUSS_NODES, dtype=k1.dtype, device=k1.device)
        weights = torch.tensor(_GAUSS_WEIGHTS, dtype=k1.dtype, device=k1.device)
        log_a_s, _ = _math.bessel_ratio_moments(nu, mid[..., None] + half[..., None] * nodes)
        rise = torch.exp(log_a)[..., None] * torch.expm1(log_a_s - log_a[..., None])
        bregman = torch.where(near, half * (weights * rise).sum(-1), far)
        return bregman + 0.5 * torch.exp(log_a) * k2 * (d * d).sum(-1)

    def _kl_uniform(self, p: Params) -> Tensor:
        # E[log p] + log|S| = g(0) - g(k) - k (1 - A), with g(0) = -nu log 2 - lgamma(nu + 1).
        k = p["concentration"]
        nu = self._nu
        log_a, _ = _math.bessel_ratio_moments(nu, k)
        g0 = -nu * math.log(2.0) - math.lgamma(nu + 1)
        # _math.expm1: ONNX writes torch.expm1 as exp - 1, which loses k (A - 1) at large k.
        return g0 - _math.log_bessel_iv_scaled(nu, k) + k * _math.expm1(log_a)

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        e = self.event_shape
        return e[:-1] + ((e[-1] - 1,) if part == "v" else (WOOD_CANDIDATES,))

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        # The beta draws of Wood's sampler depend only on E: they are noise.
        lead = shape[:-1]
        half = torch.tensor(0.5 * (shape[-1] - 1), dtype=dtype, device=device)
        gamma = torch.distributions.Gamma(half, torch.ones_like(half))
        draw = torch.Size(lead + (WOOD_CANDIDATES,))
        a = gamma.sample(draw, generator=generator)
        b = gamma.sample(draw, generator=generator)
        z = _math.clamp_open_unit(a / (a + b))
        u = _math.open_uniform(lead + (WOOD_CANDIDATES,), dtype, device, generator)
        v = torch.randn(lead + (shape[-1] - 1,), dtype=dtype, device=device, generator=generator)
        return {"z": z, "u": u, "v": v}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        z, u = noise["z"], noise["u"]
        k = p["concentration"][..., None]
        m = self._dim - 1
        # Wood (1994), without cancellation: k b = m / (2 + sqrt(4 + (m/k)^2)) is finite for
        # every k, 1 - w = 2 b z / den and 1 + w = 2 (1 - z) / den, den = (1 - z) + b z.
        ratio = m / k
        kb = m / (2 + torch.sqrt(4 + ratio * ratio))
        b = kb / k
        den = (1 - z) + b * z
        one_minus_w = 2 * b * z / den
        one_plus_w = 2 * (1 - z) / den
        # k (w - x0) + m (log(1 - x0 w) - log(1 - x0^2)) >= log u, x0 = (1 - b) / (1 + b).
        score = 2 * kb * (1 - 2 * z) / ((1 + b) * den) + m * (
            _math.log1p((1 - b) * z / den) - math.log(2.0) + _math.log1p(b)
        )
        accept = score >= torch.log(u)
        # The first accepted candidate, or the last one if none is (probability < 1.2e-8).
        hits = torch.cumsum(accept.to(z.dtype), -1)
        first = accept & (hits == 1)
        last = torch.arange(WOOD_CANDIDATES, device=z.device) == WOOD_CANDIDATES - 1
        pick = (first | (last & (hits[..., -1:] == 0))).to(z.dtype)
        lo = (pick * one_minus_w).sum(-1)
        hi = (pick * one_plus_w).sum(-1)
        t = torch.where(lo < hi, 1 - lo, hi - 1)  # w from its smaller distance to +-1
        return frame(p["loc"], t, torch.sqrt(lo * hi), noise["v"])
