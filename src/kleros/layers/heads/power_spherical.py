"""Power spherical distribution head for directions (design 0005)."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._spherical import _SphericalHead, frame, log_sphere_area
from kleros.layers.heads.beta import IndependentBeta, beta_quantile

__all__ = ["PowerSpherical"]


def _lgamma_ratio(a: Tensor, b: float) -> Tensor:
    """Return ``lgamma(a + b) - lgamma(a)`` with Stirling remainders: nothing large cancels."""
    s = a + b
    return (
        b * torch.log(s)
        - a * _math.phi_ratio(s, a)
        - 0.5 * torch.log1p(b / a)
        + _math.stirling_rem(s)
        - _math.stirling_rem(a)
    )


def _digamma_gap(a: Tensor, b: float) -> Tensor:
    """Return ``digamma(a) - digamma(a + b) < 0``, centred with Stirling's series."""
    s = a + b
    rem = _math._stirling_rem_derivative
    return -torch.log1p(b / a) - 0.5 / a + 0.5 / s + rem(a) - rem(s)


class PowerSpherical(_SphericalHead):
    r"""Power spherical distribution head for directions: unit vectors on the sphere.

    Maps the network output to the mean direction and the concentration of a power
    spherical distribution over unit vectors of length ``E``. It is the latent
    distribution of a hyperspherical variational autoencoder and suits embeddings on the
    sphere: it needs no Bessel functions, has ``rsample``, and its samples are an exact,
    exportable map of noise.

    Read more in the :ref:`User Guide <heads-directions>`.

    Parameters
    ----------
    event_shape : int or tuple of int
        Shape of one target. The last dim holds the ``E >= 2`` coordinates of a unit
        vector; leading dims, if any, index independent directions.
    min_positive : float, default=1e-6
        Floor of ``concentration``.
    bisection_steps : int, default=30
        Bisection iterations of the beta quantile in ``transform_noise``, unrolled in
        exported graphs.

    Attributes
    ----------
    bisection_steps : int
        Bisection iterations of ``transform_noise``.
    joint_ndims : int
        1: ``log_prob`` is the joint density of the unit vector.
    input_size : int
        Number of raw features the head expects, ``prod(event_shape) +
        prod(event_shape[:-1])``.

    Raises
    ------
    ValueError
        If the last dim of ``event_shape`` is not at least 2, ``bisection_steps < 1``, or
        another argument is invalid.

    See Also
    --------
    VonMisesFisher : The likelihood of observed directions; its density stays positive
        opposite the mean direction.
    IndependentVonMises : Angles on the circle (``E = 2``), one per element.

    Notes
    -----
    With :math:`\mu` = ``loc`` (shape ``(..., E)``, ``"unit_vector"``, no role),
    :math:`\kappa` = ``concentration`` (shape ``(...)``, ``"positive_exp"``, no role),
    :math:`\beta = (E - 1)/2` and :math:`\alpha = \beta + \kappa`, the density on the
    sphere is

    .. math::

        p(y) = \frac{\Gamma(\alpha + \beta)}{2^{\alpha + \beta} \pi^\beta \Gamma(\alpha)}
               (1 + \mu^\top y)^\kappa,

    and :math:`s = (1 + \mu^\top y)/2` follows :math:`\mathrm{Beta}(\alpha, \beta)` [1]_.
    It is computed as :math:`\kappa \log((1 + \mu^\top y)/2)` with
    :math:`\log1p(-\lVert y - \mu \rVert^2/4)` near the mean direction and
    :math:`2 \log(\lVert y + \mu \rVert / 2)` near the opposite point, and with Stirling
    remainders for the gamma functions: large concentrations neither lose digits near the
    mean direction nor return ``-inf`` where :math:`1 + \mu^\top y` rounds to 0. The
    density is 0 at :math:`y = -\mu`. A target is in the support when it is finite and
    :math:`\lvert \lVert y \rVert^2 - 1 \rvert \le 10^{-6} E`. A direction is observed
    whole: a mask that keeps part of a vector puts it out of the support.

    ``mean`` is :math:`\mathrm{E}[y] = \kappa/(\kappa + E - 1) \, \mu`, inside the ball,
    and ``stddev`` the standard deviation of each coordinate, from the beta moments of
    :math:`s`. The cdf and the quantiles raise ``NotImplementedError``: directions have no
    order. ``transform_noise`` maps ``U(0, 1)`` noise through the beta quantile
    (bisection, "special" tier), which gives :math:`\mu^\top y`, and normal noise to a
    uniform direction orthogonal to :math:`\mu`, by a Householder reflection.
    ``sample`` and ``rsample`` draw :math:`s` from log-space gamma draws, with implicit
    reparameterisation. ``to_torch`` raises ``NotImplementedError``.

    :meth:`kl_divergence_uniform` gives the divergence from the uniform distribution on
    the sphere in closed form. Between two power spherical distributions there is none,
    so :meth:`~kleros.layers.DistributionHead.kl_divergence` raises.

    References
    ----------
    .. [1] De Cao, N., and Aziz, W. (2020). The power spherical distribution.
       :arxiv:`2006.04437`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.PowerSpherical(event_shape=3)
    >>> head.input_size
    4
    >>> # raw is unconstrained; the head normalises loc and keeps concentration positive
    >>> params = head(torch.tensor([[0.0, 0.0, 2.0, 3.0]]))
    >>> params["loc"]
    tensor([[0., 0., 1.]])
    >>> y = head.rsample(params, (1000,), generator=torch.Generator().manual_seed(0))
    >>> y.shape
    torch.Size([1000, 1, 3])
    >>> torch.allclose(y.norm(dim=-1), torch.ones(1000, 1))
    True
    """

    has_rsample = True
    _noise_names = ("u", "v")

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int],
        min_positive: float = 1e-6,
        bisection_steps: int = 30,
    ) -> None:
        if (
            isinstance(bisection_steps, bool)
            or not isinstance(bisection_steps, int)
            or bisection_steps < 1
        ):
            raise ValueError(f"bisection_steps must be an int >= 1, got {bisection_steps!r}")
        self.bisection_steps = bisection_steps
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def _constructor_kwargs(self) -> dict[str, object]:
        return {**super()._constructor_kwargs(), "bisection_steps": self.bisection_steps}

    @property
    def _beta(self) -> float:
        return 0.5 * (self._dim - 1)

    # ------------------------------------------------------------------ hooks

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        mu, k = p["loc"], p["concentration"]
        inside = self._in_support(y).all(-1)
        y = torch.where(inside[..., None], y, mu)
        d = y - mu
        w = (d * d).sum(-1) / 4  # (1 - t) / 2 on the sphere
        near = w < 0.5
        a = y + mu
        log_half = torch.where(
            near,
            torch.log1p(-torch.where(near, w, torch.zeros_like(w))),
            torch.log((a * a).sum(-1) / 4),
        )
        # 0 * log 0 at the opposite point of a uniform (kappa = 0) is 0, not NaN.
        term = torch.where(k > 0, k * log_half, torch.zeros_like(k))
        b = self._beta
        lp = (
            term - (self._dim - 1) * math.log(2.0) - b * math.log(math.pi) + _lgamma_ratio(b + k, b)
        )
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _moments(self, p: Params) -> tuple[Tensor, Tensor, Tensor]:
        k = p["concentration"]
        b = self._beta
        a = b + k
        n = a + b  # kappa + E - 1
        # 4 a b / (n (n + 1)) and over n once more, as products of ratios: no overflow.
        perp = 4 * (a / n) * (b / (n + 1))
        return k / n, perp / n, perp

    def _kl_uniform(self, p: Params) -> Tensor:
        # E[log p] + log|S| with E[log s] = digamma(a) - digamma(a + b).
        k = p["concentration"]
        b = self._beta
        a = b + k
        e = self._dim
        return (
            k * _digamma_gap(a, b)
            + _lgamma_ratio(a, b)
            - (e - 1) * math.log(2.0)
            - b * math.log(math.pi)
            + log_sphere_area(e)
        )

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        e = self.event_shape
        return e[:-1] if part == "u" else e[:-1] + (e[-1] - 1,)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        u = _math.open_uniform(shape[:-1], dtype, device, generator)
        v = torch.randn(
            shape[:-1] + (shape[-1] - 1,), dtype=dtype, device=device, generator=generator
        )
        return {"u": u, "v": v}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        u = noise["u"]
        a = (self._beta + p["concentration"]).expand_as(u)
        s, s_rest = beta_quantile(a, torch.full_like(a, self._beta), u, self.bisection_steps)
        # t = 2 s - 1 and sqrt(1 - t^2) = 2 sqrt(s (1 - s)), from s and its complement.
        return frame(p["loc"], s - s_rest, 2 * torch.sqrt(s * s_rest), noise["v"])

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        k = p["concentration"]
        a = self._beta + k
        b = torch.full_like(k, self._beta)
        diff = IndependentBeta._log_gamma(a, sample_shape, generator) - IndependentBeta._log_gamma(
            b, sample_shape, generator
        )
        # s = sigmoid(diff): t = tanh(diff / 2) and sqrt(1 - t^2) = 1 / cosh(diff / 2).
        half = diff / 2
        loc = p["loc"]
        v = torch.randn(
            tuple(sample_shape) + loc.shape[:-1] + (self._dim - 1,),
            dtype=loc.dtype,
            device=loc.device,
            generator=generator,
        )
        return frame(loc, torch.tanh(half), 1 / torch.cosh(half), v)
