"""Shared base of the heads for directions on the sphere (design 0005)."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros._typing import Params
from kleros.layers.heads._base import DistributionHead, ParamSpec, _no_autocast

# Largest |‖y‖² - 1| of a target in the support, per element of the vector (as Dirichlet).
NORM_TOLERANCE = 1e-6


def log_sphere_area(e: int) -> float:
    """Return ``log |S^{e-1}| = log 2 + (e/2) log pi - lgamma(e/2)``."""
    return math.log(2.0) + 0.5 * e * math.log(math.pi) - math.lgamma(0.5 * e)


def complement_sums(x: Tensor) -> Tensor:
    """Return ``sum_{j != i} x_j`` along the last axis for ``x >= 0``, without cancellation.

    From an exclusive prefix and suffix sum, so that ``1 - mu_i^2`` keeps its relative
    accuracy when ``mu_i`` is close to 1.
    """
    zero = torch.zeros_like(x[..., :1])
    before = torch.cumsum(torch.cat([zero, x[..., :-1]], -1), -1)
    flipped = torch.flip(x, [-1])
    after = torch.flip(torch.cumsum(torch.cat([zero, flipped[..., :-1]], -1), -1), [-1])
    return before + after


def frame(loc: Tensor, t: Tensor, r: Tensor, v: Tensor) -> Tensor:
    """Return unit vectors ``y`` with ``loc^T y = t``, uniform in the directions orthogonal.

    ``r = sqrt(1 - t^2)``, computed by the caller without cancellation; ``v`` holds normal
    noise of shape ``(..., E - 1)``. The direction ``v / ‖v‖`` in the frame of ``e_1`` is
    moved by the Householder reflection with ``u = e_1 + s loc``, ``s = sign(loc_1)``,
    which maps ``e_1`` to ``-s loc``: ``‖u‖^2 >= 2`` for every ``loc``, so the reflection is
    well conditioned, unlike ``u = e_1 - loc`` near ``loc = e_1``.
    """
    info = torch.finfo(v.dtype)
    top = v.abs().amax(-1, keepdim=True).clamp(min=info.tiny)
    vs = v / top
    vn = vs / torch.sqrt((vs * vs).sum(-1, keepdim=True).clamp(min=info.tiny))
    loc = loc.expand(vn.shape[:-1] + loc.shape[-1:])
    first = loc[..., :1]
    s = torch.where(first >= 0, torch.ones_like(first), -torch.ones_like(first))
    x0 = torch.cat([-s * t[..., None], r[..., None] * vn], -1)
    u = s * loc + torch.cat([torch.ones_like(first), torch.zeros_like(loc[..., 1:])], -1)
    y = x0 - u * (2 * (u * x0).sum(-1, keepdim=True) / (u * u).sum(-1, keepdim=True))
    return y / torch.sqrt((y * y).sum(-1, keepdim=True))


class _SphericalHead(DistributionHead):
    """Joint head over unit vectors along the last dim of ``event_shape`` (design 0005)."""

    joint_ndims = 1
    has_entropy = True
    _tail_error = (
        "directions on the sphere have no order, so there is no tail to average. Use "
        "head.mean(p) and head.stddev(p), or head.entropy(p) for the spread"
    )

    def __init__(self, *, event_shape: int | Sequence[int], min_positive: float = 1e-6) -> None:
        shape = (event_shape,) if isinstance(event_shape, int) else tuple(event_shape)
        if not shape or not isinstance(shape[-1], int) or shape[-1] < 2:
            raise ValueError(
                f"{type(self).__name__} models unit vectors along the last dim: event_shape "
                f"must end in E >= 2 coordinates, got {event_shape!r}"
            )
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    @property
    def _dim(self) -> int:
        return self.event_shape[-1]

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` (``"unit_vector"``) and one ``concentration`` per direction.

        ``loc`` has shape ``event_shape`` and ``concentration`` (``"positive_exp"``) has
        shape ``event_shape[:-1]``. Neither has a role: directions are not standardised.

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
        >>> specs = kleros.layers.VonMisesFisher(event_shape=3).param_specs()
        >>> {name: spec.shape for name, spec in specs.items()}
        {'loc': (3,), 'concentration': ()}
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "unit_vector"),
            "concentration": ParamSpec(e[:-1], "positive_exp"),
        }

    def default_quantiles(self) -> tuple[float, ...]:
        """Return ``()``: directions on the sphere have no order, hence no quantiles.

        Asking ``export_onnx`` for quantiles raises ``NotImplementedError``.

        Returns
        -------
        tuple of float
            The empty tuple.

        See Also
        --------
        DistributionHead.default_quantiles : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.PowerSpherical(event_shape=3).default_quantiles()
        ()
        """
        return ()

    @_no_autocast
    def kl_divergence_uniform(self, p: Params) -> Tensor:
        r"""Compute the KL divergence from the uniform distribution on the sphere.

        :math:`\mathrm{KL}(p \,\|\, U) = \log |S^{E-1}| - H(p)`, in closed form, for the
        prior of a hyperspherical variational autoencoder: the uniform distribution on the
        sphere, with :math:`|S^{E-1}| = 2 \pi^{E/2} / \Gamma(E/2)`. Training path.

        Read more in the :ref:`User Guide <heads-directions>`.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape[:-1])
            The divergence per direction, non-negative. Sum over the remaining event dims
            for the divergence of the whole target.

        See Also
        --------
        DistributionHead.kl_divergence : Between two parameter sets of the same head.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.PowerSpherical(event_shape=3)
        >>> loc = torch.tensor([[0.0, 0.0, 1.0]])
        >>> kl = head.kl_divergence_uniform({"loc": loc, "concentration": torch.zeros(1)})
        >>> abs(float(kl)) < 1e-6  # the uniform distribution itself
        True
        >>> p = {"loc": loc, "concentration": torch.tensor([10.0])}
        >>> round(float(head.kl_divergence_uniform(p)), 4)
        1.4888
        """
        p, _ = self._check_params(p)
        return self._kl_uniform(p)

    # ------------------------------------------------------------------ hooks

    def _kl_uniform(self, p: Params) -> Tensor:
        raise NotImplementedError

    def _entropy(self, p: Params) -> Tensor:
        # KL(p || uniform) = log |S^(E-1)| - H(p), with the area in Python.
        return log_sphere_area(self._dim) - self._kl_uniform(p)

    def _moments(self, p: Params) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``R = E[t]``, ``Var(t)`` and ``E[1 - t^2]`` for ``t = loc^T y``."""
        raise NotImplementedError

    def _in_support(self, y: Tensor) -> Tensor:
        norm2 = (y * y).sum(-1, keepdim=True)
        ok = torch.isfinite(norm2) & ((norm2 - 1).abs() <= NORM_TOLERANCE * y.shape[-1])
        return torch.isfinite(y) & ok.expand_as(y)

    def _in_support_observed(self, y: Tensor, observed: Tensor) -> Tensor:
        # A direction is observed whole: a partially observed vector is out of support.
        whole = observed.all(-1, keepdim=True) | ~observed.any(-1, keepdim=True)
        return self._in_support(y) & whole.expand_as(y)

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        lp = self._log_prob(p, y)
        return torch.where(observed.all(-1), lp, torch.full_like(lp, -torch.inf))

    def _no_order(self) -> NotImplementedError:
        return NotImplementedError(
            f"{type(self).__name__} has no cdf or quantiles: directions on the sphere have "
            "no order. Use mean and stddev, or the distribution parameters "
            "(include_params=True when exporting)"
        )

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        raise self._no_order()

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        raise self._no_order()

    def _mean(self, p: Params) -> Tensor:
        r, _, _ = self._moments(p)
        return r[..., None] * p["loc"]

    def _stddev(self, p: Params) -> Tensor:
        # Var(y_i) = Var(t) mu_i^2 + E[1 - t^2] (1 - mu_i^2) / (E - 1): a sum of non-negative
        # terms, with 1 - mu_i^2 as the sum of the other squares.
        _, var_t, perp = self._moments(p)
        mu2 = p["loc"] * p["loc"]
        rest = complement_sums(mu2)
        var = var_t[..., None] * mu2 + perp[..., None] * rest / (self._dim - 1)
        return torch.sqrt(var)

    def _safe_value(self, p: Params) -> Tensor:
        return p["loc"]
