"""BayesianModule: the base class of layers with a posterior over their weights."""

import math
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros import _math

__all__ = ["BayesianModule"]


class BayesianModule(nn.Module):
    r"""Base class of modules with a variational posterior over their own weights.

    A Bayesian module keeps a mean-field Gaussian posterior :math:`q(w) = \mathcal{N}(\mu,
    \sigma^2)` over each of its weights, next to a fixed Gaussian prior
    :math:`\mathcal{N}(0, \sigma_p^2)`. It samples when ``module.training`` is ``True`` or
    inside :func:`kleros.infer.mc_sample`; otherwise it uses the posterior mean, so that it
    is deterministic and exports like the plain layer it replaces. :meth:`kl` returns the
    closed-form KL divergence from the posterior to the prior, which
    :class:`kleros.losses.ELBOLoss` adds to the negative log likelihood.

    Read more in the :ref:`User Guide <bayesian>`.

    Attributes
    ----------
    sampling : bool
        Whether the next forward pass samples: ``training``, or inside
        :func:`kleros.infer.mc_sample`.

    See Also
    --------
    kleros.layers.BayesianLinear : The Bayesian counterpart of :class:`torch.nn.Linear`.
    kleros.infer.kl_divergence : The sum of :meth:`kl` over a model.

    Notes
    -----
    Subclasses store each weight as a mean ``*_loc`` and an unconstrained ``*_rho``, with
    :math:`\sigma = \operatorname{softplus}(\rho) + \sigma_\text{min}`, and implement
    :meth:`kl` and ``forward``. The only state besides the parameters is the Monte Carlo
    flag that :func:`kleros.infer.mc_sample` sets (SPEC §4).

    Examples
    --------
    >>> import torch.nn as nn
    >>> import kleros
    >>> model = nn.Sequential(kleros.layers.BayesianLinear(in_features=3, out_features=1))
    >>> [type(m).__name__ for m in model.modules() if isinstance(m, kleros.layers.BayesianModule)]
    ['BayesianLinear']
    """

    # Whether the module samples its weights in training and inside mc_sample. Last-layer
    # heads integrate over their posterior instead (design 0002, D6).
    _samples_weights: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self._mc_sample = False

    @property
    def sampling(self) -> bool:
        """Whether the next forward pass samples instead of using the posterior mean.

        ``True`` in training mode, and inside :func:`kleros.infer.mc_sample` in any mode;
        ``False`` otherwise, when the module is deterministic.

        See Also
        --------
        kleros.infer.mc_sample : Sample in ``eval`` mode too.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.BayesianLinear(in_features=2, out_features=1)
        >>> layer.sampling, layer.eval().sampling
        (True, False)
        """
        return self.training or self._mc_sample

    def kl(self) -> Tensor:
        """Return the KL divergence from the posterior to the prior, a scalar tensor.

        Recomputed on every call, never cached, so that its gradient reaches the
        posterior parameters of the current step.

        Returns
        -------
        Tensor
            A scalar, at least float32.

        See Also
        --------
        kleros.infer.kl_divergence : The sum over a model.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.BayesianLinear(in_features=2, out_features=1)
        >>> bool(layer.kl() >= 0)
        True
        """
        raise NotImplementedError


def check_scales(name: str, prior_scale: float | None, init_scale: float, fan_in: int) -> float:
    """Return the prior scale (``1 / sqrt(fan_in)`` for ``None``), or raise ``ValueError``."""
    if prior_scale is None:
        prior_scale = 1 / math.sqrt(fan_in)
    if not (
        isinstance(prior_scale, int | float) and math.isfinite(prior_scale) and prior_scale > 0
    ):
        raise ValueError(f"{name} needs a finite prior_scale > 0 or None, got {prior_scale!r}")
    if not (isinstance(init_scale, int | float) and 0 < init_scale <= 1):
        raise ValueError(
            f"{name} needs 0 < init_scale <= 1 (the initial posterior scale as a fraction of "
            f"prior_scale), got {init_scale!r}"
        )
    return float(prior_scale)


# The floor of a posterior scale, relative to the prior scale, as min_positive for heads.
MIN_SCALE = 1e-6


def scale_of(rho: Tensor, prior_scale: float) -> Tensor:
    """Return the posterior scale ``softplus(rho) + MIN_SCALE * prior_scale``."""
    return F.softplus(rho) + MIN_SCALE * prior_scale


def rho_for(scale: float, prior_scale: float) -> float:
    """Return the ``rho`` whose posterior scale is ``scale`` (the inverse of :func:`scale_of`)."""
    s = scale - MIN_SCALE * prior_scale
    return s + math.log(-math.expm1(-s))  # log(exp(s) - 1), stable for small s


def gaussian_kl(loc: Tensor, scale: Tensor, prior_scale: float) -> Tensor:
    """Return ``sum KL(N(loc, scale^2) || N(0, prior_scale^2))``, centred.

    ``(phi(scale^2 / prior_scale^2) + (loc / prior_scale)^2) / 2`` with ``phi(r) = r - 1 - log r``:
    a sum of non-negative terms, exact when the posterior equals the prior (SPEC §8).
    """
    dtype = torch.promote_types(loc.dtype, torch.float32)
    loc, scale = loc.to(dtype), scale.to(dtype)
    var = scale * scale
    prior_var = torch.full_like(var, prior_scale * prior_scale)
    z = loc / prior_scale
    return 0.5 * (_math.phi_ratio(var, prior_var) + z * z).sum()


def sample_preactivation(mean: Tensor, var: Tensor) -> Tensor:
    """Return ``mean + sqrt(var) * eps`` for the local reparameterisation trick.

    ``var`` is at least float32 and gets the smallest normal float added, so that its square
    root keeps a finite gradient where an input is exactly 0 (a ReLU output, say).
    """
    std = torch.sqrt(var + torch.finfo(var.dtype).tiny)
    eps = torch.randn_like(std)
    return mean + (std * eps).to(mean.dtype)
