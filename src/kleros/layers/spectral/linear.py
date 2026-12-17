"""Linear layer with a soft bound on its spectral norm."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros.layers.spectral._base import (
    INIT_ITERATIONS,
    check_coeff,
    check_iterations,
    check_size,
    compute_dtype,
    soft_scale,
)

__all__ = ["SpectralLinear"]


class SpectralLinear(nn.Module):
    r"""Linear layer with a soft bound ``coeff`` on its Lipschitz constant.

    A drop-in replacement for :class:`torch.nn.Linear` that divides its weight by
    :math:`\max(1, \sigma / c)`, where :math:`\sigma` is the spectral norm (largest
    singular value) of the weight and :math:`c` is ``coeff``. The layer then never
    stretches distances between inputs by more than :math:`c`. With :math:`c < 1`, a
    residual block ``x + f(x)`` whose branch ``f`` is built from such layers and
    1-Lipschitz activations keeps at least a fraction :math:`1 - c` of every distance
    between inputs, so that different inputs keep different features. The layer alone
    can shrink distances further. Distance-aware uncertainty, such as a
    Gaussian-process last layer, relies on that.

    Read more in the :ref:`User Guide <spectral>`.

    Parameters
    ----------
    in_features, out_features : int
        Sizes of each input and output sample, as in :class:`torch.nn.Linear`.
    coeff : float
        Bound :math:`c > 0` on the spectral norm of the weight in use. Below 1 inside
        residual blocks (for example 0.95); larger values (for example 3) trade the
        guarantee for accuracy.
    bias : bool, default=True
        Whether the layer has a bias. The bias does not change the Lipschitz constant.
    n_power_iterations : int, default=1
        Power-iteration steps per training forward pass. One is enough, because the
        estimate carries over from step to step.

    Attributes
    ----------
    weight : Parameter of shape (out_features, in_features)
        The unnormalised weight; the layer applies ``weight / max(1, sigma / coeff)``.
    bias : Parameter of shape (out_features,) or None
        The bias, ``None`` without one.
    weight_u : Tensor of shape (out_features,)
        Buffer: the estimate of the leading left singular vector.
    weight_v : Tensor of shape (in_features,)
        Buffer: the estimate of the leading right singular vector.

    Raises
    ------
    ValueError
        If a size is not a positive int, ``coeff`` is not positive and finite, or
        ``n_power_iterations`` is not an int >= 1.

    See Also
    --------
    SpectralConv2d : The convolutional counterpart, bounded on its whole input.
    SpectralBatchNorm1d : Batch normalisation with the same kind of bound.

    Notes
    -----
    The spectral norm is estimated by power iteration [1]_ on the buffers
    :math:`u, v`:

    .. math::

        v \leftarrow \frac{W^\top u}{\lVert W^\top u \rVert}, \qquad
        u \leftarrow \frac{W v}{\lVert W v \rVert}, \qquad
        \hat\sigma = u^\top W v, \qquad
        \tilde W = \frac{W}{\max(1, \hat\sigma / c)}.

    The iteration runs in training mode only, without gradient, and in at least
    float32; the gradient flows through :math:`\hat\sigma`. In ``eval`` mode the stored
    :math:`u, v` are used as they are, so the layer is deterministic and exports with
    ``matmul``, ``clamp`` and a division. Unlike :func:`torch.nn.utils.spectral_norm`,
    which always divides by :math:`\hat\sigma`, the division is soft [2]_: weights whose
    norm is already below :math:`c` are left unchanged, as in DUE [3]_. Power iteration
    approaches :math:`\sigma` from below, :math:`\hat\sigma \le \sigma`, so the bound is
    approximate: it holds once the estimate has converged, and with one step per training
    step the estimate lags the changing weights, which can leave the norm a few percent
    above :math:`c`. The layer runs 15 steps when it is built.

    References
    ----------
    .. [1] T. Miyato, T. Kataoka, M. Koyama and Y. Yoshida, "Spectral normalization for
       generative adversarial networks", ICLR 2018. :arxiv:`1802.05957`
    .. [2] H. Gouk, E. Frank, B. Pfahringer and M. J. Cree, "Regularisation of neural
       networks by enforcing Lipschitz continuity", Machine Learning 110, 2021.
       :arxiv:`1804.04368`
    .. [3] J. van Amersfoort, L. Smith, A. Jesson, O. Key and Y. Gal, "On feature
       collapse and deep kernel learning for single forward pass uncertainty", 2021.
       :arxiv:`2102.11409`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
    <torch._C.Generator object at ...>
    >>> layer = kleros.layers.SpectralLinear(in_features=8, out_features=8, coeff=0.5)
    >>> layer(torch.randn(4, 8)).shape
    torch.Size([4, 8])
    >>> weight = layer.weight.detach()  # unnormalised
    >>> round(float(torch.linalg.matrix_norm(weight, 2)), 2)
    1.08
    >>> with torch.no_grad():  # the map the layer applies, read from its outputs
    ...     applied = (layer.eval()(torch.eye(8)) - layer.bias).T
    >>> round(float(torch.linalg.matrix_norm(applied, 2)), 2)
    0.5
    """

    weight_u: Tensor
    weight_v: Tensor

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        coeff: float,
        bias: bool = True,
        n_power_iterations: int = 1,
    ) -> None:
        super().__init__()
        name = "SpectralLinear"
        self.in_features = check_size(name, "in_features", in_features)
        self.out_features = check_size(name, "out_features", out_features)
        self.coeff = check_coeff(name, coeff)
        self.n_power_iterations = check_iterations(name, n_power_iterations)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_features)) if bias else None
        self.register_buffer("weight_u", torch.empty(out_features))
        self.register_buffer("weight_v", torch.empty(in_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise the weights as :class:`torch.nn.Linear` does; re-estimate the norm.

        The weight is Kaiming-uniform and the bias uniform in
        ``(-1/sqrt(in_features), 1/sqrt(in_features))``. The singular vectors restart
        from random unit vectors and take 15 power-iteration steps. The constructor
        calls it.

        See Also
        --------
        torch.nn.Linear.reset_parameters : The initialisation of the weights.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.SpectralLinear(
        ...     in_features=2, out_features=1, coeff=1.0
        ... )
        >>> layer.reset_parameters()
        """
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)
        with torch.no_grad():
            self.weight_u.copy_(F.normalize(torch.randn_like(self.weight_u), dim=0))
            self.weight_v.copy_(F.normalize(torch.randn_like(self.weight_v), dim=0))
        self._power_iteration(INIT_ITERATIONS)

    @torch.no_grad()
    def _power_iteration(self, steps: int) -> None:
        dtype = compute_dtype(self.weight)
        w = self.weight.detach().to(dtype)
        u, v = self.weight_u.to(dtype), self.weight_v.to(dtype)
        for _ in range(steps):
            v = F.normalize(w.t() @ u, dim=0)
            u = F.normalize(w @ v, dim=0)
        self.weight_u.copy_(u)
        self.weight_v.copy_(v)

    def _weight(self) -> Tensor:
        dtype = compute_dtype(self.weight)
        with torch.autocast(self.weight.device.type, enabled=False):
            w = self.weight.to(dtype)
            sigma = self.weight_u.to(dtype) @ (w @ self.weight_v.to(dtype))
            return (w / soft_scale(sigma, self.coeff)).to(self.weight.dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer with the normalised weight.

        In training mode, it first refines the singular vectors by
        ``n_power_iterations`` steps.

        Parameters
        ----------
        x : Tensor of shape (*, in_features)
            Input.

        Returns
        -------
        Tensor of shape (*, out_features)
            ``x @ (weight / max(1, sigma / coeff)).T + bias``.

        See Also
        --------
        torch.nn.Linear.forward : The same map with the unnormalised weight.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> layer = kleros.layers.SpectralLinear(
        ...     in_features=3, out_features=2, coeff=1.0
        ... )
        >>> layer(torch.randn(4, 3)).shape
        torch.Size([4, 2])
        """
        if self.training:
            self._power_iteration(self.n_power_iterations)
        return F.linear(x, self._weight(), self.bias)

    def extra_repr(self) -> str:
        """Return the sizes and the bound shown by ``repr``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"coeff={self.coeff:g}, bias={self.bias is not None}"
        )
