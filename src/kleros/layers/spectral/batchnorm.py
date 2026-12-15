"""Batch normalisation with a soft bound on its Lipschitz constant."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros.layers.spectral._base import check_coeff, check_size, soft_scale

__all__ = ["SpectralBatchNorm1d", "SpectralBatchNorm2d"]


class _SpectralBatchNorm(nn.Module):
    """Shared code of the spectral batch normalisations; ``_ndims`` sets the ranks."""

    _ndims: tuple[int, ...]
    running_mean: Tensor
    running_var: Tensor
    num_batches_tracked: Tensor

    def __init__(
        self,
        *,
        num_features: int,
        coeff: float,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
    ) -> None:
        super().__init__()
        name = type(self).__name__
        self.num_features = check_size(name, "num_features", num_features)
        self.coeff = check_coeff(name, coeff)
        for label, value, upper in (("eps", eps, math.inf), ("momentum", momentum, 1.0)):
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not 0 < value <= upper
                or not math.isfinite(value)
            ):
                interval = "(0, 1]" if upper == 1.0 else "> 0 and finite"
                raise ValueError(f"{name} needs {label} {interval}, got {value!r}")
        self.eps, self.momentum, self.affine = float(eps), float(momentum), affine
        self.weight: nn.Parameter | None = None
        self.bias: nn.Parameter | None = None
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def reset_parameters(self) -> None:
        """Reset the running statistics, and the affine weights to 1 and 0.

        The running mean starts at 0, the running variance at 1 and the batch count at
        0, as in the plain layer.

        See Also
        --------
        torch.nn.BatchNorm1d.reset_parameters : The same for the plain layer.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.SpectralBatchNorm1d(num_features=4, coeff=1.0)
        >>> layer.reset_parameters()
        """
        self.running_mean.zero_()
        self.running_var.fill_(1.0)
        self.num_batches_tracked.zero_()
        if self.weight is not None and self.bias is not None:
            nn.init.ones_(self.weight)
            nn.init.zeros_(self.bias)

    def _scale(self) -> Tensor:
        weight = self.weight if self.weight is not None else torch.ones_like(self.running_var)
        dtype = torch.promote_types(weight.dtype, torch.float32)
        slope = weight.to(dtype).abs() * torch.rsqrt(self.running_var.to(dtype) + self.eps)
        return (weight.to(dtype) / soft_scale(slope.max(), self.coeff)).to(weight.dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Normalise ``x`` with a scale whose largest slope is at most ``coeff``.

        In training mode the batch statistics normalise ``x`` and update the running
        ones; in ``eval`` mode the running statistics are used.

        Parameters
        ----------
        x : Tensor of shape (N, num_features, *spatial)
            Input: ``(N, C)`` or ``(N, C, L)`` for ``SpectralBatchNorm1d``,
            ``(N, C, H, W)`` for ``SpectralBatchNorm2d``.

        Returns
        -------
        Tensor
            The normalised input, of the shape of ``x``.

        Raises
        ------
        ValueError
            If ``x`` has the wrong number of dims.

        See Also
        --------
        torch.nn.functional.batch_norm : The normalisation it applies, with the bounded
            scale.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> layer = kleros.layers.SpectralBatchNorm1d(num_features=3, coeff=1.0)
        >>> layer(torch.randn(8, 3)).shape
        torch.Size([8, 3])
        """
        if x.dim() not in self._ndims:
            name = type(self).__name__
            raise ValueError(
                f"{name} expects an input with {' or '.join(map(str, self._ndims))} dims "
                f"(N, num_features, ...), got shape {tuple(x.shape)}"
            )
        if self.training:
            self.num_batches_tracked.add_(1)
        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self._scale(),
            self.bias,
            self.training,
            self.momentum,
            self.eps,
        )

    def extra_repr(self) -> str:
        """Return the size and the bound shown by ``repr``."""
        return (
            f"{self.num_features}, coeff={self.coeff:g}, eps={self.eps:g}, "
            f"momentum={self.momentum:g}, affine={self.affine}"
        )


class SpectralBatchNorm1d(_SpectralBatchNorm):
    r"""Batch normalisation of vectors whose ``eval``-mode slope is at most ``coeff``.

    A drop-in replacement for :class:`torch.nn.BatchNorm1d` with running statistics. In
    ``eval`` mode batch normalisation is the per-channel affine map
    :math:`y_j = \gamma_j (x_j - \mu_j) / \sqrt{v_j + \epsilon} + \beta_j`, whose
    Lipschitz constant is the largest slope :math:`\max_j |\gamma_j| / \sqrt{v_j +
    \epsilon}`; it can be large when a channel has a small variance. The layer divides
    :math:`\gamma` by :math:`\max(1, \text{slope} / c)` [1]_, as in DUE [2]_, so that
    spectral networks with batch normalisation keep their bound.

    Read more in the :ref:`User Guide <spectral>`.

    Parameters
    ----------
    num_features : int
        Number of channels :math:`C`.
    coeff : float
        Bound :math:`c > 0` on the largest slope :math:`|\gamma_j| /
        \sqrt{\text{running\_var}_j + \epsilon}`.
    eps : float, default=1e-5
        Added to the variance, as in the plain layer.
    momentum : float, default=0.1
        Weight of the current batch in the running statistics, in ``(0, 1]``. The
        cumulative average of the plain layer (``momentum=None``) is not supported.
    affine : bool, default=True
        Whether the layer has the learned scale :math:`\gamma` and shift :math:`\beta`.

    Attributes
    ----------
    weight, bias : Parameter of shape (num_features,) or None
        :math:`\gamma` and :math:`\beta`, ``None`` without ``affine``.
    running_mean, running_var : Tensor of shape (num_features,)
        Buffers: the running statistics.

    Raises
    ------
    ValueError
        If ``num_features`` is not a positive int, ``coeff`` or ``eps`` is not positive
        and finite, or ``momentum`` is not in ``(0, 1]``.

    See Also
    --------
    SpectralBatchNorm2d : The same for images.
    SpectralLinear : The linear layer with the same kind of bound.

    Notes
    -----
    The slope is computed from the running variance in at least float32. In training
    mode the batch variance normalises the input, so the bound holds for the running
    statistics, that is for the ``eval``-mode map that is served, and only approximately
    during training. Every operation is ONNX-safe.

    References
    ----------
    .. [1] H. Gouk, E. Frank, B. Pfahringer and M. J. Cree, "Regularisation of neural
       networks by enforcing Lipschitz continuity", Machine Learning 110, 2021.
       :arxiv:`1804.04368`
    .. [2] J. van Amersfoort, L. Smith, A. Jesson, O. Key and Y. Gal, "On feature
       collapse and deep kernel learning for single forward pass uncertainty", 2021.
       :arxiv:`2102.11409`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> layer = kleros.layers.SpectralBatchNorm1d(num_features=4, coeff=1.0)
    >>> with torch.no_grad():
    ...     _ = layer.running_var.fill_(0.01)  # slope 10 without the bound
    ...     out = layer.eval()(torch.eye(4))
    >>> round(float(out.abs().max()), 2)
    1.0
    """

    _ndims = (2, 3)


class SpectralBatchNorm2d(_SpectralBatchNorm):
    r"""Batch normalisation of images whose ``eval``-mode slope is at most ``coeff``.

    A drop-in replacement for :class:`torch.nn.BatchNorm2d` with running statistics, as
    :class:`~kleros.layers.SpectralBatchNorm1d` is for :class:`torch.nn.BatchNorm1d`:
    :math:`\gamma` is divided by :math:`\max(1, \text{slope} / c)`, with the slope
    :math:`\max_j |\gamma_j| / \sqrt{v_j + \epsilon}` of the ``eval``-mode map.

    Read more in the :ref:`User Guide <spectral>`.

    Parameters
    ----------
    num_features : int
        Number of channels :math:`C`.
    coeff : float
        Bound :math:`c > 0` on the largest slope :math:`|\gamma_j| /
        \sqrt{\text{running\_var}_j + \epsilon}`.
    eps : float, default=1e-5
        Added to the variance, as in the plain layer.
    momentum : float, default=0.1
        Weight of the current batch in the running statistics, in ``(0, 1]``. The
        cumulative average of the plain layer (``momentum=None``) is not supported.
    affine : bool, default=True
        Whether the layer has the learned scale :math:`\gamma` and shift :math:`\beta`.

    Attributes
    ----------
    weight, bias : Parameter of shape (num_features,) or None
        :math:`\gamma` and :math:`\beta`, ``None`` without ``affine``.
    running_mean, running_var : Tensor of shape (num_features,)
        Buffers: the running statistics.

    Raises
    ------
    ValueError
        If ``num_features`` is not a positive int, ``coeff`` or ``eps`` is not positive
        and finite, or ``momentum`` is not in ``(0, 1]``.

    See Also
    --------
    SpectralBatchNorm1d : The same for vectors and sequences, with the formulas.
    SpectralConv2d : The convolution with the same kind of bound.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> layer = kleros.layers.SpectralBatchNorm2d(num_features=3, coeff=3.0)
    >>> layer(torch.randn(2, 3, 8, 8)).shape
    torch.Size([2, 3, 8, 8])
    """

    _ndims = (4,)
