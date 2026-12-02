"""Convolutions with a soft bound on their operator norm."""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.grad import conv1d_input, conv2d_input

from kleros.layers.bayesian.conv import _tuple
from kleros.layers.spectral._base import (
    INIT_ITERATIONS,
    check_coeff,
    check_iterations,
    check_size,
    compute_dtype,
    soft_scale,
)

__all__ = ["SpectralConv1d", "SpectralConv2d"]

_Size = int | tuple[int, ...]


class _SpectralConv(nn.Module):
    """Shared code of the spectral convolutions; ``_dims``, ``_conv``, ``_conv_t`` set it."""

    _dims: int
    _conv: Callable[..., Tensor]
    _conv_t: Callable[..., Tensor]  # the adjoint: torch.nn.grad.conv{1,2}d_input
    weight_u: Tensor
    weight_v: Tensor

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: _Size,
        input_size: _Size,
        coeff: float,
        stride: _Size = 1,
        padding: _Size = 0,
        dilation: _Size = 1,
        groups: int = 1,
        bias: bool = True,
        n_power_iterations: int = 1,
    ) -> None:
        super().__init__()
        name = type(self).__name__
        self.in_channels = check_size(name, "in_channels", in_channels)
        self.out_channels = check_size(name, "out_channels", out_channels)
        self.groups = check_size(name, "groups", groups)
        if in_channels % groups or out_channels % groups:
            raise ValueError(
                f"{name} needs in_channels and out_channels divisible by groups, got "
                f"{in_channels}, {out_channels} and groups={groups}"
            )
        d = self._dims
        self.kernel_size = _tuple("kernel_size", kernel_size, d)
        self.input_size = _tuple("input_size", input_size, d)
        self.stride = _tuple("stride", stride, d)
        self.padding = _tuple("padding", padding, d)
        self.dilation = _tuple("dilation", dilation, d)
        self.coeff = check_coeff(name, coeff)
        self.n_power_iterations = check_iterations(name, n_power_iterations)
        out_size = tuple(
            (n + 2 * p - q * (k - 1) - 1) // s + 1
            for n, p, q, k, s in zip(
                self.input_size,
                self.padding,
                self.dilation,
                self.kernel_size,
                self.stride,
                strict=True,
            )
        )
        if min(self.input_size) < 1 or min(out_size) < 1:
            raise ValueError(
                f"{name} with kernel_size={self.kernel_size}, padding={self.padding} and "
                f"dilation={self.dilation} gives an empty output for input_size="
                f"{self.input_size}; pass the spatial size of the inputs the layer receives"
            )
        self.output_size = out_size
        shape = (out_channels, in_channels // groups, *self.kernel_size)
        self.weight = nn.Parameter(torch.empty(shape))
        self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_channels)) if bias else None
        self.register_buffer("weight_u", torch.empty(1, out_channels, *out_size))
        self.register_buffer("weight_v", torch.empty(1, in_channels, *self.input_size))
        self._fan_in = in_channels // groups * math.prod(self.kernel_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise the weights as the plain convolution does; re-estimate the norm.

        The weight is Kaiming-uniform and the bias uniform in
        ``(-1/sqrt(fan_in), 1/sqrt(fan_in))``. The singular vectors restart from random
        unit tensors and take 15 power-iteration steps. The constructor calls it.

        See Also
        --------
        kleros.layers.SpectralLinear.reset_parameters : The same for the linear layer.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.SpectralConv2d(
        ...     in_channels=1, out_channels=2, kernel_size=3, input_size=8, coeff=1.0
        ... )
        >>> layer.reset_parameters()
        """
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self._fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        with torch.no_grad():
            u, v = torch.randn_like(self.weight_u), torch.randn_like(self.weight_v)
            self.weight_u.copy_(u / torch.linalg.vector_norm(u))
            self.weight_v.copy_(v / torch.linalg.vector_norm(v))
        self._power_iteration(INIT_ITERATIONS)

    def _conv_only(self, x: Tensor, weight: Tensor) -> Tensor:
        return type(self)._conv(
            x, weight, None, self.stride, self.padding, self.dilation, self.groups
        )

    @torch.no_grad()
    def _power_iteration(self, steps: int) -> None:
        dtype = compute_dtype(self.weight)
        w = self.weight.detach().to(dtype)
        u, v = self.weight_u.to(dtype), self.weight_v.to(dtype)
        for _ in range(steps):
            # v <- A^T u / |A^T u|, with A^T the adjoint of the convolution on this input size
            v = type(self)._conv_t(
                v.shape, w, u, self.stride, self.padding, self.dilation, self.groups
            )
            v = v / torch.linalg.vector_norm(v).clamp_min(1e-12)
            u = self._conv_only(v, w)
            u = u / torch.linalg.vector_norm(u).clamp_min(1e-12)
        self.weight_u.copy_(u)
        self.weight_v.copy_(v)

    def _weight(self) -> Tensor:
        dtype = compute_dtype(self.weight)
        with torch.autocast(self.weight.device.type, enabled=False):
            w = self.weight.to(dtype)
            sigma = (self.weight_u.to(dtype) * self._conv_only(self.weight_v.to(dtype), w)).sum()
            return (w / soft_scale(sigma, self.coeff)).to(self.weight.dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the convolution with the normalised weight.

        In training mode, it first refines the singular vectors by
        ``n_power_iterations`` steps.

        Parameters
        ----------
        x : Tensor of shape (N, in_channels, *input_size)
            Input, with one spatial dim for ``SpectralConv1d`` and two for
            ``SpectralConv2d``. The spatial size must be ``input_size``.

        Returns
        -------
        Tensor of shape (N, out_channels, *output_size)
            The convolution of ``x`` with ``weight / max(1, sigma / coeff)``, plus the
            bias.

        Raises
        ------
        ValueError
            If the spatial size of ``x`` is not ``input_size``: the operator norm,
            and so the bound, depends on it.

        See Also
        --------
        kleros.layers.SpectralLinear.forward : The fully connected counterpart.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> layer = kleros.layers.SpectralConv1d(
        ...     in_channels=2, out_channels=4, kernel_size=3, input_size=16, coeff=1.0
        ... )
        >>> layer(torch.randn(5, 2, 16)).shape
        torch.Size([5, 4, 14])
        """
        spatial = tuple(x.shape[-self._dims :])
        if spatial != self.input_size:
            name = type(self).__name__
            raise ValueError(
                f"{name}(input_size={self.input_size}) bounds the operator norm on inputs "
                f"of spatial size {self.input_size}, got an input of shape "
                f"{tuple(x.shape)}; build the layer with input_size={spatial}"
            )
        if self.training:
            self._power_iteration(self.n_power_iterations)
        weight = self._weight()
        return type(self)._conv(
            x, weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )

    def extra_repr(self) -> str:
        """Return the sizes and the bound shown by ``repr``."""
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"input_size={self.input_size}, coeff={self.coeff:g}, stride={self.stride}, "
            f"padding={self.padding}, bias={self.bias is not None}"
        )


class SpectralConv1d(_SpectralConv):
    r"""1-D convolution whose operator norm is at most ``coeff`` on its input size.

    A drop-in replacement for :class:`torch.nn.Conv1d`, as
    :class:`~kleros.layers.SpectralLinear` is for :class:`torch.nn.Linear`. The bound is
    on the convolution as a linear map of the whole input, not on the reshaped kernel,
    which would not bound it: the power iteration applies the convolution and its
    adjoint to tensors of the input's shape [1]_. That shape is fixed when the layer is
    built.

    Read more in the :ref:`User Guide <spectral>`.

    Parameters
    ----------
    in_channels, out_channels : int
        Channels of the input and of the output.
    kernel_size : int or tuple of int
        Size of the kernel.
    input_size : int or tuple of int
        Length of the inputs. The operator norm depends on it, through the padding.
    coeff : float
        Bound :math:`c > 0` on the operator norm.
    stride, padding, dilation : int or tuple of int, default=1, 0, 1
        As in :class:`torch.nn.Conv1d`; ``padding`` takes numbers only.
    groups : int, default=1
        Number of blocked connections from input to output channels.
    bias : bool, default=True
        Whether the layer has a bias.
    n_power_iterations : int, default=1
        Power-iteration steps per training forward pass.

    Attributes
    ----------
    weight : Parameter
        The unnormalised kernel, of shape
        ``(out_channels, in_channels / groups, *kernel_size)``.
    bias : Parameter of shape (out_channels,) or None
        The bias, ``None`` without one.
    weight_u : Tensor of shape (1, out_channels, *output_size)
        Buffer: the estimate of the leading left singular vector.
    weight_v : Tensor of shape (1, in_channels, *input_size)
        Buffer: the estimate of the leading right singular vector.
    output_size : tuple of int
        Spatial size of the outputs.

    Raises
    ------
    ValueError
        If a size is not a positive int, the channels are not divisible by ``groups``, a
        kernel argument has the wrong length, ``input_size`` gives an empty output,
        ``coeff`` is not positive and finite, or ``n_power_iterations`` is not an int
        >= 1.

    See Also
    --------
    SpectralLinear : The fully connected counterpart, with the formulas.
    SpectralConv2d : The 2-D convolution.

    Notes
    -----
    With :math:`A` the convolution as a matrix on inputs of shape
    ``(in_channels, *input_size)``, the iteration and the normalisation are those of
    :class:`~kleros.layers.SpectralLinear` with :math:`W` replaced by :math:`A`:
    :math:`A v` is a convolution of the buffer ``weight_v``, and :math:`A^\top u` its
    adjoint, the gradient of the convolution with respect to its input. The estimate
    :math:`\hat\sigma = u^\top A v` costs one convolution of a single input, also in
    ``eval`` mode, where the stored buffers are used as they are.

    References
    ----------
    .. [1] H. Gouk, E. Frank, B. Pfahringer and M. J. Cree, "Regularisation of neural
       networks by enforcing Lipschitz continuity", Machine Learning 110, 2021.
       :arxiv:`1804.04368`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> layer = kleros.layers.SpectralConv1d(
    ...     in_channels=2, out_channels=4, kernel_size=3, input_size=16, coeff=1.0
    ... )
    >>> layer.eval()(torch.randn(5, 2, 16)).shape
    torch.Size([5, 4, 14])
    """

    _dims = 1
    _conv = staticmethod(F.conv1d)
    _conv_t = staticmethod(conv1d_input)


class SpectralConv2d(_SpectralConv):
    r"""2-D convolution whose operator norm is at most ``coeff`` on its input size.

    A drop-in replacement for :class:`torch.nn.Conv2d`, as
    :class:`~kleros.layers.SpectralLinear` is for :class:`torch.nn.Linear`. The bound is
    on the convolution as a linear map of the whole image, not on the reshaped kernel,
    which would not bound it: the power iteration applies the convolution and its
    adjoint to tensors of the input's shape [1]_, as in DUE [2]_. That shape is fixed
    when the layer is built.

    Read more in the :ref:`User Guide <spectral>`.

    Parameters
    ----------
    in_channels, out_channels : int
        Channels of the input and of the output.
    kernel_size : int or tuple of int
        Size of the kernel.
    input_size : int or tuple of int
        Height and width of the inputs. The operator norm depends on them, through the
        padding and the stride.
    coeff : float
        Bound :math:`c > 0` on the operator norm.
    stride, padding, dilation : int or tuple of int, default=1, 0, 1
        As in :class:`torch.nn.Conv2d`; ``padding`` takes numbers only.
    groups : int, default=1
        Number of blocked connections from input to output channels.
    bias : bool, default=True
        Whether the layer has a bias.
    n_power_iterations : int, default=1
        Power-iteration steps per training forward pass.

    Attributes
    ----------
    weight : Parameter
        The unnormalised kernel, of shape
        ``(out_channels, in_channels / groups, *kernel_size)``.
    bias : Parameter of shape (out_channels,) or None
        The bias, ``None`` without one.
    weight_u : Tensor of shape (1, out_channels, *output_size)
        Buffer: the estimate of the leading left singular vector.
    weight_v : Tensor of shape (1, in_channels, *input_size)
        Buffer: the estimate of the leading right singular vector.
    output_size : tuple of int
        Height and width of the outputs.

    Raises
    ------
    ValueError
        If a size is not a positive int, the channels are not divisible by ``groups``, a
        kernel argument has the wrong length, ``input_size`` gives an empty output,
        ``coeff`` is not positive and finite, or ``n_power_iterations`` is not an int
        >= 1.

    See Also
    --------
    SpectralLinear : The fully connected counterpart, with the formulas.
    SpectralBatchNorm2d : Batch normalisation with the same kind of bound.

    Notes
    -----
    As :class:`~kleros.layers.SpectralConv1d`, in two dimensions. With a stride, the
    adjoint takes the output padding that gives back ``input_size`` exactly.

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
    >>> layer = kleros.layers.SpectralConv2d(
    ...     in_channels=3, out_channels=8, kernel_size=3, padding=1,
    ...     input_size=(16, 16), coeff=3.0,
    ... )
    >>> layer(torch.randn(2, 3, 16, 16)).shape
    torch.Size([2, 8, 16, 16])
    """

    _dims = 2
    _conv = staticmethod(F.conv2d)
    _conv_t = staticmethod(conv2d_input)
