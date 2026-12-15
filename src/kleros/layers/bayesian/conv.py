"""Bayesian convolutions with the local reparameterisation trick."""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros.layers.bayesian._base import (
    BayesianModule,
    check_scales,
    gaussian_kl,
    rho_for,
    sample_preactivation,
    scale_of,
)

__all__ = ["BayesianConv1d", "BayesianConv2d"]

_Size = int | tuple[int, ...]


def _tuple(name: str, value: _Size, dims: int) -> tuple[int, ...]:
    out = (value,) * dims if isinstance(value, int) else tuple(value)
    if len(out) != dims or not all(isinstance(v, int) and not isinstance(v, bool) for v in out):
        raise ValueError(f"{name} must be an int or a tuple of {dims} ints, got {value!r}")
    return out


class _BayesianConv(BayesianModule):
    """Shared code of the Bayesian convolutions; ``_dims`` and ``_conv`` set the kind."""

    _dims: int
    _conv: Callable[..., Tensor]

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: _Size,
        stride: _Size = 1,
        padding: _Size = 0,
        dilation: _Size = 1,
        groups: int = 1,
        bias: bool = True,
        prior_scale: float | None = None,
        init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        name = type(self).__name__
        for label, size in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("groups", groups),
        ):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(f"{name} needs an int {label} >= 1, got {size!r}")
        if in_channels % groups or out_channels % groups:
            raise ValueError(
                f"{name} needs in_channels and out_channels divisible by groups, got "
                f"{in_channels}, {out_channels} and groups={groups}"
            )
        d = self._dims
        self.in_channels, self.out_channels, self.groups = in_channels, out_channels, groups
        self.kernel_size = _tuple("kernel_size", kernel_size, d)
        self.stride = _tuple("stride", stride, d)
        self.padding = _tuple("padding", padding, d)
        self.dilation = _tuple("dilation", dilation, d)
        fan_in = in_channels // groups * math.prod(self.kernel_size)
        self.prior_scale = check_scales(name, prior_scale, init_scale, fan_in)
        self.init_scale = float(init_scale)
        shape = (out_channels, in_channels // groups, *self.kernel_size)
        self.weight_loc = nn.Parameter(torch.empty(shape))
        self.weight_rho = nn.Parameter(torch.empty(shape))
        self.bias_loc: nn.Parameter | None = None
        self.bias_rho: nn.Parameter | None = None
        if bias:
            self.bias_loc = nn.Parameter(torch.empty(out_channels))
            self.bias_rho = nn.Parameter(torch.empty(out_channels))
        self._fan_in = fan_in
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise the means as the plain convolution does, the scales to ``init_scale``.

        The weight means are Kaiming-uniform and the bias means uniform in
        ``(-1/sqrt(fan_in), 1/sqrt(fan_in))``; every posterior standard deviation becomes
        ``init_scale * prior_scale``. The constructor calls it.

        See Also
        --------
        kleros.layers.BayesianLinear.reset_parameters : The same for the linear layer.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.BayesianConv2d(in_channels=1, out_channels=2, kernel_size=3)
        >>> layer.reset_parameters()
        """
        nn.init.kaiming_uniform_(self.weight_loc, a=math.sqrt(5))
        rho = rho_for(self.init_scale * self.prior_scale, self.prior_scale)
        with torch.no_grad():
            self.weight_rho.fill_(rho)
            if self.bias_loc is not None and self.bias_rho is not None:
                bound = 1 / math.sqrt(self._fan_in)
                self.bias_loc.uniform_(-bound, bound)
                self.bias_rho.fill_(rho)

    def _apply_conv(self, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
        return type(self)._conv(
            x, weight, bias, self.stride, self.padding, self.dilation, self.groups
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the convolution: sampled pre-activations, or the posterior mean.

        When :attr:`sampling`, each output is drawn from its Gaussian, with the mean and
        variance of the class docstring; otherwise the posterior mean is applied, as the
        plain convolution would.

        Parameters
        ----------
        x : Tensor of shape (N, in_channels, *spatial)
            Input, with one spatial dim for ``BayesianConv1d`` and two for
            ``BayesianConv2d``.

        Returns
        -------
        Tensor of shape (N, out_channels, *spatial_out)
            A draw of the pre-activations when :attr:`sampling`, otherwise the convolution
            with ``weight_loc`` and ``bias_loc``.

        See Also
        --------
        kleros.infer.mc_predict : Several sampled passes, stacked.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> layer = kleros.layers.BayesianConv1d(in_channels=2, out_channels=3, kernel_size=3)
        >>> layer(torch.randn(4, 2, 10)).shape
        torch.Size([4, 3, 8])
        """
        mean = self._apply_conv(x, self.weight_loc, self.bias_loc)
        if not self.sampling:
            return mean
        dtype = torch.promote_types(x.dtype, torch.float32)
        with torch.autocast(x.device.type, enabled=False):
            w_var = scale_of(self.weight_rho, self.prior_scale).to(dtype) ** 2
            b_var = None
            if self.bias_rho is not None:
                b_var = scale_of(self.bias_rho, self.prior_scale).to(dtype) ** 2
            xd = x.to(dtype)
            var = self._apply_conv(xd * xd, w_var, b_var)
        return sample_preactivation(mean, var)

    def kl(self) -> Tensor:
        """Return the KL divergence from the posterior to the prior, a scalar tensor.

        The centred closed form of :class:`~kleros.layers.BayesianLinear`, summed over the
        kernel and the bias, recomputed on every call, never cached.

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
        >>> layer = kleros.layers.BayesianConv2d(in_channels=1, out_channels=2, kernel_size=3)
        >>> layer.kl().shape
        torch.Size([])
        """
        total = gaussian_kl(
            self.weight_loc, scale_of(self.weight_rho, self.prior_scale), self.prior_scale
        )
        if self.bias_loc is not None and self.bias_rho is not None:
            total = total + gaussian_kl(
                self.bias_loc, scale_of(self.bias_rho, self.prior_scale), self.prior_scale
            )
        return total

    def extra_repr(self) -> str:
        """Return the sizes and prior shown by ``repr``."""
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, "
            f"bias={self.bias_loc is not None}, prior_scale={self.prior_scale:.4g}"
        )


class BayesianConv1d(_BayesianConv):
    r"""1-D convolution with a mean-field Gaussian posterior over its weights.

    The Bayesian counterpart of :class:`torch.nn.Conv1d`, as
    :class:`~kleros.layers.BayesianLinear` is of :class:`torch.nn.Linear`. In training it
    samples each output with the local reparameterisation trick: its mean is the
    convolution of ``x`` with the weight means, its variance the convolution of ``x**2``
    with the weight variances, at about twice the cost of the plain convolution. In
    ``eval`` mode it applies the posterior mean.

    Read more in the :ref:`User Guide <bayesian>`.

    Parameters
    ----------
    in_channels, out_channels : int
        Channels of the input and of the output.
    kernel_size : int or tuple of int
        Size of the kernel.
    stride, padding, dilation : int or tuple of int, default=1, 0, 1
        As in :class:`torch.nn.Conv1d`; ``padding`` takes numbers only.
    groups : int, default=1
        Number of blocked connections from input to output channels.
    bias : bool, default=True
        Whether the layer has a Bayesian bias.
    prior_scale : float, default=None
        Standard deviation of the zero-mean Gaussian prior of every weight and bias.
        ``None`` means ``1 / sqrt(fan_in)`` with ``fan_in = in_channels / groups *
        prod(kernel_size)``.
    init_scale : float, default=0.1
        Initial posterior standard deviation, as a fraction of ``prior_scale``.

    Attributes
    ----------
    weight_loc, weight_rho : Parameter
        Posterior mean of the weights and its unconstrained scale, of shape
        ``(out_channels, in_channels / groups, *kernel_size)``.
    bias_loc, bias_rho : Parameter of shape (out_channels,) or None
        The same for the bias, ``None`` without one.
    prior_scale : float
        The prior standard deviation in use.

    Raises
    ------
    ValueError
        If a size is not a positive int, the channels are not divisible by ``groups``, a
        kernel argument has the wrong length, ``prior_scale`` is not positive and finite,
        or ``init_scale`` is not in ``(0, 1]``.

    See Also
    --------
    BayesianLinear : The fully connected counterpart, with the formulas.

    Notes
    -----
    The posterior, the prior, the scale floor and the centred KL divergence are those of
    :class:`~kleros.layers.BayesianLinear`. Neighbouring outputs of one sample share
    weights, which would correlate them, but the local reparameterisation draws them
    independently. Each output keeps its exact marginal distribution, their joint
    distribution does not, so the loss is not an unbiased estimate of the ELBO of the
    weight posterior, as sampled weights would give; it trades that bias for gradients
    of lower variance. Outputs of different samples are independent either way.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> layer = kleros.layers.BayesianConv1d(in_channels=2, out_channels=4, kernel_size=3)
    >>> layer.eval()(torch.randn(5, 2, 16)).shape
    torch.Size([5, 4, 14])
    """

    _dims = 1
    _conv = staticmethod(F.conv1d)


class BayesianConv2d(_BayesianConv):
    r"""2-D convolution with a mean-field Gaussian posterior over its weights.

    The Bayesian counterpart of :class:`torch.nn.Conv2d`, as
    :class:`~kleros.layers.BayesianLinear` is of :class:`torch.nn.Linear`. In training it
    samples each output with the local reparameterisation trick: its mean is the
    convolution of ``x`` with the weight means, its variance the convolution of ``x**2``
    with the weight variances, at about twice the cost of the plain convolution. In
    ``eval`` mode it applies the posterior mean.

    Read more in the :ref:`User Guide <bayesian>`.

    Parameters
    ----------
    in_channels, out_channels : int
        Channels of the input and of the output.
    kernel_size : int or tuple of int
        Size of the kernel.
    stride, padding, dilation : int or tuple of int, default=1, 0, 1
        As in :class:`torch.nn.Conv2d`; ``padding`` takes numbers only.
    groups : int, default=1
        Number of blocked connections from input to output channels.
    bias : bool, default=True
        Whether the layer has a Bayesian bias.
    prior_scale : float, default=None
        Standard deviation of the zero-mean Gaussian prior of every weight and bias.
        ``None`` means ``1 / sqrt(fan_in)`` with ``fan_in = in_channels / groups *
        prod(kernel_size)``.
    init_scale : float, default=0.1
        Initial posterior standard deviation, as a fraction of ``prior_scale``.

    Attributes
    ----------
    weight_loc, weight_rho : Parameter
        Posterior mean of the weights and its unconstrained scale, of shape
        ``(out_channels, in_channels / groups, *kernel_size)``.
    bias_loc, bias_rho : Parameter of shape (out_channels,) or None
        The same for the bias, ``None`` without one.
    prior_scale : float
        The prior standard deviation in use.

    Raises
    ------
    ValueError
        If a size is not a positive int, the channels are not divisible by ``groups``, a
        kernel argument has the wrong length, ``prior_scale`` is not positive and finite,
        or ``init_scale`` is not in ``(0, 1]``.

    See Also
    --------
    BayesianLinear : The fully connected counterpart, with the formulas.

    Notes
    -----
    The posterior, the prior, the scale floor and the centred KL divergence are those of
    :class:`~kleros.layers.BayesianLinear`. Neighbouring outputs of one sample share
    weights, which would correlate them, but the local reparameterisation draws them
    independently. Each output keeps its exact marginal distribution, their joint
    distribution does not, so the loss is not an unbiased estimate of the ELBO of the
    weight posterior, as sampled weights would give; it trades that bias for gradients
    of lower variance. Outputs of different samples are independent either way.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> layer = kleros.layers.BayesianConv2d(in_channels=2, out_channels=4, kernel_size=3)
    >>> layer.eval()(torch.randn(5, 2, 8, 8)).shape
    torch.Size([5, 4, 6, 6])
    """

    _dims = 2
    _conv = staticmethod(F.conv2d)
