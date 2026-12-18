"""Almost-orthogonal layers: a closed-form rescaling that bounds the Lipschitz constant.

The ``"repeated"`` start follows ``RepeatedOrthogonalInitializer`` of the code
of Prach and Lampert (https://github.com/berndprach/AOL; Copyright 2022 Institute of
Science and Technology Austria (ISTA), MIT License; see the ``LICENSE`` file of
torch-kleros).
"""

from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros.layers.bayesian.conv import _tuple
from kleros.layers.ensemble._base import check_choice
from kleros.layers.spectral._base import check_coeff, check_size, compute_dtype

__all__ = ["AOLConv1d", "AOLConv2d", "AOLLinear"]

_Size = int | tuple[int, ...]
_WeightInit = Literal["orthogonal", "repeated", "balanced"]
_WEIGHT_INITS = ("orthogonal", "repeated", "balanced")

# Added to the sum before the inverse square root, as in the code of [Prach and Lampert,
# 2022]: it only lowers the scale, so the bound still holds, and it keeps a zero column at
# zero with a finite gradient, where the paper sets the scale of such a column to 0.
EPS = 1e-6


def _scaled(weight: Tensor, sums: Tensor, coeff: float) -> Tensor:
    """Return ``coeff * weight * (sums + EPS) ** -0.5``, ``sums`` broadcast to ``weight``."""
    return weight * (coeff * torch.rsqrt(sums + EPS))


def _start(
    out: int, inp: int, weight_init: str, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """Draw the ``(out, inp)`` start of a weight, or of one group of a kernel.

    With ``inp <= out``, or ``"orthogonal"``, it is :func:`torch.nn.init.orthogonal_`.
    Otherwise column ``i`` is ``b[:, g(i)] / sqrt(n[g(i)])``, with ``b`` orthogonal,
    ``g(i)`` the output direction of input ``i`` and ``n[g]`` the number of inputs
    that share direction ``g``: then ``|PᵀP|`` has rows that sum to 1, so the
    rescaling is the identity and every nonzero singular value is 1.
    """
    if weight_init == "orthogonal" or inp <= out:
        return nn.init.orthogonal_(torch.empty(out, inp, dtype=dtype, device=device))
    basis = nn.init.orthogonal_(torch.empty(out, out, dtype=dtype, device=device))
    if weight_init == "repeated":
        direction = torch.randint(out, (inp,), device=device)
    else:  # "balanced": every direction gets inp // out or inp // out + 1 inputs
        direction = torch.randperm(inp, device=device) % out
    shared = torch.bincount(direction, minlength=out).to(dtype)
    return basis[:, direction] * torch.rsqrt(shared[direction])


class AOLLinear(nn.Module):
    r"""Linear layer whose Lipschitz constant is at most ``coeff``, by a closed form.

    A drop-in replacement for :class:`torch.nn.Linear` that rescales each column of its
    weight :math:`P` so that the layer can never stretch distances between inputs by
    more than :math:`c` = ``coeff``: an almost-orthogonal layer (AOL) [1]_. Unlike
    :class:`~kleros.layers.SpectralLinear`, the bound is a theorem rather than an
    estimate. It holds for any weight, at every step, with no power iteration and no
    buffers (in exact arithmetic; see Notes for float16, bfloat16 and autocast). The
    bound is tight for orthogonal columns, where the layer preserves distances, and in
    the experiments of [1]_ training left the weights close to orthogonal. With
    :math:`c < 1`, a residual block ``x + f(x)`` whose branch ``f`` is built from such
    layers and 1-Lipschitz activations keeps at least a fraction :math:`1 - c` of every
    distance between inputs, so that different inputs keep different features. The
    layer alone can shrink distances further. Distance-aware uncertainty, such as a
    Gaussian-process last layer, relies on that.

    Read more in the :ref:`User Guide <spectral-aol>`.

    Parameters
    ----------
    in_features, out_features : int
        Sizes of each input and output sample, as in :class:`torch.nn.Linear`.
    coeff : float, default=1.0
        Bound :math:`c > 0` on the Lipschitz constant. 1 is the layer of the paper;
        below 1 inside residual blocks (for example 0.95).
    bias : bool, default=True
        Whether the layer has a bias. The bias does not change the Lipschitz constant.
    weight_init : {"orthogonal", "repeated", "balanced"}, default="orthogonal"
        Start of the weight. The three are the same orthogonal draw when
        ``out_features >= in_features``; they differ when the layer narrows.
        ``"repeated"`` helped a classifier made of a stack of narrowing layers,
        the default suits a network that narrows only at its last layer. See
        Notes.

    Attributes
    ----------
    weight : Parameter of shape (out_features, in_features)
        The weight :math:`P` before the rescaling; the layer applies
        :math:`c \, P D` (Notes).
    bias : Parameter of shape (out_features,) or None
        The bias, ``None`` without one.

    Raises
    ------
    ValueError
        If a size is not a positive int, ``coeff`` is not positive and finite, or
        ``weight_init`` is not one of the three choices.

    See Also
    --------
    AOLConv2d : The convolutional counterpart, bounded on inputs of any size.
    SpectralLinear : A soft bound that leaves weights below ``coeff`` unchanged.

    Notes
    -----
    With :math:`P` the weight, the layer applies :math:`W = c \, P D`, where :math:`D`
    is diagonal with

    .. math::

        D_{ii} = \Bigl(\sum_j \bigl|(P^\top P)_{ij}\bigr| + \epsilon\Bigr)^{-1/2},
        \qquad \epsilon = 10^{-6}.

    Theorem 1 of [1]_ shows that :math:`\lVert P D \rVert_2 \le 1` for every
    :math:`P` when :math:`\epsilon = 0`; :math:`\epsilon > 0` only lowers :math:`D`, so
    the Lipschitz constant of the layer is at most :math:`c`. If the columns of
    :math:`P` are orthogonal, :math:`D` normalises them and :math:`W / c` has
    orthonormal columns, an isometry: the bound is tight. :math:`\epsilon` keeps a
    zero column at zero with a finite gradient, as in the code of [1]_; the paper sets
    its scale to 0 instead.

    :math:`W` does not change when :math:`P` is multiplied by a positive scalar (up
    to :math:`\epsilon`); a negative one flips its sign. Rescaling a single column
    changes it, through the sums of the other columns. It is computed from :math:`P`
    at every forward pass, in at least float32 with autocast off, and then rounded to
    the dtype of the weight. Under :func:`torch.autocast` to float16 or bfloat16, the
    matrix product that follows rounds it to that dtype as well, even for a float32
    weight. The bound holds for the exact :math:`W`, not for its rounding: rounding
    moves each entry by at most :math:`u` times itself, with :math:`u` the unit
    roundoff of the dtype (a float16 entry below :math:`2^{-14}`, its smallest normal
    number, moves by at most :math:`2^{-25}` instead), so the norm can grow by up to
    about a factor :math:`1 + u \sqrt{\min(m, n)}` for a weight of shape
    :math:`(m, n)`. That is negligible in float32 (:math:`u = 2^{-24}`), but in
    bfloat16 (:math:`2^{-8}`) and float16 (:math:`2^{-11}`) the Lipschitz constant of
    the layer can exceed ``coeff`` slightly: a certificate that must hold needs a
    float32 weight and autocast off. The layer keeps no state, behaves the same in
    ``train`` and ``eval`` mode, and exports to ONNX and ``.pt2`` with ``matmul``,
    ``abs``, a sum and ``rsqrt``.

    The bias starts at zero and the weight as ``weight_init`` says. When
    ``out_features >= in_features`` every choice draws orthonormal columns with
    :func:`torch.nn.init.orthogonal_`, so the layer starts as ``coeff`` times an
    isometry, as recommended in [1]_. A narrowing layer, ``out_features <
    in_features``, has no isometry, and the choices differ:

    - ``"orthogonal"`` (default) draws orthonormal rows with
      :func:`torch.nn.init.orthogonal_`. Their columns overlap, so :math:`D` shrinks
      them, and a random draw starts below :math:`c`: on average about :math:`0.6 c`
      for 64 inputs and 16 outputs, :math:`0.43 c` for 256 and 64. The norm of a
      stack of such layers is at most the product.
    - ``"repeated"``, the start of the code of [1]_, draws an orthogonal :math:`B` of
      size ``out_features`` and gives each input :math:`i` an output direction
      :math:`g(i)`, uniformly at random: column :math:`i` of :math:`P` is
      :math:`b_{g(i)} / \sqrt{n_{g(i)}}`, with :math:`n_g` the number of inputs of
      direction :math:`g`. Every row of :math:`|P^\top P|` then sums to 1, :math:`D`
      is the identity up to :math:`\epsilon`, and every nonzero singular value of the
      layer is :math:`c`: the bound is tight. A direction that no input draws stays
      unused, so the start can have rank below ``out_features``.
    - ``"balanced"`` gives the directions to the inputs in a random partition of equal
      sizes (up to one), so that each is used: the same tight start, with rank
      ``out_features``.

    Neither start is better everywhere (design 0030). In a classifier of five
    narrowing layers on FashionMNIST, the tight starts raised the accuracy and the
    certified accuracy by 2 to 5 points: there ``"orthogonal"`` contracts the signal
    at each of them, and no later layer can scale it up by more than its ``coeff``.
    In a regression through three narrowing layers they fit the training data
    faster but reached no better test NLL, and then overfit slightly. Where only the
    last layer narrows, to a few logits, they lowered the certified accuracy of a
    convolutional network by about 20 points and made it vary across seeds. In a
    convolutional network that narrows its channels, the three starts were within
    about one standard error of each other. ``"balanced"`` gained nothing over
    ``"repeated"`` for its full rank.

    References
    ----------
    .. [1] B. Prach and C. H. Lampert, "Almost-orthogonal layers for efficient
       general-purpose Lipschitz networks", ECCV 2022. :arxiv:`2208.03160`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
    <torch._C.Generator object at ...>
    >>> layer = kleros.layers.AOLLinear(in_features=8, out_features=8, coeff=0.5)
    >>> layer(torch.randn(4, 8)).shape
    torch.Size([4, 8])
    >>> with torch.no_grad():  # any weight, here a random one
    ...     _ = layer.weight.normal_()
    ...     applied = layer(torch.eye(8)).T  # the map the layer applies; bias is 0
    >>> bool(torch.linalg.matrix_norm(applied, 2) <= 0.5)
    True

    A narrowing layer in a stack of them starts tight with ``"repeated"``:

    >>> narrow = kleros.layers.AOLLinear(
    ...     in_features=64, out_features=16, bias=False, weight_init="repeated"
    ... )
    >>> with torch.no_grad():
    ...     start = narrow(torch.eye(64)).T
    >>> round(float(torch.linalg.matrix_norm(start, 2)), 4)
    1.0
    """

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        coeff: float = 1.0,
        bias: bool = True,
        weight_init: _WeightInit = "orthogonal",
    ) -> None:
        super().__init__()
        name = "AOLLinear"
        self.in_features = check_size(name, "in_features", in_features)
        self.out_features = check_size(name, "out_features", out_features)
        self.coeff = check_coeff(name, coeff)
        self.weight_init = check_choice(name, "weight_init", weight_init, _WEIGHT_INITS)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise the weight as ``weight_init`` says, and the bias at zero.

        When ``out_features >= in_features`` the weight is drawn by
        :func:`torch.nn.init.orthogonal_`, with orthonormal columns: the layer is then
        ``coeff`` times an isometry. Otherwise ``"orthogonal"`` draws orthonormal rows,
        and the two other choices give each input one output direction of an
        orthogonal matrix, so that every nonzero singular value of the layer is
        ``coeff`` (class Notes). The constructor calls it.

        The draw runs in at least float32, because the QR factorisation behind
        :func:`torch.nn.init.orthogonal_` has no float16 or bfloat16 kernel, and is
        then rounded to the dtype of the weight. The rounding leaves the columns
        orthonormal only to the precision of that dtype, so the start is close to
        ``coeff`` times an isometry, not exactly one.

        See Also
        --------
        torch.nn.init.orthogonal_ : The orthogonal draw.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.AOLLinear(in_features=2, out_features=3)
        >>> layer.reset_parameters()
        """
        draw = _start(
            self.out_features,
            self.in_features,
            self.weight_init,
            compute_dtype(self.weight),
            self.weight.device,
        )
        with torch.no_grad():
            self.weight.copy_(draw)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _weight(self) -> Tensor:
        dtype = compute_dtype(self.weight)
        with torch.autocast(self.weight.device.type, enabled=False):
            p = self.weight.to(dtype)
            sums = (p.t() @ p).abs().sum(dim=0)
            return _scaled(p, sums, self.coeff).to(self.weight.dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer with the rescaled weight.

        The rescaled weight is computed from ``weight`` at each call, the same way in
        ``train`` and ``eval`` mode.

        Parameters
        ----------
        x : Tensor of shape (*, in_features)
            Input.

        Returns
        -------
        Tensor of shape (*, out_features)
            ``x @ (coeff * weight @ D).T + bias``, with ``D`` the diagonal of the
            class Notes.

        See Also
        --------
        torch.nn.Linear.forward : The same map with the weight as it is.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> layer = kleros.layers.AOLLinear(in_features=3, out_features=2)
        >>> layer(torch.randn(4, 3)).shape
        torch.Size([4, 2])
        """
        return F.linear(x, self._weight(), self.bias)

    def extra_repr(self) -> str:
        """Return the sizes and the bound shown by ``repr``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"coeff={self.coeff:g}, bias={self.bias is not None}, "
            f"weight_init={self.weight_init!r}"
        )


def _kernel_arg(name: str, label: str, value: _Size, dims: int, low: int) -> tuple[int, ...]:
    """Return ``value`` as a tuple of ``dims`` ints, or raise if one is below ``low``."""
    out = _tuple(label, value, dims)
    if min(out) < low:
        raise ValueError(f"{name} needs {label} >= {low} in every dim, got {value!r}")
    return out


class _AOLConv(nn.Module):
    """Shared code of the AOL convolutions; ``_dims`` and ``_conv`` set the kind."""

    _dims: int
    _conv: Callable[..., Tensor]

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: _Size,
        coeff: float = 1.0,
        stride: _Size = 1,
        padding: _Size = 0,
        dilation: _Size = 1,
        groups: int = 1,
        bias: bool = True,
        weight_init: _WeightInit = "orthogonal",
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
        self.kernel_size = _kernel_arg(name, "kernel_size", kernel_size, d, 1)
        self.stride = _kernel_arg(name, "stride", stride, d, 1)
        self.padding = _kernel_arg(name, "padding", padding, d, 0)
        self.dilation = _kernel_arg(name, "dilation", dilation, d, 1)
        self.coeff = check_coeff(name, coeff)
        self.weight_init = check_choice(name, "weight_init", weight_init, _WEIGHT_INITS)
        shape = (out_channels, in_channels // groups, *self.kernel_size)
        self.weight = nn.Parameter(torch.empty(shape))
        self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise the kernel to an orthogonal map at one tap; the bias at zero.

        Every tap of the kernel is zero except the one at index
        ``(kernel_size - 1) // 2`` in each dim, which holds, for each group, a matrix of
        shape ``(out_channels / groups, in_channels / groups)`` drawn as the weight of
        :class:`~kleros.layers.AOLLinear` with the same ``weight_init``: orthonormal
        columns when the group does not narrow, and otherwise, except for
        ``"orthogonal"``, one output direction per input channel, which makes every
        nonzero singular value of the start ``coeff``. The constructor calls it.

        With ``out_channels >= in_channels``, an odd ``kernel_size``, stride 1 and
        padding ``dilation * (kernel_size - 1) // 2``, the layer then starts as
        ``coeff`` times an isometry, the initialisation recommended by Prach and
        Lampert. An even ``kernel_size`` has no centre tap, and the start is not an
        isometry: with an odd ``dilation`` that padding leaves the output shorter
        than the input, and with an even one it keeps the length but shifts the
        output by ``dilation / 2``, so that inputs at one end are dropped.

        As in :meth:`kleros.layers.AOLLinear.reset_parameters`, each matrix is drawn in
        at least float32 and then rounded to the dtype of the weight.

        See Also
        --------
        kleros.layers.AOLLinear.reset_parameters : The same for the linear layer.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.AOLConv2d(in_channels=1, out_channels=2, kernel_size=3)
        >>> layer.reset_parameters()
        """
        groups, out_g, in_g = self.groups, self.out_channels // self.groups, self.weight.shape[1]
        centre = tuple((k - 1) // 2 for k in self.kernel_size)
        dtype = compute_dtype(self.weight)
        with torch.no_grad():
            self.weight.zero_()
            for g in range(groups):
                block = _start(out_g, in_g, self.weight_init, dtype, self.weight.device)
                index: tuple[slice | int, ...] = (slice(g * out_g, (g + 1) * out_g), slice(None))
                self.weight[index + centre] = block
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _weight(self) -> Tensor:
        dtype = compute_dtype(self.weight)
        with torch.autocast(self.weight.device.type, enabled=False):
            p = self.weight.to(dtype)
            groups, k = self.groups, self.kernel_size
            out_g, in_g = self.out_channels // groups, p.shape[1]
            # The cross-correlations of every pair of input channels (i, j) of a group,
            # summed over the output channels o of the group: the kernel of A^T A, of size
            # 2k - 1 (class Notes). Input channels are the batch, output channels the
            # channels.
            signals = p.transpose(0, 1)  # (in_g, out, *k)
            filters = (
                p.reshape(groups, out_g, in_g, *k).transpose(1, 2).reshape(-1, out_g, *k)
            )  # (groups * in_g, out_g, *k), filter (g, j) = P[outputs of group g, j]
            gram = type(self)._conv(
                signals, filters, None, 1, [s - 1 for s in k], 1, groups
            )  # (in_g, groups * in_g, *(2k - 1)), entry [i, (g, j)]
            sums = gram.abs().flatten(2).sum(2).reshape(in_g, groups, in_g).sum(2).t()
            scale_shape = (groups, 1, in_g) + (1,) * self._dims
            w = _scaled(p.reshape(groups, out_g, in_g, *k), sums.reshape(scale_shape), self.coeff)
            return w.reshape(p.shape).to(self.weight.dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the convolution with the rescaled kernel.

        The rescaled kernel is computed from ``weight`` at each call, the same way in
        ``train`` and ``eval`` mode, and does not depend on the size of ``x``.

        Parameters
        ----------
        x : Tensor of shape (N, in_channels, *spatial)
            Input, with one spatial dim for ``AOLConv1d`` and two for ``AOLConv2d``, of
            any size. The bound holds for every size.

        Returns
        -------
        Tensor of shape (N, out_channels, *output_spatial)
            The convolution of ``x`` with the rescaled kernel, plus the bias. The
            output size is that of :class:`torch.nn.Conv1d` or :class:`torch.nn.Conv2d`.

        See Also
        --------
        kleros.layers.AOLLinear.forward : The fully connected counterpart.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> layer = kleros.layers.AOLConv1d(in_channels=2, out_channels=4, kernel_size=3)
        >>> layer(torch.randn(5, 2, 16)).shape
        torch.Size([5, 4, 14])
        """
        return type(self)._conv(
            x, self._weight(), self.bias, self.stride, self.padding, self.dilation, self.groups
        )

    def extra_repr(self) -> str:
        """Return the sizes and the bound shown by ``repr``."""
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"coeff={self.coeff:g}, stride={self.stride}, padding={self.padding}, "
            f"dilation={self.dilation}, groups={self.groups}, bias={self.bias is not None}, "
            f"weight_init={self.weight_init!r}"
        )


class AOLConv1d(_AOLConv):
    r"""1-D convolution whose Lipschitz constant is at most ``coeff``, by a closed form.

    A drop-in replacement for :class:`torch.nn.Conv1d`, as
    :class:`~kleros.layers.AOLLinear` is for :class:`torch.nn.Linear`: it rescales each
    input channel of the kernel so that the convolution, as a linear map of the whole
    input, never stretches distances by more than ``coeff`` [1]_. The bound holds for
    inputs of every length, so the layer, unlike
    :class:`~kleros.layers.SpectralConv1d`, needs no ``input_size``.

    Read more in the :ref:`User Guide <spectral-aol>`.

    Parameters
    ----------
    in_channels, out_channels : int
        Channels of the input and of the output.
    kernel_size : int or tuple of int
        Size of the kernel.
    coeff : float, default=1.0
        Bound :math:`c > 0` on the Lipschitz constant.
    stride, padding, dilation : int or tuple of int, default=1, 0, 1
        As in :class:`torch.nn.Conv1d`; ``padding`` takes numbers only and pads with
        zeros.
    groups : int, default=1
        Number of blocked connections from input to output channels.
    bias : bool, default=True
        Whether the layer has a bias.
    weight_init : {"orthogonal", "repeated", "balanced"}, default="orthogonal"
        Start of the kernel, as for :class:`~kleros.layers.AOLLinear`, applied to the
        tap at the centre of each group (:meth:`reset_parameters`).

    Attributes
    ----------
    weight : Parameter
        The kernel :math:`P` before the rescaling, of shape
        ``(out_channels, in_channels / groups, *kernel_size)``.
    bias : Parameter of shape (out_channels,) or None
        The bias, ``None`` without one.

    Raises
    ------
    ValueError
        If a size is not a positive int, the channels are not divisible by ``groups``, a
        kernel argument has the wrong length or is out of range (``padding < 0``, any
        other below 1), ``coeff`` is not positive and finite, or ``weight_init`` is not
        one of the three choices.

    See Also
    --------
    AOLLinear : The fully connected counterpart.
    AOLConv2d : The 2-D convolution, with the formulas.
    SpectralConv1d : A soft bound on inputs of one length, by power iteration.

    Notes
    -----
    As :class:`~kleros.layers.AOLConv2d`, in one dimension.

    References
    ----------
    .. [1] B. Prach and C. H. Lampert, "Almost-orthogonal layers for efficient
       general-purpose Lipschitz networks", ECCV 2022. :arxiv:`2208.03160`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> layer = kleros.layers.AOLConv1d(
    ...     in_channels=2, out_channels=4, kernel_size=3, padding=1, coeff=0.9
    ... )
    >>> layer(torch.randn(5, 2, 16)).shape
    torch.Size([5, 4, 16])
    >>> layer(torch.randn(5, 2, 40)).shape  # any length
    torch.Size([5, 4, 40])
    """

    _dims = 1
    _conv = staticmethod(F.conv1d)


class AOLConv2d(_AOLConv):
    r"""2-D convolution whose Lipschitz constant is at most ``coeff``, by a closed form.

    A drop-in replacement for :class:`torch.nn.Conv2d`, as
    :class:`~kleros.layers.AOLLinear` is for :class:`torch.nn.Linear`: it rescales each
    input channel of the kernel so that the convolution, as a linear map of the whole
    image, never stretches distances by more than ``coeff`` [1]_. The bound holds for
    images of every size, so the layer, unlike
    :class:`~kleros.layers.SpectralConv2d`, needs no ``input_size``.

    Read more in the :ref:`User Guide <spectral-aol>`.

    Parameters
    ----------
    in_channels, out_channels : int
        Channels of the input and of the output.
    kernel_size : int or tuple of int
        Size of the kernel.
    coeff : float, default=1.0
        Bound :math:`c > 0` on the Lipschitz constant.
    stride, padding, dilation : int or tuple of int, default=1, 0, 1
        As in :class:`torch.nn.Conv2d`; ``padding`` takes numbers only and pads with
        zeros.
    groups : int, default=1
        Number of blocked connections from input to output channels.
    bias : bool, default=True
        Whether the layer has a bias.
    weight_init : {"orthogonal", "repeated", "balanced"}, default="orthogonal"
        Start of the kernel, as for :class:`~kleros.layers.AOLLinear`, applied to the
        tap at the centre of each group (:meth:`reset_parameters`).

    Attributes
    ----------
    weight : Parameter
        The kernel :math:`P` before the rescaling, of shape
        ``(out_channels, in_channels / groups, *kernel_size)``.
    bias : Parameter of shape (out_channels,) or None
        The bias, ``None`` without one.

    Raises
    ------
    ValueError
        If a size is not a positive int, the channels are not divisible by ``groups``, a
        kernel argument has the wrong length or is out of range (``padding < 0``, any
        other below 1), ``coeff`` is not positive and finite, or ``weight_init`` is not
        one of the three choices.

    See Also
    --------
    AOLLinear : The fully connected counterpart.
    SpectralConv2d : A soft bound on images of one size, by power iteration.

    Notes
    -----
    With :math:`P_{oi}` the kernel from input channel :math:`i` to output channel
    :math:`o`, the layer convolves with :math:`c \, d_i P_{oi}`, :math:`c` = ``coeff``,
    where

    .. math::

        d_i = \Bigl(\sum_j \sum_t
              \Bigl|\sum_o (P_{oi} \star P_{oj})(t)\Bigr| + \epsilon\Bigr)^{-1/2},
        \qquad \epsilon = 10^{-6},

    :math:`\star` is the cross-correlation, :math:`t` runs over the
    :math:`(2k - 1)^2` offsets of a :math:`k \times k` kernel, and :math:`j, o` over
    the channels of the group of :math:`i`. :math:`\sum_o P_{oi} \star P_{oj}` is the
    kernel of :math:`A^\top A`, with :math:`A` the convolution, so on an unbounded
    input, where every position of a channel has the same sum, :math:`d_i` is the
    rescaling of :class:`~kleros.layers.AOLLinear` applied to :math:`A`. Lemma 2 of
    [1]_ shows that it bounds the operator norm of :math:`A` by 1, on inputs of any
    size, for stride 1 and the full zero padding :math:`k - 1`, which keeps every
    output that sees an input. The bound extends to the other arguments,
    since the layer is then that convolution followed by maps of norm at most 1
    (design 0030): a smaller padding or a stride drops outputs, and a larger padding
    adds outputs that see only the padding; a dilation splits the input into
    interleaved grids, each convolved with the dense kernel; groups make the map block
    diagonal, one block per group. For a :math:`1 \times 1` kernel :math:`d_i` is the
    :math:`D_{ii}` of :class:`~kleros.layers.AOLLinear`.

    The kernel of :math:`A^\top A` is itself a convolution of the kernel, computed at
    every forward pass in at least float32 with autocast off: its cost does not depend
    on the batch. The rescaled kernel is then rounded to the dtype of the weight, and
    under :func:`torch.autocast` by the convolution to the autocast dtype, which in
    float16 or bfloat16 can raise the operator norm slightly above ``coeff``, as for
    :class:`~kleros.layers.AOLLinear`. The layer keeps no state, behaves the same in
    ``train`` and ``eval`` mode, and exports to ONNX and ``.pt2``.

    References
    ----------
    .. [1] B. Prach and C. H. Lampert, "Almost-orthogonal layers for efficient
       general-purpose Lipschitz networks", ECCV 2022. :arxiv:`2208.03160`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> layer = kleros.layers.AOLConv2d(
    ...     in_channels=3, out_channels=8, kernel_size=3, padding=1
    ... )
    >>> layer(torch.randn(2, 3, 16, 16)).shape
    torch.Size([2, 8, 16, 16])
    """

    _dims = 2
    _conv = staticmethod(F.conv2d)
