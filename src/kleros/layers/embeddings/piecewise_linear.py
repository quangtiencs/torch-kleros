"""Piecewise-linear encoding and embeddings of numerical features (PLE).

Ported from ``rtdl_num_embeddings`` 0.0.12 (Copyright 2023 Yandex LLC, Apache
License 2.0; see ``LICENSE.rtdl-num-embeddings`` in this folder).
Changes: the bins are estimated into buffers by ``estimate_bins_`` instead of being
passed to the constructor, so that the shapes, and the ``state_dict``, depend on
``num_bins`` only; quantiles in float64; the centred offset ``(x - left) / width``
instead of ``x / width - left / width``; the padding of the encoding kept, so that its
size is fixed; any batch shape; errors that name the fix.
"""

import warnings
from typing import Any, Literal, Self

import torch
from torch import Tensor, nn

from kleros.layers.embeddings._base import (
    PerFeatureLinear,
    check_bool,
    check_input,
    check_int,
    compute_dtype,
)
from kleros.layers.embeddings.linear import LinearEmbeddings

__all__ = ["PiecewiseLinearEmbeddings", "PiecewiseLinearEncoding"]


class _PiecewiseLinearBase(nn.Module):
    """Bin edges in buffers, ``estimate_bins_``, the encoding ``[B..., F, num_bins]``.

    Persistent buffers (in the ``state_dict``): ``bin_edges``, ``bin_counts`` and
    ``bins_estimated``. The affine map and the clamp bounds of the encoding are derived
    from them, kept as non-persistent buffers, and rebuilt after ``load_state_dict``.
    """

    bin_edges: Tensor
    bin_counts: Tensor
    bins_estimated: Tensor
    _left: Tensor
    _inv_width: Tensor
    _low: Tensor
    _high: Tensor

    def __init__(self, name: str, num_features: int, num_bins: int) -> None:
        super().__init__()
        self._name = name
        self.num_features = check_int(name, "num_features", num_features)
        self.num_bins = check_int(name, "num_bins", num_bins, minimum=2)
        self.register_buffer("bin_edges", torch.zeros(num_features, num_bins + 1))
        self.register_buffer("bin_counts", torch.zeros(num_features, dtype=torch.long))
        self.register_buffer("bins_estimated", torch.tensor(False))
        for buffer in ("_left", "_inv_width", "_low", "_high"):
            self.register_buffer(buffer, torch.zeros(num_features, num_bins), persistent=False)
        # A Python mirror of bins_estimated, so that forward can refuse to run without
        # bins without reading a tensor value (SPEC §8).
        self._bins_ready = False

    def _call_repr(self) -> str:
        return f"{self._name}(num_features={self.num_features}, num_bins={self.num_bins})"

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        # The derived buffers are not saved: rebuild them from the loaded bins.
        if bool(self.bins_estimated):
            self._rebuild()
        else:
            self._bins_ready = False

    @torch.no_grad()
    def _estimate(self, x: Tensor) -> None:
        name, num_features, num_bins = self._call_repr(), self.num_features, self.num_bins
        if not isinstance(x, Tensor) or x.ndim != 2 or x.shape[1] != num_features:
            got = list(x.shape) if isinstance(x, Tensor) else type(x).__name__
            raise ValueError(
                f"{name}.estimate_bins_ expects x of shape [N, num_features] = "
                f"[N, {num_features}], the numerical features of the training rows, got {got}"
            )
        n = x.shape[0]
        if n <= num_bins:
            fix = f", or build the layer with num_bins={n - 1}" if n >= 3 else ""
            raise ValueError(
                f"{name}.estimate_bins_ needs more rows than num_bins={num_bins} to place "
                f"{num_bins + 1} quantile edges, got {n} rows; pass more training rows{fix}"
            )
        values = x.detach().to(torch.float64)
        bad = (~torch.isfinite(values)).any(0).nonzero().flatten().tolist()
        if bad:
            raise ValueError(
                f"{name}.estimate_bins_ found NaN or infinite values in features {bad}; "
                "impute or drop them before estimating the bins"
            )
        ordered = values.sort(0).values
        constant = (ordered[0] == ordered[-1]).nonzero().flatten().tolist()
        if constant:
            raise ValueError(
                f"{name}.estimate_bins_ found features {constant} with a single distinct "
                "value; they carry no information, so drop them from the input"
            )
        # The quantiles of torch.quantile(..., interpolation="linear"), without its limit
        # of 2**24 rows: linear interpolation between order statistics, in float64.
        levels = torch.linspace(0.0, 1.0, num_bins + 1, dtype=torch.float64, device=x.device)
        rank = levels * (n - 1)
        below = rank.floor()
        above = rank.ceil().long()
        quantiles = torch.lerp(
            ordered[below.long()], ordered[above], (rank - below)[:, None]
        ).T  # [F, num_bins + 1]
        dtype = self.bin_edges.dtype
        edges = []
        for i, q in enumerate(quantiles.to(dtype)):
            unique = q.unique()  # sorted; equal quantiles (repeated values) merge
            if unique.numel() < 2:
                raise ValueError(
                    f"{name}.estimate_bins_: feature {i} has no two values that differ in "
                    f"{dtype}; rescale it, or convert the layer with .double()"
                )
            edges.append(unique)
        single = [i for i, e in enumerate(edges) if e.numel() == 2]
        if single:
            warnings.warn(
                f"{name}.estimate_bins_: features {single} have a single bin, so their "
                "encoding is a min-max scaling; if they are binary or categorical, encode "
                "them separately",
                UserWarning,
                stacklevel=3,
            )
        self.bin_edges.copy_(
            torch.stack([torch.cat([e, e[-1:].expand(num_bins + 1 - e.numel())]) for e in edges])
        )
        self.bin_counts.copy_(torch.tensor([e.numel() - 1 for e in edges]))
        self.bins_estimated.fill_(True)
        self._rebuild()

    @torch.no_grad()
    def _rebuild(self) -> None:
        """Derive the affine map and the clamp bounds from the bin edges and counts.

        Bin ``t < n - 1`` of a feature with ``n`` bins takes component ``t``, its last
        bin the last component, and the components between are padding, always 0, as
        in ``rtdl_num_embeddings``: the last component of every feature is then
        unbounded above in the same place.
        """
        shape = (self.num_features, self.num_bins)
        left = torch.zeros(shape, dtype=torch.float64)
        inv_width = torch.zeros(shape, dtype=torch.float64)
        low = torch.zeros(shape, dtype=torch.float64)
        high = torch.ones(shape, dtype=torch.float64)
        low[:, 0] = -torch.inf  # the first bin extends to -inf
        high[:, -1] = torch.inf  # the last bin extends to +inf
        for i, count in enumerate(self.bin_counts.tolist()):
            edges = self.bin_edges[i, : count + 1].cpu().to(torch.float64)
            starts, widths = edges[:-1], edges.diff()
            left[i, -1], inv_width[i, -1] = starts[-1], 1 / widths[-1]
            left[i, : count - 1], inv_width[i, : count - 1] = starts[:-1], 1 / widths[:-1]
            if count == 1:  # one bin: a min-max scaling, unbounded on both sides
                low[i, -1] = -torch.inf
        for buffer, value in (
            (self._left, left),
            (self._inv_width, inv_width),
            (self._low, low),
            (self._high, high),
        ):
            buffer.copy_(value)
        self._bins_ready = True

    def _encode(self, x: Tensor) -> Tensor:
        """Return the encoding ``[B..., F, num_bins]``, in at least float32."""
        if not self._bins_ready:
            raise ValueError(
                f"{self._call_repr()} has no bin edges yet; call "
                "estimate_bins_(x_train) with the numerical features of the training rows "
                "before training, or load a state_dict that holds them"
            )
        dtype = compute_dtype(x.dtype, self._left.dtype)
        offset = (x.to(dtype)[..., None] - self._left.to(dtype)) * self._inv_width.to(dtype)
        return torch.minimum(torch.maximum(offset, self._low.to(dtype)), self._high.to(dtype))


class PiecewiseLinearEncoding(_PiecewiseLinearBase):
    r"""Piecewise-linear encoding of each numerical feature (PLE), without weights.

    Splits the range of every feature into bins at quantiles of the training data and
    encodes a value by how far it fills each bin: 1 for the bins below it, its relative
    position in its own bin, 0 for the bins above it. The encoding is fixed once the
    bins are estimated; the network learns what to do with each bin.

    Read more in the :ref:`User Guide <numerical-embeddings>`.

    Parameters
    ----------
    num_features : int
        Number of numerical features, the last dim of the input.
    num_bins : int, default=48
        Largest number of bins of a feature, at least 2. A feature gets fewer when
        quantiles coincide, as for features with few distinct values.

    Attributes
    ----------
    bin_edges : Tensor of shape (num_features, num_bins + 1)
        Buffer: the edges of each feature in increasing order, the last one repeated
        after its ``bin_counts + 1`` edges. Set by :meth:`estimate_bins_`.
    bin_counts : Tensor of shape (num_features,), dtype=long
        Buffer: the number of bins of each feature.
    bins_estimated : Tensor, dtype=bool
        Buffer: whether :meth:`estimate_bins_` has run (or a ``state_dict`` holding bins
        was loaded).
    output_shape : torch.Size
        ``(num_features * num_bins,)``, the output shape without the batch dims.

    Raises
    ------
    ValueError
        If ``num_features`` is not a positive int or ``num_bins`` not an int >= 2.

    See Also
    --------
    PiecewiseLinearEmbeddings : A learned vector per bin; usually the better start.
    PeriodicEmbeddings : Needs no bins.

    Notes
    -----
    For a feature with edges :math:`b_0 < b_1 < \dots < b_T`, component :math:`t` of
    the encoding is

    .. math::

        e_t(x) = \operatorname{clamp}\left(\frac{x - b_{t-1}}{b_t - b_{t-1}},
        \, l_t, \, u_t\right),

    with :math:`l_t = 0` and :math:`u_t = 1`, except :math:`l_1 = -\infty` (the first
    bin extends below :math:`b_0`) and :math:`u_T = \infty` (the last bin extends above
    :math:`b_T`) [1]_. A feature with a single bin is not clamped: a min-max scaling.
    The edges are the quantiles at levels :math:`0, 1/T, \dots, 1` of the training
    values (linear interpolation, as :func:`torch.quantile`), computed in float64, with
    repeated values merged; the edges at the levels 0 and 1 are the minimum and the
    maximum.

    The output concatenates the features, ``num_bins`` components each. A feature with
    :math:`T` bins fills the first :math:`T - 1` components and the last one; the
    components between are padding, always 0. Unlike ``rtdl_num_embeddings``, which
    drops them, they are kept, so that the size is fixed by ``num_bins`` and the next
    layer can be built before the bins are estimated; a linear layer ignores them.

    The offset is computed centred, as :math:`(x - b_{t-1}) / (b_t - b_{t-1})`, in at
    least float32 (SPEC §8): the form :math:`x / w - b / w` loses the digits of
    :math:`x` when the edges are large and the bins narrow. The forward pass raises
    until the bins are estimated. Exported graphs use ``Sub``, ``Mul``, ``Max`` and
    ``Min``.

    References
    ----------
    .. [1] Y. Gorishniy, I. Rubachev and A. Babenko, "On embeddings for numerical
       features in tabular deep learning", NeurIPS 2022. :arxiv:`2203.05556`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> encoding = kleros.layers.PiecewiseLinearEncoding(num_features=1, num_bins=4)
    >>> encoding = encoding.estimate_bins_(torch.arange(9.0)[:, None])
    >>> encoding.bin_edges
    tensor([[0., 2., 4., 6., 8.]])
    >>> encoding(torch.tensor([[-2.0], [3.0], [12.0]]))
    tensor([[-1.0000,  0.0000,  0.0000,  0.0000],
            [ 1.0000,  0.5000,  0.0000,  0.0000],
            [ 1.0000,  1.0000,  1.0000,  3.0000]])
    """

    def __init__(self, *, num_features: int, num_bins: int = 48) -> None:
        super().__init__("PiecewiseLinearEncoding", num_features, num_bins)
        self.output_shape = torch.Size((num_features * num_bins,))

    def estimate_bins_(self, x: Tensor) -> Self:
        """Set the bin edges to quantiles of the training features.

        Call it once, before training, under no gradient. Calling it again replaces the
        bins.

        Parameters
        ----------
        x : Tensor of shape (N, num_features)
            Numerical features of the training rows, with ``N > num_bins``.

        Returns
        -------
        PiecewiseLinearEncoding
            The layer itself.

        Raises
        ------
        ValueError
            If ``x`` is not of shape ``(N, num_features)``, ``N <= num_bins``, ``x``
            holds NaN or infinite values, or a feature has a single distinct value.

        Warns
        -----
        UserWarning
            If a feature has a single bin (two distinct quantiles, as a binary feature):
            its encoding is then a min-max scaling.

        See Also
        --------
        torch.quantile : The same quantiles, limited to 2**24 elements.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> encoding = kleros.layers.PiecewiseLinearEncoding(num_features=2, num_bins=8)
        >>> x_train = torch.stack([torch.linspace(0, 1, 99), torch.arange(99.0) % 3], 1)
        >>> encoding.estimate_bins_(x_train).bin_counts  # 3 distinct values: 2 bins
        tensor([8, 2])
        """
        self._estimate(x)
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Encode each feature.

        Each feature becomes ``num_bins`` components, concatenated over the features;
        padding components are 0.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, num_features)
            Numerical features, in the units the bins were estimated in.

        Returns
        -------
        Tensor of shape (*batch_shape, num_features * num_bins)
            The encodings of the features, concatenated, in
            ``torch.promote_types(x.dtype, torch.float32)``, or the dtype of the
            buffers if wider.

        Raises
        ------
        ValueError
            If the last dim of ``x`` is not ``num_features``, or the bins are not
            estimated.

        See Also
        --------
        PiecewiseLinearEmbeddings.forward : A learned vector per bin.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> encoding = kleros.layers.PiecewiseLinearEncoding(num_features=3, num_bins=4)
        >>> encoding = encoding.estimate_bins_(torch.randn(50, 3))
        >>> encoding(torch.randn(8, 3)).shape
        torch.Size([8, 12])
        """
        x = check_input(self._call_repr(), x, self.num_features)
        return self._encode(x).flatten(-2)

    def extra_repr(self) -> str:
        """Return the sizes shown by ``repr``."""
        return f"num_features={self.num_features}, num_bins={self.num_bins}"


class PiecewiseLinearEmbeddings(_PiecewiseLinearBase):
    r"""Piecewise-linear embedding of each numerical feature (PLE).

    Encodes every feature by quantile bins, as :class:`PiecewiseLinearEncoding`, then
    maps the encoding of each feature to a vector with its own linear layer: every bin
    gets a learned vector, and the embedding of a value mixes the vectors of the bins it
    fills. With ``version="B"`` the embedding starts as a linear embedding and learns
    the piecewise-linear part during training.

    Read more in the :ref:`User Guide <numerical-embeddings>`.

    Parameters
    ----------
    num_features : int
        Number of numerical features, the last dim of the input.
    embedding_dim : int
        Size of the vector of each feature. About 12 with ``activation=False``, 24 with
        ``activation=True`` for an MLP backbone.
    num_bins : int, default=48
        Largest number of bins of a feature, at least 2.
    activation : bool, default=False
        Whether a ReLU follows the piecewise-linear part.
    version : {"B", "A"}, default="B"
        ``"B"`` (TabM [2]_): a :class:`LinearEmbeddings` plus the piecewise-linear
        part, whose linear layers start at zero and have no bias. ``"A"`` (the paper
        [1]_): the piecewise-linear part alone, with random weights and a bias.

    Attributes
    ----------
    linear0 : LinearEmbeddings or None
        The linear embedding of ``version="B"``, ``None`` for ``"A"``.
    linear : Module
        The linear layer of each feature, ``linear.weight`` of shape
        ``(num_features, num_bins, embedding_dim)``.
    activation : bool
        Whether a ReLU follows the piecewise-linear part.
    bin_edges : Tensor of shape (num_features, num_bins + 1)
        Buffer: the edges of each feature in increasing order, the last one repeated
        after its ``bin_counts + 1`` edges. Set by :meth:`estimate_bins_`.
    bin_counts : Tensor of shape (num_features,), dtype=long
        Buffer: the number of bins of each feature.
    bins_estimated : Tensor, dtype=bool
        Buffer: whether :meth:`estimate_bins_` has run (or a ``state_dict`` holding bins
        was loaded).
    output_shape : torch.Size
        ``(num_features, embedding_dim)``, the output shape without the batch dims.

    Raises
    ------
    ValueError
        If a size is not a positive int, ``num_bins < 2``, or ``version`` is not ``"A"``
        or ``"B"``.

    See Also
    --------
    PiecewiseLinearEncoding : The encoding alone, without weights.
    PeriodicEmbeddings : Needs no bins; sometimes more accurate.

    Notes
    -----
    With the encoding :math:`\mathrm{ple}(x_i) \in \mathbb{R}^T` of
    :class:`PiecewiseLinearEncoding`, the embedding of feature :math:`i` is

    .. math::

        e_i(x_i) = w_i x_i + b_i + \phi\left(V_i \, \mathrm{ple}(x_i)\right)
        \quad \text{("B")}, \qquad
        e_i(x_i) = \phi\left(V_i \, \mathrm{ple}(x_i) + c_i\right)
        \quad \text{("A")},

    with :math:`\phi` the ReLU if ``activation=True`` and the identity otherwise.
    :math:`V_i` starts at zero for ``"B"``, so that the layer starts as
    :class:`LinearEmbeddings`, and uniform in :math:`(-1/\sqrt T, 1/\sqrt T)` for
    ``"A"``, with :math:`T` = ``num_bins`` (``rtdl_num_embeddings`` uses the largest
    number of bins of the estimated features, the same when one feature reaches
    ``num_bins``). The rows of :math:`V_i` for padding components never receive a
    gradient. The bins, the padding and the precision are those of
    :class:`PiecewiseLinearEncoding`; the forward pass raises until the bins are
    estimated.

    References
    ----------
    .. [1] Y. Gorishniy, I. Rubachev and A. Babenko, "On embeddings for numerical
       features in tabular deep learning", NeurIPS 2022. :arxiv:`2203.05556`
    .. [2] Y. Gorishniy, A. Kotelnikov and A. Babenko, "TabM: Advancing tabular deep
       learning with parameter-efficient ensembling", ICLR 2025. :arxiv:`2410.24210`

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> x_train = torch.randn(500, 3)
    >>> embeddings = kleros.layers.PiecewiseLinearEmbeddings(
    ...     num_features=3, embedding_dim=12
    ... ).estimate_bins_(x_train)
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> model = nn.Sequential(
    ...     embeddings,
    ...     nn.Flatten(),
    ...     nn.Linear(embeddings.output_shape.numel(), 64),
    ...     nn.ReLU(),
    ...     nn.Linear(64, head.input_size),
    ...     head,
    ... )
    >>> model(x_train[:8])["scale"].shape
    torch.Size([8, 1])
    """

    def __init__(
        self,
        *,
        num_features: int,
        embedding_dim: int,
        num_bins: int = 48,
        activation: bool = False,
        version: Literal["B", "A"] = "B",
    ) -> None:
        name = "PiecewiseLinearEmbeddings"
        super().__init__(name, num_features, num_bins)
        self.embedding_dim = check_int(name, "embedding_dim", embedding_dim)
        check_bool(name, "activation", activation)
        if version not in ("A", "B"):
            raise ValueError(
                f'{name} needs version="B" (TabM, the default) or version="A" (the '
                f"paper), got {version!r}"
            )
        self.version = version
        self.output_shape = torch.Size((num_features, embedding_dim))
        self.linear0 = (
            LinearEmbeddings(num_features=num_features, embedding_dim=embedding_dim)
            if version == "B"
            else None
        )
        # For "B", linear0 holds the bias.
        self.linear = PerFeatureLinear(num_features, num_bins, embedding_dim, bias=version == "A")
        if version == "B":
            # The layer starts as a linear embedding; training learns the piecewise part.
            nn.init.zeros_(self.linear.weight)
        self.activation = activation

    def estimate_bins_(self, x: Tensor) -> Self:
        """Set the bin edges to quantiles of the training features.

        Call it once, before training, under no gradient. Calling it again replaces the
        bins but keeps the weights, which then refer to other bins.

        Parameters
        ----------
        x : Tensor of shape (N, num_features)
            Numerical features of the training rows, with ``N > num_bins``.

        Returns
        -------
        PiecewiseLinearEmbeddings
            The layer itself.

        Raises
        ------
        ValueError
            If ``x`` is not of shape ``(N, num_features)``, ``N <= num_bins``, ``x``
            holds NaN or infinite values, or a feature has a single distinct value.

        Warns
        -----
        UserWarning
            If a feature has a single bin (two distinct quantiles, as a binary feature):
            its encoding is then a min-max scaling.

        See Also
        --------
        PiecewiseLinearEncoding.estimate_bins_ : The same bins for the encoding.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> embeddings = kleros.layers.PiecewiseLinearEmbeddings(
        ...     num_features=2, embedding_dim=4, num_bins=16
        ... )
        >>> bool(embeddings.estimate_bins_(torch.randn(100, 2)).bins_estimated)
        True
        """
        self._estimate(x)
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Embed each feature.

        Encodes each feature by its bins, maps the encoding with the linear layer of
        the feature, and with ``version="B"`` adds the linear embedding.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, num_features)
            Numerical features, in the units the bins were estimated in.

        Returns
        -------
        Tensor of shape (*batch_shape, num_features, embedding_dim)
            The embeddings, in the dtype of the weights.

        Raises
        ------
        ValueError
            If the last dim of ``x`` is not ``num_features``, or the bins are not
            estimated.

        See Also
        --------
        PiecewiseLinearEncoding.forward : The encoding alone.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> embeddings = kleros.layers.PiecewiseLinearEmbeddings(
        ...     num_features=3, embedding_dim=4, num_bins=8, version="A",
        ...     activation=True,
        ... ).estimate_bins_(torch.randn(50, 3))
        >>> embeddings(torch.randn(6, 5, 3)).shape
        torch.Size([6, 5, 3, 4])
        """
        x = check_input(self._call_repr(), x, self.num_features)
        out: Tensor = self.linear(self._encode(x))
        if self.activation:
            out = torch.relu(out)
        return out if self.linear0 is None else self.linear0(x) + out

    def extra_repr(self) -> str:
        """Return the sizes and options shown by ``repr``."""
        return (
            f"num_features={self.num_features}, embedding_dim={self.embedding_dim}, "
            f"num_bins={self.num_bins}, activation={self.activation}, "
            f'version="{self.version}"'
        )
