"""MatryoshkaLinear: one linear layer per nested prefix of the input (design 0019)."""

from collections.abc import Sequence
from typing import Self

import torch
from torch import Tensor, nn

from kleros.layers.ensemble._base import check_int

__all__ = ["MatryoshkaLinear"]


def _check_sizes(value: object, in_features: int) -> tuple[int, ...]:
    """Return ``value`` as a tuple, or raise if it is not a valid list of nested sizes."""
    example = tuple(in_features >> s for s in range(3, -1, -1) if in_features >> s > 0)
    hint = (
        "strictly increasing positive ints that end at in_features="
        f"{in_features}, for example {example}"
    )
    if isinstance(value, (str, bytes, Tensor)) or not isinstance(value, Sequence):
        raise ValueError(f"MatryoshkaLinear needs nested_sizes as {hint}; got {value!r}")
    sizes = tuple(value)
    valid = (
        len(sizes) > 0
        and all(isinstance(m, int) and not isinstance(m, bool) and m >= 1 for m in sizes)
        and all(a < b for a, b in zip(sizes, sizes[1:], strict=False))
        and sizes[-1] == in_features
    )
    if not valid:
        raise ValueError(f"MatryoshkaLinear needs nested_sizes as {hint}; got {value!r}")
    return sizes


class MatryoshkaLinear(nn.Module):
    r"""Linear layer with one output for each nested prefix of its input.

    Maps ``[B..., in_features]`` to ``[B..., g, out_features]``, one row for each of the
    ``g`` nested sizes :math:`m_1 < \dots < m_g`: row :math:`i` reads only the first
    :math:`m_i` coordinates of the input, with weights of its own. The layers after it,
    and the head, treat the nested dim as one more batch dim, so a loss on the output
    trains every prefix at once, and the model before the layer learns to put what
    matters most in the first coordinates (Matryoshka representation learning [1]_).
    After training, the input can be cut to any of the nested sizes, and
    :meth:`select_size_` keeps the weights of that size only.

    The input is a vector worth cutting: a latent code or features that are stored or
    sent, and read back at a size chosen after training. Inside one forward pass a
    shorter prefix saves only this layer; the layers before it still compute every
    coordinate.

    Read more in the :ref:`User Guide <matryoshka>`.

    .. versionadded:: 0.14.0

    Parameters
    ----------
    in_features : int
        Size of each input sample, the last dim of the input.
    out_features : int
        Size of each output row: ``head.input_size`` when the layer feeds a head, or the
        width of the next layer.
    nested_sizes : sequence of int
        The sizes :math:`m_1 < \dots < m_g` of the prefixes, strictly increasing,
        positive, and ending at ``in_features``. [1]_ uses the powers of two from 8 to
        ``in_features``; every size adds one row to the output and one prefix to train.
    bias : bool, default=True
        Whether each size has a bias. :meth:`~kleros.layers.DistributionHead.init_bias_`
        needs it.

    Attributes
    ----------
    weight : Parameter of shape (sum(nested_sizes), out_features)
        The weights of every size, stacked: rows ``offset_i`` to ``offset_i + m_i`` map
        the prefix of size :math:`m_i`, with ``offset_i`` the sum of the smaller sizes.
        Uniform in :math:`\pm 1/\sqrt{m_i}` at the start, as an ``nn.Linear(m_i, ...)``.
    bias : Parameter of shape (g, out_features) or None
        The bias of each size, drawn as its weights. After :meth:`select_size_`,
        ``weight`` has shape ``(m, out_features)`` and ``bias`` ``(out_features,)``.
    nested_sizes : tuple of int
        The nested sizes, as passed.
    selected_size : int or None
        The size kept by :meth:`select_size_`, ``None`` before.

    Raises
    ------
    ValueError
        If ``in_features`` or ``out_features`` is not a positive int, ``nested_sizes``
        is not strictly increasing positive ints ending at ``in_features``, or ``bias``
        is not a bool.

    See Also
    --------
    torch.nn.Linear : The layer for one size, which :meth:`select_size_` reduces this to.
    LinearEnsemble : One linear layer per ensemble member, another dim before the features.

    Notes
    -----
    With :math:`x` the input, row :math:`i` of the output is

    .. math::

        h_i = x_{1:m_i} W_i + b_i, \qquad W_i \in \mathbb{R}^{m_i \times
        \text{out\_features}},

    and a loss on every row, such as the negative log-likelihood of a head averaged over
    the nested dim, is the objective :math:`\sum_i \ell(h_i)` of [1]_ with equal
    weights, divided by :math:`g`. Per-size weights :math:`c_i` go through the
    ``weight=`` argument of the losses, of shape ``[B, g]``.

    Each size has weights of its own, the MRL variant of [1]_. The variant that ties
    them (MRL-E), :math:`W_i` the first :math:`m_i` rows of one matrix and one bias, is
    not provided: the output of a longer prefix is then that of a shorter one plus the
    term of the added coordinates, so the same weights must give the wide predictive
    distribution of the short prefix and the narrow one of the long prefix. In design
    0019 it was 1.5 to 2.6 nats per image worse at the middle sizes of a VAE of
    handwritten digits. The cost of separate weights,
    :math:`\sum_i m_i \cdot \text{out\_features}`, is about twice that of one
    ``nn.Linear`` for sizes in powers of two.

    The layer runs one matrix product per size, in the dtype of the input. Exported
    graphs use ``Slice``, ``MatMul``, ``Concat`` and ``Add``.

    References
    ----------
    .. [1] A. Kusupati, G. Bhatt, A. Rege, M. Wallingford, A. Sinha, V. Ramanujan,
       W. Howard-Snyder, K. Chen, S. Kakade, P. Jain and A. Farhadi, "Matryoshka
       representation learning", NeurIPS 2022. :arxiv:`2205.13147`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> proj = kleros.layers.MatryoshkaLinear(
    ...     in_features=16, out_features=head.input_size, nested_sizes=(4, 8, 16)
    ... )
    >>> params = head(proj(torch.randn(32, 16)))
    >>> params["loc"].shape
    torch.Size([32, 3, 1])
    >>> y = torch.randn(32, 1)
    >>> loss = kleros.losses.NLLLoss(head)(params, y[:, None].expand(-1, 3, 1))
    >>> proj.select_size_(4)(torch.randn(32, 4)).shape
    torch.Size([32, 2])
    """

    bias: nn.Parameter | None

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        nested_sizes: Sequence[int],
        bias: bool = True,
    ) -> None:
        super().__init__()
        name = "MatryoshkaLinear"
        self.in_features = check_int(name, "in_features", in_features)
        self.out_features = check_int(name, "out_features", out_features)
        self.nested_sizes = _check_sizes(nested_sizes, in_features)
        if not isinstance(bias, bool):
            raise ValueError(f"{name} needs bias=True or bias=False, got {bias!r}")
        self.selected_size: int | None = None
        rows, g = sum(self.nested_sizes), len(self.nested_sizes)
        self.weight = nn.Parameter(torch.empty(rows, out_features))
        self.bias = nn.Parameter(torch.empty(g, out_features)) if bias else None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        r"""Draw the weights and bias of each size uniform in :math:`\pm 1/\sqrt{m_i}`.

        The constructor calls it. Each size starts as an ``nn.Linear(m_i,
        out_features)`` would, so that its output has the same scale whatever its size.

        See Also
        --------
        torch.nn.init.uniform_ : The initialiser it uses.

        Examples
        --------
        >>> import kleros
        >>> proj = kleros.layers.MatryoshkaLinear(
        ...     in_features=16, out_features=2, nested_sizes=(4, 16)
        ... )
        >>> proj.reset_parameters()
        >>> bool(proj.weight[:4].abs().max() <= 0.5)
        True
        """
        start = 0
        for i, m in enumerate(self._sizes()):
            bound = m**-0.5
            nn.init.uniform_(self.weight[start : start + m], -bound, bound)
            if self.bias is not None:
                nn.init.uniform_(self.bias if self.bias.ndim == 1 else self.bias[i], -bound, bound)
            start += m

    def _sizes(self) -> tuple[int, ...]:
        return self.nested_sizes if self.selected_size is None else (self.selected_size,)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer of every nested size to its prefix of ``x``.

        Row ``i`` of the output reads only the first ``m_i`` coordinates of ``x``, with
        the weights and bias of that size. Every dim before the last is a batch dim.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, in_features)
            The input. After :meth:`select_size_` with size ``m``, also
            ``(*batch_shape, m)``: the prefix itself, as stored.

        Returns
        -------
        Tensor of shape (*batch_shape, g, out_features)
            Row ``i`` is ``x[..., :m_i] @ W_i + b_i``. After :meth:`select_size_`,
            ``(*batch_shape, out_features)``.

        Raises
        ------
        ValueError
            If ``x`` is not a Tensor whose last dim is ``in_features`` (or the selected
            size).

        See Also
        --------
        select_size_ : Keep one size, and return its output without the nested dim.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> proj = kleros.layers.MatryoshkaLinear(
        ...     in_features=8, out_features=3, nested_sizes=(2, 4, 8)
        ... )
        >>> proj(torch.randn(5, 8)).shape
        torch.Size([5, 3, 3])
        """
        m = self.selected_size
        widths = (
            (self.in_features,) if m is None or m == self.in_features else (m, self.in_features)
        )
        if not isinstance(x, Tensor) or x.ndim < 1 or x.shape[-1] not in widths:
            shapes = " or ".join(f"[B..., {w}]" for w in widths)
            got = list(x.shape) if isinstance(x, Tensor) else type(x).__name__
            raise ValueError(
                f"{self._call_repr()} expects x of shape {shapes}, got {got}; feed it the "
                f"features whose first coordinates it was trained on (in_features="
                f"{self.in_features})"
            )
        if m is not None:
            out = x[..., :m] @ self.weight
            return out if self.bias is None else out + self.bias
        rows, start = [], 0
        for size in self.nested_sizes:
            rows.append(x[..., :size] @ self.weight[start : start + size])
            start += size
        out = torch.stack(rows, dim=-2)
        return out if self.bias is None else out + self.bias

    @torch.no_grad()
    def select_size_(self, size: int) -> Self:
        """Keep the weights of one nested size only, in place, for serving.

        The layer then returns ``[B..., out_features]``, without the nested dim, and
        takes either the full input ``[B..., in_features]``, of which it reads the
        first ``size`` coordinates, or the prefix ``[B..., size]`` itself. The weights
        of the other sizes are dropped, so call it after training, and before
        ``load_state_dict`` of a state saved after it.

        Parameters
        ----------
        size : int
            One of ``nested_sizes``.

        Returns
        -------
        MatryoshkaLinear
            The layer itself.

        Raises
        ------
        ValueError
            If ``size`` is not one of ``nested_sizes``, or another size was already
            selected.

        See Also
        --------
        select_members_ : The same pruning for the members of an ensemble.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> proj = kleros.layers.MatryoshkaLinear(
        ...     in_features=8, out_features=3, nested_sizes=(2, 4, 8)
        ... )
        >>> x = torch.randn(5, 8)
        >>> before = proj(x)[:, 1]
        >>> proj = proj.select_size_(4)
        >>> proj.weight.shape
        torch.Size([4, 3])
        >>> torch.allclose(proj(x), before), torch.allclose(proj(x[:, :4]), before)
        (True, True)
        """
        if self.selected_size is not None:
            if size == self.selected_size:
                return self
            raise ValueError(
                f"{self._call_repr()} already serves size {self.selected_size}; the weights "
                f"of the other sizes are gone. Load the trained state_dict into a new "
                f"MatryoshkaLinear and call select_size_({size!r}) on it"
            )
        if isinstance(size, bool) or not isinstance(size, int) or size not in self.nested_sizes:
            raise ValueError(
                f"{self._call_repr()}.select_size_ needs one of nested_sizes "
                f"{self.nested_sizes}, got {size!r}"
            )
        i = self.nested_sizes.index(size)
        start = sum(self.nested_sizes[:i])
        self.weight = nn.Parameter(self.weight[start : start + size].clone())
        if self.bias is not None:
            self.bias = nn.Parameter(self.bias[i].clone())
        self.selected_size = size
        return self

    def _call_repr(self) -> str:
        return f"MatryoshkaLinear(in_features={self.in_features}, nested_sizes={self.nested_sizes})"

    def extra_repr(self) -> str:
        """Return the constructor arguments, and the selected size once there is one."""
        text = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"nested_sizes={self.nested_sizes}, bias={self.bias is not None}"
        )
        return text if self.selected_size is None else f"{text}, selected_size={self.selected_size}"
