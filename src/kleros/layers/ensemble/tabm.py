"""TabMBackbone: the MLP backbone of TabM, an ensemble of MLPs that share most weights.

Ported from ``tabm`` 0.0.3 (``make_tabm_backbone``, ``MLPBackboneBatchEnsemble`` and
``MLPBackboneMiniEnsemble``; Copyright 2024 Yandex LLC, Apache License 2.0; see the
``LICENSE`` file of torch-kleros). Changes: one class for the two variants with Kleros
argument names, a closed set of activations, any batch shape, per-member training
batches as a constructor flag tied to the training mode, and errors that name the fix.
"""

import torch
from torch import Tensor, nn

from kleros.layers.ensemble._base import (
    BatchEnsembleLinear,
    ElementwiseScaling,
    ScalingInit,
    check_choice,
    check_int,
    init_scaling_,
)

_ACTIVATIONS = ("relu", "leaky_relu", "gelu", "silu")
_SHARING = ("batch", "mini")
_SCALING = ("auto", "random-signs", "normal")


def _activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.01)
    if name == "gelu":
        return nn.GELU()
    return nn.SiLU()


class TabMBackbone(nn.Module):
    r"""TabM backbone: an ensemble of MLPs in one module, sharing most of their weights.

    Holds ``ensemble_size`` MLPs of ``num_layers`` blocks
    ``Linear -> activation -> Dropout`` and runs them in parallel on every row:
    ``[B..., in_features]`` becomes ``[B..., ensemble_size, hidden_size]``, one feature
    vector per member. A :class:`~kleros.layers.LinearEnsemble` and a head on top give
    each member its own predictive distribution; together they are an ensemble whose
    disagreement measures the epistemic uncertainty, from one forward pass. Sharing the
    weights makes the ensemble about as cheap as one wide MLP and regularises it [1]_.

    Read more in the :ref:`User Guide <tabm>`.

    Parameters
    ----------
    in_features : int
        Size of the input, the last dim of ``x``: the flattened numerical embeddings and
        any other columns.
    feature_sizes : int or tuple of int, default=1
        Size of the block of each feature in the input. ``1`` means one column per
        feature; an int ``d`` means features of ``d`` columns each, such as the output
        of :class:`~kleros.layers.PiecewiseLinearEmbeddings` with ``embedding_dim=d``; a
        tuple gives one size per feature and sums to ``in_features``. The columns of one
        feature share their random scale at the start.
    ensemble_size : int, default=32
        Number of members :math:`k`.
    num_layers : int, default=3
        Number of blocks of every member.
    hidden_size : int, default=512
        Width of every block, the size of the output of each member.
    dropout : float, default=0.1
        Dropout rate after each activation, in ``[0, 1)``.
    activation : {"relu", "leaky_relu", "gelu", "silu"}, default="relu"
        Activation of every block. TabM uses ``"relu"``; the others are for experiments.
        ``"leaky_relu"`` has the slope 0.01 for negative inputs.
    sharing : {"batch", "mini"}, default="batch"
        What the members share. ``"batch"`` (TabM): every linear layer is a
        BatchEnsemble layer, a shared weight with per-member scalings and bias [2]_.
        ``"mini"`` (TabM-mini): one per-member scaling of the input, then a fully shared
        MLP; lighter and faster, and sometimes better because it regularises more.
    scaling_init : {"auto", "random-signs", "normal"}, default="auto"
        Distribution of the first per-member scaling, the only place where the members
        differ at the start. ``"auto"`` takes ``"normal"`` when some feature size is
        above 1 (embeddings) and ``"random-signs"`` (±1) otherwise, as TabM does.
    per_member_batches : bool, default=False
        If True, in training mode the input is ``[B..., ensemble_size, in_features]``,
        one batch per member, as in the main experiments of TabM; in eval mode it stays
        ``[B..., in_features]``. If False, every member sees the same rows.

    Attributes
    ----------
    output_shape : torch.Size
        ``(ensemble_size, hidden_size)``, the output shape without the batch dims.
    blocks : torch.nn.ModuleList
        The ``num_layers`` blocks, ``Sequential(linear, activation, dropout)``.
    affine : torch.nn.Module or None
        The per-member input scaling of ``sharing="mini"``, with ``weight`` of shape
        ``(ensemble_size, in_features)``; None for ``sharing="batch"``.

    Raises
    ------
    ValueError
        If a size is not a positive int, ``feature_sizes`` does not add up to
        ``in_features``, ``dropout`` is outside ``[0, 1)``, or a choice is unknown.

    See Also
    --------
    LinearEnsemble : The output layer of each member, the ``proj`` before the head.
    select_members_ : Keep a subset of the members after training, for faster serving.

    Notes
    -----
    **Train the members, not the ensemble.** The loss is the mean of the losses of the
    members, each on its own prediction, never the loss of the averaged prediction. A
    loss of the average couples the members: they specialise to make up for each other
    instead of each fitting the data, and the ensemble loses the disagreement that
    measures the epistemic uncertainty. With params of shape ``[B, k, ...]`` and the
    target expanded to ``[B, k, ...]``, :class:`~kleros.losses.NLLLoss` with
    ``reduction="mean"`` is exactly this mean. Evaluate and early-stop the ensemble, the
    mixture of the members.

    With ``sharing="batch"``, block :math:`l` of member :math:`i` is

    .. math::

        h_l = \phi\big(s_{l,i} \odot (W_l (r_{l,i} \odot h_{l-1})) + b_{l,i}\big),

    the linear layer of weight :math:`W_l \circ (s_{l,i} r_{l,i}^\top)`. :math:`r_{1,i}`
    is random (one draw per member and feature), the other :math:`r` and :math:`s` start
    at 1, and :math:`b_{l,i}` starts equal in every member, so the members differ only
    in their first scaling at the start. With ``sharing="mini"``, member :math:`i` is
    the shared MLP applied to :math:`r_i \odot x`. The parameter names are those of the
    ``tabm`` backbones, so their weights load with ``load_state_dict``, and a seed draws
    the same weights.

    The sharing saves storage, not compute: the members add :math:`k` scalings and
    biases per layer (``"batch"``) or one scaling of the input (``"mini"``) to the
    weights of one MLP, but every layer still processes :math:`k` rows per input row.

    References
    ----------
    .. [1] Y. Gorishniy, A. Kotelnikov and A. Babenko, "TabM: Advancing tabular deep
       learning with parameter-efficient ensembling", ICLR 2025. :arxiv:`2410.24210`
    .. [2] Y. Wen, D. Tran and J. Ba, "BatchEnsemble: an alternative approach to
       efficient ensemble and lifelong learning", ICLR 2020. :arxiv:`2002.06715`

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> backbone = kleros.layers.TabMBackbone(
    ...     in_features=6, ensemble_size=8, num_layers=2, hidden_size=32
    ... )
    >>> proj = kleros.layers.LinearEnsemble(
    ...     in_features=32, out_features=head.input_size, ensemble_size=8
    ... )
    >>> model = nn.Sequential(backbone, proj, head)
    >>> params = model(torch.randn(5, 6))
    >>> params["loc"].shape
    torch.Size([5, 8, 1])
    >>> y = torch.randn(5, 1)
    >>> loss = kleros.losses.NLLLoss(head)(params, y[:, None].expand(-1, 8, -1))
    >>> loss.shape
    torch.Size([])
    """

    affine: ElementwiseScaling | None

    def __init__(
        self,
        *,
        in_features: int,
        feature_sizes: int | tuple[int, ...] = 1,
        ensemble_size: int = 32,
        num_layers: int = 3,
        hidden_size: int = 512,
        dropout: float = 0.1,
        activation: str = "relu",
        sharing: str = "batch",
        scaling_init: str = "auto",
        per_member_batches: bool = False,
    ) -> None:
        super().__init__()
        name = "TabMBackbone"
        self.in_features = check_int(name, "in_features", in_features)
        self.ensemble_size = check_int(name, "ensemble_size", ensemble_size)
        self.num_layers = check_int(name, "num_layers", num_layers)
        self.hidden_size = check_int(name, "hidden_size", hidden_size)
        self.feature_sizes = _check_feature_sizes(feature_sizes, in_features)
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, int | float)
            or not 0 <= dropout < 1
        ):
            raise ValueError(f"{name} needs a dropout in [0, 1), got {dropout!r}")
        self.dropout = float(dropout)
        self.activation = check_choice(name, "activation", activation, _ACTIVATIONS)
        self.sharing = check_choice(name, "sharing", sharing, _SHARING)
        self.scaling_init = check_choice(name, "scaling_init", scaling_init, _SCALING)
        if not isinstance(per_member_batches, bool):
            raise ValueError(
                f"{name} needs per_member_batches=True or per_member_batches=False, got "
                f"{per_member_batches!r}"
            )
        self.per_member_batches = per_member_batches

        first: ScalingInit
        if scaling_init == "auto":
            first = "normal" if any(s > 1 for s in self.feature_sizes) else "random-signs"
        else:
            first = "normal" if scaling_init == "normal" else "random-signs"
        self._first_scaling: ScalingInit = first

        # Built in the order of tabm, so that a seed draws the same weights: the blocks,
        # then the input scaling of TabM-mini.
        widths = [in_features] + [hidden_size] * num_layers
        blocks = []
        for i in range(num_layers):
            linear: nn.Module
            if sharing == "batch":
                linear = BatchEnsembleLinear(
                    widths[i],
                    widths[i + 1],
                    ensemble_size,
                    first if i == 0 else None,
                    self.feature_sizes if i == 0 else None,
                )
            else:
                linear = nn.Linear(widths[i], widths[i + 1])
            blocks.append(nn.Sequential(linear, _activation(activation), nn.Dropout(dropout)))
        self.blocks = nn.ModuleList(blocks)
        if sharing == "mini":
            self.affine = ElementwiseScaling(ensemble_size, in_features)
            init_scaling_(self.affine.weight, first, self.feature_sizes)
        else:
            self.affine = None

    @property
    def output_shape(self) -> torch.Size:
        """The output shape without the batch dims, ``(ensemble_size, hidden_size)``.

        A property, so that it follows :func:`~kleros.layers.select_members_`, which
        lowers ``ensemble_size``.

        See Also
        --------
        LinearEnsemble : Sized with ``in_features=hidden_size``.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.TabMBackbone(in_features=6, ensemble_size=4).output_shape
        torch.Size([4, 512])
        """
        return torch.Size((self.ensemble_size, self.hidden_size))

    def _call_repr(self) -> str:
        return f"TabMBackbone(in_features={self.in_features}, ensemble_size={self.ensemble_size})"

    def forward(self, x: Tensor) -> Tensor:
        """Run every member on its input.

        Each row goes to every member, or, with ``per_member_batches=True`` in training
        mode, row ``i`` of dim −2 goes to member ``i``.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, in_features)
            The input of every member. With ``per_member_batches=True`` in training
            mode, ``(*batch_shape, ensemble_size, in_features)``: one batch per member.

        Returns
        -------
        Tensor of shape (*batch_shape, ensemble_size, hidden_size)
            The features of each member.

        Raises
        ------
        ValueError
            If the last dim of ``x`` is not ``in_features``, or, with one batch per
            member, dim −2 is not ``ensemble_size``.

        See Also
        --------
        LinearEnsemble.forward : The output layer that takes these features.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> backbone = kleros.layers.TabMBackbone(
        ...     in_features=6, ensemble_size=4, hidden_size=16, per_member_batches=True
        ... )
        >>> backbone.train()(torch.randn(5, 4, 6)).shape  # one batch per member
        torch.Size([5, 4, 16])
        >>> backbone.eval()(torch.randn(5, 6)).shape  # every member sees each row
        torch.Size([5, 4, 16])
        """
        if self.per_member_batches and self.training:
            x = self._check_input(x, per_member=True)
        else:
            # [B..., 1, in]: broadcast against the k members by the first scaling.
            x = self._check_input(x, per_member=False).unsqueeze(-2)
        if self.affine is not None:
            x = self.affine(x)
        for block in self.blocks:
            x = block(x)
        return x

    def _check_input(self, x: object, *, per_member: bool) -> Tensor:
        k, d = self.ensemble_size, self.in_features
        if not isinstance(x, Tensor):
            raise ValueError(
                f"{self._call_repr()} expects a Tensor of shape [B..., in_features] = "
                f"[B..., {d}], got {type(x).__name__}"
            )
        if per_member:
            if x.ndim < 2 or x.shape[-2] != k or x.shape[-1] != d:
                raise ValueError(
                    f"{self._call_repr()} with per_member_batches=True in training mode "
                    f"expects x of shape [B..., ensemble_size, in_features] = "
                    f"[B..., {k}, {d}], one batch per member, got {list(x.shape)}; stack "
                    f"one batch per member, x_train[idx] with idx of shape [B, {k}], or call "
                    "model.eval() to give every member the same rows"
                )
        elif x.ndim < 1 or x.shape[-1] != d:
            raise ValueError(
                f"{self._call_repr()} expects x of shape [B..., in_features] = [B..., {d}], "
                f"got {list(x.shape)}; build the backbone with in_features={x.shape[-1]}"
                if x.ndim
                else f"{self._call_repr()} expects x of shape [B..., {d}], got a scalar"
            )
        return x

    def extra_repr(self) -> str:
        """Return the arguments shown by ``repr``."""
        return (
            f"in_features={self.in_features}, ensemble_size={self.ensemble_size}, "
            f"num_layers={self.num_layers}, hidden_size={self.hidden_size}, "
            f"dropout={self.dropout}, activation={self.activation!r}, "
            f"sharing={self.sharing!r}, scaling_init={self._first_scaling!r}, "
            f"per_member_batches={self.per_member_batches}"
        )


def _check_feature_sizes(feature_sizes: object, in_features: int) -> tuple[int, ...]:
    name = "TabMBackbone"
    if isinstance(feature_sizes, int) and not isinstance(feature_sizes, bool):
        if feature_sizes < 1 or in_features % feature_sizes:
            raise ValueError(
                f"{name} needs an int feature_sizes >= 1 that divides "
                f"in_features={in_features}, got {feature_sizes!r}; pass the embedding_dim "
                "of the embeddings, or a tuple with one size per feature"
            )
        return (feature_sizes,) * (in_features // feature_sizes)
    if (
        isinstance(feature_sizes, tuple | list)
        and feature_sizes
        and all(isinstance(s, int) and not isinstance(s, bool) and s >= 1 for s in feature_sizes)
    ):
        sizes = tuple(int(s) for s in feature_sizes)
        if sum(sizes) != in_features:
            raise ValueError(
                f"{name} needs feature_sizes that add up to in_features={in_features}, got "
                f"{sizes} (sum {sum(sizes)}); list the number of columns of every feature "
                "of the input, in order"
            )
        return sizes
    raise ValueError(
        f"{name} needs feature_sizes as an int >= 1 or a tuple of ints >= 1, got {feature_sizes!r}"
    )
