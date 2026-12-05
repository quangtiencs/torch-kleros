"""LinearEnsemble: one linear layer per member, the output layer of an ensemble.

Ported from ``tabm`` 0.0.3 (Copyright 2024 Yandex LLC, Apache License 2.0; see
the ``LICENSE`` file of torch-kleros). Changes: keyword-only arguments, any batch shape
before the member dim, and errors that name the fix.
"""

import torch
from torch import Tensor, nn

from kleros.layers.ensemble._base import check_int, check_member_dim


class LinearEnsemble(nn.Module):
    r"""One linear layer per member of an ensemble, applied to the input of that member.

    Maps the features of each member, ``[B..., ensemble_size, in_features]``, to
    ``[B..., ensemble_size, out_features]``: member :math:`i` gets
    :math:`y_i = x_i W_i + b_i` with weights of its own. It is the output layer of a
    :class:`~kleros.layers.TabMBackbone`, sized from the head as ``proj``:
    ``out_features=head.input_size``. The head then sees the member dim as one more
    batch dim.

    Read more in the :ref:`User Guide <tabm>`.

    Parameters
    ----------
    in_features : int
        Size of the input of each member, the ``hidden_size`` of the backbone.
    out_features : int
        Size of the output of each member, ``head.input_size`` for a head.
    ensemble_size : int
        Number of members, the ``ensemble_size`` of the backbone.
    bias : bool, default=True
        Whether each member has a bias.
        :meth:`~kleros.layers.DistributionHead.init_bias_` needs it.

    Attributes
    ----------
    weight : Parameter of shape (ensemble_size, in_features, out_features)
        The weights of every member, uniform in :math:`\pm 1/\sqrt{\text{in\_features}}`
        at the start.
    bias : Parameter of shape (ensemble_size, out_features) or None
        The biases, drawn as ``weight``.
    ensemble_size : int
        Number of members; :func:`~kleros.layers.select_members_` lowers it.

    Raises
    ------
    ValueError
        If a size is not a positive int, or ``bias`` is not a bool.

    See Also
    --------
    TabMBackbone : The backbone whose members it ends.
    select_members_ : Keep a subset of the members, here and in the backbone at once.

    Notes
    -----
    The parameter names are those of ``tabm.LinearEnsemble``, so its weights load with
    ``load_state_dict``. The product runs as one batched matrix product over the
    members, which exports to ONNX ``MatMul``.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> proj = kleros.layers.LinearEnsemble(
    ...     in_features=16, out_features=head.input_size, ensemble_size=4
    ... )
    >>> proj(torch.randn(8, 4, 16)).shape
    torch.Size([8, 4, 2])
    >>> head(proj(torch.randn(8, 4, 16)))["loc"].shape
    torch.Size([8, 4, 1])
    """

    bias: nn.Parameter | None

    def __init__(
        self, *, in_features: int, out_features: int, ensemble_size: int, bias: bool = True
    ) -> None:
        super().__init__()
        name = "LinearEnsemble"
        self.in_features = check_int(name, "in_features", in_features)
        self.out_features = check_int(name, "out_features", out_features)
        self.ensemble_size = check_int(name, "ensemble_size", ensemble_size)
        if not isinstance(bias, bool):
            raise ValueError(f"{name} needs bias=True or bias=False, got {bias!r}")
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(ensemble_size, out_features)) if bias else None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Draw the weights and biases uniform in ``±1/sqrt(in_features)``.

        The constructor calls it. Every member gets its own draw, so the members start
        different.

        See Also
        --------
        torch.nn.init.uniform_ : The initialiser it uses.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> proj = kleros.layers.LinearEnsemble(
        ...     in_features=4, out_features=2, ensemble_size=3
        ... )
        >>> proj.reset_parameters()
        >>> bool(proj.weight.abs().max() <= 0.5)
        True
        """
        bound = self.in_features**-0.5
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer of each member to its input.

        The member dim is dim −2 of ``x``; every dim before it is a batch dim.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, ensemble_size, in_features)
            The features of each member, the output of the backbone.

        Returns
        -------
        Tensor of shape (*batch_shape, ensemble_size, out_features)
            ``x_i @ weight[i] + bias[i]`` for member ``i``.

        Raises
        ------
        ValueError
            If the last two dims of ``x`` are not ``(ensemble_size, in_features)``.

        See Also
        --------
        TabMBackbone.forward : What produces the input.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> proj = kleros.layers.LinearEnsemble(
        ...     in_features=4, out_features=2, ensemble_size=3
        ... )
        >>> proj(torch.randn(5, 7, 3, 4)).shape
        torch.Size([5, 7, 3, 2])
        """
        name = f"LinearEnsemble(ensemble_size={self.ensemble_size})"
        check_member_dim(name, x, self.ensemble_size, self.in_features)
        # [B..., k, in] -> [k, N, in] @ [k, in, out]: one batched product, as tabm does.
        batch = x.shape[:-2]
        members = x.reshape(-1, self.ensemble_size, self.in_features).transpose(0, 1)
        out = (members @ self.weight).transpose(0, 1)
        out = out.reshape(*batch, self.ensemble_size, self.out_features)
        return out if self.bias is None else out + self.bias

    def extra_repr(self) -> str:
        """Return the sizes shown by ``repr``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"ensemble_size={self.ensemble_size}, bias={self.bias is not None}"
        )
