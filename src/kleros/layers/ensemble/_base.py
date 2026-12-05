"""Shared code of the ensemble layers: argument checks, scalings, BatchEnsemble layers.

Ported from ``tabm`` 0.0.3 (Copyright 2024 Yandex LLC, Apache License 2.0; see the
``LICENSE`` file of torch-kleros). Changes: keyword-only arguments with Kleros names,
errors that name the fix, any batch shape before the member dim, and only the
initialisations that TabM uses.
"""

from typing import Literal

import torch
from torch import Tensor, nn

ScalingInit = Literal["random-signs", "normal"]


def check_int(name: str, label: str, value: object, minimum: int = 1) -> int:
    """Return ``value``, or raise if it is not an int >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} needs an int {label} >= {minimum}, got {value!r}")
    return value


def check_choice(name: str, label: str, value: object, choices: tuple[str, ...]) -> str:
    """Return ``value``, or raise if it is not one of ``choices``."""
    if not isinstance(value, str) or value not in choices:
        listed = ", ".join(repr(c) for c in choices)
        raise ValueError(f"{name} needs {label} in {{{listed}}}, got {value!r}")
    return value


def check_member_dim(name: str, x: object, ensemble_size: int, in_features: int) -> Tensor:
    """Return ``x``, or raise if it is not ``[B..., ensemble_size, in_features]``."""
    if not isinstance(x, Tensor):
        raise ValueError(
            f"{name} expects a Tensor of shape [B..., ensemble_size, in_features] = "
            f"[B..., {ensemble_size}, {in_features}], got {type(x).__name__}"
        )
    if x.ndim < 2 or x.shape[-2] != ensemble_size or x.shape[-1] != in_features:
        raise ValueError(
            f"{name} expects x of shape [B..., ensemble_size, in_features] = "
            f"[B..., {ensemble_size}, {in_features}], one row per member, got "
            f"{list(x.shape)}; feed it the output of a TabMBackbone with the same "
            "ensemble_size and hidden_size"
        )
    return x


@torch.no_grad()
def init_scaling_(weight: Tensor, distribution: ScalingInit, chunks: tuple[int, ...]) -> None:
    """Fill ``weight`` ``[k, d]`` with one random scale per member and chunk.

    The columns of a chunk (the elements of one feature) share the scale of their
    member, as the chunked initialisation of ``tabm``: one draw of shape ``[k, 1]`` per
    chunk, in order.
    """
    start = 0
    for size in chunks:
        draw = torch.empty(weight.shape[0], 1)
        if distribution == "normal":
            nn.init.normal_(draw)
        else:
            draw.bernoulli_(0.5).mul_(2).add_(-1)
        weight[:, start : start + size] = draw
        start += size


class ElementwiseScaling(nn.Module):
    """A scale per member and input element, ``x * weight``: the start of TabM-mini.

    Maps ``[B..., 1 or k, d]`` to ``[B..., k, d]``. The parameter name ``weight`` is
    that of ``tabm.ElementwiseAffine`` (without bias, as TabM-mini uses it).
    """

    def __init__(self, ensemble_size: int, features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ensemble_size, features))

    def forward(self, x: Tensor) -> Tensor:
        """Scale the input of each member."""
        return x * self.weight

    def extra_repr(self) -> str:
        """Return the sizes shown by ``repr``."""
        k, d = self.weight.shape
        return f"ensemble_size={k}, features={d}"


class BatchEnsembleLinear(nn.Module):
    """``k`` linear layers that share a weight: ``((x * r_i) @ W.T) * s_i + b_i`` [1]_.

    Maps ``[B..., 1 or k, in_features]`` to ``[B..., k, out_features]``. The parameter
    names are those of ``tabm.LinearBatchEnsemble``: ``weight`` ``[out, in]`` (shared),
    ``r`` ``[k, in]``, ``s`` ``[k, out]`` and ``bias`` ``[k, out]``.

    References
    ----------
    .. [1] Y. Wen, D. Tran and J. Ba, "BatchEnsemble: an alternative approach to
       efficient ensemble and lifelong learning", ICLR 2020. :arxiv:`2002.06715`
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ensemble_size: int,
        first_scaling: ScalingInit | None,
        chunks: tuple[int, ...] | None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.r = nn.Parameter(torch.empty(ensemble_size, in_features))
        self.s = nn.Parameter(torch.empty(ensemble_size, out_features))
        self.bias = nn.Parameter(torch.empty(ensemble_size, out_features))
        self._first_scaling = first_scaling
        self._chunks = chunks
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Draw the weights as ``tabm`` does with ``tabm_init=True``.

        ``weight`` and ``bias`` are uniform in ``±1/sqrt(in_features)``, the bias equal
        in every member; ``r`` is random in the first layer (one scale per member and
        chunk) and 1 in the others; ``s`` is 1.
        """
        bound = self.weight.shape[1] ** -0.5
        nn.init.uniform_(self.weight, -bound, bound)
        if self._first_scaling is None:
            nn.init.ones_(self.r)
        else:
            assert self._chunks is not None
            init_scaling_(self.r, self._first_scaling, self._chunks)
        nn.init.ones_(self.s)
        bias = nn.init.uniform_(torch.empty(self.bias.shape[1]), -bound, bound)
        self.bias.copy_(bias)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer of each member to its input."""
        return (x * self.r) @ self.weight.T * self.s + self.bias

    def extra_repr(self) -> str:
        """Return the sizes shown by ``repr``."""
        out_features, in_features = self.weight.shape
        return (
            f"in_features={in_features}, out_features={out_features}, "
            f"ensemble_size={self.r.shape[0]}"
        )
