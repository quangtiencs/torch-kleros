"""select_members_: keep a subset of the members in every ensemble module of a model."""

from collections.abc import Sequence
from typing import TypeVar

import torch
from torch import Tensor, nn

from kleros.layers.ensemble._base import BatchEnsembleLinear, ElementwiseScaling
from kleros.layers.ensemble.linear import LinearEnsemble
from kleros.layers.ensemble.tabm import TabMBackbone
from kleros.layers.heads.ensemble_average import EnsembleAverageDistribution

M = TypeVar("M", bound=nn.Module)


@torch.no_grad()
def select_members_(model: M, indices: Sequence[int] | Tensor) -> M:
    """Keep only the given members in every ensemble module of ``model``, in place.

    Slices every :class:`~kleros.layers.TabMBackbone` and
    :class:`~kleros.layers.LinearEnsemble` of ``model`` along the member dim, with the
    same ``indices`` for all of them, so that each member keeps its own backbone and
    output layer, and sets ``ensemble_size`` of every
    :class:`~kleros.layers.EnsembleAverageDistribution`. Member ``j`` of the result is
    member ``indices[j]`` of the full model.
    Serving cost then drops in proportion; calling it is optional, and a model that is
    not pruned serves the full ensemble.

    Read more in the :ref:`User Guide <tabm>`.

    Parameters
    ----------
    model : torch.nn.Module
        The trained model, or a single ensemble module.
    indices : sequence of int or Tensor of shape (m,)
        The members to keep, distinct, in ``[0, ensemble_size)``. Choose them on
        held-out validation data, never on the training rows, where the members that
        overfit look best and the members agree more than on new data.

    Returns
    -------
    torch.nn.Module
        ``model``, with ``m`` members.

    Raises
    ------
    ValueError
        If ``model`` has no ensemble module, its ensemble modules and
        :class:`~kleros.layers.EnsembleAverageDistribution` heads have different
        ``ensemble_size``, or ``indices`` is empty, repeats a member or is out of range.

    See Also
    --------
    TabMBackbone : The backbone it slices.
    LinearEnsemble : The output layer it slices.

    Notes
    -----
    The parameters are replaced by new, smaller ones: build the optimizer again if
    training continues. The ``state_dict`` then has the shapes of an ensemble of ``m``
    members and loads into the same model built with ``ensemble_size=m``.

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> backbone = kleros.layers.TabMBackbone(
    ...     in_features=6, ensemble_size=8, hidden_size=16
    ... )
    >>> proj = kleros.layers.LinearEnsemble(
    ...     in_features=16, out_features=head.input_size, ensemble_size=8
    ... )
    >>> model = nn.Sequential(backbone, proj, head).eval()
    >>> x = torch.randn(5, 6)
    >>> full = model(x)["loc"]
    >>> model = kleros.layers.select_members_(model, [6, 1, 3])
    >>> model(x)["loc"].shape
    torch.Size([5, 3, 1])
    >>> torch.allclose(model(x)["loc"], full[:, [6, 1, 3]])
    True
    """
    modules = [m for m in model.modules() if isinstance(m, TabMBackbone | LinearEnsemble)]
    if not modules:
        raise ValueError(
            f"select_members_ found no TabMBackbone or LinearEnsemble in {type(model).__name__}; "
            "pass the model that holds the ensemble"
        )
    heads = [m for m in model.modules() if isinstance(m, EnsembleAverageDistribution)]
    sizes = {m.ensemble_size for m in [*modules, *heads]}
    if len(sizes) > 1:
        found = ", ".join(
            f"{type(m).__name__}(ensemble_size={m.ensemble_size})" for m in [*modules, *heads]
        )
        raise ValueError(
            f"select_members_ needs every ensemble module of the model to have the same "
            f"ensemble_size, got {found}; build them with one ensemble_size"
        )
    (k,) = sizes
    keep = _check_indices(indices, k)
    index = torch.tensor(keep, dtype=torch.long)
    for module in modules:
        for sub in module.modules():
            if isinstance(sub, BatchEnsembleLinear):
                for name in ("r", "s", "bias"):
                    _slice(sub, name, index)
            elif isinstance(sub, ElementwiseScaling | LinearEnsemble):
                _slice(sub, "weight", index)
                if getattr(sub, "bias", None) is not None:
                    _slice(sub, "bias", index)
        module.ensemble_size = len(keep)
    for head in heads:
        head.ensemble_size = len(keep)
    return model


def _slice(module: nn.Module, name: str, index: Tensor) -> None:
    param = getattr(module, name)
    new = param.detach().index_select(0, index.to(param.device)).clone()
    setattr(module, name, nn.Parameter(new, requires_grad=param.requires_grad))


def _check_indices(indices: object, k: int) -> list[int]:
    if isinstance(indices, Tensor):
        if indices.ndim != 1 or indices.dtype.is_floating_point or indices.dtype == torch.bool:
            raise ValueError(
                "select_members_ needs indices as a 1-D integer tensor or a sequence of "
                f"ints, got a tensor of shape {list(indices.shape)} and dtype {indices.dtype}"
            )
        keep = [int(i) for i in indices.tolist()]
    elif (
        isinstance(indices, Sequence)
        and not isinstance(indices, str)
        and all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
    ):
        keep = [int(i) for i in indices]
    else:
        raise ValueError(f"select_members_ needs indices as a sequence of ints, got {indices!r}")
    if not keep:
        raise ValueError("select_members_ needs at least one member to keep, got no indices")
    bad = [i for i in keep if not 0 <= i < k]
    if bad:
        raise ValueError(
            f"select_members_ got indices {bad} outside [0, {k}) for an ensemble of {k} members"
        )
    if len(set(keep)) != len(keep):
        repeated = sorted({i for i in keep if keep.count(i) > 1})
        raise ValueError(
            f"select_members_ got members {repeated} more than once; pass distinct indices "
            "(a repeated member would count twice in the ensemble)"
        )
    return keep
