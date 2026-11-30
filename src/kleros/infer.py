"""Inference with Bayesian modules: Monte Carlo sampling, predictions and the KL term."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn

from kleros.layers.bayesian._base import BayesianModule

__all__ = ["kl_divergence", "mc_predict", "mc_sample"]


def _bayesian_modules(model: nn.Module) -> list[BayesianModule]:
    if not isinstance(model, nn.Module):
        raise TypeError(f"expected an nn.Module, got {type(model).__name__}")
    return [m for m in model.modules() if isinstance(m, BayesianModule)]


@contextmanager
def mc_sample(model: nn.Module) -> Iterator[nn.Module]:
    """Make every Bayesian module of ``model`` sample, also in ``eval`` mode.

    On exit, each module's previous state is restored, even after an error. Modules that
    are not Bayesian, and their ``training`` flags (dropout, batch norm), are untouched.

    Read more in the :ref:`User Guide <bayesian>`.

    Parameters
    ----------
    model : nn.Module
        The model whose Bayesian modules sample.

    Yields
    ------
    nn.Module
        ``model`` itself.

    Raises
    ------
    TypeError
        If ``model`` is not an :class:`torch.nn.Module`.

    See Also
    --------
    mc_predict : Several sampled forward passes, stacked.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> layer = kleros.layers.BayesianLinear(in_features=2, out_features=1).eval()
    >>> x = torch.ones(1, 2)
    >>> with kleros.infer.mc_sample(layer):
    ...     a, b = layer(x), layer(x)
    >>> bool(a.equal(b)), layer.sampling
    (False, False)
    """
    modules = _bayesian_modules(model)
    previous = [m._mc_sample for m in modules]
    try:
        for m in modules:
            m._mc_sample = True
        yield model
    finally:
        for m, flag in zip(modules, previous, strict=True):
            m._mc_sample = flag


def mc_predict(model: nn.Module, *inputs: Tensor, num_samples: int) -> dict[str, Tensor] | Tensor:
    """Run ``model`` ``num_samples`` times with sampled weights and stack the outputs.

    Each pass draws new weights from the posterior, inside :func:`mc_sample`. For a model
    that ends in a head the result is the head's distribution parameters with a new leading
    dim, ``[num_samples, B..., ...]``; :meth:`~kleros.layers.DistributionHead.sample` on it
    gives draws of the predictive distribution, and the spread across the leading dim is
    the epistemic uncertainty. Gradients are recorded only if the caller records them.

    Read more in the :ref:`User Guide <bayesian>`.

    Parameters
    ----------
    model : nn.Module
        A model with at least one Bayesian module.
    *inputs : Tensor
        The positional inputs of ``model``.
    num_samples : int
        Number of forward passes, at least 1.

    Returns
    -------
    dict of str to Tensor or Tensor
        The stacked outputs: a dict when ``model`` returns one, otherwise a tensor.

    Raises
    ------
    ValueError
        If ``num_samples`` is not a positive int, or ``model`` has no Bayesian module that
        samples its weights (none, or only last-layer heads), so that every pass would
        return the same prediction.
    TypeError
        If ``model`` is not an :class:`torch.nn.Module`, or returns neither a tensor nor a
        dict of tensors.

    See Also
    --------
    mc_sample : The context that makes the Bayesian modules sample.

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> model = nn.Sequential(kleros.layers.BayesianLinear(in_features=3, out_features=2), head)
    >>> params = kleros.infer.mc_predict(model.eval(), torch.randn(5, 3), num_samples=10)
    >>> params["loc"].shape
    torch.Size([10, 5, 1])
    >>> head.sample(params, (4,)).shape  # 4 draws per weight sample
    torch.Size([4, 10, 5, 1])
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError(f"mc_predict needs an int num_samples >= 1, got {num_samples!r}")
    modules = _bayesian_modules(model)
    if not modules:
        raise ValueError(
            f"mc_predict found no Bayesian module in {type(model).__name__}, so every pass "
            "would give the same prediction; use a layer such as "
            "kleros.layers.BayesianLinear, or call the model once"
        )
    if not any(m._samples_weights for m in modules):
        names = sorted({type(m).__name__ for m in modules})
        raise ValueError(
            f"mc_predict found only last-layer heads ({', '.join(names)}) in "
            f"{type(model).__name__}; they integrate over their posterior in closed form, so "
            "every pass would give the same prediction: call the model once"
        )
    with mc_sample(model):
        outputs = [model(*inputs) for _ in range(num_samples)]
    first = outputs[0]
    if isinstance(first, Tensor):
        return torch.stack(outputs)
    if isinstance(first, dict) and all(isinstance(v, Tensor) for v in first.values()):
        return {k: torch.stack([o[k] for o in outputs]) for k in first}
    raise TypeError(
        f"mc_predict stacks tensors or dicts of tensors, but {type(model).__name__} returned "
        f"{type(first).__name__}"
    )


def kl_divergence(model: nn.Module) -> Tensor:
    """Return the sum of :meth:`~kleros.layers.BayesianModule.kl` over ``model``.

    The KL term of the evidence lower bound for all of the model's weight posteriors.
    Recomputed on every call.

    Read more in the :ref:`User Guide <bayesian>`.

    Parameters
    ----------
    model : nn.Module
        The model.

    Returns
    -------
    Tensor
        A scalar, at least float32; 0 for a model without Bayesian modules.

    Raises
    ------
    TypeError
        If ``model`` is not an :class:`torch.nn.Module`.

    See Also
    --------
    kleros.losses.ELBOLoss : Adds this term, scaled by the training set size, to the NLL.

    Examples
    --------
    >>> import torch.nn as nn
    >>> import kleros
    >>> model = nn.Sequential(kleros.layers.BayesianLinear(in_features=3, out_features=2))
    >>> kleros.infer.kl_divergence(model).shape
    torch.Size([])
    """
    modules = _bayesian_modules(model)
    if not modules:
        return torch.zeros(())
    total = modules[0].kl()
    for m in modules[1:]:
        total = total + m.kl()
    return total
