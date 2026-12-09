"""Shared checks of the right-censored survival heads."""

import torch
from torch import Tensor

from kleros._typing import Params


def check_uncensored(name: str, uncensored: float | Tensor | None) -> None:
    """Raise ``ValueError`` unless ``uncensored`` is ``None`` or 0/1 indicators."""
    if uncensored is None:
        return
    t = torch.as_tensor(uncensored, dtype=torch.float64)
    if not bool(torch.isfinite(t).all()) or not bool(((t == 0) | (t == 1)).all()):
        raise ValueError(
            f"{name} needs uncensored indicators in {{0, 1}} (1 = observed at y, "
            f"0 = right-censored at y), got {t.flatten()[:4].tolist()}"
        )


def valid_indicator(p: Params) -> Tensor:
    """Return where ``uncensored`` is 0 or 1."""
    u = p["uncensored"]
    return (u == 0) | (u == 1)


def uncensored_warnings(head: str, p: Params, observed: Tensor) -> list[str]:
    """Warn when no observed target of the batch is right-censored.

    The constructor default ``uncensored=1.0`` serves predictions without an input; a
    training call that forgets ``head(raw, uncensored=...)`` falls back to it and treats
    every censoring time as an observed time, without an error.
    """
    if not bool(observed.any()) or not bool((p["uncensored"][observed] == 1).all()):
        return []
    return [
        f"every observed target in this batch of {head} has uncensored=1, which is also "
        "the constructor default: if some targets are right-censored, pass their "
        "indicators with head(raw, uncensored=uncensored), one value per target; if none "
        "is censored, the uncensored head (IndependentWeibull, IndependentLogNormal) fits "
        "the same model"
    ]
