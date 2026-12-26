"""The cases of the heads in ``kleros.layers.last_layer.classification``."""

import math

import torch
import torch.distributions as td

import kleros
from cases._case import Case, Params


def _mean_field_logits(p: Params) -> torch.Tensor:
    """The mean-field logits of design 0002: logits / sqrt(1 + (pi/8) K/(K-1) v)."""
    k = p["logits"].shape[-1]
    v = p["epistemic_scale"] ** 2
    return p["logits"] / torch.sqrt(1 + math.pi / 8 * k / (k - 1) * v)[..., None]


def _cases() -> list[Case]:
    out: list[Case] = []
    for kwargs in (
        {"in_features": 5, "num_categories": 3, "event_shape": ()},
        {"in_features": 4, "num_categories": 4, "event_shape": (2,), "covariance": "diagonal"},
    ):
        out.append(
            Case(
                kleros.layers.VariationalDiscriminativeClassificationCategorical,
                kwargs,
                lambda p: td.Categorical(logits=_mean_field_logits(p)),
                None,
                None,
                False,
                discrete=True,
                nominal=True,
                last_layer=True,
            )
        )
    out.append(
        Case(
            kleros.layers.VariationalGenerativeClassificationCategorical,
            {"in_features": 5, "num_categories": 3},
            lambda p: td.Categorical(logits=p["logits"]),
            None,
            None,
            False,
            discrete=True,
            nominal=True,
            last_layer=True,
        )
    )
    for kwargs in (
        {"in_features": 5, "num_categories": 3, "num_inducing": 7},
        {
            "in_features": 4,
            "num_categories": 2,
            "num_inducing": 4,
            "kernel": "matern52",
            "expected_nll": "delta",
        },
    ):
        out.append(
            Case(
                kleros.layers.SparseGPClassificationCategorical,
                kwargs,
                lambda p: td.Categorical(logits=_mean_field_logits(p)),
                None,
                None,
                False,
                discrete=True,
                nominal=True,
                last_layer=True,
            )
        )
    return out


CASES = _cases()
