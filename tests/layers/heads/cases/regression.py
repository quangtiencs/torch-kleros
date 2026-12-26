"""The cases of the heads in ``kleros.layers.last_layer.regression``."""

import numpy as np
import torch
import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _predictive_scale(p):
    """sqrt(noise^2 + epistemic^2), for tensors or numpy arrays."""
    if isinstance(p["noise_scale"], torch.Tensor):
        return torch.sqrt(p["noise_scale"] ** 2 + p["epistemic_scale"] ** 2)
    return np.sqrt(p["noise_scale"] ** 2 + p["epistemic_scale"] ** 2)


def _cases() -> list[Case]:
    out: list[Case] = []
    for kwargs in (
        {"in_features": 5, "event_shape": ()},
        {"in_features": 4, "event_shape": (3,), "shared_covariance": False},
        {"in_features": 4, "event_shape": (2,), "covariance": "diagonal"},
    ):
        out.append(
            Case(
                kleros.layers.VariationalRegressionNormal,
                kwargs,
                lambda p: td.Normal(p["loc"], _predictive_scale(p)),
                lambda p, y: stats.norm.cdf(y, p["loc"], _predictive_scale(p)),
                lambda p, q: stats.norm.ppf(q, p["loc"], _predictive_scale(p)),
                True,
                last_layer=True,
            )
        )
    for kwargs in (
        {"in_features": 5, "event_shape": (), "num_inducing": 7},
        {"in_features": 4, "event_shape": (2,), "num_inducing": 3, "kernel": "matern32"},
    ):
        out.append(
            Case(
                kleros.layers.SparseGPRegressionNormal,
                kwargs,
                lambda p: td.Normal(p["loc"], _predictive_scale(p)),
                lambda p, y: stats.norm.cdf(y, p["loc"], _predictive_scale(p)),
                lambda p, q: stats.norm.ppf(q, p["loc"], _predictive_scale(p)),
                True,
                last_layer=True,
            )
        )
    # df = 2 a0 + num_train / kl_weight = 2 + 8 = 10.
    out.append(
        Case(
            kleros.layers.VariationalRegressionStudentT,
            {"in_features": 5, "num_train": 8, "event_shape": (2,)},
            lambda p: td.StudentT(10.0, p["loc"], _predictive_scale(p)),
            lambda p, y: stats.t.cdf(y, 10.0, p["loc"], _predictive_scale(p)),
            lambda p, q: stats.t.ppf(q, 10.0, p["loc"], _predictive_scale(p)),
            True,
            last_layer=True,
        )
    )
    return out


CASES = _cases()
