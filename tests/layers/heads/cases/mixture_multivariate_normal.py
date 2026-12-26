"""The cases of the heads in ``kleros.layers.heads.mixture_multivariate_normal``."""

import numpy as np
import torch.distributions as td

import kleros
from cases._case import Case, _mixture_cdf


def _cases() -> list[Case]:
    out: list[Case] = []
    for size, k in ((2, 1), (3, 3)):
        out.append(
            Case(
                kleros.layers.MixtureMultivariateNormalDiag,
                {"event_shape": (size,), "num_components": k},
                lambda p: td.MixtureSameFamily(
                    td.Categorical(logits=p["logits"]),
                    td.Independent(
                        td.Normal(p["loc"].movedim(-1, -2), p["scale"].movedim(-1, -2)), 1
                    ),
                ),
                lambda p, y: _mixture_cdf({**p, "logits": p["logits"][..., None, :]}, y),
                None,
                False,
                ref_sf=lambda p, y: 1 - _mixture_cdf(p, y),
                extra={
                    "marginal": lambda p: {
                        **p,
                        "logits": np.broadcast_to(p["logits"][..., None, :], p["loc"].shape),
                    }
                },
            )
        )
    return out


CASES = _cases()
