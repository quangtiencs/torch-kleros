"""The cases of the heads in ``kleros.layers.heads.beta``."""

import torch.distributions as td
from scipy import stats

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentBeta,
                {"event_shape": e},
                lambda p: td.Beta(
                    p["proportion"] * p["concentration"],
                    (1 - p["proportion"]) * p["concentration"],
                ),
                lambda p, y: stats.beta.cdf(
                    y,
                    p["proportion"] * p["concentration"],
                    (1 - p["proportion"]) * p["concentration"],
                ),
                None,
                False,
                positive_support=True,
                support_end=1.0,
                quantile_tol=1e-4,
                # A small beta puts mass within 2^-52 of 1, where float64 rounds the draws
                # and log_prob misses the peak of the density.
                mc_valid=lambda p: (
                    stats.beta.cdf(
                        2.0**-52,
                        (1 - p["proportion"]) * p["concentration"],
                        p["proportion"] * p["concentration"],
                    )
                    < 1e-4
                ),
            ),
        ]
    return out


CASES = _cases()
