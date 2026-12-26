"""The cases of the heads in ``kleros.layers.heads.mixture_normal``."""

import torch.distributions as td

import kleros
from cases._case import Case, Params, _mixture_cdf


def _mixture_reference(p: Params) -> td.Distribution:
    return td.MixtureSameFamily(td.Categorical(logits=p["logits"]), td.Normal(p["loc"], p["scale"]))


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentMixtureNormal,
                {"event_shape": e, "num_components": 3},
                _mixture_reference,
                _mixture_cdf,
                None,
                False,
            ),
        ]
    return out


CASES = _cases()
