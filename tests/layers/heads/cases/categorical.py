"""The cases of the heads in ``kleros.layers.heads.categorical``."""

import torch.distributions as td

import kleros
from cases._case import Case


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentCategorical,
                {"event_shape": e, "num_categories": 4},
                lambda p: td.Categorical(logits=p["logits"]),
                None,
                None,
                False,
                discrete=True,
                nominal=True,
            ),
        ]
    out.append(
        Case(
            kleros.layers.IndependentCategorical,
            {"event_shape": (2,), "num_categories": 3, "temperature": 0.4},
            lambda p: td.Categorical(logits=p["logits"]),
            None,
            None,
            False,
            discrete=True,
            nominal=True,
        )
    )
    return out


CASES = _cases()
