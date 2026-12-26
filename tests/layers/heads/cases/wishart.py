"""The cases of the heads in ``kleros.layers.heads.wishart``."""

import torch
import torch.distributions as td

import kleros
from cases._case import Case, _no_cdf


def _cases() -> list[Case]:
    out: list[Case] = []
    for shape, df in (((2, 2), 5.0), ((3, 3), 6.0)):
        out.append(
            Case(
                kleros.layers.Wishart,
                {"event_shape": shape, "df": df},
                lambda p, df=df: td.Wishart(
                    df=torch.full(
                        p["scale_tril"].shape[:-2],
                        df,
                        dtype=p["scale_tril"].dtype,
                        device=p["scale_tril"].device,
                    ),
                    scale_tril=p["scale_tril"],
                ),
                _no_cdf,
                None,
                False,
                matrix=True,
            )
        )
    return out


CASES = _cases()
