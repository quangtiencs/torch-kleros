"""Accuracy of the von Mises quantiles: Newton (design 0023, D1) against 30 bisection steps.

``python vonmises.py`` prints ``max |F(Q(q)) - q|`` with ``F`` the float64 cdf, over 703
concentrations from 1e-8 to 1e7 and 310 levels (random, and the extremes of noise), for
the library's quantile and for 30 bisection steps of the cdf, the method before 0023; and
float32 percentiles below the switch, with the float64 root rounded to float32 as the
floor. Writes ``results/vonmises.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from kleros import _math

RESULTS = Path(__file__).parent / "results"


def main() -> None:
    """Measure both methods and write the results."""
    torch.manual_seed(0)
    ks = torch.cat(
        [
            torch.logspace(-8, math.log10(49.999), 600),
            torch.tensor([49.9999, 50.0, 50.0001]),
            torch.logspace(math.log10(50), 7, 100),
        ]
    ).double()
    out: dict[str, dict[str, float]] = {}
    for dtype in (torch.float64, torch.float32):
        fi = torch.finfo(dtype)
        extremes = [fi.tiny, 1e-30, 1e-12, 1e-9, 1e-6, 1e-3, 1 - 1e-3, 1 - 1e-6]
        extremes += [1 - fi.eps / 2, 1 - fi.eps]
        q = torch.cat([torch.tensor(extremes), torch.rand(300, dtype=torch.float64)]).to(dtype)
        k = ks.to(dtype)[:, None].expand(-1, len(q))
        qq = q.expand_as(k)
        newton = _math.vonmises_quantile(k, qq, _math.ndtri(qq, 1 - qq))
        lo = torch.full_like(k, -math.pi)
        bisect = _math.bisect(_math.vonmises_cdf_at(k), lo, -lo, qq, 30)
        cdf = _math.vonmises_cdf_at(k.double())
        small = ks[:, None].expand_as(k) < _math.VONMISES_SWITCH
        row: dict[str, float] = {}
        for name, d in (("newton", newton), ("bisection_30", bisect)):
            err = (cdf(d.double()) - qq.double()).abs()
            row[f"{name}_small_max"] = err[small].max().item()
            row[f"{name}_large_max"] = err[~small].max().item()
            if dtype == torch.float32:
                e = err[small]
                for p in (0.5, 0.99, 0.999):
                    row[f"{name}_small_p{p}"] = e.quantile(p).item()
        if dtype == torch.float32:
            k64, q64 = k.double(), qq.double()
            root = _math.vonmises_quantile(k64, q64, _math.ndtri(q64, 1 - q64)).float()
            floor = (cdf(root.double()) - q64).abs()[small]
            for p in (0.5, 0.99, 0.999):
                row[f"rounded_root_small_p{p}"] = floor.quantile(p).item()
            row["rounded_root_small_max"] = floor.max().item()
        out[str(dtype)] = row
        print(dtype, json.dumps({key: f"{v:.2e}" for key, v in row.items()}))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "vonmises.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
