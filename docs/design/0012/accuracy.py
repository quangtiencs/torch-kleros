"""A1: error of the kernel estimate. A2: float32 error of the features far from 0."""

import json
import math
import sys

import torch

from proto import RFF

torch.set_default_dtype(torch.float64)


def a1() -> dict:
    """RMS error of phi(x)·phi(x') against exp(-d² / 2), by distance d."""
    out = {}
    D, draws = 8, 200
    for d in (0.0, 0.5, 1.0, 2.0, 3.0):
        x = torch.zeros(1, D)
        y = torch.zeros(1, D)
        y[0, 0] = d
        k = math.exp(-0.5 * d * d)
        for R in (64, 256, 1024):
            for paired in (True, False):
                err = []
                for seed in range(draws):
                    g = torch.Generator().manual_seed(seed)
                    f = RFF(D, R, 1.0, paired=paired, unit_norm=True, generator=g).double()
                    err.append(float((f(x) * f(y)).sum()) - k)
                rms = torch.tensor(err).pow(2).mean().sqrt().item()
                out[f"d={d} R={R} {'paired' if paired else 'phase'}"] = rms
    return out


def a2() -> dict:
    """Largest float32 error of a feature, with and without subtracting the mean."""
    out = {}
    D, R = 64, 512
    for offset in (0.0, 10.0, 250.0, 1e4):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(4096, D, generator=g) + offset
        ell = math.sqrt(2 * D)  # the mean pairwise distance of the rows
        for name, loc in (("plain", None), ("centred", x.mean(0))):
            g = torch.Generator().manual_seed(1)
            f = RFF(D, R, ell, unit_norm=True, loc=loc, generator=g)
            want = f.double()(x)
            got = f.float()(x.float()).double()
            out[f"offset={offset:g} {name}"] = float((got - want).abs().max())
    return out


if __name__ == "__main__":
    results = {"A1": a1(), "A2": a2()}
    with open(sys.argv[1], "w") as fh:
        json.dump(results, fh, indent=1)
    for key, table in results.items():
        print(key)
        for name, value in table.items():
            print(f"  {name:32s} {value:.3g}")
