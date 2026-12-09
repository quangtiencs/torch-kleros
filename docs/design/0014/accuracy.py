"""A: error of the kernel estimate of random Fourier features, by kernel and draw.

A1: mean squared error of phi(x)^T phi(x') against the kernel, independent against
orthogonal frequencies, over the input dim D, the number of outputs R and the distance
|x - x'| (in lengthscales); the bias of each, which must be 0. A2: the R that a Matérn
kernel needs to match the error of the RBF at R = 512.
"""

import json
import sys

import torch

from proto import KINDS, frequencies, kernel

TRIALS = 300
DISTANCES = (0.25, 0.5, 1.0, 2.0, 4.0)


def errors(D: int, R: int, kind: str, orthogonal: bool, g: torch.Generator) -> dict:
    # A fixed random direction per trial; the estimate at distance t is mean cos(t w.u).
    sq, bias = {t: 0.0 for t in DISTANCES}, {t: 0.0 for t in DISTANCES}
    for _ in range(TRIALS):
        u = torch.randn(D, generator=g, dtype=torch.float64)
        u = u / u.norm()
        proj = frequencies(R // 2, D, kind, orthogonal, g) @ u
        for t in DISTANCES:
            e = float(torch.cos(t * proj).mean() - kernel(torch.tensor(t * t), kind))
            sq[t] += e * e / TRIALS
            bias[t] += e / TRIALS
    return {"mse": sq, "bias": bias}


if __name__ == "__main__":
    out: dict = {"A1": {}, "A2": {}}
    g = torch.Generator().manual_seed(0)
    for kind in KINDS:
        for D in (1, 2, 4, 8, 16, 64, 256):
            for R in (128, 512, 2048):
                row = {o: errors(D, R, kind, o == "orthogonal", g) for o in ("iid", "orthogonal")}
                key = f"{kind} D={D} R={R}"
                out["A1"][key] = row
                ratio = [row["orthogonal"]["mse"][t] / row["iid"]["mse"][t] for t in DISTANCES]
                worst_bias = max(
                    abs(row[o]["bias"][t]) for o in row for t in DISTANCES
                )
                print(f"{key:26s} mse iid " + " ".join(
                    f"{row['iid']['mse'][t]:.1e}" for t in DISTANCES
                ) + "  orth/iid " + " ".join(f"{r:.2f}" for r in ratio)
                  + f"  |bias| <= {worst_bias:.1e}", flush=True)  # fmt: skip
    # A2: mean MSE over distances 0.25..2 at D=8, against R.
    for kind in KINDS:
        for R in (512, 1024, 2048, 4096, 8192):
            for o in ("iid", "orthogonal"):
                e = errors(8, R, kind, o == "orthogonal", g)["mse"]
                out["A2"][f"{kind} R={R} {o}"] = sum(e[t] for t in DISTANCES[:4]) / 4
        print("A2", kind, {k: f"{v:.1e}" for k, v in out["A2"].items() if k.startswith(kind)})
    with open(sys.argv[1], "w") as fh:
        json.dump(out, fh, indent=1)
