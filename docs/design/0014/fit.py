"""B: fit of the three kernels, sparse GP head and random Fourier features.

Tasks (3 seeds each, Adam, 3000 steps, batch 128):
B1 toy raw: two clusters in one dim, a smooth sum of cosines (design 0012, B1).
B2 smooth8 raw: a draw of an RBF Gaussian process in eight dims (design 0012, B2).
B3 rough8 raw: a draw of a Matérn-3/2 Gaussian process in eight dims.
B4 kinks8 raw: a fixed function of eight dims with kinks and one jump.
B5 ihdp raw: IHDP factual outcome from treatment and 25 covariates (replications 1-3,
   the split of design 0006, G4; "shift" is its held-out covariate shift).
B6 toy backbone: B1 behind a backbone of spectral layers, trained jointly.

Models: "gp <kind>" the sparse GP head (M = 50, 20 behind the backbone); "rff <kind>
<draw> R=<R>" RandomFourierFeatures (lengthscale trained, started at the mean distance)
under VariationalRegressionNormal(prior_scale=1.0).
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import kleros
from proto import KINDS, GPReg, frequencies, gp_head, mean_pairwise_distance, rff

STEPS = 3000
SEEDS = int(os.environ.get("SEEDS", "3"))


def toy(seed: int) -> dict:
    rng = np.random.RandomState(2)
    frequency = torch.tensor(rng.randn(30), dtype=torch.float32)
    phase = torch.tensor(rng.rand(30) * 2 * math.pi, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)

    def truth(x):
        return torch.cos(frequency * x + phase).sum(-1, keepdim=True)

    def inputs(n):
        side = torch.where(torch.rand(n, 1, generator=g) < 0.5, -5.0, 5.0)
        return side + torch.randn(n, 1, generator=g).clamp(-2, 2)

    x, xt = inputs(1000), inputs(1000)
    return {
        "x": x, "y": truth(x) + 0.05 * torch.randn(1000, 1, generator=g),
        "xt": xt, "yt": truth(xt) + 0.05 * torch.randn(1000, 1, generator=g),
        "regions": {
            "near": xt,
            "gap": 4 * torch.rand(1000, 1, generator=g) - 2,
            "far": torch.where(torch.rand(1000, 1, generator=g) < 0.5, -1.0, 1.0)
            * (9 + 6 * torch.rand(1000, 1, generator=g)),
        },
    }  # fmt: skip


def draw8(seed: int, kind: str, n: int = 2000, ell: float = 1.5) -> dict:
    """A draw of a GP of the given kernel: 4096 random features, a fixed function."""
    g = torch.Generator().manual_seed(seed)
    D = 8
    x, xt = torch.randn(n, D, generator=g), torch.randn(1000, D, generator=g)
    far = 6.0 * torch.nn.functional.normalize(torch.randn(1000, D, generator=g), dim=-1)
    w = frequencies(4096, D, kind, False, g) / ell
    b = torch.rand(4096, generator=g, dtype=torch.float64) * 2 * math.pi
    coef = torch.randn(4096, generator=g, dtype=torch.float64)

    def truth(v):
        return (math.sqrt(2 / 4096) * torch.cos(v.double() @ w.T + b) @ coef).float()[:, None]

    return {
        "x": x, "y": truth(x) + 0.1 * torch.randn(n, 1, generator=g),
        "xt": xt, "yt": truth(xt) + 0.1 * torch.randn(1000, 1, generator=g),
        "regions": {"near": xt, "far": far},
    }  # fmt: skip


def kinks8(seed: int, n: int = 2000) -> dict:
    g = torch.Generator().manual_seed(seed)
    D = 8
    x, xt = torch.randn(n, D, generator=g), torch.randn(1000, D, generator=g)
    far = 6.0 * torch.nn.functional.normalize(torch.randn(1000, D, generator=g), dim=-1)

    def truth(v):
        f = (
            v[:, 0].abs()
            + torch.maximum(v[:, 1], v[:, 2])
            - torch.relu(v[:, 3] + v[:, 4])
            + 0.5 * (v[:, 5] > 0).float()
            + 0.3 * v[:, 6] * v[:, 7]
        )
        return f[:, None]

    return {
        "x": x, "y": truth(x) + 0.1 * torch.randn(n, 1, generator=g),
        "xt": xt, "yt": truth(xt) + 0.1 * torch.randn(1000, 1, generator=g),
        "regions": {"near": xt, "far": far},
    }  # fmt: skip


def ihdp(seed: int) -> dict:
    rep = seed + 1
    a = np.loadtxt(os.path.expanduser(f"~/.cache/kleros/IHDP/ihdp_npci_{rep}.csv"), delimiter=",")
    t, y, x = a[:, 0:1], a[:, 1:2], a[:, 5:]
    X = np.concatenate([t, x], 1)
    shift = x[:, 0] > np.quantile(x[:, 0], 0.85)
    rng = np.random.RandomState(rep)
    rest = np.where(~shift)[0]
    rng.shuffle(rest)
    nte = int(0.2 * len(rest))
    te, tr = rest[:nte], rest[nte:]
    T = lambda v: torch.tensor(v, dtype=torch.float32)  # noqa: E731
    return {
        "x": T(X[tr]), "y": T(y[tr]), "xt": T(X[te]), "yt": T(y[te]),
        "regions": {"near": T(X[te]), "shift": T(X[shift])},
        "extra_test": {"shift": (T(X[shift]), T(y[shift]))},
    }  # fmt: skip


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = kleros.layers.SpectralLinear(
            in_features=width, out_features=width, coeff=0.95
        )

    def forward(self, x):
        return x + torch.relu(self.linear(x))


def backbone(D: int) -> nn.Module:
    first = kleros.layers.SpectralLinear(in_features=D, out_features=128, coeff=0.95)
    return nn.Sequential(first, *[Block(128) for _ in range(4)])


def run(data: dict, name: str, seed: int, body: bool) -> dict:
    torch.manual_seed(seed)
    x, y = data["x"], data["y"]
    trunk = backbone(x.shape[1]) if body else nn.Identity()
    with torch.no_grad():
        feats = trunk(x)
    D = feats.shape[-1]
    model_kind, kind, *opts = name.split()
    opts = dict(o.split("=") for o in opts)
    lr = 1e-3 if body else 1e-2
    if model_kind == "rff":
        R = int(opts.get("R", 512))
        layer = rff(D, R, kind, opts["draw"] == "orth", 100 + seed)
        layer.estimate_lengthscale_(feats, generator=torch.Generator().manual_seed(seed))
        head = kleros.layers.VariationalRegressionNormal(
            in_features=R, event_shape=1, prior_scale=1.0
        )
        model = nn.Sequential(trunk, layer, head)
    else:
        M = 20 if body else 50
        head = gp_head(GPReg, kind, in_features=D, event_shape=1, num_inducing=min(M, len(y)))
        head.init_inducing_(feats, generator=torch.Generator().manual_seed(seed))
        layer = head
        model = nn.Sequential(trunk, head)
    head.estimate_target_stats_(y)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y), validate=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    for _ in range(STEPS):
        batch = torch.randint(0, len(y), (128,), generator=g)
        optimizer.zero_grad()
        loss_fn(model(x[batch]), y[batch]).backward()
        optimizer.step()
    seconds = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        p = model(data["xt"])
        out = {
            "nll": float(-head.log_prob(p, data["yt"]).mean()),
            "rmse": float((head.mean(p) - data["yt"]).pow(2).mean().sqrt()),
            "seconds": seconds,
            "lengthscale": float(layer.lengthscale if model_kind == "rff" else head._lengthscale()),
        }
        for region, xs in data["regions"].items():
            out[f"std_{region}"] = float(head.epistemic_stddev(model(xs)).median())
        for region, (xs, ys) in data.get("extra_test", {}).items():
            q = model(xs)
            out[f"nll_{region}"] = float(-head.log_prob(q, ys).mean())
            out[f"rmse_{region}"] = float((head.mean(q) - ys).pow(2).mean().sqrt())
    return out


GP = [f"gp {k}" for k in KINDS]
RFF512 = [f"rff {k} draw={d} R=512" for k in KINDS for d in ("iid", "orth")]
RFF128 = [f"rff {k} draw={d} R=128" for k in KINDS for d in ("iid", "orth")]
TASKS = {
    "B1 toy raw": (toy, False, GP + RFF512),
    "B2 smooth8 raw": (lambda s: draw8(s, "rbf"), False, GP + RFF512 + RFF128),
    "B3 rough8 raw": (lambda s: draw8(s, "matern32"), False, GP + RFF512 + RFF128),
    "B4 kinks8 raw": (kinks8, False, GP + RFF512 + RFF128),
    "B5 ihdp raw": (ihdp, False, GP + RFF512),
    "B6 toy backbone": (toy, True, GP + [f"rff {k} draw=orth R=128" for k in KINDS]),
}

if __name__ == "__main__":
    path, threads, select = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    torch.set_num_threads(threads)
    try:
        with open(path) as fh:
            results = json.load(fh)
    except FileNotFoundError:
        results = {}
    for task, (make, body, names) in TASKS.items():
        if select and not any(task.startswith(s) for s in select):
            continue
        for name in names:
            key = f"{task} | {name}"
            if key in results:
                continue  # delete the entry to measure it again
            runs = [run(make(seed), name, seed, body) for seed in range(SEEDS)]
            mean = {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}
            mean["nll_runs"] = [r["nll"] for r in runs]
            results[key] = mean
            extra = " ".join(
                f"{k} {v:.3f}" for k, v in mean.items() if k.startswith(("std_", "nll_s", "rmse_s"))
            )
            print(
                f"{task:16s} | {name:28s} nll {mean['nll']:7.3f} rmse {mean['rmse']:.3f} "
                f"ell {mean['lengthscale']:.3f} {extra} {mean['seconds']:.0f}s",
                flush=True,
            )
            with open(path, "w") as fh:
                json.dump(results, fh, indent=1)
