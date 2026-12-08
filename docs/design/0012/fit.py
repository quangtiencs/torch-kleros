"""B: random Fourier features under a variational last layer, against a sparse GP head.

B1 raw inputs, two clusters in one dim (the toy task of DUE). B2 raw inputs in eight
dims, the target a draw of a Gaussian process of known lengthscale. B3 the toy task
behind a backbone of spectral layers, trained jointly.
"""

import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import kleros
from proto import RFF, mean_pairwise_distance

STEPS = 3000
SEEDS = 3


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
        "x": x,
        "y": truth(x) + 0.05 * torch.randn(1000, 1, generator=g),
        "xt": xt,
        "yt": truth(xt) + 0.05 * torch.randn(1000, 1, generator=g),
        "regions": {
            "near": xt,
            "gap": 4 * torch.rand(1000, 1, generator=g) - 2,
            "far": torch.where(torch.rand(1000, 1, generator=g) < 0.5, -1.0, 1.0)
            * (9 + 6 * torch.rand(1000, 1, generator=g)),
        },
    }


def gp8(seed: int, n: int = 2000, ell: float = 1.5) -> dict:
    g = torch.Generator().manual_seed(seed)
    D = 8
    x, xt = torch.randn(n, D, generator=g), torch.randn(1000, D, generator=g)
    direction = torch.nn.functional.normalize(torch.randn(1000, D, generator=g), dim=-1)
    far = 6.0 * direction
    w = torch.randn(4096, D, generator=g, dtype=torch.float64) / ell
    b = torch.rand(4096, generator=g, dtype=torch.float64) * 2 * math.pi
    coef = torch.randn(4096, generator=g, dtype=torch.float64)

    def truth(v):
        return (math.sqrt(2 / 4096) * torch.cos(v.double() @ w.T + b) @ coef).float()[:, None]

    return {
        "x": x,
        "y": truth(x) + 0.1 * torch.randn(n, 1, generator=g),
        "xt": xt,
        "yt": truth(xt) + 0.1 * torch.randn(1000, 1, generator=g),
        "regions": {"near": xt, "far": far},
    }


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = kleros.layers.SpectralLinear(
            in_features=width, out_features=width, coeff=0.95
        )

    def forward(self, x):
        return x + torch.relu(self.linear(x))


def backbone() -> nn.Module:
    first = kleros.layers.SpectralLinear(in_features=1, out_features=128, coeff=0.95)
    return nn.Sequential(first, *[Block(128) for _ in range(4)])


def run(data: dict, model_name: str, seed: int, body: bool) -> dict:
    torch.manual_seed(seed)
    x, y = data["x"], data["y"]
    trunk = backbone() if body else nn.Identity()
    with torch.no_grad():
        feats = trunk(x)
    D = feats.shape[-1]
    h = mean_pairwise_distance(feats)
    kind, *opts = model_name.split()
    opts = dict(o.split("=") for o in opts)
    lr = float(opts.pop("lr", 1e-3 if body else 1e-2))
    if kind == "rff":
        R = int(opts.get("R", 512))
        g = torch.Generator().manual_seed(100 + seed)
        layer = RFF(
            D, R, h * float(opts.get("scale", 1.0)), learn=opts.get("ell") == "learned",
            unit_norm=opts.get("norm") == "unit", loc=feats.mean(0), generator=g,
        )  # fmt: skip
        # Features of norm 1 need a prior of scale 1 for a prior spread of 1 (design 0002).
        head = kleros.layers.VariationalRegressionNormal(
            in_features=R,
            event_shape=1,
            prior_scale=1.0 if opts.get("norm") == "unit" else None,
        )
        model = nn.Sequential(trunk, layer, head)
    elif kind == "gp":
        head = kleros.layers.SparseGPRegressionNormal(
            in_features=D, event_shape=1, num_inducing=int(opts.get("M", 50))
        )
        with torch.no_grad():
            head.init_inducing_(feats)
        layer = None
        model = nn.Sequential(trunk, head)
    else:  # a linear last layer on the features
        head = kleros.layers.VariationalRegressionNormal(in_features=D, event_shape=1)
        layer = None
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
            "noise": float(head.noise_stddev(p).median()),
            "seconds": seconds,
            "heuristic": h,
        }
        for region, xs in data["regions"].items():
            out[f"std_{region}"] = float(head.epistemic_stddev(model(xs)).median())
        out["target_scale"] = float(y.std())
        if layer is not None:
            out["lengthscale"] = float(layer.lengthscale)
        elif kind == "gp":
            out["lengthscale"] = float(head._lengthscale())
    return out


# Each task with the models it compares. "norm=unit" is the output of norm 1 with
# prior_scale=1 (D3); without it every feature has mean square 1 and the prior is the
# head's default. "scale" multiplies the mean pairwise distance, the start of the
# lengthscale.
B1 = [
    "rff ell=fixed scale=0.25",
    "rff ell=fixed scale=0.5",
    "rff ell=fixed scale=1",
    "rff ell=fixed scale=2",
    "rff ell=learned scale=0.25",
    "rff ell=learned scale=1",
    "rff ell=learned scale=4",
    "rff ell=learned scale=0.25 R=64",
    "rff ell=fixed scale=0.25 norm=unit",
    "rff ell=fixed scale=1 norm=unit",
    "rff ell=learned scale=0.25 norm=unit",
    "rff ell=learned scale=1 norm=unit",
    "rff ell=learned scale=0.25 norm=unit R=64",
    "gp M=50",
    "gp M=200",
]
B2 = [
    "rff ell=fixed scale=1 norm=unit",
    "rff ell=learned scale=1 norm=unit",
    "rff ell=learned scale=0.375 norm=unit",
    "rff ell=learned scale=1 norm=unit R=128",
    "gp M=50",
    "gp M=200",
]
B2_SMALL = ["rff ell=learned scale=1 norm=unit R=128", "gp M=50"]
B3 = [
    "linear",
    "rff ell=fixed scale=1 norm=unit R=128",
    "rff ell=learned scale=1 norm=unit R=128",
    "rff ell=learned scale=1 norm=unit",
    "rff ell=learned scale=1 R=128",
    "gp M=20",
]
TASKS = {
    "B1 toy raw": (toy, False, B1),
    "B2 gp8 raw": (gp8, False, B2),
    "B2 small gp8 raw n=100": (lambda s: gp8(s, n=100), False, B2_SMALL),
    "B3 toy backbone": (toy, True, B3),
}

if __name__ == "__main__":
    path, select = sys.argv[1], sys.argv[2:]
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
            print(
                f"{task:22s} | {name:42s} nll {mean['nll']:7.3f} rmse {mean['rmse']:.3f} "
                f"noise {mean['noise']:.3f} std near/gap/far {mean['std_near']:.3f} "
                f"{mean.get('std_gap', float('nan')):.3f} {mean['std_far']:.3f} "
                f"ell {mean.get('lengthscale', float('nan')):.3f} (h {mean['heuristic']:.2f}) "
                f"sd(y) {mean['target_scale']:.2f} {mean['seconds']:.0f}s",
                flush=True,
            )
            with open(path, "w") as fh:
                json.dump(results, fh, indent=1)
