"""C: what makes the variational head converge on fixed random features (task B1).

One seed, the lengthscale fixed at 1.3, close to the best one. ``order 1`` scales every
feature to mean square 1 and uses the default prior of the head; ``norm 1`` scales the
output to norm 1 and uses ``prior_scale=1``: the same model, in two parameterisations.
"""

import json
import sys
import time

import torch
import torch.nn as nn

import kleros
from fit import toy
from proto import RFF

data = toy(0)
x, y = data["x"], data["y"]


def run(R: int, unit: bool, lr: float, steps: int, batch: int, covariance: str) -> dict:
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(100)
    layer = RFF(1, R, 1.3, unit_norm=unit, loc=x.mean(0), generator=g)
    head = kleros.layers.VariationalRegressionNormal(
        in_features=R,
        event_shape=1,
        prior_scale=1.0 if unit else None,
        covariance=covariance,
    )
    head.estimate_target_stats_(y)
    model = nn.Sequential(layer, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y), validate=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(0, len(y), (batch,), generator=gen) if batch else slice(None)
        optimizer.zero_grad()
        loss_fn(model(x[idx]), y[idx]).backward()
        optimizer.step()
    with torch.no_grad():
        p = model.eval()(data["xt"])
        return {
            "nll": float(-head.log_prob(p, data["yt"]).mean()),
            "noise": float(head.noise_stddev(p).median()),
            "seconds": time.perf_counter() - start,
        }


if __name__ == "__main__":
    results = {}
    settings = [
        (lr, steps, batch, covariance)
        for lr, steps, batch, covariance in (
            (1e-2, 3000, 128, "dense"),
            (1e-2, 20000, 128, "dense"),
            (1e-3, 20000, 128, "dense"),
            (1e-2, 3000, 0, "dense"),
            (1e-2, 3000, 128, "diagonal"),
        )
    ]
    for R in (64, 128):
        for lr, steps, batch, covariance in settings:
            for unit in (False, True):
                name = (
                    f"R={R} lr={lr:g} steps={steps} batch={batch or 'all'} {covariance} "
                    f"{'norm 1' if unit else 'order 1'}"
                )
                results[name] = run(R, unit, lr, steps, batch, covariance)
                r = results[name]
                print(f"{name:58s} nll {r['nll']:7.3f} noise {r['noise']:.3f}", flush=True)
    with open(sys.argv[1], "w") as fh:
        json.dump(results, fh, indent=1)
