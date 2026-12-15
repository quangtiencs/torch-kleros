"""Draft design 0026, Q3: CRPSLoss (the RPS) against NLLLoss for the ordinal head, wine data.

Same network and training as examples/plot_ordered_classes.py (1500 Adam steps, lr 1e-3,
no early stopping); 3 draws of each training size; one fixed test set of 1625 wines.
Reports test NLL, test RPS, accuracy of the median class, mean absolute error of the
median class, and the test RPS of the categorical head (for scale).
"""

import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

import kleros

torch.set_num_threads(1)
rows = list(csv.DictReader((Path.home() / ".cache/kleros/wine_quality.csv").open()))
names = [k for k in rows[0] if k not in ("quality", "color")]
x = torch.tensor([[float(r[k]) for k in names] + [float(r["color"] == "red")] for r in rows])
y = torch.tensor([float(r["quality"]) - 3 for r in rows])
K = 7
torch.manual_seed(0)
order = torch.randperm(len(y))
pool, test = order[: int(0.75 * len(y))], order[int(0.75 * len(y)) :]
x = (x - x[pool].mean(0)) / x[pool].std(0)


def fit(loss_name, train, seed, steps=1500):
    head = kleros.layers.IndependentOrdinalLogistic(num_categories=K)
    head.estimate_class_cutpoints_(y[train])
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
        nn.Linear(64, head.input_size), head,
    )
    loss_fn = (kleros.losses.NLLLoss if loss_name == "NLL" else kleros.losses.CRPSLoss)(head)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        b = train[torch.randint(len(train), (min(256, len(train)),))]
        opt.zero_grad()
        loss_fn(model(x[b]), y[b]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        p = model(x[test])
        t = y[test]
        med = head.quantiles(p, (0.5,))[..., 0]
        return {
            "nll": head.nll(p, t).mean().item(),
            "rps": head.crps(p, t).mean().item(),
            "acc": (med == t).float().mean().item(),
            "mae": (med - t).abs().mean().item(),
        }


out = {}
for n in (250, 500, 1000, 2000, len(pool)):
    for loss in ("NLL", "CRPS"):
        res = []
        for seed in range(3):
            g = torch.Generator().manual_seed(100 + seed)
            train = pool[torch.randperm(len(pool), generator=g)[:n]]
            res.append(fit(loss, train, seed))
        mean = {k: sum(r[k] for r in res) / 3 for k in res[0]}
        out[f"{n}/{loss}"] = mean
        print(n, loss, {k: round(v, 4) for k, v in mean.items()}, flush=True)
Path(sys.argv[1] if len(sys.argv) > 1 else "ordinal_wine.json").write_text(json.dumps(out, indent=1))
