"""C: out-of-distribution detection of the sparse GP classification head, by kernel.

The 2-D blobs of design 0006, G2: three classes at radius 3, std 0.8 (separated) or 1.8
(overlapping). OOD sets: a ring outside the data and, when separated, the disk r < 0.8
between the classes. The head sits on the raw inputs, or behind a backbone of spectral
layers (2 -> 64, four residual blocks, coeff 0.95). Adam 1e-3 (1e-2 raw), batch 256,
3000 steps, 3 seeds. AUROC of ood_score in-distribution test against each OOD set.
"""

import json
import math
import os
import sys

import torch
import torch.nn as nn

import kleros
from proto import KINDS, GPCls, auroc, gp_head

K = 3
SEEDS = int(os.environ.get("SEEDS", "3"))


def blobs(n, std, g):
    y = torch.randint(0, K, (n,), generator=g)
    ang = 2 * math.pi * y / K
    c = 3 * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
    return c + std * torch.randn(n, 2, generator=g), y


def ring(n, r0, r1, g):
    r = r0 + (r1 - r0) * torch.rand(n, generator=g)
    a = 2 * math.pi * torch.rand(n, generator=g)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)


def disk(n, r1, g):
    r = r1 * torch.sqrt(torch.rand(n, generator=g))
    a = 2 * math.pi * torch.rand(n, generator=g)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = kleros.layers.SpectralLinear(
            in_features=width, out_features=width, coeff=0.95
        )

    def forward(self, x):
        return x + torch.relu(self.linear(x))


def run(kind: str, std: float, body: bool, seed: int) -> dict:
    g = torch.Generator().manual_seed(1000 + seed)
    xtr, ytr = blobs(3000, std, g)
    xte, yte = blobs(3000, std, g)
    r0 = 3 + 5 * std
    sets = {"ring": ring(2000, r0, r0 + 2, g)}
    if std < 1:
        sets["hole"] = disk(2000, 0.8, g)
    torch.manual_seed(seed)
    if body:
        first = kleros.layers.SpectralLinear(in_features=2, out_features=64, coeff=0.95)
        trunk = nn.Sequential(first, *[Block(64) for _ in range(4)])
    else:
        trunk = nn.Identity()
    with torch.no_grad():
        feats = trunk(xtr)
    head = gp_head(GPCls, kind, in_features=feats.shape[-1], num_categories=K, num_inducing=20)
    head.init_inducing_(feats, generator=torch.Generator().manual_seed(seed))
    model = nn.Sequential(trunk, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(ytr), validate=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3 if body else 1e-2)
    for _ in range(3000):
        b = torch.randint(0, len(ytr), (256,), generator=g)
        optimizer.zero_grad()
        loss_fn(model(xtr[b]), ytr[b]).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        p = model(xte)
        out = {
            "accuracy": float((head.probs(p).argmax(-1) == yte).float().mean()),
            "nll": float(-head.log_prob(p, yte).mean()),
            "lengthscale": float(head._lengthscale()),
        }
        score_in = head.ood_score(p)
        for name, xs in sets.items():
            out[f"auroc_{name}"] = auroc(score_in, head.ood_score(model(xs)))
            out[f"entropy_auroc_{name}"] = auroc(head.entropy(p), head.entropy(model(xs)))
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    path = sys.argv[1]
    results = {}
    for body in (False, True):
        for std in (0.8, 1.8):
            for kind in KINDS:
                runs = [run(kind, std, body, s) for s in range(SEEDS)]
                mean = {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}
                mean["runs"] = runs
                key = f"{'backbone' if body else 'raw'} std={std} | {kind}"
                results[key] = mean
                print(f"{key:28s} " + " ".join(
                    f"{k} {v:.3f}" for k, v in mean.items() if k != "runs"),
                      flush=True)  # fmt: skip
                with open(path, "w") as fh:
                    json.dump(results, fh, indent=1)
