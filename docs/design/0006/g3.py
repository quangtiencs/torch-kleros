"""G3 — MNIST against FashionMNIST (design 0002 E2/E5 setting), design 0006.

Backbone FC-ResNet 784 -> 128, depth 3 (ELU), with and without soft spectral norm
(coeff 0.95). AdamW, batch 512, 30 epochs; lr 1e-3 plain, 3e-3 last-layer heads;
weight decay 1e-4 on the backbone, 0 on the heads. Mean of 2 seeds.
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kleros
from g2 import gda_fit as _gda_fit_k
from sgp import (
    FCResNet, SparseGP, auroc, ece, entropy_from_logits, entropy_from_probs,
    gp_cls_delta_nll, gp_cls_jensen_nll, gp_cls_mc_nll, mc_probs, meanfield_logits,
)

K = 10
CACHE = os.path.expanduser("~/.cache/kleros")


def idx(path):
    raw = open(path, "rb").read()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load():
    m = lambda n: idx(f"{CACHE}/MNIST/raw/{n}")
    f = lambda n: idx(f"{CACHE}/FashionMNIST/raw/{n}")
    xtr = torch.tensor(m("train-images-idx3-ubyte"), dtype=torch.float32).reshape(-1, 784) / 255
    ytr = torch.tensor(m("train-labels-idx1-ubyte"), dtype=torch.long)
    xte = torch.tensor(m("t10k-images-idx3-ubyte"), dtype=torch.float32).reshape(-1, 784) / 255
    yte = torch.tensor(m("t10k-labels-idx1-ubyte"), dtype=torch.long)
    xood = torch.tensor(f("t10k-images-idx3-ubyte"), dtype=torch.float32).reshape(-1, 784) / 255
    mu, sd = xtr.mean(), xtr.std()
    n = lambda x: (x - mu) / sd
    return n(xtr), ytr, n(xte), yte, n(xood)


def gda_fit(feat, y):
    import g2

    g2.K = K
    return _gda_fit_k(feat, y)


def run(head_kind, sn, seed, M=50, init="random", epochs=30, data=None):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    xtr, ytr, xte, yte, xood = data or load()
    N = len(xtr)
    bb = FCResNet(784, 128, 3, sn=sn, coeff=0.95, act=F.elu)
    steps_per_epoch = N // 512

    def loop(step_fn, opt):
        for _ in range(epochs):
            perm = torch.randperm(N, generator=g)
            for i in range(steps_per_epoch):
                b = perm[i * 512 : (i + 1) * 512]
                loss = step_fn(xtr[b], ytr[b])
                opt.zero_grad()
                loss.backward()
                opt.step()

    t0 = time.time()
    if head_kind.startswith("gp"):
        shared = head_kind in ("gp_design", "gp_shared_mc", "gp_shared_delta")
        train_mc = head_kind in ("gp_due", "gp_shared_mc")
        gp = SparseGP(128, K, M, shared=shared)
        with torch.no_grad():
            bb.eval()
            sub = xtr[torch.randperm(N, generator=g)[:5000]]
            if init == "kmeans":
                gp.init_inducing_kmeans_(bb(sub), seed=seed)
            else:
                gp.init_inducing_(bb(sub), generator=g)
            bb.train()
        opt = torch.optim.AdamW(
            [{"params": bb.parameters(), "weight_decay": 1e-4},
             {"params": gp.parameters(), "weight_decay": 0.0}], lr=3e-3,
        )

        def step(x, y):
            mean, var, _ = gp(bb(x))
            if head_kind == "gp_shared_delta":
                nll = gp_cls_delta_nll(mean, var, y)
            elif train_mc:
                nll = gp_cls_mc_nll(mean, var, y, S=10)
            else:
                nll = gp_cls_jensen_nll(mean, var, y)
            return nll.mean() + gp.kl() / N

        loop(step, opt)
        bb.eval()

        @torch.no_grad()
        def predict(x):
            mean, var, s0 = gp(bb(x))
            if head_kind == "gp_due":
                probs = mc_probs(mean, var, S=32)
                ent = entropy_from_probs(probs)
            else:
                z = meanfield_logits(mean, var)
                probs, ent = torch.softmax(z, -1), entropy_from_logits(z)
            return probs, {"maxprob": -probs.max(-1).values, "entropy": ent,
                           "own": (var / s0).clamp(0, 1).mean(-1),
                           "nystrom": gp.nystrom_score(bb(x))}
    elif head_kind == "vbll":
        head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
            in_features=128, num_categories=K
        )
        model = nn.Sequential(bb, head)
        loss_fn = kleros.losses.ELBOLoss(head, model, num_train=N)
        opt = torch.optim.AdamW(
            [{"params": bb.parameters(), "weight_decay": 1e-4},
             {"params": head.parameters(), "weight_decay": 0.0}], lr=3e-3,
        )
        loop(lambda x, y: loss_fn(model(x), y), opt)
        model.eval()

        @torch.no_grad()
        def predict(x):
            p = model(x)
            probs = head.probs(p)
            return probs, {"maxprob": -probs.max(-1).values, "entropy": entropy_from_probs(probs),
                           "own": head.epistemic_stddev(p)}
    else:
        lin = nn.Linear(128, K)
        opt = torch.optim.AdamW(
            [{"params": bb.parameters(), "weight_decay": 1e-4},
             {"params": lin.parameters(), "weight_decay": 1e-4}], lr=1e-3,
        )
        loop(lambda x, y: F.cross_entropy(lin(bb(x)), y), opt)
        bb.eval()
        with torch.no_grad():
            logp = gda_fit(bb(xtr), ytr)

        @torch.no_grad()
        def predict(x):
            f = bb(x)
            probs = torch.softmax(lin(f), -1)
            return probs, {"maxprob": -probs.max(-1).values, "entropy": entropy_from_probs(probs),
                           "own": -logp(f)}

    secs = time.time() - t0
    probs, si = predict(xte)
    _, so = predict(xood)
    res = dict(
        head=head_kind, sn=sn, seed=seed, M=M, init=init, secs=round(secs, 1),
        acc=(probs.argmax(-1) == yte).float().mean().item(),
        nll=-torch.log(probs.gather(-1, yte[:, None]).clamp_min(1e-30)).mean().item(),
        ece=ece(probs, yte),
    )
    for s in si:
        res[f"auroc_{s}"] = auroc(si[s].numpy(), so[s].numpy())
    if head_kind.startswith("gp"):
        res["score_in"] = si["own"].median().item()
        res["score_out"] = so["own"].median().item()
        # false-alarm rate: in-distribution test points above the 99% quantile of training scores
        _, st = predict(xtr[:10000])
        thr = torch.quantile(st["own"], 0.99)
        res["false_alarm_99"] = (si["own"] > thr).float().mean().item()
    return res


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    data = load()
    out = []
    kinds = sys.argv[3].split(",") if len(sys.argv) > 3 else ("gp_design", "gp_due", "vbll", "plain")
    sns = (True,) if len(sys.argv) > 4 else (True, False)
    for sn in sns:
        for head_kind in kinds:
            for seed in range(2):
                r = run(head_kind, sn, seed, data=data)
                print(json.dumps(r), flush=True)
                out.append(r)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "g3.json", "w"), indent=1)
