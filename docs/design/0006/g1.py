"""G1 — DUE toy regression (toy_regression.ipynb data), design 0006.

Heads on the same FC-ResNet backbone (128 features, depth 4), with and without soft
spectral norm (coeff 0.95): sparse GP (M = 20), kleros VariationalRegressionNormal,
kleros IndependentNormal. Adam 1e-3, batch 128, 5000 steps, 3 seeds.
"""

import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import kleros
from sgp import FCResNet, SparseGP, auroc, gp_regression_nll

torch.set_num_threads(2)


def make_function(seed=2):
    rng = np.random.RandomState(seed)
    W = rng.randn(30, 1)
    b = rng.rand(30, 1) * 2 * np.pi
    return lambda x: np.cos(W * x[None, :] + b).sum(0)


def sample_x(n, rng):
    return 5 * np.sign(rng.randn(n)) + rng.randn(n).clip(-2, 2)


def data(seed):
    f = make_function(2)
    rng = np.random.RandomState(100 + seed)
    noise = 0.05
    xtr = sample_x(1000, rng)
    ytr = f(xtr) + noise * rng.randn(1000)
    xte = sample_x(2000, rng)
    yte = f(xte) + noise * rng.randn(2000)
    xgap = rng.uniform(-2, 2, 1000)
    xout = np.sign(rng.randn(1000)) * rng.uniform(9, 15, 1000)
    t = lambda a: torch.tensor(a, dtype=torch.float32)[:, None]
    return t(xtr), t(ytr), t(xte), t(yte), t(xgap), t(xout), f


def batches(n, bs, steps, g):
    i = 0
    perm = torch.randperm(n, generator=g)
    for _ in range(steps):
        if i + bs > n:
            perm = torch.randperm(n, generator=g)
            i = 0
        yield perm[i : i + bs]
        i += bs


def run(head_kind, sn, seed, steps=5000, M=20):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    xtr, ytr, xte, yte, xgap, xout, f = data(seed)
    N = len(xtr)
    bb = FCResNet(1, 128, 4, sn=sn, coeff=0.95)
    ymu, ysd = ytr.mean(), ytr.std()
    t0 = time.time()
    if head_kind == "gp":
        gp = SparseGP(128, 1, M)
        with torch.no_grad():
            bb.eval()
            gp.init_inducing_(bb(xtr), generator=g)
            bb.train()
        raw_noise = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        params = list(bb.parameters()) + list(gp.parameters()) + [raw_noise]
        opt = torch.optim.Adam(params, lr=1e-3)
        for idx in batches(N, 128, steps, g):
            mean, var, _ = gp(bb(xtr[idx]))
            noise = torch.nn.functional.softplus(raw_noise) + 1e-6
            loss = gp_regression_nll(mean, var, (ytr[idx] - ymu) / ysd, noise).mean() + gp.kl() / N
            opt.zero_grad()
            loss.backward()
            opt.step()
        bb.eval()

        @torch.no_grad()
        def predict(x):
            mean, var, s0 = gp(bb(x))
            noise = torch.nn.functional.softplus(raw_noise) + 1e-6
            return dict(
                mean=mean * ysd + ymu,
                std=torch.sqrt(noise**2 + var) * ysd,
                epi=var.sqrt() * ysd,
                score=(var / s0).clamp(0, 1),
                noise=noise * ysd,
            )
    else:
        if head_kind == "vbll":
            head = kleros.layers.VariationalRegressionNormal(in_features=128, event_shape=1)
            head.estimate_target_stats_(ytr)
            model = nn.Sequential(bb, head)
            loss_fn = kleros.losses.ELBOLoss(head, model, num_train=N)
        else:
            head = kleros.layers.IndependentNormal(event_shape=1)
            head.estimate_target_stats_(ytr)
            model = nn.Sequential(bb, nn.Linear(128, head.input_size), head)
            loss_fn = kleros.losses.NLLLoss(head)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for idx in batches(N, 128, steps, g):
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()

        @torch.no_grad()
        def predict(x):
            p = model(x)
            out = dict(mean=head.mean(p), std=head.stddev(p))
            if head_kind == "vbll":
                out["epi"] = head.epistemic_stddev(p)
                out["score"] = out["epi"]
                out["noise"] = head.noise_stddev(p)
            else:
                out["epi"] = torch.zeros_like(out["std"])
                out["score"] = out["std"]
                out["noise"] = out["std"]
            return out

    secs = time.time() - t0
    pte, pgap, pout = predict(xte), predict(xgap), predict(xout)
    nll = (
        0.5 * math.log(2 * math.pi) + torch.log(pte["std"]) + 0.5 * ((yte - pte["mean"]) / pte["std"]) ** 2
    ).mean().item()
    rmse = ((yte - pte["mean"]) ** 2).mean().sqrt().item()
    med = lambda d, k: d[k].median().item()
    return dict(
        head=head_kind, sn=sn, seed=seed, secs=round(secs, 1), nll=nll, rmse=rmse,
        noise=med(pte, "noise"),
        std_data=med(pte, "std"), std_gap=med(pgap, "std"), std_out=med(pout, "std"),
        epi_data=med(pte, "epi"), epi_gap=med(pgap, "epi"), epi_out=med(pout, "epi"),
        score_data=med(pte, "score"), score_gap=med(pgap, "score"), score_out=med(pout, "score"),
        auroc_gap=auroc(pte["score"].numpy(), pgap["score"].numpy()),
        auroc_out=auroc(pte["score"].numpy(), pout["score"].numpy()),
    )


if __name__ == "__main__":
    out = []
    for sn in (True, False):
        for head_kind in ("gp", "vbll", "plain"):
            for seed in range(3):
                r = run(head_kind, sn, seed)
                print(json.dumps(r), flush=True)
                out.append(r)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "g1.json", "w"), indent=1)
