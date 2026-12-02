"""G4 — IHDP factual-outcome regression under covariate shift, design 0006.

Inputs: treatment + 25 covariates (6 continuous, standardised in the files). Target: y_factual.
Shift (our scheme, not Jesson et al.'s): rows whose first continuous covariate is above its 85 %
quantile are held out as the shifted set; of the rest, 20 % is the in-distribution test set.
Replications 1–5. FC-ResNet 26 -> 128, depth 3 (ELU), soft spectral norm 0.95 (and without).
Adam 1e-3, batch 64, 3000 steps. Heads: sparse GP (M = 100, as DUE on IHDP), kleros
VariationalRegressionNormal, kleros IndependentNormal.
"""

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kleros
from sgp import FCResNet, SparseGP, auroc, gp_regression_nll

torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)


def data(rep):
    a = np.loadtxt(os.path.expanduser(f"~/.cache/kleros/IHDP/ihdp_npci_{rep}.csv"), delimiter=",")
    t, y, x = a[:, 0:1], a[:, 1:2], a[:, 5:]
    X = np.concatenate([t, x], 1)
    shift = x[:, 0] > np.quantile(x[:, 0], 0.85)
    rng = np.random.RandomState(rep)
    rest = np.where(~shift)[0]
    rng.shuffle(rest)
    nte = int(0.2 * len(rest))
    te, tr = rest[:nte], rest[nte:]
    T = lambda v: torch.tensor(v, dtype=torch.float32)
    return T(X[tr]), T(y[tr]), T(X[te]), T(y[te]), T(X[shift]), T(y[shift])


def run(head_kind, sn, rep, steps=3000, M=100):
    torch.manual_seed(rep)
    g = torch.Generator().manual_seed(rep)
    xtr, ytr, xte, yte, xsh, ysh = data(rep)
    N = len(xtr)
    bb = FCResNet(xtr.shape[1], 128, 3, sn=sn, coeff=0.95, act=F.elu)
    ymu, ysd = ytr.mean(), ytr.std()

    def batches():
        i, perm = 0, torch.randperm(N, generator=g)
        for _ in range(steps):
            if i + 64 > N:
                perm, i = torch.randperm(N, generator=g), 0
            yield perm[i : i + 64]
            i += 64

    if head_kind == "gp":
        gp = SparseGP(128, 1, min(M, N))
        with torch.no_grad():
            bb.eval()
            gp.init_inducing_(bb(xtr), generator=g)
            bb.train()
        raw_noise = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        opt = torch.optim.Adam(list(bb.parameters()) + list(gp.parameters()) + [raw_noise], lr=1e-3)
        for idx in batches():
            mean, var, _ = gp(bb(xtr[idx]))
            noise = F.softplus(raw_noise) + 1e-6
            loss = gp_regression_nll(mean, var, (ytr[idx] - ymu) / ysd, noise).mean() + gp.kl() / N
            opt.zero_grad()
            loss.backward()
            opt.step()
        bb.eval()

        @torch.no_grad()
        def predict(x):
            mean, var, s0 = gp(bb(x))
            noise = F.softplus(raw_noise) + 1e-6
            return mean * ysd + ymu, torch.sqrt(noise**2 + var) * ysd, (var / s0).clamp(0, 1)[:, 0]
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
        for idx in batches():
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()

        @torch.no_grad()
        def predict(x):
            p = model(x)
            score = head.epistemic_stddev(p) if head_kind == "vbll" else head.stddev(p)
            return head.mean(p), head.stddev(p), score[:, 0]

    mte, ste, scte = predict(xte)
    msh, ssh, scsh = predict(xsh)
    nll = lambda y, m, s: (0.5 * math.log(2 * math.pi) + torch.log(s) + 0.5 * ((y - m) / s) ** 2).mean().item()
    rmse = lambda y, m: ((y - m) ** 2).mean().sqrt().item()
    # deferral: pool in-distribution and shifted, drop the 20 % with the highest score
    ya, ma, sca = torch.cat([yte, ysh]), torch.cat([mte, msh]), torch.cat([scte, scsh])
    keep = sca.argsort()[: int(0.8 * len(sca))]
    rnd = torch.randperm(len(sca), generator=g)[: int(0.8 * len(sca))]
    return dict(
        head=head_kind, sn=sn, rep=rep,
        rmse_in=rmse(yte, mte), nll_in=nll(yte, mte, ste),
        rmse_shift=rmse(ysh, msh), nll_shift=nll(ysh, msh, ssh),
        auroc_shift=auroc(scte.numpy(), scsh.numpy()),
        rmse_defer20=rmse(ya[keep], ma[keep]), rmse_random20=rmse(ya[rnd], ma[rnd]),
        score_in=scte.median().item(), score_shift=scsh.median().item(),
    )


if __name__ == "__main__":
    out = []
    for sn in (True, False):
        for head_kind in ("gp", "vbll", "plain"):
            for rep in range(1, 6):
                r = run(head_kind, sn, rep)
                print(json.dumps(r), flush=True)
                out.append(r)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
