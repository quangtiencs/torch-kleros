"""G2 — 2-D blobs (design 0002 P6d/P6f setting, re-created), design 0006.

3 classes at radius 3, std 0.8 (separated) or 1.8 (overlapping). OOD: a ring outside the
data, and (separated only) the disk r < 0.8 between the classes. Backbone FC-ResNet
(2 -> 64, depth 4), with and without soft spectral norm (coeff 0.95). Adam 1e-3, batch 256,
4000 steps, 3 seeds.

Heads: plain softmax (+ DDU GDA post hoc on its features), kleros discriminative VBLL,
sparse GP (design: Jensen, shared kernel/S, mean field), sparse GP (DUE: MC 10 train,
per-class kernel/S, MC 32 predict).
"""

import json
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import kleros
from sgp import (
    FCResNet, SparseGP, auroc, ece, entropy_from_logits, entropy_from_probs,
    gp_cls_jensen_nll, gp_cls_mc_nll, mc_probs, meanfield_logits,
)

torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
K = 3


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


def data(std, seed):
    g = torch.Generator().manual_seed(1000 + seed)
    xtr, ytr = blobs(3000, std, g)
    xte, yte = blobs(3000, std, g)
    r0 = 3 + 5 * std
    sets = {"ring": ring(2000, r0, r0 + 2, g)}
    if std < 1:
        sets["hole"] = disk(2000, 0.8, g)
    return xtr, ytr, xte, yte, sets


def batches(n, bs, steps, g):
    i, perm = 0, torch.randperm(n, generator=g)
    for _ in range(steps):
        if i + bs > n:
            perm, i = torch.randperm(n, generator=g), 0
        yield perm[i : i + bs]
        i += bs


def gda_fit(feat, y):
    D = feat.shape[1]
    f = feat.double()
    mus, Ls, logdets = [], [], []
    for k in range(K):
        fk = f[y == k]
        mu = fk.mean(0)
        C = torch.cov((fk - mu).T) + 1e-4 * torch.diag(torch.cov(f.T)).mean() * torch.eye(D, dtype=torch.float64)
        L = torch.linalg.cholesky(C)
        mus.append(mu)
        Ls.append(L)
        logdets.append(2 * torch.log(torch.diagonal(L)).sum())
    logpi = torch.log(torch.bincount(y, minlength=K).double() / len(y))

    def logp(x):
        x = x.double()
        out = []
        for k in range(K):
            z = torch.linalg.solve_triangular(Ls[k], (x - mus[k]).T, upper=False)
            out.append(logpi[k] - 0.5 * (z**2).sum(0) - 0.5 * logdets[k] - 0.5 * D * math.log(2 * math.pi))
        return torch.logsumexp(torch.stack(out, -1), -1)

    return logp


def run(head_kind, std, sn, seed, steps=4000, M=20, init="random"):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    xtr, ytr, xte, yte, sets = data(std, seed)
    N = len(xtr)
    bb = FCResNet(2, 64, 4, sn=sn, coeff=0.95)
    t0 = time.time()
    if head_kind.startswith("gp"):
        shared = head_kind == "gp_design"
        gp = SparseGP(64, K, M, shared=shared)
        with torch.no_grad():
            bb.eval()
            if init == "kmeans":
                gp.init_inducing_kmeans_(bb(xtr), seed=seed)
            else:
                gp.init_inducing_(bb(xtr), generator=g)
            bb.train()
        opt = torch.optim.Adam(list(bb.parameters()) + list(gp.parameters()), lr=1e-3)
        for idx in batches(N, 256, steps, g):
            mean, var, _ = gp(bb(xtr[idx]))
            if shared:
                nll = gp_cls_jensen_nll(mean, var, ytr[idx])
            else:
                nll = gp_cls_mc_nll(mean, var, ytr[idx], S=10)
            loss = nll.mean() + gp.kl() / N
            opt.zero_grad()
            loss.backward()
            opt.step()
        bb.eval()

        @torch.no_grad()
        def predict(x):
            mean, var, s0 = gp(bb(x))
            if shared:
                z = meanfield_logits(mean, var)
                probs, ent = torch.softmax(z, -1), entropy_from_logits(z)
            else:
                probs = mc_probs(mean, var, S=32)
                ent = entropy_from_probs(probs)
            score = (var / s0).clamp(0, 1).mean(-1)
            return probs, {"maxprob": -probs.max(-1).values, "entropy": ent, "own": score}
    elif head_kind == "vbll":
        head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
            in_features=64, num_categories=K
        )
        model = nn.Sequential(bb, head)
        loss_fn = kleros.losses.ELBOLoss(head, model, num_train=N)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for idx in batches(N, 256, steps, g):
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()

        @torch.no_grad()
        def predict(x):
            p = model(x)
            probs = head.probs(p)
            return probs, {
                "maxprob": -probs.max(-1).values,
                "entropy": entropy_from_probs(probs),
                "own": head.epistemic_stddev(p),
            }
    else:  # plain softmax + DDU GDA
        lin = nn.Linear(64, K)
        opt = torch.optim.Adam(list(bb.parameters()) + list(lin.parameters()), lr=1e-3)
        for idx in batches(N, 256, steps, g):
            loss = F.cross_entropy(lin(bb(xtr[idx])), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        bb.eval()
        with torch.no_grad():
            logp = gda_fit(bb(xtr), ytr)

        @torch.no_grad()
        def predict(x):
            f = bb(x)
            probs = torch.softmax(lin(f), -1)
            return probs, {
                "maxprob": -probs.max(-1).values,
                "entropy": entropy_from_probs(probs),
                "own": -logp(f),
            }

    secs = time.time() - t0
    probs, sc_in = predict(xte)
    res = dict(
        head=head_kind, std=std, sn=sn, seed=seed, M=M, init=init, secs=round(secs, 1),
        acc=(probs.argmax(-1) == yte).float().mean().item(),
        nll=-torch.log(probs.gather(-1, yte[:, None]).clamp_min(1e-30)).mean().item(),
        ece=ece(probs, yte),
    )
    for name, x in sets.items():
        _, sc_out = predict(x)
        for s in sc_in:
            res[f"auroc_{name}_{s}"] = auroc(sc_in[s].numpy(), sc_out[s].numpy())
        if head_kind.startswith("gp"):
            res[f"score_{name}"] = sc_out["own"].median().item()
    if head_kind.startswith("gp"):
        res["score_data"] = sc_in["own"].median().item()
        _, scr = predict(xtr)
        res["score_train"] = scr["own"].median().item()
    return res


if __name__ == "__main__":
    out = []
    for std in (0.8, 1.8):
        for sn in (True, False):
            for head_kind in ("gp_design", "gp_due", "vbll", "plain"):
                for seed in range(3):
                    r = run(head_kind, std, sn, seed)
                    print(json.dumps(r), flush=True)
                    out.append(r)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "g2.json", "w"), indent=1)
