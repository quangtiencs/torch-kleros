"""Post-hoc per-class GDA on the features of a GP head (Jensen or delta), MNIST, soft SN."""

import json

import torch
import torch.nn.functional as F

import g2
import g3
from sgp import FCResNet, SparseGP, auroc, gp_cls_delta_nll, gp_cls_jensen_nll

torch.set_num_threads(8)
g2.K = 10
xtr, ytr, xte, yte, xood = g3.load()
N = len(xtr)
for kind in ("delta", "jensen"):
    for seed in (0, 1):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        bb = FCResNet(784, 128, 3, sn=True, coeff=0.95, act=F.elu)
        gp = SparseGP(128, 10, 50)
        with torch.no_grad():
            bb.eval()
            gp.init_inducing_(bb(xtr[torch.randperm(N, generator=g)[:5000]]), generator=g)
            bb.train()
        opt = torch.optim.AdamW(
            [{"params": bb.parameters(), "weight_decay": 1e-4},
             {"params": gp.parameters(), "weight_decay": 0.0}], lr=3e-3,
        )
        for _ in range(30):
            perm = torch.randperm(N, generator=g)
            for i in range(N // 512):
                b = perm[i * 512 : (i + 1) * 512]
                mean, var, _ = gp(bb(xtr[b]))
                loss_fn = gp_cls_delta_nll if kind == "delta" else gp_cls_jensen_nll
                loss = loss_fn(mean, var, ytr[b]).mean() + gp.kl() / N
                opt.zero_grad()
                loss.backward()
                opt.step()
        bb.eval()
        with torch.no_grad():
            logp = g2.gda_fit(bb(xtr), ytr)
            a = auroc((-logp(bb(xte))).numpy(), (-logp(bb(xood))).numpy())
        print(json.dumps(dict(kind=kind, seed=seed, auroc_gda_on_gp_features=a)), flush=True)
