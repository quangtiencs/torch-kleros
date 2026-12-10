"""Measurements of design 0016. ``python experiments.py {fixed,joint,numerics} [--seeds N]``.

fixed    : features that do not change (random Fourier features, a sparse GP on raw
           inputs with fixed hyper-parameters). How far Adam is from the closed form after
           a given number of steps, and what each costs.
joint    : a backbone trained with the head by Adam, then the posterior refitted on the
           training features (with and without the noise, EM), or refitted every epoch
           during training. Test NLL, coverage, epistemic spread far from the data.
numerics : the closed form from float32 features: many rows, small kl_weight, collinear
           and dead features, float32 accumulation (as on MPS).

Results go to ``results/<name>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

import kleros
from proto import F64, _set_noise, fit_gp, fit_vll

RESULTS = Path(__file__).parent / "results"
torch.set_num_threads(4)


# ---------------------------------------------------------------------------- data


def gap_data(n, seed, noise=0.1):
    """1-D: x in [-3, -1] u [1, 3], y = sin(2x) + noise; test also covers the gap."""
    g = torch.Generator().manual_seed(seed)
    side = torch.randint(0, 2, (n,), generator=g) * 2 - 1
    x = (side * (1 + 2 * torch.rand(n, generator=g)))[:, None]
    y = torch.sin(2 * x[:, 0]) + noise * torch.randn(n, generator=g)
    return x, y


def friedman(n, seed, noise=0.3):
    """8-D, Friedman #1 on the first five inputs."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 8, generator=g)
    y = (10 * torch.sin(math.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2
         + 10 * x[:, 3] + 5 * x[:, 4]) / 5 + noise * torch.randn(n, generator=g)
    return x, y


def nll(head, p, y):
    return float(head.nll(p, y).mean())


def coverage(head, p, y, level=0.9):
    q = head.quantiles(p, [(1 - level) / 2, (1 + level) / 2])
    return float(((y >= q[..., 0]) & (y <= q[..., 1])).float().mean())


def bound_per_row(head, feats, y, num_train):
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=num_train)
    with torch.no_grad():
        return float(loss_fn(head(feats), y))


def adam_head(head, feats, y, steps, lr, params, batch=256, seed=0):
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=len(feats))
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(feats), (batch,), generator=g)
        loss = loss_fn(head(feats[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()


# ---------------------------------------------------------------------------- fixed


def run_fixed(seeds):
    out = []
    for seed in range(seeds):
        for task in ("rff", "gp"):
            torch.manual_seed(seed)
            x, y = gap_data(4000, seed)
            xt, yt = gap_data(2000, seed + 100)
            xg = torch.linspace(-0.8, 0.8, 200)[:, None]  # inside the gap
            if task == "rff":
                rff = kleros.layers.RandomFourierFeatures(in_features=1, out_features=256)
                rff.estimate_lengthscale_(x)
                with torch.no_grad():
                    f, ft, fg = rff(x), rff(xt), rff(xg)

                def make():
                    return kleros.layers.VariationalRegressionNormal(
                        in_features=256, prior_scale=1.0,
                        target_loc=float(y.mean()), target_scale=float(y.std()))

                def q_params(h):
                    return list(h.parameters())
                fit = fit_vll
            else:
                f, ft, fg = x, xt, xg
                proto_head = kleros.layers.SparseGPRegressionNormal(
                    in_features=1, num_inducing=30,
                    target_loc=float(y.mean()), target_scale=float(y.std()))
                proto_head.init_inducing_(x, generator=torch.Generator().manual_seed(seed))
                state = proto_head.state_dict()

                def make():
                    h = kleros.layers.SparseGPRegressionNormal(
                        in_features=1, num_inducing=30,
                        target_loc=float(y.mean()), target_scale=float(y.std()))
                    h.load_state_dict(state)
                    return h

                def q_params(h):
                    return [h.inducing_loc, h.constant, h.scale_tril_raw, h.noise_rho]
                fit = fit_gp
            # closed form with the noise (EM), in float64 statistics
            ref = make()
            t0 = time.perf_counter()
            fit(ref, [(f[i:i + 1000], y[i:i + 1000]) for i in range(0, 4000, 1000)],
                noise_steps=30)
            t_fit = time.perf_counter() - t0
            with torch.no_grad():
                ref_gap = ref(fg)["epistemic_scale"]
                row = dict(task=task, seed=seed, method="closed", steps=0, time=t_fit,
                           bound=bound_per_row(ref, f, y, 4000), nll=nll(ref, ref(ft), yt),
                           cover=coverage(ref, ref(ft), yt),
                           gap_epi=float(ref_gap.mean()), gap_err=0.0)
            out.append(row)
            print(row, flush=True)
            for steps in (250, 1000, 4000, 16000):
                for lr in (1e-2, 3e-2):
                    h = make()
                    t0 = time.perf_counter()
                    adam_head(h, f, y, steps, lr, q_params(h), seed=seed)
                    t = time.perf_counter() - t0
                    with torch.no_grad():
                        epi = h(fg)["epistemic_scale"]
                        row = dict(task=task, seed=seed, method=f"adam{lr:g}", steps=steps,
                                   time=t, bound=bound_per_row(h, f, y, 4000),
                                   nll=nll(h, h(ft), yt), cover=coverage(h, h(ft), yt),
                                   gap_epi=float(epi.mean()),
                                   gap_err=float(((epi - ref_gap).abs() / ref_gap).median()))
                    out.append(row)
                    print(row, flush=True)
    return out


# ---------------------------------------------------------------------------- joint


class Net(nn.Module):
    def __init__(self, d_in, head, spectral=False):
        super().__init__()
        lin = (lambda i, o: kleros.layers.SpectralLinear(in_features=i, out_features=o, coeff=0.95)) \
            if spectral else nn.Linear
        self.backbone = nn.Sequential(lin(d_in, 64), nn.ReLU(), lin(64, 64), nn.ReLU())
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(x))


def run_joint(seeds, steps_list=(500, 2000)):
    out = []
    for task in ("gap", "friedman"):
        for kind in ("vll", "gp"):
            for seed in range(seeds):
                for steps in steps_list:
                    data = gap_data if task == "gap" else friedman
                    x, y = data(4000, seed)
                    xt, yt = data(2000, seed + 100)
                    d = x.shape[1]
                    probe = (torch.full((200, 1), 0.0) + torch.linspace(-0.8, 0.8, 200)[:, None]
                             if task == "gap" else torch.rand(200, d) * 2 + 1)  # far outside
                    for mode in ("adam", "epoch"):
                        torch.manual_seed(seed)
                        stats = dict(target_loc=float(y.mean()), target_scale=float(y.std()))
                        if kind == "vll":
                            head = kleros.layers.VariationalRegressionNormal(in_features=64,
                                                                             **stats)
                            fit = fit_vll
                        else:
                            head = kleros.layers.SparseGPRegressionNormal(
                                in_features=64, num_inducing=30, **stats)
                            fit = fit_gp
                        net = Net(d, head, spectral=(kind == "gp"))
                        if kind == "gp":
                            with torch.no_grad():
                                head.init_inducing_(net.backbone(x),
                                                    generator=torch.Generator().manual_seed(0))
                        loss_fn = kleros.losses.ELBOLoss(head, net, num_train=len(x))
                        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
                        g = torch.Generator().manual_seed(seed)
                        t_refit = 0.0
                        for step in range(steps):
                            net.train()
                            idx = torch.randint(0, len(x), (256,), generator=g)
                            loss = loss_fn(net(x[idx]), y[idx])
                            opt.zero_grad()
                            loss.backward()
                            opt.step()
                            if mode == "epoch" and (step + 1) % 16 == 0:  # 16 x 256 ~ an epoch
                                net.eval()
                                t0 = time.perf_counter()
                                with torch.no_grad():
                                    fit(head, [(net.backbone(x), y)])
                                t_refit += time.perf_counter() - t0
                        net.eval()
                        variants = [(mode, None)]
                        if mode == "adam":
                            variants += [("adam+refit", 0), ("adam+refit+noise", 30)]
                        snapshot = {k: v.clone() for k, v in head.state_dict().items()}
                        for name, em in variants:
                            head.load_state_dict(snapshot)
                            with torch.no_grad():
                                feats = net.backbone(x)
                                if em is not None:
                                    fit(head, [(feats, y)], noise_steps=em)
                                pt = net(xt)
                                row = dict(
                                    task=task, kind=kind, seed=seed, steps=steps, method=name,
                                    bound=bound_per_row(head, feats, y, len(x)),
                                    nll=nll(head, pt, yt), cover=coverage(head, pt, yt),
                                    probe_epi=float(net(probe)["epistemic_scale"].mean()),
                                    noise=float(head._noise().mean()) * float(y.std()),
                                    refit_time=t_refit)
                            out.append(row)
                            print(row, flush=True)
    return out


# ---------------------------------------------------------------------------- numerics


def run_numerics(seeds):
    """Relative error of the epistemic std from float32 features, vs an all-float64 fit."""
    out = []
    D = 64
    for seed in range(seeds):
        for N in (10_000, 100_000, 1_000_000):
            for beta in (1.0, 1e-3):
                for feat in ("gauss", "relu_dead_dup"):
                    g = torch.Generator().manual_seed(seed)
                    phi = torch.randn(N, D, generator=g, dtype=F64)
                    if feat == "relu_dead_dup":
                        phi = torch.relu(phi + 3)  # offset: far from centred
                        phi[:, :8] = 0.0  # dead units
                        phi[:, 8:16] = phi[:, 16:24] * (1 + 1e-7)  # near duplicates
                    y = phi[:, 16:24].sum(-1) * 0.1 + 0.3 * torch.randn(N, generator=g,
                                                                         dtype=F64)
                    test = phi[:2000]
                    res, floor = {}, {}
                    for name, dt in (("f64", F64), ("f32", torch.float32)):
                        head = kleros.layers.VariationalRegressionNormal(
                            in_features=D, target_loc=float(y.mean()),
                            target_scale=float(y.std()))
                        head = head.double()
                        p = phi.to(dt).to(F64)  # features rounded to float32 or not
                        chunks = [(p[i:i + 65536], y[i:i + 65536]) for i in range(0, N, 65536)]
                        try:
                            fit_vll(head, chunks, kl_weight=beta, noise_steps=5)
                        except Exception as exc:  # noqa: BLE001 - recorded as a result
                            res[name] = None
                            floor[name] = repr(exc)[:120]
                            continue
                        with torch.no_grad():
                            res[name] = head(test.to(dt).to(F64))
                            d = torch.diagonal(head._factor()[0])
                            floor[name] = float(d.min())
                    if res["f64"] is None or res["f32"] is None:
                        row = dict(seed=seed, N=N, kl_weight=beta, features=feat, failed=floor)
                        out.append(row)
                        print(row, flush=True)
                        continue
                    e64 = res["f64"]["epistemic_scale"]
                    err32 = float(((res["f32"]["epistemic_scale"] - e64).abs() / e64).max())
                    loc_err = float((res["f32"]["loc"] - res["f64"]["loc"]).abs().max()
                                    / y.std())
                    row = dict(seed=seed, N=N, kl_weight=beta, features=feat,
                               min_factor_diag=floor["f64"], epi_rel_err_f32_features=err32, loc_err_f32_features=loc_err,
                               **_f32_solve_error(phi, y, beta, test, e64))
                    out.append(row)
                    print(row, flush=True)
    return out


def _f32_solve_error(phi, y, beta, test, e64):
    """Accumulate G and solve the precision in float32 throughout: the MPS question."""
    p = phi.float()
    ys = ((y - y.mean()) / y.std()).float()
    s = 1 / math.sqrt(phi.shape[1])
    u = torch.cat([p * s, torch.ones(len(p), 1)], -1)
    G = torch.zeros(u.shape[1], u.shape[1])
    for i in range(0, len(u), 65536):
        G += u[i:i + 65536].T @ u[i:i + 65536]
    sigma2 = 0.3**2 / float(y.var())
    A = G / sigma2 / beta + torch.eye(u.shape[1])
    ok = True
    try:
        L = torch.linalg.cholesky(A)
    except RuntimeError:
        ok = False
    ut = torch.cat([test.float() * s, torch.ones(len(test), 1)], -1)
    if not ok:
        return dict(f32_solve="cholesky failed")
    z = torch.linalg.solve_triangular(L, ut.T, upper=False)
    epi32 = z.pow(2).sum(0).sqrt() * float(y.std())
    # same noise as the float64 reference is not guaranteed; compare against float64 solve
    G64 = u.double().T @ u.double()
    A64 = G64 / sigma2 / beta + torch.eye(u.shape[1], dtype=F64)
    z64 = torch.linalg.solve_triangular(torch.linalg.cholesky(A64), ut.double().T, upper=False)
    epi64 = z64.pow(2).sum(0).sqrt() * float(y.std())
    cond = float(torch.linalg.cond(A64))
    return dict(f32_solve_rel_err=float(((epi32.double() - epi64).abs() / epi64).max()),
                precision_cond=cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fixed", "joint", "numerics"])
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    out = {"fixed": run_fixed, "joint": run_joint, "numerics": run_numerics}[a.what](a.seeds)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{a.what}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
