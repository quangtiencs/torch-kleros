"""Measurements of design 0020. ``python experiments.py {fixed,joint,eb} [--seeds N]``.

fixed : features that do not change. Classification: random Fourier features of three
        spirals under the discriminative head, the sparse GP classification head on the raw
        inputs with frozen hyper-parameters. Regression with few rows: random Fourier
        features under the Student-t head. Adam for a number of steps against the fit.
joint : a backbone trained with the head by Adam, then the posterior refitted on the
        training features (``+noise``: with the noise, Student-t). Spirals and MNIST for
        the classification heads (the generative head refitted by the joint bound, a
        different objective), the gap and Friedman data with 300 rows for the Student-t.
eb    : empirical Bayes for ``prior_scale`` on fixed features, against the default.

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
from proto import (
    eb_prior,
    fit_discriminative,
    fit_generative_joint,
    fit_sparse_gp_class,
    fit_student_t,
)

RESULTS = Path(__file__).parent / "results"
torch.set_num_threads(2)


# ---------------------------------------------------------------------------- data


def spirals(n, seed, K=3, noise=0.25):
    """Three interleaved spirals in 2-D, labels 0..K-1."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, K, (n,), generator=g)
    t = torch.rand(n, generator=g) * 3 + 0.3
    angle = t * 1.6 + y * 2 * math.pi / K
    x = torch.stack([t * torch.cos(angle), t * torch.sin(angle)], -1)
    return x + noise * torch.randn(n, 2, generator=g), y


def gap_data(n, seed, noise=0.1):
    g = torch.Generator().manual_seed(seed)
    side = torch.randint(0, 2, (n,), generator=g) * 2 - 1
    x = (side * (1 + 2 * torch.rand(n, generator=g)))[:, None]
    return x, torch.sin(2 * x[:, 0]) + noise * torch.randn(n, generator=g)


def friedman(n, seed, noise=0.3):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 8, generator=g)
    y = (10 * torch.sin(math.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2
         + 10 * x[:, 3] + 5 * x[:, 4]) / 5 + noise * torch.randn(n, generator=g)
    return x, y


_MNIST = None


def mnist(n_train=10_000):
    global _MNIST
    if _MNIST is None:
        import torchvision

        root = Path.home() / ".cache" / "kleros"
        tr = torchvision.datasets.MNIST(root, train=True, download=True)
        te = torchvision.datasets.MNIST(root, train=False, download=True)
        _MNIST = (tr.data.flatten(1).float() / 255, tr.targets, te.data.flatten(1).float() / 255,
                  te.targets)
    x, y, xt, yt = _MNIST
    return x[:n_train], y[:n_train], xt, yt


# ---------------------------------------------------------------------------- metrics


def nll(head, p, y):
    return float(head.nll(p, y).mean())


def accuracy(head, p, y):
    return float((head.mode(p) == y).float().mean())


def coverage(head, p, y, level=0.9):
    q = head.quantiles(p, [(1 - level) / 2, (1 + level) / 2])
    return float(((y >= q[..., 0]) & (y <= q[..., 1])).float().mean())


def bound_per_row(head, feats, y, num_train, kl_weight=1.0):
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=num_train, kl_weight=kl_weight)
    with torch.no_grad():
        return float(loss_fn(head(feats), y))


def adam_head(head, feats, y, steps, lr, params, batch=256, seed=0):
    num_train = getattr(head, "num_train", len(feats))
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=num_train)
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(feats), (min(batch, len(feats)),), generator=g)
        loss = loss_fn(head(feats[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()


# ---------------------------------------------------------------------------- fixed


def run_fixed(seeds, only=None):
    out = []
    for seed in (range(seeds) if only is None else [only]):
        for task in ("rff_class", "gp_class", "rff_t"):
            torch.manual_seed(seed)
            if task == "rff_t":
                x, y = gap_data(200, seed)
                xt, yt = gap_data(2000, seed + 100)
            else:
                x, y = spirals(4000, seed)
                xt, yt = spirals(2000, seed + 100)
            if task in ("rff_class", "rff_t"):
                rff = kleros.layers.RandomFourierFeatures(in_features=x.shape[1], out_features=256)
                rff.estimate_lengthscale_(x)
                with torch.no_grad():
                    f, ft = rff(x), rff(xt)
            else:
                f, ft = x, xt
            if task == "rff_class":
                def make():
                    return kleros.layers.VariationalDiscriminativeClassificationCategorical(
                        in_features=256, num_categories=3, prior_scale=1.0)

                def q_params(h):
                    return list(h.parameters())

                fits = {"mm": lambda h: fit_discriminative(h, [(f, y)], max_iter=2000, tol=1e-9),
                        "mm_accel": lambda h: fit_discriminative(h, [(f, y)], max_iter=2000,
                                                                 tol=1e-9, accel=True)}
            elif task == "gp_class":
                proto_head = kleros.layers.SparseGPClassificationCategorical(
                    in_features=2, num_categories=3, num_inducing=30)
                proto_head.init_inducing_(x, generator=torch.Generator().manual_seed(seed))
                state = proto_head.state_dict()

                def make():
                    h = kleros.layers.SparseGPClassificationCategorical(
                        in_features=2, num_categories=3, num_inducing=30)
                    h.load_state_dict(state)
                    return h

                def q_params(h):
                    return [h.inducing_loc, h.constant, h.scale_tril_raw]

                fits = {"mm": lambda h: fit_sparse_gp_class(h, [(f, y)], max_iter=2000, tol=1e-9),
                        "mm_accel": lambda h: fit_sparse_gp_class(h, [(f, y)], max_iter=2000,
                                                                  tol=1e-9, accel=True)}
            else:
                stats = dict(target_loc=float(y.mean()), target_scale=float(y.std()))

                def make():
                    return kleros.layers.VariationalRegressionStudentT(
                        in_features=256, num_train=len(f), prior_scale=1.0, **stats)

                def q_params(h):
                    return list(h.parameters())

                fits = {"closed": lambda h: fit_student_t(h, [(f, y)]),
                        "closed+noise": lambda h: fit_student_t(h, [(f, y)], fit_noise=True)}

            def metrics(h):
                with torch.no_grad():
                    p = h(ft)
                    row = dict(bound=bound_per_row(h, f, y, len(f)), nll=nll(h, p, yt))
                    if task == "rff_t":
                        row["cover"] = coverage(h, p, yt)
                    else:
                        row["acc"] = accuracy(h, p, yt)
                return row

            for name, fit in fits.items():
                h = make()
                t0 = time.perf_counter()
                res = fit(h)
                t = time.perf_counter() - t0
                iters = len(res) - 1 if isinstance(res, list) else res
                row = dict(task=task, seed=seed, method=name, steps=iters, time=t, **metrics(h))
                out.append(row)
                print(row, flush=True)
            for steps in (250, 1000, 4000, 16000):
                for lr in (1e-2, 3e-2):
                    h = make()
                    t0 = time.perf_counter()
                    adam_head(h, f, y, steps, lr, q_params(h), seed=seed)
                    t = time.perf_counter() - t0
                    row = dict(task=task, seed=seed, method=f"adam{lr:g}", steps=steps, time=t,
                               **metrics(h))
                    out.append(row)
                    print(row, flush=True)
    return out


# ---------------------------------------------------------------------------- joint


class Net(nn.Module):
    def __init__(self, d_in, head, width=64, spectral=False):
        super().__init__()

        def lin(i, o):
            if spectral:
                return kleros.layers.SpectralLinear(in_features=i, out_features=o, coeff=0.95)
            return nn.Linear(i, o)

        self.backbone = nn.Sequential(lin(d_in, width), nn.ReLU(), lin(width, width), nn.ReLU())
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(x))


def _class_head(kind, K):
    if kind == "disc":
        return kleros.layers.VariationalDiscriminativeClassificationCategorical(
            in_features=64, num_categories=K)
    if kind == "gp":
        return kleros.layers.SparseGPClassificationCategorical(
            in_features=64, num_categories=K, num_inducing=50)
    return kleros.layers.VariationalGenerativeClassificationCategorical(
        in_features=64, num_categories=K)


def run_joint(seeds, steps_list=(500, 2000)):
    out = []
    jobs = [("spirals", k) for k in ("disc", "gp", "gen")]
    jobs += [("mnist", k) for k in ("disc", "gp", "gen")]
    jobs += [("gap", "t"), ("friedman", "t")]
    for task, kind in jobs:
        for seed in range(seeds):
            for steps in steps_list:
                if task == "spirals":
                    x, y = spirals(4000, seed)
                    xt, yt = spirals(2000, seed + 100)
                elif task == "mnist":
                    x, y, xt, yt = mnist()
                elif task == "gap":
                    x, y = gap_data(300, seed)
                    xt, yt = gap_data(2000, seed + 100)
                else:
                    x, y = friedman(300, seed)
                    xt, yt = friedman(2000, seed + 100)
                torch.manual_seed(seed)
                if kind == "t":
                    head = kleros.layers.VariationalRegressionStudentT(
                        in_features=64, num_train=len(x), target_loc=float(y.mean()),
                        target_scale=float(y.std()))
                else:
                    head = _class_head(kind, 3 if task == "spirals" else 10)
                net = Net(x.shape[1], head, spectral=(kind == "gp"))
                if kind == "gp":
                    with torch.no_grad():
                        head.init_inducing_(net.backbone(x),
                                            generator=torch.Generator().manual_seed(0))
                loss_fn = kleros.losses.ELBOLoss(head, net, num_train=len(x))
                opt = torch.optim.Adam(net.parameters(), lr=3e-3)
                g = torch.Generator().manual_seed(seed)
                for _ in range(steps):
                    net.train()
                    idx = torch.randint(0, len(x), (min(256, len(x)),), generator=g)
                    loss = loss_fn(net(x[idx]), y[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                net.eval()
                if kind == "t":
                    variants = [("adam", None), ("refit", lambda h, b: fit_student_t(h, b)),
                                ("refit+noise",
                                 lambda h, b: fit_student_t(h, b, fit_noise=True))]
                elif kind == "disc":
                    variants = [("adam", None),
                                ("refit", lambda h, b: fit_discriminative(h, b, accel=True))]
                elif kind == "gp":
                    variants = [("adam", None),
                                ("refit", lambda h, b: fit_sparse_gp_class(h, b, accel=True))]
                else:
                    variants = [("adam", None), ("joint EM", lambda h, b: fit_generative_joint(h, b))]
                snapshot = {k: v.clone() for k, v in head.state_dict().items()}
                for name, fit in variants:
                    head.load_state_dict(snapshot)
                    with torch.no_grad():
                        feats = net.backbone(x)
                        t0 = time.perf_counter()
                        res = None if fit is None else fit(head, [(feats, y)])
                        t = time.perf_counter() - t0
                        pt = net(xt)
                        row = dict(task=task, kind=kind, seed=seed, steps=steps, method=name,
                                   bound=bound_per_row(head, feats, y, len(x)),
                                   nll=nll(head, pt, yt), fit_time=t,
                                   fit_steps=(len(res) - 1 if isinstance(res, list) else res))
                        if kind == "t":
                            row["cover"] = coverage(head, pt, yt)
                            row["noise"] = float(head._noise().mean()) * float(y.std())
                        else:
                            row["acc"] = accuracy(head, pt, yt)
                    out.append(row)
                    print(row, flush=True)
    return out


# ---------------------------------------------------------------------------- empirical Bayes


def run_eb(seeds):
    from kleros.layers.last_layer._fit import fit_regression

    out = []
    for seed in range(seeds):
        for task in ("rff_reg", "rff_reg_200", "rff_class", "rff_class_200"):
            torch.manual_seed(seed)
            rows = 200 if task.endswith("_200") else 4000
            if task.startswith("rff_reg"):
                x, y = gap_data(rows, seed)
                xt, yt = gap_data(2000, seed + 100)
            else:
                x, y = spirals(rows, seed)
                xt, yt = spirals(2000, seed + 100)
            rff = kleros.layers.RandomFourierFeatures(in_features=x.shape[1], out_features=256)
            rff.estimate_lengthscale_(x)
            with torch.no_grad():
                f, ft = rff(x), rff(xt)
            for prior in ("1.0", "default", "eb"):
                if task.startswith("rff_reg"):
                    h = kleros.layers.VariationalRegressionNormal(
                        in_features=256, prior_scale=None if prior == "default" else 1.0,
                        target_loc=float(y.mean()), target_scale=float(y.std()))

                    def fit(h, b):
                        fit_regression(h, b, None, 1.0, True)
                else:
                    h = kleros.layers.VariationalDiscriminativeClassificationCategorical(
                        in_features=256, num_categories=3,
                        prior_scale=None if prior == "default" else 1.0)

                    def fit(h, b):
                        fit_discriminative(h, b, accel=True, tol=1e-9)
                hist = None
                t0 = time.perf_counter()
                if prior == "eb":
                    hist = eb_prior(h, fit, [(f, y)], rounds=2000)
                else:
                    fit(h, [(f, y)])
                t = time.perf_counter() - t0
                with torch.no_grad():
                    p = h(ft)
                    row = dict(task=task, seed=seed, prior=prior,
                               prior_scale=h._layer_prior_scale,
                               rounds=None if hist is None else len(hist) - 1, time=t,
                               bound=bound_per_row(h, f, y, len(f)), nll=nll(h, p, yt))
                    if task.startswith("rff_reg"):
                        row["cover"] = coverage(h, p, yt)
                    else:
                        row["acc"] = accuracy(h, p, yt)
                out.append(row)
                print(row, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fixed", "joint", "eb"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None, help="fixed: one seed only")
    a = ap.parse_args()
    if a.what == "fixed":
        out = run_fixed(a.seeds, a.seed)
    else:
        out = {"joint": run_joint, "eb": run_eb}[a.what](a.seeds)
    RESULTS.mkdir(exist_ok=True)
    name = a.what if a.seed is None else f"{a.what}_seed{a.seed}"
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
