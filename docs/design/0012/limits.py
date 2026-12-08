"""L: what a prior on the output weights fixes, and what it does not.

L1 fixed features, eight input dims, the target a draw of the same Gaussian process, the
noise known: least squares against the exact posterior of a Bayesian linear layer, and its
spread far from the data, by the number of features R and of rows n. L2 the same exact
posterior on the features of task B1, which the trained head of ``fit.py`` approaches.
"""

import json
import math
import sys

import torch

from fit import toy
from proto import RFF

torch.set_default_dtype(torch.float64)
D, ELL, NOISE = 8, 1.5, 0.1


def kernel(a, b, ell):
    return torch.exp(-0.5 * torch.cdist(a, b).pow(2) / ell**2)


def nll(mean, var, y):
    return (0.5 * torch.log(2 * math.pi * var) + 0.5 * (y - mean) ** 2 / var).mean().item()


def l1(n: int, sizes: list[int], seeds: int) -> dict:
    out: dict = {}
    for seed in range(seeds):
        g = torch.Generator().manual_seed(seed)
        xtr, xte = torch.randn(n, D, generator=g), torch.randn(500, D, generator=g)
        far = torch.zeros(1, D)
        far[0, 0] = 6.0  # 4 lengthscales from the centre of the data
        xs = torch.cat([xtr, xte])
        truth = RFF(D, 8192, ELL, unit_norm=True, generator=g).double()
        y = truth(xs) @ torch.randn(8192, generator=g) + NOISE * torch.randn(len(xs), generator=g)
        ytr, yte = y[:n], y[n:]
        probe = torch.cat([xte, far])
        chol = torch.linalg.cholesky(kernel(xtr, xtr, ELL) + NOISE**2 * torch.eye(n))
        ks = kernel(probe, xtr, ELL)
        mean = ks @ torch.cholesky_solve(ytr[:, None], chol)[:, 0]
        v = torch.linalg.solve_triangular(chol, ks.T, upper=False)
        var = (1.0 - v.pow(2).sum(0)).clamp_min(0)
        out.setdefault("exact GP", []).append(
            [nll(mean[:-1], var[:-1] + NOISE**2, yte),
             (mean[:-1] - yte).pow(2).mean().sqrt().item(), var[-1].sqrt().item(), float("nan")]
        )  # fmt: skip
        for r in sizes:
            f = RFF(D, r, ELL, unit_norm=True, generator=g).double()
            ptr, pte = f(xtr), f(probe)
            # weights N(0, I): the exact posterior of a Bayesian linear layer
            s = torch.linalg.inv(torch.eye(r) + ptr.T @ ptr / NOISE**2)
            m = s @ ptr.T @ ytr / NOISE**2
            var = ((pte @ s) * pte).sum(-1)
            mean = pte @ m
            # no prior: least squares of minimum norm
            ls = (pte[:-1] @ (torch.linalg.pinv(ptr) @ ytr) - yte).pow(2).mean().sqrt().item()
            out.setdefault(f"R={r}", []).append(
                [nll(mean[:-1], var[:-1] + NOISE**2, yte),
                 (mean[:-1] - yte).pow(2).mean().sqrt().item(), var[-1].sqrt().item(), ls]
            )  # fmt: skip
    keys = ("nll", "rmse", "std_far", "rmse_least_squares")
    return {
        k: dict(zip(keys, torch.tensor(v).mean(0).tolist(), strict=True)) for k, v in out.items()
    }


def l2() -> dict:
    """Test NLL of the exact posterior on the features of B1, the noise chosen on a grid."""
    torch.set_default_dtype(torch.float32)  # the data and the draws of fit.py, seed 0
    data = toy(0)
    layers = {
        (r, ell): RFF(
            1, r, ell, unit_norm=True, loc=data["x"].mean(0),
            generator=torch.Generator().manual_seed(100),
        ).double()
        for r in (64, 128, 512)
        for ell in (0.7, 1.1, 2.0, 5.5)
    }  # fmt: skip
    torch.set_default_dtype(torch.float64)
    x, y, xt, yt = (data[k].double() for k in ("x", "y", "xt", "yt"))
    mu, sd = y.mean(), y.std()
    ys, yts = (y - mu) / sd, (yt - mu) / sd
    out = {}
    for r in (64, 128, 512):
        for ell in (0.7, 1.1, 2.0, 5.5):
            f = layers[r, ell]
            p, pt = f(x), f(xt)
            best = math.inf
            for noise in (0.02, 0.05, 0.1, 0.2, 0.5):  # standardised; the true one is 0.019
                s = torch.linalg.inv(torch.eye(r) + p.T @ p / noise**2)
                m = s @ p.T @ ys / noise**2
                var = ((pt @ s) * pt).sum(-1, keepdim=True) + noise**2
                best = min(best, nll(pt @ m, var, yts) + math.log(sd))
            out[f"R={r} ell={ell}"] = best
    return out


if __name__ == "__main__":
    results = {
        "L1 n=200": l1(200, [50, 100, 200, 400, 1600], seeds=10),
        "L1 n=4000": l1(4000, [128, 512, 2048], seeds=3),
        "L2": l2(),
    }
    with open(sys.argv[1], "w") as fh:
        json.dump(results, fh, indent=1)
    for task in ("L1 n=200", "L1 n=4000"):
        print(task, "(test NLL | RMSE | epistemic std far away | RMSE of least squares)")
        for name, v in results[task].items():
            print(
                f"  {name:9s} {v['nll']:8.3f} | {v['rmse']:.3f} | {v['std_far']:.3f} | "
                f"{v['rmse_least_squares']:8.3f}"
            )
    print("L2 (test NLL of the exact posterior)")
    for name, v in results["L2"].items():
        print(f"  {name:16s} {v:7.3f}")
