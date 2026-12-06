"""Appendix A rerun on the library code: kleros after design 0009 against kleros 0.6.0.

Run from this folder with the 0.6.0 sources unpacked somewhere, for example
``git archive v0.6.0 src | tar -x -C /tmp/kleros-0.6.0``::

    ../../../.venv/bin/python library.py results/library.json /tmp/kleros-0.6.0/src

The 0.6.0 package is copied under the name ``kleros_060`` so that both versions run in one
process on the same inputs (those of ``accuracy.py``). Every section reports the errors of
both versions against scipy, the excess of the library over 0.6.0 point by point, and for
the series the share of bitwise equal results.
"""

import json
import pathlib
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from scipy import special

from accuracy import (
    F32,
    F64,
    NP,
    SEED,
    bands,
    beta_inputs,
    beta_residual,
    loguniform,
    stats,
)

import kleros
from kleros import _math
from kleros.layers.heads.beta import beta_quantile


def load_060(src: str):
    """Import the 0.6.0 sources at ``src`` (the folder holding ``kleros/``) as ``kleros_060``."""
    root = pathlib.Path(tempfile.mkdtemp())
    shutil.copytree(pathlib.Path(src) / "kleros", root / "kleros_060")
    for path in (root / "kleros_060").rglob("*.py"):
        text = path.read_text()
        text = text.replace("from kleros.", "from kleros_060.").replace(
            "from kleros import", "from kleros_060 import"
        )
        text = text.replace("import kleros\n", "import kleros_060 as kleros\n")
        path.write_text(text)
    sys.path.insert(0, str(root))
    import kleros_060

    return kleros_060


def compare(new: np.ndarray, old: np.ndarray, ref: np.ndarray, masks: dict) -> dict:
    err_new, err_old = np.abs(new - ref), np.abs(old - ref)
    out = {}
    for name, m in masks.items():
        out[name] = {
            "library": stats(err_new[m]),
            "0.6.0": stats(err_old[m]),
            "excess over 0.6.0": stats(np.maximum(err_new - err_old, 0)[m]),
        }
    out["bitwise equal to 0.6.0"] = float(np.mean(new == old))
    out["largest |library - 0.6.0|"] = float(np.max(np.abs(new - old)))
    return out


def l1_betainc(old) -> dict:
    out = {}
    for dtype in (F32, F64):
        ta, tb, X, Y, Ad, Bd, ref = beta_inputs(400_000, dtype)
        series = Ad * Bd / (Ad + Bd) <= 1000
        with torch.no_grad():
            new = _math.betainc(ta, tb, X, Y).double().numpy()
            prev = old._math.betainc(ta, tb, X, Y).double().numpy()
        out[str(dtype)] = compare(
            new, prev, ref, {"series region": series, "Paulson region": ~series}
        )
    return out


def l2_gammainc(old) -> dict:
    out = {}
    rng = np.random.default_rng(SEED)
    for dtype in (F32, F64):
        a = loguniform(rng, 0.05, 1e4, 400_000)
        x = special.gammaincinv(a, rng.uniform(1e-4, 1 - 1e-4, a.size))
        A, X = a.astype(NP[dtype]), x.astype(NP[dtype])
        Ad, Xd = A.astype(float), X.astype(float)
        ta, tx = torch.tensor(A), torch.tensor(X)
        ref = special.gammainc(Ad, Xd)
        with torch.no_grad():
            new = _math.gammainc(ta, tx).double().numpy()
            prev = old._math.gammainc(ta, tx).double().numpy()
        series = Ad < 300
        out[str(dtype)] = compare(
            new, prev, ref, {"series region": series, "Wilson-Hilferty": ~series}
        )
    return out


def l2b_log_gammainc_pair(old) -> dict:
    """Both logs by branch, with points packed just above the split (as A2b)."""
    out = {}
    rng = np.random.default_rng(SEED)
    for dtype in (F32, F64):
        a = loguniform(rng, 0.05, 299.0, 200_000)
        x = special.gammaincinv(a, rng.uniform(1e-4, 1 - 1e-4, a.size))
        a2 = loguniform(rng, 0.05, 299.0, 100_000)
        x2 = a2 + np.sqrt(a2) + 1 + rng.uniform(0, 0.5, a2.size) * np.sqrt(a2)
        A = np.concatenate([a, a2]).astype(NP[dtype])
        X = np.concatenate([x, x2]).astype(NP[dtype])
        keep = X >= np.finfo(NP[dtype]).tiny
        A, X = A[keep], X[keep]
        Ad, Xd = A.astype(float), X.astype(float)
        split = Ad + np.sqrt(Ad) + 1
        masks = {
            "small-a series": (Xd <= split) & (Ad < 0.5),
            "series": (Xd <= split) & (Ad >= 0.5),
            "continued fraction": Xd > split,
        }
        ta, tx = torch.tensor(A), torch.tensor(X)
        with torch.no_grad():
            new = [v.double().numpy() for v in _math.log_gammainc_pair(ta, tx)]
            prev = [v.double().numpy() for v in old._math.log_gammainc_pair(ta, tx)]
        out[str(dtype)] = {
            "log P": compare(new[0], prev[0], np.log(special.gammainc(Ad, Xd)), masks),
            "log Q": compare(new[1], prev[1], np.log(special.gammaincc(Ad, Xd)), masks),
        }
    return out


def l3_beta_quantile(old) -> dict:
    out = {}
    rng = np.random.default_rng(SEED + 1)
    n = 100_000
    a, b = loguniform(rng, 0.05, 1e5, n), loguniform(rng, 0.05, 1e5, n)
    q = rng.uniform(1e-4, 1 - 1e-4, n)
    for dtype in (F32, F64):
        A, B, Q = (v.astype(NP[dtype]) for v in (a, b, q))
        Ad, Bd, Qd = A.astype(float), B.astype(float), Q.astype(float)
        ta, tb, tq = (torch.tensor(v) for v in (A, B, Q))
        series = Ad * Bd / (Ad + Bd) <= 1000
        with torch.no_grad():
            new = beta_residual(Ad, Bd, Qd, beta_quantile(ta, tb, tq))
            prev = beta_residual(Ad, Bd, Qd, old.layers.heads.beta.beta_quantile(ta, tb, tq, 30))
        res = compare(
            new, prev, np.zeros_like(new), {"series region": series, "Paulson region": ~series}
        )
        res["series region by min(a, b)"] = bands(
            np.minimum(Ad, Bd)[series], [0, 1, 10, 100, 1e5], new[series]
        )
        out[str(dtype)] = res
    return out


def gamma_quantile(module, k: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    head = module.layers.IndependentGamma()
    p = {"concentration": k, "scale": torch.ones_like(k)}
    return head._quantile_at(p, q[..., None])[..., 0]


def l4_gamma_quantile(old) -> dict:
    out = {}
    rng = np.random.default_rng(SEED + 2)
    n = 100_000
    a = loguniform(rng, 0.05, 1e4, n)
    q = rng.uniform(1e-4, 1 - 1e-4, n)
    for dtype in (F32, F64):
        A, Q = a.astype(NP[dtype]), q.astype(NP[dtype])
        Ad, Qd = A.astype(float), Q.astype(float)
        ta, tq = torch.tensor(A), torch.tensor(Q)
        with torch.no_grad():
            new = np.abs(special.gammainc(Ad, gamma_quantile(kleros, ta, tq).double().numpy()) - Qd)
            prev = np.abs(special.gammainc(Ad, gamma_quantile(old, ta, tq).double().numpy()) - Qd)
        series = Ad < 300
        res = compare(
            new, prev, np.zeros_like(new), {"series region": series, "Wilson-Hilferty": ~series}
        )
        res["series region by a"] = bands(Ad[series], [0, 1, 10, 100, 300], new[series])
        out[str(dtype)] = res
    return out


def l5_gradients(old) -> dict:
    """d Q / d shape and d Q / d level against central differences (float64), as A5."""
    rng = np.random.default_rng(SEED + 3)
    n = 400

    def check(fn, params: list[np.ndarray]) -> dict:
        ts = [torch.tensor(p, requires_grad=True) for p in params]
        grads = torch.autograd.grad(fn(*ts).sum(), ts)
        rel = []
        for i, g in enumerate(grads):
            eps = 1e-6 * np.maximum(np.abs(params[i]), 1e-3)
            up = [torch.tensor(p + (eps if j == i else 0)) for j, p in enumerate(params)]
            dn = [torch.tensor(p - (eps if j == i else 0)) for j, p in enumerate(params)]
            with torch.no_grad():
                fd = ((fn(*up) - fn(*dn)) / torch.tensor(2 * eps)).numpy()
            rel.append(np.abs(g.numpy() - fd) / np.maximum(np.abs(fd), 1e-12))
        r = np.concatenate(rel)
        return {"median rel": float(np.median(r)), "p99 rel": float(np.quantile(r, 0.99))}

    a, b = loguniform(rng, 0.3, 300, n), loguniform(rng, 0.3, 300, n)
    q = rng.uniform(0.05, 0.95, n)
    k = loguniform(rng, 0.3, 200, n)
    return {
        "beta, library": check(lambda a, b, q: beta_quantile(a, b, q)[0], [a, b, q]),
        "beta, 0.6.0": check(
            lambda a, b, q: old.layers.heads.beta.beta_quantile(a, b, q, 30)[0], [a, b, q]
        ),
        "gamma, library": check(lambda k, q: gamma_quantile(kleros, k, q), [k, q]),
        "gamma, 0.6.0": check(lambda k, q: gamma_quantile(old, k, q), [k, q]),
    }


def main() -> None:
    path, src = sys.argv[1], sys.argv[2]
    old = load_060(src)
    import kleros_060.layers.heads.beta  # noqa: F401

    results: dict = {"torch": torch.__version__, "0.6.0 sources": src}
    for name, fn in (
        ("L1 betainc", l1_betainc),
        ("L2 gammainc", l2_gammainc),
        ("L2b log_gammainc_pair", l2b_log_gammainc_pair),
        ("L3 beta quantile", l3_beta_quantile),
        ("L4 gamma quantile", l4_gamma_quantile),
        ("L5 gradients", l5_gradients),
    ):
        t = time.perf_counter()
        results[name] = fn(old)
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
