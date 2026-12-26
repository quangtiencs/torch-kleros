"""The graph of ``bgrat`` without its Python loops (design 0042, D2), against D1.

Run from the repository: ``.venv/bin/python docs/design/0042/bgrat.py``, the output in
``docs/design/0042/results/d2.txt``. "Before" is ``_math`` at commit 639a1d7 (D1), read
with ``git show``.

1. ``lgamma1p``: ``lgamma(1 + b)`` for ``0 < b <= 1`` against mpmath.
2. ``tails``: the relative error of ``I_x(a, b)`` where ``bgrat`` applies (``b < 1``, ``a``
   from 3 in float32 and 8 in float64, ``x > 1/2``) against mpmath, the float32 inputs
   rounded first.
3. ``domain``: where before and after differ over the whole domain, value and gradient.
4. ``nodes``: the ONNX nodes of one float32 ``betainc`` call.
"""

import importlib.util
import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import mpmath
import numpy as np
import onnx
import torch
from scipy import special

from kleros import _math

ROOT = Path(__file__).resolve().parents[3]


def before():
    """``_math`` of D1, loaded from git."""
    src = subprocess.run(
        ["git", "show", "639a1d7:src/kleros/_math.py"], cwd=ROOT, capture_output=True,
        text=True, check=True,
    ).stdout
    path = Path(tempfile.mkdtemp()) / "math_d1.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("math_d1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULES = {"before": before(), "after": _math}


def lgamma1p():
    print("1. lgamma(1 + b), 0 < b <= 1, against mpmath")
    rng = np.random.default_rng(0)
    b = np.concatenate([np.exp(rng.uniform(np.log(1e-35), 0, 3000)),
                        np.linspace(0.4, 0.9999, 2000), [1.0, 0.5, 1e-30]])
    mpmath.mp.dps = 50
    for dtype in (torch.float64, torch.float32):
        bt = torch.tensor(b, dtype=dtype)
        bd = bt.double().numpy()
        ref = np.array([float(mpmath.loggamma(1 + mpmath.mpf(v))) for v in bd])
        low = bd <= 0.5
        for name, module in MODULES.items():
            err = np.abs(module._lgamma1p(bt).double().numpy() - ref)
            print(f"   {dtype} {name}: relative, b <= 1/2: {(err / np.maximum(np.abs(ref), 1e-300))[low].max():.1e}; "
                  f"absolute, b > 1/2: {err[~low].max():.1e}", flush=True)


def _ref(a, b, y):
    with mpmath.workdps(40 + int(max(0, -np.log10(y)))):
        one = mpmath.mpf(1)
        return float(mpmath.betainc(mpmath.mpf(a), mpmath.mpf(b), 0, one - mpmath.mpf(y),
                                    regularized=True))


def tails():
    print("2. I_x(a, b) where bgrat applies, below 1/2: relative error against mpmath")
    rng = np.random.default_rng(0)
    n = 1500
    a = np.exp(rng.uniform(np.log(3), np.log(1e7), n))
    b = np.exp(rng.uniform(np.log(1e-30), np.log(0.999), n))
    b[:300] = np.exp(rng.uniform(np.log(1e-4), np.log(0.999), 300))
    # y from a level of the gamma limit nu (-log x) ~ Gamma(b), 1e-30 to 0.4.
    level = np.exp(rng.uniform(np.log(1e-30), np.log(0.4), n))
    z = special.gammainccinv(b, level)
    z = np.where(np.isfinite(z) & (z > 0), z, 1.0)
    y = -np.expm1(-z / (a + (b - 1) / 2))
    for dtype, low, tiny in ((torch.float64, 8.0, 1e-300), (torch.float32, 3.0, 1e-30)):
        ad, bd, yd = a, b, y
        if dtype == torch.float32:
            ad, bd, yd = (v.astype(np.float32).astype(np.float64) for v in (a, b, y))
        keep = (ad >= low) & (yd < 0.5) & (yd >= torch.finfo(dtype).tiny)
        ad, bd, yd = ad[keep], bd[keep], yd[keep]
        ref = np.array([_ref(*t) for t in zip(ad, bd, yd, strict=True)])
        ok = ref >= tiny
        at, bt, yt = (torch.tensor(v[ok], dtype=dtype) for v in (ad, bd, yd))
        for name, module in MODULES.items():
            got = module.betainc(at, bt, 1 - yt, yt).double().numpy()
            rel = np.abs(got - ref[ok]) / ref[ok]
            wide = bd[ok] >= 1e-4
            print(f"   {dtype} {name}: {ok.sum()} points, max {rel.max():.1e}, "
                  f"b >= 1e-4 {rel[wide].max():.1e}, median {np.median(rel):.1e}", flush=True)


def domain():
    print("3. Before against after, 200 000 points of a in [e^-8, e^16], b down to e^-30")
    for dtype in (torch.float64, torch.float32):
        gen = torch.Generator().manual_seed(1)
        m = 200_000
        a = torch.exp(torch.empty(m, dtype=dtype).uniform_(-8, 16, generator=gen))
        low = -30 if dtype == torch.float64 else -20
        b = torch.exp(torch.empty(m, dtype=dtype).uniform_(low, 16, generator=gen))
        x = torch.rand(m, dtype=dtype, generator=gen)
        out = {}
        for name, module in MODULES.items():
            args = [v.clone().requires_grad_() for v in (a, b, x)]
            v = module.betainc(args[0], args[1], args[2], 1 - args[2])
            out[name] = (v.detach(), torch.autograd.grad(v.sum(), args))
        v0, v1 = out["before"][0], out["after"][0]
        grat = (b < 1) & (a >= _math.BETAINC_BGRAT_MIN[dtype]) & (x > 0.5)
        differ = v0 != v1
        rel = ((v0 - v1).abs() / v0.abs().clamp(min=torch.finfo(dtype).tiny)).max()
        grel = max(((p - q).abs() / p.abs().clamp(min=1e-30)).max().item()
                   for p, q in zip(out["before"][1], out["after"][1], strict=True))
        finite = all(bool(torch.isfinite(t).all()) for t in out["after"][1])
        print(f"   {dtype}: {int(differ.sum())} differ, {int((differ & ~grat).sum())} outside "
              f"bgrat; relative difference {rel:.1e}, of the gradient {grel:.1e}; "
              f"gradient finite: {finite}", flush=True)


def nodes():
    print("4. ONNX nodes of one float32 betainc call")
    for name, module in MODULES.items():

        class Call(torch.nn.Module):
            def forward(self, a, b, x, module=module):
                return module.betainc(a, b, x, 1 - x)

        gen = torch.Generator().manual_seed(0)
        ex = tuple(torch.rand(8, generator=gen) * 50 + 0.5 for _ in range(2)) + (
            torch.rand(8, generator=gen),
        )
        path = os.path.join(tempfile.mkdtemp(), "b.onnx")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(Call(), ex, path, dynamo=True, verbose=False,
                              dynamic_shapes=({0: "n"}, {0: "n"}, {0: "n"}))
        print(f"   {name}: {len(onnx.load(path).graph.node)}", flush=True)


if __name__ == "__main__":
    print(f"torch {torch.__version__}")
    lgamma1p()
    tails()
    domain()
    nodes()
