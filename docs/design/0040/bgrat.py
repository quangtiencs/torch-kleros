"""TOMS 708's bgrat in the incomplete beta function (design 0040), against design 0039.

Run from the repository: ``.venv/bin/python docs/design/0040/bgrat.py [part ...]``, the
output in ``docs/design/0040/results/``. "Before" is ``_math`` at commit a32bf39 (design
0039), read with ``git show``.

1. ``q``: ``log Q(b, z)`` for ``b < 1`` (``_log_gammaincc_below_one``) against mpmath.
2. ``terms``: the error of ``bgrat`` by its terms and by the larger shape, against scipy.
3. ``tails``: the relative error of a result below 1/2 where a shape is below 1.
4. ``sampling``: float32 draws more than 3 standard deviations from scipy's quantile.
5. ``cost``: one ``betainc`` call and one ``beta_quantile`` call, and the served
   ``IndependentBeta`` head in onnxruntime, at N = 1 and N = 1024, one thread.
"""

import importlib.util
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import mpmath
import numpy as np
import torch
from scipy import special

import kleros
from kleros import _math
from kleros.layers.heads import beta as beta_module


def _set_math(name, value):
    """Bind ``kleros._math.<name>`` to ``value`` wherever ``kleros._math`` binds it.

    ``_math`` was one file when this prototype ran; it is a package since design 0044,
    and its modules import names from one another, so setting the package's attribute
    alone would not reach them. This binds the name in the package and in every module of
    it that holds the name, as one assignment did in the single file.
    """
    import importlib

    from kleros import _math as package

    setattr(package, name, value)
    for module in sorted(set(package._WHERE.values())):
        module = importlib.import_module(module)
        if name in vars(module):
            setattr(module, name, value)

ROOT = Path(__file__).resolve().parents[3]


def before():
    """``_math`` of design 0039, loaded from git."""
    src = subprocess.run(
        ["git", "show", "a32bf39:src/kleros/_math.py"], cwd=ROOT, capture_output=True,
        text=True, check=True,
    ).stdout
    path = Path(tempfile.mkdtemp()) / "math_0039.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("math_0039", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def q():
    print("1. log Q(b, z), b < 1: error against mpmath relative to max(1, |log Q|)")
    rng = np.random.default_rng(0)
    b = np.exp(rng.uniform(np.log(1e-6), 0, 4000))
    z = np.exp(rng.uniform(np.log(1e-6), np.log(2e3), 4000))
    mpmath.mp.dps = 30
    for dtype in (torch.float64, torch.float32):
        bt, zt = torch.tensor(b, dtype=dtype), torch.tensor(z, dtype=dtype)
        ref = np.array([
            float(mpmath.log(mpmath.gammainc(float(u), float(v), regularized=True)))
            for u, v in zip(bt, zt)
        ])
        got = _math._log_gammaincc_below_one(bt, zt, _math._lgamma1p(bt), _math.lgamma(bt))
        err = np.abs(got.double().numpy() - ref) / np.maximum(1, np.abs(ref))
        print(f"   {str(dtype)[6:]}: z < 2 {err[z < 2].max():.1e}; z >= 2 {err[z >= 2].max():.1e}")
    for steps in (8, 16):
        saved = _math.BETAINC_BGRAT_Q_STEPS[torch.float32]
        _math.BETAINC_BGRAT_Q_STEPS[torch.float32] = steps
        bt, zt = torch.tensor(b, dtype=torch.float32), torch.tensor(z, dtype=torch.float32)
        above = zt.double().numpy() >= 2
        ref = np.array([
            float(mpmath.log(mpmath.gammainc(float(u), float(v), regularized=True)))
            for u, v in zip(bt[above], zt[above])
        ])
        got = _math._log_gammaincc_below_one(bt, zt, _math._lgamma1p(bt), _math.lgamma(bt))
        err = np.abs(got.double().numpy()[above] - ref) / np.maximum(1, np.abs(ref))
        _math.BETAINC_BGRAT_Q_STEPS[torch.float32] = saved
        print(f"   float32, {steps} steps of the continued fraction: {err.max():.1e}")


def terms():
    print("2. bgrat, I_x(a, b) for b < 1 at x > 1/2: relative error against scipy, max")
    rng = np.random.default_rng(1)
    n = 100000
    for lo, hi in ((1, 3), (3, 8), (8, 15), (15, 1e6)):
        a = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
        b = np.exp(rng.uniform(np.log(1e-4), 0, n))
        y = np.exp(rng.uniform(np.log(1e-12), np.log(0.5), n))
        for dtype in (torch.float64, torch.float32):
            t = [torch.tensor(v, dtype=dtype) for v in (a, b, y)]
            a64, b64, y64 = (v.double().numpy() for v in t)
            with np.errstate(all="ignore"):
                ref = special.betaincc(b64, a64, y64)
            keep = (ref > (1e-290 if dtype == torch.float64 else 1e-30)) & (ref < 0.5)
            cells = []
            for k in (3, 4, 6, 8, 12):
                d = _math._bgrat_coefficients(t[1], k)
                ga, gb = t[0], t[1]
                nu = ga + (gb - 1) / 2
                log_m = (
                    (ga - 0.5) * _math.log1p(gb / ga) - gb + gb * _math.log1p((gb + 1) / (2 * nu))
                    + _math._stirling_series(ga + gb) - _math._stirling_series(ga)
                )
                with torch.no_grad():
                    w = torch.exp(_math._bgrat_log(
                        ga, gb, log_m, _math._lgamma1p(gb), _math.lgamma(gb), d, t[2]
                    )).double().numpy()
                cells.append(f"{k}: {np.max(np.abs(w[keep] / ref[keep] - 1)):.1e}")
            print(f"   a in [{lo:g}, {hi:g}), {str(dtype)[6:]}: " + ", ".join(cells), flush=True)


def tails():
    print("3. Results below 1/2 where a shape is below 1: relative error, max (before -> after)")
    old = before()
    rng = np.random.default_rng(4)
    n = 150000
    small = np.exp(rng.uniform(np.log(1e-4), 0, n))
    large = np.exp(rng.uniform(0, np.log(1e7), n))
    flip = rng.random(n) < 0.5
    a, b = np.where(flip, small, large), np.where(flip, large, small)
    x = np.clip(special.expit(rng.uniform(-40, 40, n)), 1e-30, 1 - 1e-7)
    for dtype in (torch.float64, torch.float32):
        if dtype == torch.float32:
            a_, b_, x_ = (v.astype(np.float32).astype(np.float64) for v in (a, b, x))
            y_ = (1 - x_).astype(np.float32).astype(np.float64)
            keep = np.maximum(a, b) < 1e5
        else:
            a_, b_, x_, y_ = a, b, x, 1 - x
            keep = np.ones(n, bool)
        with np.errstate(all="ignore"):
            ref = np.where(x_ > 0.5, special.betaincc(b_, a_, y_), special.betainc(a_, b_, x_))
        t = [torch.tensor(v, dtype=dtype) for v in (a_, b_, x_, y_)]
        m = keep & (ref < 0.5) & (ref > (1e-290 if dtype == torch.float64 else 1e-30))
        big = np.maximum(a_, b_) >= 3
        cells = []
        for f in (old.betainc, _math.betainc):
            with torch.no_grad():
                v = f(*t).double().numpy()
            rel = np.abs(v / ref - 1)
            cells.append((np.abs(v - ref)[keep].max(), rel[m].max(), rel[m & big].max()))
        print(f"   {str(dtype)[6:]}: absolute {cells[0][0]:.1e} -> {cells[1][0]:.1e}; "
              f"relative {cells[0][1]:.1e} -> {cells[1][1]:.1e}; "
              f"max(a, b) >= 3: {cells[0][2]:.1e} -> {cells[1][2]:.1e}", flush=True)


def sampling():
    print("4. float32 draws more than 3 sd from their quantile, of 2 000 000 (before, after)")
    old = before()
    for a, b in ((1000.0, 0.5), (1e4, 0.9), (50.0, 0.2), (10.0, 0.001), (5.0, 0.01),
                 (1173.0, 65.0)):
        torch.manual_seed(0)
        n = 2_000_000
        u = _math.open_uniform((n,), torch.float32, torch.device("cpu"), None)
        true = special.betaincinv(a, b, u.double().numpy())
        sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        row = []
        for f in (old.betainc_at, _math.betainc_at):
            saved = _math.betainc_at
            _set_math("betainc_at", f)
            try:
                with torch.no_grad():
                    y = torch.cat([
                        beta_module.beta_quantile(torch.full_like(c, a), torch.full_like(c, b), c)[0]
                        for c in u.split(250_000)
                    ])
            finally:
                _set_math("betainc_at", saved)
            row.append(str(int((np.abs(y.double().numpy() - true) / sd > 3).sum())))
        print(f"   Beta({a:g}, {b:g}): " + ", ".join(row), flush=True)


def _median(fn, reps):
    times = []
    with torch.no_grad():
        for i in range(reps + 5):
            start = time.perf_counter()
            fn()
            if i >= 5:
                times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e3


def _cost_of(variant):
    import onnx
    import onnxruntime as ort

    torch.set_num_threads(1)
    if variant == "before":
        old = before()
        _set_math("betainc_at", old.betainc_at)
        _set_math("betainc", old.betainc)
    gen = torch.Generator().manual_seed(0)
    cells = []

    class Call(torch.nn.Module):
        def forward(self, a, b, x):
            return _math.betainc(a, b, x, 1 - x)

    path = os.path.join(tempfile.mkdtemp(), "b.onnx")
    ex = [torch.rand(8, generator=gen) * 50 + 0.5 for _ in range(2)] + [torch.rand(8, generator=gen)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(Call(), tuple(ex), path, dynamo=True, verbose=False,
                          dynamic_shapes=({0: "n"}, {0: "n"}, {0: "n"}))
    cells.append(f"betainc {len(onnx.load(path).graph.node)} nodes")
    for n in (1, 1024):
        a = torch.exp(torch.empty(n).uniform_(-2, 7, generator=gen))
        b = torch.exp(torch.empty(n).uniform_(-2, 7, generator=gen))
        q = torch.rand(n, generator=gen)
        cells.append(f"betainc N={n} {_median(lambda: _math.betainc(a, b, q, 1 - q), 50):.2f} ms")
        cells.append(f"beta_quantile N={n} "
                     f"{_median(lambda: beta_module.beta_quantile(a, b, q), 50 if n == 1 else 10):.2f} ms")
    head = kleros.layers.IndependentBeta(event_shape=1)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, head.input_size), head).eval()
    path = os.path.join(tempfile.mkdtemp(), "h.onnx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kleros.serving.export_onnx(model, torch.randn(8, 4), path)
    sess = ort.InferenceSession(path)
    cells.append(f"served head {len(onnx.load(path).graph.node)} nodes")
    for n in (1, 1024):
        feed = {sess.get_inputs()[0].name: (torch.randn(n, 4, generator=gen) * 2).numpy()}
        cells.append(f"served N={n} {_median(lambda: sess.run(None, feed), 50 if n == 1 else 10):.2f} ms")
    print(f"   {variant}: " + "; ".join(cells), flush=True)


def cost():
    print("5. Cost, float32, one thread, median (a fresh process per variant)")
    for variant in ("before", "after", "before", "after"):
        out = subprocess.run([sys.executable, __file__, "_cost", variant], capture_output=True,
                             text=True, cwd=ROOT)
        print("\n".join(line for line in out.stdout.splitlines() if line.startswith("   ")),
              flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_cost"]:
        _cost_of(sys.argv[2])
        sys.exit()
    print(f"torch {torch.__version__}")
    for part in sys.argv[1:] or ["q", "terms", "tails", "sampling", "cost"]:
        globals()[part]()
