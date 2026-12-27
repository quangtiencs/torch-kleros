"""The incomplete beta function with TOMS 708's continued fraction (design 0039), against
the series and Paulson's approximation it replaces below the switch.

Run from this folder: ``../../../.venv/bin/python betainc.py > results/betainc.txt``.

1. Accuracy against scipy (``special.betainc``, Boost's ibeta) on the grids of
   ``tests/test_accuracy_claims.py`` and on the grids of design 0009's region (``max(a, b)``
   from 1e5 to 1e6, where DLMF's continued fraction failed).
2. The defect of design 0038, "Limits": float32 draws of skewed betas that land more than
   3 standard deviations from their quantile, per 2 million draws.
3. The open defect of design 0023: ``betainc(10100, 101, 0.95332)``.
4. Graph size and latency of one call, ``N = 1`` and ``N = 4096``, eager and onnxruntime.
5. The choices: steps of the continued fraction, the switch to Paulson's approximation,
   the terms of the series, and the continued fraction where a shape is below 1.

``python betainc.py <part> ...`` runs some parts only.
"""

import math
import os
import statistics
import sys
import tempfile
import time
import warnings

import numpy as np
import torch
from scipy import special

from kleros import _math
from kleros._math import (
    LOG_SQRT_2PI,
    _stirling_rem_lanczos,
    expm1,
    log1p,
    log_sum_exp_series_blocks,
    no_grad_below_normal,
    normal_cdf,
    phi_ratio,
)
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


OLD_TERMS = 512
OLD_BLOCK = 128
OLD_SWITCH = 1000.0


def old_betainc_at(a, b):
    """Return ``(x, y) -> betainc(a, b, x, y)`` with the terms of ``a`` and ``b`` computed once.

    Both orientations of the series symmetry are prepared, since the choice depends on
    ``x``; a root finder then evaluates only the terms that depend on ``x``. The series is
    summed in blocks (:func:`log_sum_exp_series_blocks`).
    """
    big = a * b / (a + b) > OLD_SWITCH
    one = torch.ones_like(a)
    sa, sb = torch.where(big, one, a), torch.where(big, one, b)  # series shapes
    s = sa + sb
    rem = _stirling_rem_lanczos(sa) + _stirling_rem_lanczos(sb) - _stirling_rem_lanczos(s)
    half_log = 0.5 * (torch.log(sa) + torch.log(sb) - torch.log(s)) - LOG_SQRT_2PI - rem
    c1, c2 = 1 / (9 * a), 1 / (9 * b)  # Paulson
    log_ba = torch.log(b) - torch.log(a)
    ab = a + b

    def evaluate(x: Tensor, y: Tensor) -> Tensor:
        # I_0 = 0 and I_1 = 1, selected at the end: stand-ins keep log 0 out of the
        # gradient, and below the smallest normal number x and y pass none.
        at_zero, at_one = x <= 0, y <= 0
        ends = at_zero | at_one
        half = torch.full_like(x, 0.5)
        x = no_grad_below_normal(torch.where(ends, half, x))
        y = no_grad_below_normal(torch.where(ends, half, y))
        swap = x > 0.5
        aa, bb = torch.where(swap, sb, sa), torch.where(swap, sa, sb)
        xx, yy = torch.where(swap, y, x), torch.where(swap, x, y)
        log_pref = (
            -(aa * phi_ratio(xx, aa / s) + bb * phi_ratio(yy, bb / s)) + half_log - torch.log(aa)
        )

        def log_step(n: Tensor) -> Tensor:
            ratio = xx[..., None] * ((s[..., None] + n) / (aa[..., None] + 1 + n))
            return torch.log(no_grad_below_normal(ratio))

        log_sum, last = log_sum_exp_series_blocks(xx, log_step, OLD_TERMS - 1, OLD_BLOCK)
        # The terms left out, as a geometric series in the ratio r of the next one: the
        # ratios change slowly that far out. Where the terms still grow (r >= 1) the peak
        # lies beyond the series and the result is 1.
        nxt = float(OLD_TERMS - 1)
        r = xx * ((s + nxt) / (aa + 1 + nxt))
        growing = r >= 1
        rc = torch.where(growing, torch.full_like(r, 0.5), r)
        log_tail = last + torch.log(no_grad_below_normal(rc)) - log1p(-rc)
        # Where the terms grow the result is 1, and the tail would overflow exp.
        log_tail = torch.where(growing, torch.full_like(r, -math.inf), log_tail)
        log_sum = log_sum + log1p(torch.exp(log_tail - log_sum))
        # The exponent clamped, not the result: exp may overflow where the clamp would
        # then pass 0 * inf to the gradient.
        v = torch.exp((log_pref + log_sum).clamp(max=0.0))
        v = torch.where(growing, torch.ones_like(v), v)
        series = torch.where(swap, 1 - v, v)
        # I_x(a, b) = P(F(2a, 2b) <= b x / (a y)), with the cube-root normal approximation.
        # Near the mean the log of the ratio comes from t = b x / (a y) - 1 = -lam / (a y),
        # lam = a - (a + b) x formed from x below 1/2 and from y above, where each carries
        # its digits: the four logs round by |log b| eps each, which z multiplies by
        # sqrt(9h), 1.6e-4 in float32 at a = 1e7, b = 8e4. Beyond |t| = 1/2, |z| > 19.
        # near is decided without a division: a y underflows for small shapes, and its
        # zero would pass 0 * inf to the gradient. Where |t| < 1/2, a y is close to b x.
        lam = torch.where(x <= 0.5, a - ab * x, ab * y - b)
        den = a * y
        near = big & (lam.abs() < 0.5 * den)
        t = -lam / torch.where(near, den, torch.ones_like(den))
        direct = log_ba + torch.log(x) - torch.log(y)
        centred = log1p(torch.where(near, t, torch.zeros_like(t)))
        lf3 = (torch.where(near, centred, direct) / 3).clamp(-30.0, 30.0)
        f3 = torch.exp(lf3)
        z = ((1 - c2) * expm1(lf3) + (c1 - c2)) / torch.sqrt(c2 * f3 * f3 + c1)
        out = torch.where(big, normal_cdf(z), series)
        return torch.where(at_zero, torch.zeros_like(out), torch.where(at_one, 1.0, out))

    return evaluate


def old_betainc(a, b, x, y):
    a, b, x, y = torch.broadcast_tensors(a, b, x, y)
    return old_betainc_at(a, b)(x, y)


def reference(a, b, x, y):
    """scipy, from the side of x where the input carries its digits."""
    return np.where(x > 0.5, 1 - special.betainc(b, a, y), special.betainc(a, b, x))


def grids(dtype):
    """The grids of ``tests/test_accuracy_claims.py`` (``_betainc``, ``_betainc_tails``),
    and the region of design 0009 where DLMF's continued fraction failed."""
    out = {}
    rng = np.random.default_rng(0)
    a = np.exp(rng.uniform(np.log(0.1), np.log(1e5), 80000))
    b = np.exp(rng.uniform(np.log(0.1), np.log(3e6), 80000))
    near = rng.uniform(5, 2100, (2, 40000))
    large = np.exp(rng.uniform(np.log(1e3), np.log(1e8), 40000))
    small = np.exp(rng.uniform(np.log(0.1), np.log(1e5), 40000))
    flip = rng.random(40000) < 0.5
    a = np.concatenate([a, near[0], np.where(flip, large, small)])
    b = np.concatenate([b, near[1], np.where(flip, small, large)])
    if dtype == torch.float32:
        keep = np.minimum(a, b) < 1e5
        a, b = a[keep], b[keep]
    sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    x = np.clip(a / (a + b) + rng.uniform(-9, 9, a.size) * sd, 1e-300, 1 - 1e-16)
    if dtype == torch.float32:
        x = np.clip(x, 1e-30, 1 - 1e-7)
    out["within 9 sd"] = (a, b, x)
    if dtype == torch.float32:
        rng = np.random.default_rng(1)
        a = np.exp(rng.uniform(np.log(1e-4), np.log(1e8), 150000))
        b = np.exp(rng.uniform(np.log(1e-4), np.log(1e8), 150000))
        x = special.expit(rng.uniform(-40, 40, a.size))
        small = np.exp(rng.uniform(np.log(1e-4), np.log(30), 150000))
        large = np.exp(rng.uniform(np.log(10), np.log(1e8), 150000))
        far = np.exp(rng.uniform(0, np.log(700), 150000)) / (small + large)
        keep = far < 0.5
        small, large, far = small[keep], large[keep], far[keep]
        flip = rng.random(small.size) < 0.5
        a = np.concatenate([a, np.where(flip, large, small)])
        b = np.concatenate([b, np.where(flip, small, large)])
        x = np.concatenate([x, np.where(flip, 1 - far, far)])
        keep = np.minimum(a, b) < 1e5
        out["any x"] = (a[keep], b[keep], np.clip(x[keep], 1e-30, 1 - 1e-7))
    rng = np.random.default_rng(2)
    big = np.exp(rng.uniform(np.log(1e5), np.log(1e6), 40000))
    other = np.exp(rng.uniform(np.log(1.0), np.log(1e4), 40000))
    flip = rng.random(40000) < 0.5
    a, b = np.where(flip, big, other), np.where(flip, other, big)
    sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    x = np.clip(a / (a + b) + rng.uniform(-9, 9, a.size) * sd, 1e-300, 1 - 1e-16)
    if dtype == torch.float32:
        x = np.clip(x, 1e-30, 1 - 1e-7)
    out["max(a, b) in [1e5, 1e6)"] = (a, b, x)
    return out


def accuracy():
    print("1. Absolute error against scipy (max), by the branch of the new code")
    for dtype in (torch.float32, torch.float64):
        switch = _math.BETAINC_SWITCHES[dtype]
        for name, (a, b, x) in grids(dtype).items():
            y = 1 - x
            if dtype == torch.float32:
                a, b, x = (v.astype(np.float32).astype(np.float64) for v in (a, b, x))
                y = (1 - x).astype(np.float32).astype(np.float64)
            ref = reference(a, b, x, y)
            t = [torch.tensor(v, dtype=dtype) for v in (a, b, x, y)]
            with torch.no_grad():
                e_old = np.abs(old_betainc(*t).double().numpy() - ref)
                e_new = np.abs(_math.betainc(*t).double().numpy() - ref)
            small = np.minimum(a, b) < 1
            big = ~small & (a * b / (a + b) > switch)
            cells = []
            for label, m in (("all", np.ones_like(small)), ("series", small),
                             ("fraction", ~small & ~big), ("Paulson", big)):
                if m.any():
                    cells.append(f"{label} {np.nanmax(e_old[m]):.1e} -> {np.nanmax(e_new[m]):.1e}")
            print(f"   {str(dtype)[6:]} {name} (n = {a.size}, NaN {int(np.isnan(e_new).sum())}): "
                  + "; ".join(cells), flush=True)


def _errors(dtype, a, b, x, f=None):
    y = 1 - x
    if dtype == torch.float32:
        a, b, x = (v.astype(np.float32).astype(np.float64) for v in (a, b, x))
        y = (1 - x).astype(np.float32).astype(np.float64)
    ref = reference(a, b, x, y)
    t = [torch.tensor(v, dtype=dtype) for v in (a, b, x, y)]
    with torch.no_grad():
        got = (f or _math.betainc)(*t).double().numpy()
    return np.abs(got - ref)


def choices():
    """The steps, the switches and the series terms of D2 and D3."""
    print("5. Choices, absolute error against scipy (max)")
    rng = np.random.default_rng(7)
    n = 40000
    for dtype, switch, counts in ((torch.float32, 1000.0, (32, 64, 128)),
                                  (torch.float64, 30000.0, (128, 256, 512))):
        # The continued fraction up to the switch: h from 1 to the switch, 9 sd around.
        h = np.exp(rng.uniform(0, np.log(switch), n))
        ratio = np.exp(rng.uniform(np.log(1e-3), np.log(1e3), n))
        a = h * (1 + ratio) / ratio
        b = a * ratio
        keep = (a >= 1) & (b >= 1)
        a, b = a[keep], b[keep]
        sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        x = np.clip(a / (a + b) + rng.uniform(-9, 9, a.size) * sd, 1e-30, 1 - 1e-7)
        saved = _math.BETAINC_CF_STEPS[dtype]
        cells = []
        for steps in counts:
            _math.BETAINC_CF_STEPS[dtype] = steps
            cells.append(f"{steps} steps {_errors(dtype, a, b, x).max():.1e}")
        _math.BETAINC_CF_STEPS[dtype] = saved
        print(f"   {str(dtype)[6:]} continued fraction, h up to {switch:g}: " + ", ".join(cells))
        # Paulson's approximation just above candidate switches.
        cells = []
        for s in (1e3, 3e3, 1e4, 3e4):
            hh = np.exp(rng.uniform(np.log(s), np.log(1.2 * s), n))
            a = hh * (1 + ratio) / ratio
            b = a * ratio
            sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
            x = np.clip(a / (a + b) + rng.uniform(-9, 9, a.size) * sd, 1e-30, 1 - 1e-7)
            cells.append(f"h {s:g}: {_errors(dtype, a, b, x, old_betainc).max():.1e}")
        print(f"   {str(dtype)[6:]} Paulson just above h: " + ", ".join(cells))
        # The series where min(a, b) < 1: any x.
        small = np.exp(rng.uniform(np.log(1e-4), 0, n))
        large = np.exp(rng.uniform(np.log(1e-4), np.log(1e8), n))
        flip = rng.random(n) < 0.5
        a, b = np.where(flip, small, large), np.where(flip, large, small)
        x = np.clip(special.expit(rng.uniform(-40, 40, n)), 1e-30, 1 - 1e-7)
        keep = np.minimum(a, b) < 1e5
        saved = _math.BETAINC_SERIES_TERMS[dtype]
        cells = []
        for terms in (32, 64, 128, 256):
            _math.BETAINC_SERIES_TERMS[dtype] = terms
            cells.append(f"{terms} terms {_errors(dtype, a[keep], b[keep], x[keep]).max():.1e}")
        _math.BETAINC_SERIES_TERMS[dtype] = saved
        print(f"   {str(dtype)[6:]} series, min(a, b) < 1: " + ", ".join(cells), flush=True)
    # The continued fraction where one shape is below 1 (not adopted).
    import inspect

    src = inspect.getsource(_math.betainc_at).replace(
        "small = torch.minimum(a, b) < 1", "small = torch.maximum(a, b) < 1")
    ns = dict(vars(_math))
    exec(src, ns)
    variant = ns["betainc_at"]
    small = np.exp(rng.uniform(np.log(1e-3), 0, n))
    large = np.exp(rng.uniform(0, np.log(1e6), n))
    flip = rng.random(n) < 0.5
    a, b = np.where(flip, small, large), np.where(flip, large, small)
    x = np.clip(special.expit(rng.uniform(-30, 30, n)), 1e-30, 1 - 1e-7)
    for dtype in (torch.float32, torch.float64):
        saved = _math.BETAINC_CF_STEPS[dtype]
        cells = []
        for steps in (64, 256, 1024):
            _math.BETAINC_CF_STEPS[dtype] = steps
            e = _errors(dtype, a, b, x, lambda a_, b_, x_, y_: variant(a_, b_)(x_, y_))
            cells.append(f"{steps} steps {e.max():.1e}")
        _math.BETAINC_CF_STEPS[dtype] = saved
        print(f"   {str(dtype)[6:]} continued fraction, min(a, b) < 1 <= max(a, b): "
              + ", ".join(cells), flush=True)


def sampling():
    print("2. float32 draws more than 3 sd from their quantile, of 2 000 000")
    for a, b in ((1173.0, 65.0), (100.0, 5.0), (30.0, 2.0), (1e3, 0.5), (1e4, 0.9), (50.0, 0.2), (2.0, 2.0)):
        torch.manual_seed(0)
        n = 2_000_000
        u = _math.open_uniform((n,), torch.float32, torch.device("cpu"), None)
        rows = []
        for label, f in (("old", old_betainc_at), ("new", _math.betainc_at)):
            saved = _math.betainc_at
            _set_math("betainc_at", f)
            try:
                with torch.no_grad():
                    y = torch.cat([
                        beta_module.beta_quantile(torch.full_like(c, a), torch.full_like(c, b), c)[0]
                        for c in u.split(200_000)
                    ])
            finally:
                _set_math("betainc_at", saved)
            y64, u64 = y.double().numpy(), u.double().numpy()
            true = special.betaincinv(a, b, u64)
            sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
            rows.append(f"{label} {int((np.abs(y64 - true) / sd > 3).sum())}")
        print(f"   Beta({a:g}, {b:g}): " + ", ".join(rows), flush=True)


def defect_0023():
    print("3. betainc(10100, 101, 0.95332), scipy", f"{special.betainc(10100, 101, 0.95332):.3e}")
    a, b, x = (torch.tensor([v], dtype=torch.float64) for v in (10100.0, 101.0, 0.95332))
    print(f"   old {old_betainc(a, b, x, 1 - x).item():.3e}  new {_math.betainc(a, b, x, 1 - x).item():.3e}")


def cost():
    import onnx
    import onnxruntime as ort

    torch.set_num_threads(1)
    print("4. One call, one thread: ONNX nodes; median ms eager / onnxruntime")

    class Call(torch.nn.Module):
        def __init__(self, f):
            super().__init__()
            self.f = f

        def forward(self, a, b, x):
            return self.f(a, b, x, 1 - x)

    def series_only(a, b, x, y):
        return _math.betainc(a, b, x, y, series_only=True)

    for label, f in (("old", old_betainc), ("new", _math.betainc), ("series_only", series_only)):
        for dtype in (torch.float32,):
            gen = torch.Generator().manual_seed(0)
            path = os.path.join(tempfile.mkdtemp(), "b.onnx")
            ex = [torch.rand(8, generator=gen, dtype=dtype) * 50 + 0.5 for _ in range(2)]
            ex.append(torch.rand(8, generator=gen, dtype=dtype))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.onnx.export(Call(f), tuple(ex), path, dynamo=True,
                                  dynamic_shapes=({0: "n"}, {0: "n"}, {0: "n"}))
            nodes = len(onnx.load(path).graph.node)
            sess = ort.InferenceSession(path)
            cells = []
            for n, reps in ((1, 200), (4096, 20)):
                a = torch.exp(torch.empty(n).uniform_(-2, 7, generator=gen)).to(dtype)
                b = torch.exp(torch.empty(n).uniform_(-2, 7, generator=gen)).to(dtype)
                x = torch.rand(n, generator=gen, dtype=dtype)
                feed = {i.name: v.numpy() for i, v in zip(sess.get_inputs(), (a, b, x))}
                for fn in (lambda: f(a, b, x, 1 - x), lambda: sess.run(None, feed)):
                    times = []
                    with torch.no_grad():
                        for i in range(reps + 5):
                            t = time.perf_counter()
                            fn()
                            if i >= 5:
                                times.append(time.perf_counter() - t)
                    cells.append(f"{statistics.median(times) * 1e3:.3f}")
            print(f"   {label} {str(dtype)[6:]}: {nodes} nodes; N=1 {cells[0]} / {cells[1]} ms; "
                  f"N=4096 {cells[2]} / {cells[3]} ms", flush=True)


if __name__ == "__main__":
    print(f"torch {torch.__version__}")
    parts = sys.argv[1:] or ["accuracy", "sampling", "defect_0023", "cost", "choices"]
    for p in parts:
        globals()[p]()
