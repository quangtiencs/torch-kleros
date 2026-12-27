"""The prototypes of D2 (design 0041) on the rows of F3, against float64.

Run from the repository: ``.venv/bin/python docs/design/0041/d2.py``, the output in
``docs/design/0041/results/d2.txt``. The rows are those of ``extremes.py``. Variants,
each patched in for the run:

- V1: ``log(prob1)`` of the negative binomial heads as ``log mu - log(r + mu)``;
- V2: ``no_grad_below_normal`` on ``num`` in the log of ``_math.phi_ratio``;
- V3: ``log_beta_prefactor`` with ``phi_ratio(x s, a)`` for ``phi_ratio(x, a / s)``.

For each combination: the rows with a finite loss and a non-finite gradient; of the rows
whose float64 gradient is at most 1e6, those still not finite and the largest error of
the finite ones (``|g32 - g64| / (1 + |g64|)``); the largest relative error of the loss.
Then the gradients of the rows that V1 and V2 make finite, against float64.
"""

import copy
import itertools
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
warnings.filterwarnings("ignore")
import torch
import evaluate_heads as E
from kleros import _math
from kleros.layers.heads import negative_binomial as nbm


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

orig_phi, orig_pref, orig_lp = _math.phi_ratio, _math.log_beta_prefactor, nbm.IndependentNegativeBinomial._log_prob

def phi_v2(num, den):
    r = num / den
    u = r - 1
    centred = u - torch.log1p(torch.where(r < 0.5, torch.zeros_like(u), u))
    direct = u - (torch.log(_math.no_grad_below_normal(num)) - torch.log(den))
    us = u.clamp(-0.01, 0.01)
    poly = torch.zeros_like(us)
    for m in range(8, -1, -1):
        poly = (-1) ** m / (m + 2) + us * poly
    series = us * us * poly
    out = torch.where(r < 0.5, direct, centred)
    return torch.where(u.abs() < 0.01, series, out)

def pref_v3(a, b, x, y, rem=_math.stirling_rem):
    s = a + b
    return (-(a * _math.phi_ratio(x * s, a) + b * _math.phi_ratio(y * s, b))
            + 0.5 * (torch.log(a) + torch.log(b) - torch.log(s)) - _math.LOG_SQRT_2PI
            - (rem(a) + rem(b) - rem(s)))

def lp_v1(self, p, y):
    mu, r = p["rate"], p["concentration"]
    prob, prob1 = self._probs(p)
    count = nbm._is_count(y)
    k = torch.where(count, y, torch.zeros_like(y))
    lp = _math.log_beta_prefactor(r, k + 1, prob, prob1) - torch.log(k + r) - (torch.log(mu) - torch.log(r + mu))
    return torch.where(count, lp, torch.full_like(lp, -torch.inf))

def setv(v1, v2, v3):
    _set_math("phi_ratio", phi_v2 if v2 else orig_phi)
    _set_math("log_beta_prefactor", pref_v3 if v3 else orig_pref)
    nbm.IndependentNegativeBinomial._log_prob = lp_v1 if v1 else orig_lp

def rows(name):
    setv(0, 0, 0)
    head = E.make(name)
    g = torch.Generator().manual_seed(0)
    p32 = head(torch.randn(E.raw_shape(head, 1024), generator=g))
    with torch.no_grad():
        y = head.sample(p32, generator=g)
    y = y[E._valid_rows(head, p32, y)]
    for scale in (10, 30):
        raw = torch.randn(E.raw_shape(head, y.shape[0]), generator=g) * scale
    return head, raw, y

for name in ("IndependentNegativeBinomial", "IndependentZeroInflatedNegativeBinomial", "IndependentTweedie"):
    head, raw, y = rows(name)
    h64 = copy.deepcopy(head).double()
    for v in itertools.product((0, 1), repeat=3):
        setv(*v)
        L, L64 = E.per_sample_loss(head), E.per_sample_loss(h64)
        r = raw.clone().requires_grad_()
        l = L(head(r), y); fin = torch.isfinite(l)
        (g32,) = torch.autograd.grad(torch.where(fin, l, 0.0).sum(), r)
        r64 = raw.double().requires_grad_()
        l64 = L64(h64(r64), y.double()); f64 = torch.isfinite(l64)
        (g64,) = torch.autograd.grad(torch.where(f64, l64, 0.0).sum(), r64)
        gfin = torch.isfinite(g32).all(-1)
        bad = int((fin & ~gfin).sum())
        small = (g64.abs().max(-1).values <= 1e6) & fin
        err = ((g32.double() - g64).abs() / (1 + g64.abs())).max(-1).values[small & gfin]
        lerr = ((l.double() - l64).abs() / (1 + l64.abs()))[fin & f64]
        print(f"{name[11:]:32s} V1={v[0]} V2={v[1]} V3={v[2]}: finite loss, grad not {bad:3d}; "
              f"small-gradient rows not finite {int((small & ~gfin).sum())}, their grad err max {float(err.max()):.1e}; loss err max {float(lerr.max()):.1e}", flush=True)
    setv(0, 0, 0)

print("--- rows fixed by V1 + V2: float32 gradient against float64")
for name in ("IndependentNegativeBinomial", "IndependentZeroInflatedNegativeBinomial", "IndependentTweedie"):
    head, raw, y = rows(name)
    h64 = copy.deepcopy(head).double()
    def grads(v):
        setv(*v)
        L = E.per_sample_loss(head); r = raw.clone().requires_grad_()
        l = L(head(r), y); fin = torch.isfinite(l)
        (g32,) = torch.autograd.grad(torch.where(fin, l, 0.0).sum(), r)
        return g32, fin
    g0, fin = grads((0, 0, 0)); g1, _ = grads((1, 1, 0)); setv(0, 0, 0)
    r64 = raw.double().requires_grad_(); L64 = E.per_sample_loss(h64)
    l64 = L64(h64(r64), y.double()); (g64,) = torch.autograd.grad(torch.where(torch.isfinite(l64), l64, 0.0).sum(), r64)
    fixed = fin & ~torch.isfinite(g0).all(-1) & torch.isfinite(g1).all(-1)
    same = fin & torch.isfinite(g0).all(-1)
    print(f"{name[11:]}: same bits elsewhere {bool(torch.equal(g0[same], g1[same]))}")
    for i in fixed.nonzero().flatten().tolist():
        print(f"   row {i}: float32 {[f'{v:.3g}' for v in g1[i].tolist()]} float64 {[f'{v:.3g}' for v in g64[i].tolist()]}")
