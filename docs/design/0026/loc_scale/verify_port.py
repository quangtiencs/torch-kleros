"""Compare the library _crps of both heads with the prototypes, values and gradients.

Run: .venv/bin/python verify_port.py
"""

import sys
import warnings
from pathlib import Path

import torch

import kleros

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import measure_skt  # noqa: E402
import measure_tn  # noqa: E402
import skt_forms  # noqa: E402
import tn_forms  # noqa: E402

warnings.simplefilter("ignore")
measure_tn.ROWS = 200
measure_skt.ROWS = 500


def grads(fn, *xs):
    xs = [x.clone().requires_grad_() for x in xs]
    out = fn(*xs)
    out.sum().backward()
    return out.detach(), [x.grad for x in xs]


def compare(a, b):
    va, ga = a
    vb, gb = b
    dv = float(((va - vb).abs() / vb.abs().clamp(min=1e-300)).max())
    dg = max(float((x - y).abs().max()) for x, y in zip(ga, gb, strict=True))
    same = bool(torch.equal(va, vb)) and all(torch.equal(x, y) for x, y in zip(ga, gb, strict=True))
    return same, dv, dg


worst = {}
for bname, (lo, hi) in measure_tn.BOUNDS.items():
    head64 = kleros.layers.IndependentTruncatedNormal(low=lo, high=hi).double()
    for name, loc, scale in measure_tn.regimes(lo, hi):
        sd = torch.tensor([measure_tn.sd_ref(lo, hi, float(a), float(b)) for a, b in zip(loc, scale)],
                          dtype=torch.float64)
        y = measure_tn.targets(head64, loc, scale, sd, lo, hi)
        k = y.shape[-1]
        L = loc[:, None].expand(-1, k).reshape(-1)
        S = scale[:, None].expand(-1, k).reshape(-1)
        Y = y.reshape(-1)
        for dt in (torch.float32, torch.float64):
            head = kleros.layers.IndependentTruncatedNormal(low=lo, high=hi).to(dt)
            args = (L.to(dt), S.to(dt), Y.to(dt))
            lib = grads(lambda a, b, c: head.crps({"loc": a, "scale": b}, c), *args)
            pro = grads(lambda a, b, c: tn_forms.centred(a, b, c, lo, hi), *args)
            same, dv, dg = compare(lib, pro)
            key = ("TruncatedNormal", str(dt))
            w = worst.setdefault(key, [True, 0.0, 0.0])
            w[0] &= same
            w[1] = max(w[1], dv)
            w[2] = max(w[2], dg)

for df in measure_skt.DFS:
    for name, loc, scale, gam in measure_skt.regimes():
        head64 = kleros.layers.IndependentSkewStudentT(df=df).double()
        p = {"loc": loc, "scale": scale, "asymmetry": gam}
        y = measure_skt.targets(head64, p, measure_skt.spread_of(scale, gam))
        q, Y = measure_skt.flat(p, y)
        for dt in (torch.float32, torch.float64):
            head = kleros.layers.IndependentSkewStudentT(df=df).to(dt)
            args = (q["loc"].to(dt), q["scale"].to(dt), q["asymmetry"].to(dt), Y.to(dt))
            lib = grads(lambda a, b, c, d: head.crps({"loc": a, "scale": b, "asymmetry": c}, d), *args)
            pro = grads(lambda a, b, c, d: skt_forms.centred(a, b, c, d, df), *args)
            same, dv, dg = compare(lib, pro)
            key = ("SkewStudentT", str(dt))
            w = worst.setdefault(key, [True, 0.0, 0.0])
            w[0] &= same
            w[1] = max(w[1], dv)
            w[2] = max(w[2], dg)

for key, (same, dv, dg) in worst.items():
    print(f"{key[0]:16s} {key[1]:14s} bit-identical {same}  max rel value diff {dv:.1e}  "
          f"max abs grad diff {dg:.1e}")
