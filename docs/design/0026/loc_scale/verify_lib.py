"""The library crps of both heads: float64 against mpmath on a subset, float32 against
float64 on the regime grids, the df <= 1 error, and the cost against nll.

Run: .venv/bin/python verify_lib.py
"""

import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

import kleros

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import measure_skt  # noqa: E402
import measure_tn  # noqa: E402
import skt_ref  # noqa: E402
import tn_ref  # noqa: E402

warnings.simplefilter("ignore")
measure_tn.ROWS = 200
measure_skt.ROWS = 1000
F32, F64 = torch.float32, torch.float64

r_tn = p_tn = 0.0
for bname, (lo, hi) in measure_tn.BOUNDS.items():
    h64 = kleros.layers.IndependentTruncatedNormal(low=lo, high=hi).double()
    h32 = kleros.layers.IndependentTruncatedNormal(low=lo, high=hi)
    for name, loc, scale in measure_tn.regimes(lo, hi):
        sd = torch.tensor([measure_tn.sd_ref(lo, hi, float(a), float(b)) for a, b in zip(loc, scale)],
                          dtype=F64)
        y = measure_tn.targets(h64, loc, scale, sd, lo, hi)
        k = y.shape[-1]
        L, S, SD = (t[:, None].expand(-1, k).reshape(-1) for t in (loc, scale, sd))
        Y = y.reshape(-1)
        L32, S32, Y32 = L.float(), S.float(), Y.float()
        c64 = h64.crps({"loc": L32.double(), "scale": S32.double()}, Y32.double())
        c32 = h32.crps({"loc": L32, "scale": S32}, Y32).double()
        floor = 1e-3 * SD
        p_tn = max(p_tn, float(((c32 - c64).abs() / torch.maximum(c64, floor)).max()))
        for i in range(0, 5 * k):  # 5 rows of every regime against mpmath
            ref = tn_ref.ref(lo, hi, float(L32[i]), float(S32[i]), float(Y32[i]))
            r_tn = max(r_tn, abs(float(c64[i]) - ref) / max(ref, 1e-3 * float(SD[i])))
print(f"IndependentTruncatedNormal: float64 vs mpmath {r_tn:.1e}; float32 vs float64 {p_tn:.1e}")

r_s = p_s = 0.0
for df in measure_skt.DFS:
    h64 = kleros.layers.IndependentSkewStudentT(df=df).double()
    h32 = kleros.layers.IndependentSkewStudentT(df=df)
    for name, loc, scale, gam in measure_skt.regimes():
        p = {"loc": loc.float().double(), "scale": scale.float().double(),
             "asymmetry": gam.float().double()}
        sp = measure_skt.spread_of(p["scale"], p["asymmetry"])
        y = measure_skt.targets(h64, p, sp)
        q, Y = measure_skt.flat(p, y.float().double())
        SP = measure_skt.spread_of(q["scale"], q["asymmetry"])
        c64 = h64.crps(q, Y)
        c32 = h32.crps({kk: v.float() for kk, v in q.items()}, Y.float()).double()
        p_s = max(p_s, float(((c32 - c64).abs() / torch.maximum(c64, 1e-3 * SP)).max()))
        if name.startswith("gamma"):
            for i in range(0, 3 * y.shape[-1]):
                ref = skt_ref.crps(float(q["loc"][i]), float(q["scale"][i]),
                                   float(q["asymmetry"][i]), float(Y[i]), df)
                r_s = max(r_s, abs(float(c64[i]) - ref) / max(ref, 1e-3 * float(SP[i])))
print(f"IndependentSkewStudentT: float64 vs mpmath {r_s:.1e}; float32 vs float64 {p_s:.1e}")

for df in (1.0, 0.8):
    try:
        kleros.layers.IndependentSkewStudentT(df=df).crps(
            {"loc": torch.zeros(1), "scale": torch.ones(1), "asymmetry": torch.ones(1)},
            torch.zeros(1))
    except ValueError as e:
        print("df =", df, "->", e)

torch.set_num_threads(1)


def timed(fn, raw):
    times = []
    for _ in range(53):
        t0 = time.perf_counter()
        torch.autograd.grad(fn(raw), raw)
        times.append(time.perf_counter() - t0)
    return 1000 * statistics.median(times[3:])


g = torch.Generator().manual_seed(0)
for head in (kleros.layers.IndependentTruncatedNormal(low=0.0),
             kleros.layers.IndependentTruncatedNormal(high=0.0),
             kleros.layers.IndependentTruncatedNormal(low=0.0, high=1.0),
             kleros.layers.IndependentSkewStudentT(df=1.5),
             kleros.layers.IndependentSkewStudentT(df=3.0),
             kleros.layers.IndependentSkewStudentT(df=30.0)):
    raw = torch.randn(4000, head.input_size, generator=g, requires_grad=True)
    with torch.no_grad():
        y = head.sample(head(raw), generator=g)
    tn = timed(lambda r: head.nll(head(r), y).sum(), raw)
    tc = timed(lambda r: head.crps(head(r), y).sum(), raw)
    print(f"C {head!r}: nll {tn:.3f} ms, crps {tc:.3f} ms, ratio {tc / tn:.1f}")
