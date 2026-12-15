"""Measure the centred CRPS of IndependentSkewStudentT (draft design 0026).

R  float64 against mpmath quadrature of the definition (a subset of rows per df)
I  asymmetry = 1 against IndependentStudentT.crps in float64
P  float32 against float64 on the same float32 inputs, per regime; the naive two-piece
   form with the published Student's t score in float32 on the same grid
G  gradients: non-finite counts, float32 against float64 (loc, scale, asymmetry, y), and
   d CRPS / dy against 2F - 1 (the head's float64 cdf)
C  time of the score and its backward pass for 4000 elements, one thread, next to nll

Run: .venv/bin/python measure_skt.py [rows] [quadrature rows]
"""

import json
import math
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

import kleros

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import skt_forms  # noqa: E402
import skt_ref  # noqa: E402

F32, F64 = torch.float32, torch.float64
ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
QROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 25
DFS = (1.5, 3.0, 30.0)


def log_uniform_gamma(n, g, lo=0.1, hi=10.0):
    return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(n, dtype=F64, generator=g))


def regimes():
    g = torch.Generator().manual_seed(17)
    n = ROWS
    yield "gamma in [0.1, 10], scale ~ 1", torch.randn(n, dtype=F64, generator=g), torch.exp(
        0.5 * torch.randn(n, dtype=F64, generator=g)), log_uniform_gamma(n, g)
    for gam in (0.1, 10.0):
        yield f"gamma = {gam:g}, scale ~ 1", torch.randn(n, dtype=F64, generator=g), torch.exp(
            0.5 * torch.randn(n, dtype=F64, generator=g)), torch.full((n,), gam, dtype=F64)
    for width in (1e-2, 1e-4, 1e-6):
        yield f"relative spread {width:g}", torch.randn(n, dtype=F64, generator=g), width * (
            0.5 + torch.rand(n, dtype=F64, generator=g)), log_uniform_gamma(n, g)
    yield "loc 250000, scale ~ 0.5", 250000 + 0.5 * torch.randn(n, dtype=F64, generator=g), 0.5 * torch.exp(
        0.5 * torch.randn(n, dtype=F64, generator=g)), log_uniform_gamma(n, g)


def spread_of(scale, gam):
    return scale * (gam + 1 / gam) / 2


def targets(head, p, spread):
    g = torch.Generator().manual_seed(19)
    cols = [head.sample(p, generator=g), p["loc"]]
    cols += list(head.quantiles(p, [0.001, 0.5, 0.999]).unbind(-1))
    for k in (10, 1000):
        cols += [p["loc"] - k * spread, p["loc"] + k * spread]
    return torch.stack(cols, -1)


def flat(p, y):
    k = y.shape[-1]
    q = {n: v[:, None].expand(-1, k).reshape(-1) for n, v in p.items()}
    return q, y.reshape(-1)


def run(df, name, loc, scale, gam):
    head = kleros.layers.IndependentSkewStudentT(df=df).double()
    p32 = {"loc": loc.float(), "scale": scale.float(), "asymmetry": gam.float()}
    p64r = {k: v.double() for k, v in p32.items()}
    sp = spread_of(p64r["scale"], p64r["asymmetry"])
    y64 = targets(head, p64r, sp)
    q32, Y32 = flat(p32, y64.float())
    q64 = {k: v.double() for k, v in q32.items()}
    Y64 = Y32.double()
    SP = spread_of(q64["scale"], q64["asymmetry"])
    floor = 1e-3 * SP
    out = {}
    args32 = [q32[k].clone().requires_grad_() for k in ("loc", "scale", "asymmetry")] + [Y32.clone().requires_grad_()]
    c32 = skt_forms.centred(*args32[:3], args32[3], df)
    args64 = [q64[k].clone().requires_grad_() for k in ("loc", "scale", "asymmetry")] + [Y64.clone().requires_grad_()]
    c64 = skt_forms.centred(*args64[:3], args64[3], df)
    err = (c32.detach().double() - c64.detach()).abs() / torch.maximum(c64.detach(), floor)
    fin = torch.isfinite(c64.detach())
    out["P_float32"] = float(err[fin].max())
    out["non_finite"] = int((~torch.isfinite(c32.detach())).sum())
    out["negative"] = int((c32.detach() < 0).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nv = skt_forms.naive(q32["loc"], q32["scale"], q32["asymmetry"], Y32, df)
    bad = ~torch.isfinite(nv)
    nerr = (nv.double() - c64.detach()).abs() / torch.maximum(c64.detach(), floor)
    out["naive_float32"] = float(nerr[fin & ~bad].max())
    out["naive_non_finite"] = int(bad.sum())
    out["naive_negative"] = int((nv < 0).sum())
    lp32 = kleros.layers.IndependentSkewStudentT(df=df).log_prob(q32, Y32).double()
    lp64 = head.log_prob(q64, Y64)
    out["log_prob_float32"] = float(((lp32 - lp64).abs() / (1 + lp64.abs())).max())
    c32.sum().backward()
    c64.sum().backward()
    g32 = torch.stack([a.grad for a in args32], -1).double()
    g64 = torch.stack([a.grad for a in args64], -1)
    out["grad_non_finite_float32"] = int((~torch.isfinite(g32)).any(-1).sum())
    out["grad_non_finite_float64"] = int((~torch.isfinite(g64)).any(-1).sum())
    gerr = (g32 - g64).abs() / g64.abs().clamp(min=1e-3)
    out["grad_float32_vs_float64"] = [float(gerr[:, j].max()) for j in range(4)]
    cdf = head.cdf(q64, Y64)
    out["dy_float64_vs_2F-1"] = float((g64[:, 3] - (2 * cdf - 1)).abs().max())
    out["dy_float32_vs_2F-1"] = float((g32[:, 3] - (2 * cdf - 1)).abs().max())
    out["points"] = int(Y32.numel())
    # R: a subset of rows against quadrature
    if QROWS and name.startswith(("gamma in", "gamma = ")):
        k = y64.shape[-1]
        idx = range(0, min(QROWS * k, Y64.numel()))
        worst = 0.0
        for i in idx:
            ref = skt_ref.crps(float(q64["loc"][i]), float(q64["scale"][i]), float(q64["asymmetry"][i]),
                               float(Y64[i]), df)
            worst = max(worst, abs(float(c64[i]) - ref) / max(ref, 1e-3 * float(SP[i])))
        out["R_float64_vs_quadrature"] = worst
        out["R_points"] = len(idx)
    return out


def identity():
    res = {}
    g = torch.Generator().manual_seed(23)
    for df in DFS:
        head = kleros.layers.IndependentStudentT(df=df)
        z = torch.cat([torch.linspace(-50, 50, 2001, dtype=F64), torch.logspace(-8, 6, 500, dtype=F64),
                       -torch.logspace(-8, 6, 500, dtype=F64)])
        loc = torch.randn(z.shape, dtype=F64, generator=g)
        sc = torch.exp(torch.randn(z.shape, dtype=F64, generator=g))
        y = loc + sc * z
        lib = head.crps({"loc": loc, "scale": sc}, y)
        c = skt_forms.centred(loc, sc, torch.ones_like(loc), y, df)
        res[str(df)] = float(((c - lib).abs() / lib).max())
    print("I asymmetry = 1 vs IndependentStudentT (float64):", res, flush=True)
    return res


def cost():
    torch.set_num_threads(1)
    res = {}
    for df in DFS:
        head = kleros.layers.IndependentSkewStudentT(df=df)
        sym = kleros.layers.IndependentStudentT(df=df)
        g = torch.Generator().manual_seed(0)
        raw = torch.randn(4000, 3, generator=g, requires_grad=True)
        raw2 = torch.randn(4000, 2, generator=g, requires_grad=True)
        with torch.no_grad():
            y = head.sample(head(raw), generator=g)
        fns = {
            "nll": (head, raw, lambda p: head.nll(p, y).sum()),
            "crps": (head, raw, lambda p: skt_forms.centred(p["loc"], p["scale"], p["asymmetry"], y, df).sum()),
            "StudentT crps": (sym, raw2, lambda p: sym.crps(p, y).sum()),
        }
        row = {}
        for key, (h, r, fn) in fns.items():
            times = []
            for _ in range(53):
                t0 = time.perf_counter()
                torch.autograd.grad(fn(h(r)), r)
                times.append(time.perf_counter() - t0)
            row[key] = 1000 * statistics.median(times[3:])
        res[str(df)] = row
        print(f"C df={df}: nll {row['nll']:.3f} ms, crps {row['crps']:.3f} ms "
              f"(ratio {row['crps'] / row['nll']:.1f}), IndependentStudentT crps "
              f"{row['StudentT crps']:.3f} ms", flush=True)
    return res


def main():
    results = {"identity": identity()}
    try:
        skt_forms.check_df(1.0)
    except ValueError as e:
        results["df<=1 message"] = str(e)
        print("df = 1:", e)
    for df in DFS:
        for name, loc, scale, gam in regimes():
            r = run(df, name, loc, scale, gam)
            results[f"df={df} | {name}"] = r
            extra = f" | R {r['R_float64_vs_quadrature']:.1e} ({r['R_points']})" if "R_points" in r else ""
            print(f"df={df:4} | {name:30s} | P {r['P_float32']:.1e} (nf {r['non_finite']}, neg "
                  f"{r['negative']}) | lp {r['log_prob_float32']:.1e} | naive {r['naive_float32']:.1e} "
                  f"(nf {r['naive_non_finite']}, neg {r['naive_negative']}) | G nf "
                  f"{r['grad_non_finite_float32']}/{r['grad_non_finite_float64']} f32 "
                  f"{max(r['grad_float32_vs_float64']):.1e} dy64 {r['dy_float64_vs_2F-1']:.1e} "
                  f"dy32 {r['dy_float32_vs_2F-1']:.1e}{extra}", flush=True)
    results["cost"] = cost()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "skew_student_t.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
