"""Measure the centred and published CRPS of IndependentTruncatedNormal (draft design 0026).

R  float64 centred form against the mpmath reference (published form at 80 digits with
   tail probabilities, itself checked against quadrature of the definition)
P  float32 against the reference on the same float32 inputs, per regime, with the
   published form in float32 on the same grid; error relative to max(score, 1e-3 sd)
G  gradients: non-finite counts, float32 against float64 (loc, scale, y), and
   d CRPS / dy against 2F - 1 from mpmath
C  time of the score and its backward pass for 4000 elements, one thread, next to nll

Run: .venv/bin/python measure_tn.py [rows]   (from the repository root or anywhere)
"""

import json
import math
import statistics
import sys
import time
import warnings
from pathlib import Path

import mpmath as mp
import torch

import kleros

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import tn_forms  # noqa: E402
import tn_ref  # noqa: E402

F32, F64 = torch.float32, torch.float64
ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
BOUNDS = {"low=0": (0.0, None), "high=0": (None, 0.0), "[0, 1]": (0.0, 1.0)}


def sd_ref(lo, hi, loc, scale) -> float:
    a, b, _, s, _ = tn_ref._oriented(lo, hi, loc, scale, loc)
    sa, sb = tn_ref._sf(a), tn_ref._sf(b)
    zm = sa - sb
    pa = mp.npdf(a)
    pb = mp.npdf(b) if b != mp.inf else mp.mpf(0)
    bpb = b * pb if b != mp.inf else mp.mpf(0)
    var = 1 + (a * pa - bpb) / zm - ((pa - pb) / zm) ** 2
    return float(s * mp.sqrt(var))


def regimes(lo, hi):
    """Yield (name, loc, scale) in float64 for one pair of bounds."""
    g = torch.Generator().manual_seed(7)
    n = ROWS
    two = lo is not None and hi is not None
    centre = 0.5 if two else (lo if lo is not None else hi)
    yield "inside, scale ~ 1", centre + torch.randn(n, dtype=F64, generator=g), torch.exp(
        0.5 * torch.randn(n, dtype=F64, generator=g)
    )
    for width in (1e-2, 1e-4, 1e-6):
        loc = torch.randn(n, dtype=F64, generator=g)
        scale = width * (0.5 + torch.rand(n, dtype=F64, generator=g))
        yield f"relative spread {width:g}", loc, scale
    for al in (3.0, 10.0, 30.0, 1e2, 1e3, 1e4):
        scale = torch.exp(torch.randn(n, dtype=F64, generator=g))
        side = torch.rand(n, generator=g) < 0.5 if two else None
        if lo is not None and (side is None or True):
            loc_lo = lo - al * scale
        if hi is not None:
            loc_hi = hi + al * scale
        if two:
            loc = torch.where(side, loc_lo, loc_hi)
        else:
            loc = loc_lo if lo is not None else loc_hi
        yield f"far tail, |alpha| = {al:g}", loc, scale
    if two:
        for ratio in (1e-2, 1e-4, 1e-6):
            scale = (hi - lo) / ratio * (0.5 + torch.rand(n, dtype=F64, generator=g))
            loc = 0.5 + 2 * scale * torch.randn(n, dtype=F64, generator=g)
            yield f"narrow interval, width/scale {ratio:g}", loc, scale


def targets(head, loc, scale, sd, lo, hi):
    """Targets per row, in float64: [n, k]."""
    p = {"loc": loc, "scale": scale}
    g = torch.Generator().manual_seed(11)
    cols = [head.sample(p, generator=g), loc.clamp(-math.inf if lo is None else lo,
                                                     math.inf if hi is None else hi)]
    cols += list(head.quantiles(p, [0.001, 0.5, 0.999]).unbind(-1))
    if lo is not None:
        cols += [torch.full_like(loc, lo), lo - 10 * sd, lo - 1000 * sd]
        if hi is None:
            cols += [lo + 10 * sd, lo + 1000 * sd]
    if hi is not None:
        cols += [torch.full_like(loc, hi), hi + 10 * sd, hi + 1000 * sd]
        if lo is None:
            cols += [hi - 10 * sd, hi - 1000 * sd]
    return torch.stack(cols, -1)


def rel(a, ref, floor):
    err = (a.double() - ref).abs() / torch.maximum(ref.abs(), floor)
    ok = torch.isfinite(ref)
    bad = ~torch.isfinite(a)
    return float(err[ok & ~bad].max()) if bool((ok & ~bad).any()) else float("nan"), int(bad.sum())


def run_regime(lo, hi, name, loc64, scale64):
    head = kleros.layers.IndependentTruncatedNormal(low=lo, high=hi).double()
    loc32, scale32 = loc64.float(), scale64.float()
    sd = torch.tensor([sd_ref(lo, hi, a, b) for a, b in zip(loc32.tolist(), scale32.tolist())],
                      dtype=F64)
    y64 = targets(head, loc32.double(), scale32.double(), sd, lo, hi)
    k = y64.shape[-1]
    y32 = y64.float()
    L = loc32[:, None].expand(-1, k).reshape(-1)
    S = scale32[:, None].expand(-1, k).reshape(-1)
    Y = y32.reshape(-1)
    SD = sd[:, None].expand(-1, k).reshape(-1)
    ref = torch.tensor([tn_ref.ref(lo, hi, a, b, c) for a, b, c in
                        zip(L.tolist(), S.tolist(), Y.tolist())], dtype=F64)
    floor = 1e-3 * SD
    out = {}
    # R
    c64 = tn_forms.centred(L.double(), S.double(), Y.double(), lo, hi)
    out["R_float64"], _ = rel(c64, ref, floor)
    # P
    Lg, Sg, Yg = (t.clone().requires_grad_() for t in (L, S, Y))
    c32 = tn_forms.centred(Lg, Sg, Yg, lo, hi)
    out["P_float32"], out["non_finite"] = rel(c32.detach(), ref, floor)
    out["negative"] = int((c32.detach() < 0).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pub = tn_forms.published(L, S, Y, lo, hi)
    out["published_float32"], out["published_non_finite"] = rel(pub, ref, floor)
    out["published_negative"] = int((pub < 0).sum())
    # log_prob on the same rows (inside the support only)
    inside = head._in_support(Y.double())
    lp64 = head.log_prob({"loc": L.double(), "scale": S.double()}, Y.double())
    head32 = kleros.layers.IndependentTruncatedNormal(low=lo, high=hi)
    lp32 = head32.log_prob({"loc": L, "scale": S}, Y)
    okl = inside & torch.isfinite(lp64)
    out["log_prob_float32"] = float(((lp32.double() - lp64).abs() / (1 + lp64.abs()))[okl].max())
    # G
    c32.sum().backward()
    g32 = torch.stack([Lg.grad, Sg.grad, Yg.grad], -1).double()
    L6, S6, Y6 = (t.double().clone().requires_grad_() for t in (L, S, Y))
    tn_forms.centred(L6, S6, Y6, lo, hi).sum().backward()
    g64 = torch.stack([L6.grad, S6.grad, Y6.grad], -1)
    out["grad_non_finite_float32"] = int((~torch.isfinite(g32)).any(-1).sum())
    out["grad_non_finite_float64"] = int((~torch.isfinite(g64)).any(-1).sum())
    gerr = (g32 - g64).abs() / torch.clamp(g64.abs(), min=1e-3)
    fin = torch.isfinite(gerr)
    out["grad_float32_vs_float64"] = [float(gerr[..., j][fin[..., j]].max()) for j in range(3)]
    cdf = torch.tensor([tn_ref.cdf(lo, hi, a, b, c) for a, b, c in
                        zip(L.tolist(), S.tolist(), Y.tolist())], dtype=F64)
    out["dy_float64_vs_2F-1"] = float((g64[:, 2] - (2 * cdf - 1)).abs().max())
    out["dy_float32_vs_2F-1"] = float((g32[:, 2] - (2 * cdf - 1)).abs().max())
    out["points"] = int(L.numel())
    return out


def cost():
    torch.set_num_threads(1)
    res = {}
    for label, (lo, hi) in BOUNDS.items():
        head = kleros.layers.IndependentTruncatedNormal(low=lo, high=hi)
        g = torch.Generator().manual_seed(0)
        raw = torch.randn(4000, 2, generator=g, requires_grad=True)
        with torch.no_grad():
            y = head.sample(head(raw), generator=g)

        def crps(p):
            return tn_forms.centred(p["loc"], p["scale"], y, lo, hi).sum()

        def nll(p):
            return head.nll(p, y).sum()

        row = {}
        for key, fn in (("nll", nll), ("crps", crps)):
            times = []
            for _ in range(53):
                t0 = time.perf_counter()
                torch.autograd.grad(fn(head(raw)), raw)
                times.append(time.perf_counter() - t0)
            row[key] = 1000 * statistics.median(times[3:])
        res[label] = row
        print(f"C {label}: nll {row['nll']:.3f} ms, crps {row['crps']:.3f} ms, "
              f"ratio {row['crps'] / row['nll']:.1f}", flush=True)
    return res


def check_reference():
    """The mpmath reference against quadrature of the definition, a few rows per case."""
    worst = 0.0
    g = torch.Generator().manual_seed(3)
    for label, (lo, hi) in BOUNDS.items():
        for loc, scale, y in [(0.3, 0.7, 0.2), (-2.0, 0.5, 0.05), (2.5, 1.0, 0.4),
                              (-30.0, 1.0, 0.02), (30.0, 1.0, -0.02), (0.5, 50.0, 0.7),
                              (-1.0, 2.0, 3.0), (1.0, 0.1, -0.4)]:
            if lo is None:
                loc, y = -loc, -y
            r, q = tn_ref.ref(lo, hi, loc, scale, y), tn_ref.quad(lo, hi, loc, scale, y)
            worst = max(worst, abs(r - q) / q)
    print(f"reference vs quadrature: {worst:.1e}")
    return worst


def main():
    results = {"reference_vs_quadrature": check_reference()}
    for label, (lo, hi) in BOUNDS.items():
        for name, loc, scale in regimes(lo, hi):
            r = run_regime(lo, hi, name, loc, scale)
            results[f"{label} | {name}"] = r
            print(f"{label:7s} | {name:34s} | R {r['R_float64']:.1e} | P {r['P_float32']:.1e} "
                  f"(nf {r['non_finite']}, neg {r['negative']}) | lp {r['log_prob_float32']:.1e} | "
                  f"pub {r['published_float32']:.1e} (nf {r['published_non_finite']}, "
                  f"neg {r['published_negative']}) | G nf {r['grad_non_finite_float32']}/"
                  f"{r['grad_non_finite_float64']} f32 {max(r['grad_float32_vs_float64']):.1e} "
                  f"dy64 {r['dy_float64_vs_2F-1']:.1e} dy32 {r['dy_float32_vs_2F-1']:.1e}",
                  flush=True)
    results["cost"] = cost()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "truncated_normal.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
