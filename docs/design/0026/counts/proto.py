"""Measurements of draft design 0026 for IndependentPoisson and IndependentNegativeBinomial.

R  float64 against references: the definition summed at 60 digits (modest parameters), and
   the closed form at 30 to 60 digits over the whole grid
P  float32 against a float64 reference on the same float32-rounded inputs, by regime and
   by kind of target; the centred form with three sources of the cdf, and the published
   form
G  gradients: finite values, float32 against a float64 reference (fourth-order central
   differences of the float64 reference), the float64 autograd against the same, and
   d CRPS / d y against 2F(n) - 1
C  cost of the score and its backward pass, 4000 elements, one thread, next to the NLL
Z  the zero-inflated compositions, float32 against 60 digits

Run: python proto.py [R] [P] [G] [C] [Z]
Writes results.json next to this file; NOTES.md copies its numbers.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import torch
from scipy import special as sc

import kleros

sys.path.insert(0, str(Path(__file__).parent))
import forms  # noqa: E402
import ref  # noqa: E402

F32, F64 = torch.float32, torch.float64
HERE = Path(__file__).parent
RESULTS: dict[str, object] = {}

LAMS = [1e-6, 1e-4, 1e-2, 0.3, 1.0, 3.0, 30.0, 1e3, 1e4, 1e5, 1e6]
MUS = [1e-6, 1e-3, 1.0, 1e2, 1e4, 1e6]
RS = [1e-3, 0.1, 1.0, 10.0, 1e3, 1e6]
CDFS = ("kleros", "kleros64", "exact")


def r32(x: float) -> float:
    return float(np.float32(x))


def targets(mu: float, sd: float) -> list[tuple[str, float]]:
    """Targets by kind: at 0, at the mean, within 3 sd, 10 and 1000 sd away, non-integer,
    negative."""
    out: list[tuple[str, float]] = [("y = 0", 0.0), ("centre", float(math.floor(mu)))]
    for z in (-3, -2, -1, -0.5, 0.5, 1, 2, 3):
        y = round(mu + z * sd)
        if y >= 0:
            out.append(("centre", float(y)))
    for z, kind in ((10, "10 sd"), (-10, "10 sd"), (1000, "1000 sd")):
        y = round(mu + z * sd)
        if y > 0:
            out.append((kind, float(y)))
    out += [("small counts", 1.0), ("small counts", 2.0), ("small counts", 5.0)]
    out += [("non-integer", v + 0.37) for _, v in list(out) if v + 0.37 < 3e38]
    out += [("negative", -0.5), ("negative", -1000.0)]
    return out


def poisson_rows():
    rows = []
    for lam in LAMS:
        lam = r32(lam)
        for kind, y in targets(lam, math.sqrt(lam)):
            rows.append(dict(lam=lam, y=r32(y), kind=kind, regime=f"{lam:g}"))
    return rows


def nb_sd(mu: float, r: float) -> float:
    return math.sqrt(mu + mu * mu / r)


def nb_rows():
    rows = []
    for mu, r in itertools.product(MUS, RS):
        mu, r = r32(mu), r32(r)
        for kind, y in targets(mu, nb_sd(mu, r)):
            rows.append(dict(mu=mu, r=r, y=r32(y), kind=kind, regime=f"mu={mu:g}, r={r:g}"))
    return rows


def random_rows(kind: str, n: int = 4000, seed: int = 0):
    """Log-uniform parameters and targets drawn from the distribution, shifted at times."""
    g = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        if kind == "poisson":
            lam = r32(10 ** g.uniform(-6, 6))
            y = float(g.poisson(lam))
            sd = math.sqrt(lam)
            par = dict(lam=lam)
        else:
            mu, r = r32(10 ** g.uniform(-6, 6)), r32(10 ** g.uniform(-3, 6))
            p = r / (r + mu)
            y = float(g.negative_binomial(r, p)) if mu < 1e9 else 0.0
            sd = nb_sd(mu, r)
            par = dict(mu=mu, r=r)
        u = g.uniform()
        if u < 0.1:
            y = y + 0.5
        elif u < 0.2:
            y = round(y + g.choice([-10, 10, 100]) * sd)
        rows.append(dict(**par, y=r32(max(y, -1.0)), kind="random", regime="random"))
    return rows


def tensors(rows, keys, dtype):
    return [torch.tensor([row[k] for row in rows], dtype=dtype) for k in keys]


def score(kind: str, rows, dtype, cdf: str, grad: bool = False):
    if kind == "poisson":
        lam, y = tensors(rows, ("lam", "y"), dtype)
        if grad:
            lam.requires_grad_(True)
            y.requires_grad_(True)
        out = forms.crps_poisson(lam, y, cdf)
        return out, (lam,), y
    mu, r, y = tensors(rows, ("mu", "r", "y"), dtype)
    if grad:
        mu.requires_grad_(True)
        r.requires_grad_(True)
        y.requires_grad_(True)
    return forms.crps_nb(mu, r, y, cdf), (mu, r), y


def published(kind: str, rows, dtype):
    if kind == "poisson":
        lam, y = tensors(rows, ("lam", "y"), dtype)
        return forms.crps_poisson_published(lam, y)
    mu, r, y = tensors(rows, ("mu", "r", "y"), dtype)
    with np.errstate(all="ignore"):
        return forms.crps_nb_published(mu, r, y)


def spread(kind: str, rows) -> np.ndarray:
    if kind == "poisson":
        return np.sqrt([row["lam"] for row in rows])
    return np.array([nb_sd(row["mu"], row["r"]) for row in rows])


def log_prob_err(kind: str, rows) -> np.ndarray:
    """``|lp32 - lp64| / (1 + |lp64|)`` of the head's log_prob on in-support rows."""
    if kind == "poisson":
        head = kleros.layers.IndependentPoisson()
        lam, y = tensors(rows, ("lam", "y"), F64)
        p64, p32 = {"rate": lam}, {"rate": lam.float()}
    else:
        head = kleros.layers.IndependentNegativeBinomial()
        mu, r, y = tensors(rows, ("mu", "r", "y"), F64)
        p64, p32 = {"rate": mu, "concentration": r}, {"rate": mu.float(), "concentration": r.float()}
    ok = (y >= 0) & (y == torch.floor(y))
    yy = torch.where(ok, y, torch.zeros_like(y))
    a = head._log_prob(p32, yy.float()).double()
    b = head._log_prob(p64, yy)
    err = ((a - b).abs() / (1 + b.abs())).numpy()
    return np.where(ok.numpy() & np.isfinite(b.numpy()), err, 0.0)


def errors(got: torch.Tensor, ref64: torch.Tensor, sd: np.ndarray):
    g, r = got.double().detach().numpy(), ref64.double().detach().numpy()
    with np.errstate(all="ignore"):
        rel = np.abs(g - r) / np.abs(r)
        floored = np.abs(g - r) / np.maximum(np.abs(r), 1e-3 * sd)
    bad = ~np.isfinite(g)
    rel = np.where(bad, np.inf, rel)
    floored = np.where(bad, np.inf, floored)
    return rel, floored, bad, g < 0


def fmt(x: float) -> str:
    if not np.isfinite(x):
        return "inf"
    if x == 0:
        return "0"
    return f"{x:.1e}"


def table(title: str, header: list[str], lines: list[list[str]]) -> str:
    out = [f"\n{title}", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(line) + " |" for line in lines]
    text = "\n".join(out)
    print(text)
    return text


# ----------------------------------------------------------------------------------- R


def part_r() -> None:
    res: dict[str, object] = {}
    # R1: the definition summed at 60 digits, modest parameters.
    cases = []
    for lam in (1e-6, 1e-3, 0.3, 1.0, 1.7, 3.0, 30.0, 400.0):
        for y in (0, 0.4, 1, 2.5, 7, lam, lam + 3 * math.sqrt(lam), 3 * lam + 5, -0.7):
            cases.append(("poisson", lam, None, float(y)))
    for mu in (1e-3, 0.5, 3.0, 50.0):
        for r in (0.05, 0.7, 3.0, 40.0, 1e4):
            for y in (0, 1, 2.5, 7, mu, mu + 3 * nb_sd(mu, r), -0.5):
                cases.append(("nb", mu, r, float(y)))
    worst = {}
    for kind, mu, r, y in cases:
        b = float(ref.brute_crps(kind, y, mu, r))
        t, m = torch.tensor([y], dtype=F64), torch.tensor([mu], dtype=F64)
        out = {}
        for cdf in ("kleros", "exact"):
            if kind == "poisson":
                out[cdf] = forms.crps_poisson(m, t, cdf).item()
            else:
                out[cdf] = forms.crps_nb(m, torch.tensor([r], dtype=F64), t, cdf).item()
        out["closed form, 60 digits"] = ref.hp_crps(kind, y, mu, r)
        for key, v in out.items():
            w = worst.setdefault((kind, key), 0.0)
            worst[(kind, key)] = max(w, abs(v - b) / b)
    lines = [[k, key, fmt(v), str(sum(1 for c in cases if c[0] == k))] for (k, key), v in worst.items()]
    res["R1"] = table(
        "R1 - float64 (and the closed form at 60 digits) against the definition summed at "
        "60 digits, largest relative error",
        ["head", "form / cdf", "error", "rows"],
        lines,
    )
    # R2: the float64 forms against the closed form at high precision, the whole grid.
    lines = []
    for kind, rows in (("poisson", poisson_rows()), ("nb", nb_rows())):
        rows = [r_ for r_ in rows if r_["kind"] != "negative"]
        t0 = time.time()
        hp = np.array(
            [
                ref.hp_crps(kind, row["y"], row.get("lam", row.get("mu")), row.get("r"))
                for row in rows
            ]
        )
        sd = spread(kind, rows)
        for cdf in ("kleros", "exact"):
            got, _, _ = score(kind, rows, F64, cdf)
            rel, floored, bad, neg = errors(got, torch.tensor(hp), sd)
            i = int(np.argmax(floored))
            lines.append(
                [kind, cdf, fmt(rel.max()), fmt(floored.max()), str(rows[i]["regime"]),
                 str(len(rows)), f"{time.time() - t0:.0f} s"]
            )
    res["R2"] = table(
        "R2 - float64 against the closed form at 30-60 digits (NB cdf from scipy), whole grid",
        ["head", "cdf", "relative", "rel. to max(score, 1e-3 sd)", "worst regime", "rows",
         "ref time"],
        lines,
    )
    # The spread terms alone.
    grid = [(r32(a), r32(b)) for a, b in itertools.product(
        [1e-6, 1e-4, 1e-2, 0.3, 1, 3, 30, 1e3, 1e5, 1e6],
        [1e-3, 1e-2, 0.1, 0.5, 1, 1.5, 3, 10, 100, 1e4, 1e6])]
    refs = [ref.nb_spread_quad(a, b) for a, b in grid]
    rd, rs_ = np.array([x[0] for x in refs]), np.array([x[1] for x in refs])
    mu_t = torch.tensor([g[0] for g in grid], dtype=F64)
    r_t = torch.tensor([g[1] for g in grid], dtype=F64)
    lines = []
    for dt in (F64, F32):
        d, s0 = forms.nb_spread(mu_t.to(dt), r_t.to(dt))
        ed = np.abs(d.double().numpy() - rd) / rd
        es = np.abs(s0.double().numpy() - rs_) / rs_
        q = forms.NB_QUAD[dt]
        nodes = int(q["d_v"] / q["d_h"]) + 1 + int((q["s_low"] + q["s_high"]) / q["s_h"]) + 1
        lines.append([str(dt).replace("torch.", ""), fmt(ed.max()), fmt(es.max()), str(nodes)])
    lam_t = torch.tensor([r32(v) for v in LAMS + [0.5, 0.9, 1.1, 2.0]], dtype=F64)
    hp_d, hp_s = [], []
    with mp.workdps(50):
        for v in lam_t.tolist():
            m = mp.mpf(v)
            d = m * mp.e ** (-2 * m) * (mp.besseli(0, 2 * m) + mp.besseli(1, 2 * m))
            hp_d.append(float(d))
            hp_s.append(float(m - d))  # 50 digits: the cancellation for small lam is harmless
    hp_d, hp_s = np.array(hp_d), np.array(hp_s)
    for dt in (F64, F32):
        d, s0 = forms.poisson_spread(lam_t.to(dt))
        ed = np.abs(d.double().numpy() - hp_d) / hp_d
        es = np.abs(s0.double().numpy() - hp_s) / hp_s
        lines.append([f"Poisson, {str(dt).replace('torch.', '')}", fmt(ed.max()), fmt(es.max()), "-"])
    res["R3"] = table(
        f"R3 - D = E|X - X'|/2 and S0 = E min(X, X') against 30 digits; NB: {len(grid)} "
        "pairs (mu, r), mu 1e-6..1e6, r 1e-3..1e6",
        ["case", "D", "S0", "nodes per element"],
        lines,
    )
    RESULTS["R"] = res


# ----------------------------------------------------------------------------------- P


def part_p() -> None:
    res: dict[str, object] = {}
    for kind, rows in (("poisson", poisson_rows() + random_rows("poisson")),
                       ("nb", nb_rows() + random_rows("nb"))):
        sd = spread(kind, rows)
        ref64, _, _ = score(kind, rows, F64, "exact")
        cdfs = CDFS + (("kleros1", "torch") if kind == "poisson" else ())
        methods = {f"centred, cdf {c}": score(kind, rows, F32, c)[0] for c in cdfs}
        methods["published"] = published(kind, rows, F32)
        lp = log_prob_err(kind, rows)
        stats = {m: errors(v, ref64, sd) for m, v in methods.items()}
        by_regime: dict[str, list[int]] = {}
        by_kind: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            by_regime.setdefault(row["regime"], []).append(i)
            by_kind.setdefault(row["kind"], []).append(i)
        header = ["regime", *[f"{m} (rel. / floored)" for m in methods], "log_prob",
                  "neg. / non-finite (centred, kleros)", "neg. / non-finite (published)"]
        for label, groups in (("regime", by_regime), ("target", by_kind)):
            lines = []
            for name, idx in groups.items():
                idx = np.array(idx)
                line = [name]
                for m in methods:
                    rel, floored, bad, neg = stats[m]
                    line.append(f"{fmt(rel[idx].max())} / {fmt(floored[idx].max())}")
                line.append(fmt(lp[idx].max()))
                for m in ("centred, cdf kleros", "published"):
                    _, _, bad, neg = stats[m]
                    line.append(f"{int(neg[idx].sum())} / {int(bad[idx].sum())}")
                lines.append(line)
            header[0] = label
            res[f"{kind} by {label}"] = table(
                f"P - {kind}, float32 against float64 (exact cdf) on the same rounded inputs, "
                f"by {label}; {len(rows)} rows",
                header,
                lines,
            )
        RESULTS[f"P {kind} worst rows"] = worst_rows(kind, rows, stats, ref64)
    RESULTS["P"] = res


def worst_rows(kind, rows, stats, ref64):
    out = {}
    for m, (rel, floored, bad, neg) in stats.items():
        i = int(np.argmax(np.where(np.isfinite(floored), floored, 1e300)))
        out[m] = dict(row=rows[i], floored=float(floored[i]), ref=float(ref64[i]))
    return out


# ----------------------------------------------------------------------------------- G


def fd_grad(kind: str, rows, name: str, h_rel: float = 1e-2) -> np.ndarray:
    """``theta d CRPS / d theta`` (``theta`` = a positive distribution parameter) by
    fourth-order central differences in ``log theta`` of the float64 reference, with a
    step of ``h_rel`` times the relative spread ``min(1, sd / mean)`` of each row (the
    score varies on that scale in ``log theta``)."""
    sd = spread(kind, rows)
    mean = np.array([row.get("lam", row.get("mu")) for row in rows])
    h = h_rel * np.minimum(1.0, sd / mean)
    vals = []
    for k in (-2, -1, 1, 2):
        shifted = [dict(row, **{name: row[name] * math.exp(k * hi)}) for row, hi in zip(rows, h)]
        vals.append(score(kind, shifted, F64, "exact")[0].numpy())
    return (vals[0] - 8 * vals[1] + 8 * vals[2] - vals[3]) / (12 * h)


def part_g() -> None:
    res: dict[str, object] = {}
    lines, dy_lines = [], []
    for kind, rows in (("poisson", poisson_rows() + random_rows("poisson", 1500)),
                       ("nb", nb_rows() + random_rows("nb", 1500))):
        sd = spread(kind, rows)
        names = ("lam",) if kind == "poisson" else ("mu", "r")
        fd = {n: fd_grad(kind, rows, n) for n in names}
        configs = [(F32, "kleros", False), (F32, "kleros", True), (F32, "kleros64", True),
                   (F64, "kleros", False), (F64, "kleros", True)]
        if kind == "poisson":
            configs.append((F32, "torch", False))
        for dt, cdf, patch in configs:
            if patch:
                with forms.patched_phi_ratio():
                    out, params, y = score(kind, rows, dt, cdf, grad=True)
                    grads = torch.autograd.grad(out.sum(), [*params, y])
            else:
                out, params, y = score(kind, rows, dt, cdf, grad=True)
                grads = torch.autograd.grad(out.sum(), [*params, y])
            for n, p, g in zip(names, params, grads[:-1], strict=True):
                tg = (g * p).double().detach().numpy()  # theta d/dtheta
                # The floor: 1e-3 of the scale of the score on that row.
                floor = 1e-3 * np.maximum(sd, out.detach().double().numpy())
                err = np.abs(tg - fd[n]) / np.maximum(np.abs(fd[n]), floor)
                finite = np.isfinite(tg)
                i = int(np.argmax(np.where(finite, err, -1)))
                regimes = sorted({row["regime"] for row in rows})
                q99 = float(np.quantile(err[finite], 0.99))
                lines.append([kind, n, str(dt).replace("torch.", ""), cdf,
                              "fixed" if patch else "library", fmt(err[finite].max()), fmt(q99),
                              str(rows[i]["regime"]) + f", y={rows[i]['y']:g}",
                              str(int((~finite).sum()))])
            if dt == F32 and cdf == "kleros" and patch:
                gy = grads[-1].double().numpy()
                n_ = np.floor([row["y"] for row in rows])
                if kind == "poisson":
                    lam = np.array([row["lam"] for row in rows])
                    big_f = np.where(n_ >= 0, sc.gammaincc(np.maximum(n_, 0) + 1, lam), 0.0)
                else:
                    mu = np.array([row["mu"] for row in rows])
                    r = np.array([row["r"] for row in rows])
                    big_f = np.where(n_ >= 0, sc.betainc(r, np.maximum(n_, 0) + 1, r / (r + mu)), 0.0)
                yv = np.array([row["y"] for row in rows])
                nonint = yv != np.floor(yv)
                e = np.abs(gy - (2 * big_f - 1))
                dy_lines.append([kind, fmt(e[nonint].max()), fmt(e.max()),
                                 str(int((~np.isfinite(gy)).sum()))])
    res["G1"] = table(
        "G1 - theta dCRPS/dtheta against fourth-order differences of the float64 reference, "
        "error relative to max(|g|, 1e-3 max(sd, score))",
        ["head", "parameter", "dtype", "cdf", "phi_ratio", "largest error", "99th percentile",
         "worst row", "non-finite"],
        lines,
    )
    res["G2"] = table(
        "G2 - dCRPS/dy (float32, kleros cdf) against 2F(floor y) - 1 from scipy, absolute",
        ["head", "non-integer y", "all y", "non-finite"],
        dy_lines,
    )
    RESULTS["G"] = res


# ----------------------------------------------------------------------------------- C


def bench(fn, reps: int = 60) -> float:
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def part_c() -> None:
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(0)
    n = 4000
    raw = torch.randn(n, 2, generator=g) * 2
    lines = []
    pois = kleros.layers.IndependentPoisson()
    nb = kleros.layers.IndependentNegativeBinomial()
    for name, head, cols in (("IndependentPoisson", pois, 1), ("IndependentNegativeBinomial", nb, 2)):
        r_ = raw[:, :cols].clone().requires_grad_(True)
        p = head(r_)
        y = head.sample({k: v.detach() for k, v in p.items()}, generator=g)

        def nll():
            pp = head(r_)
            loss = -head.log_prob(pp, y).sum()
            loss.backward()

        def crps(cdf="kleros"):
            pp = head(r_)
            if cols == 1:
                s = forms.crps_poisson(pp["rate"], y, cdf)
            else:
                s = forms.crps_nb(pp["rate"], pp["concentration"], y, cdf)
            s.sum().backward()

        def spread_only():
            pp = head(r_)
            if cols == 1:
                d, s0 = forms.poisson_spread(pp["rate"])
            else:
                d, s0 = forms.nb_spread(pp["rate"], pp["concentration"])
            (d + s0).sum().backward()

        def published():
            pp = head(r_)
            with torch.no_grad():
                if cols == 1:
                    forms.crps_poisson_published(pp["rate"], y)
                else:
                    forms.crps_nb_published(pp["rate"].detach(), pp["concentration"].detach(), y)

        t_nll = bench(nll)
        t_c = bench(crps)
        t_c64 = bench(lambda: crps("kleros64"))
        extra = ""
        if cols == 1:
            extra = "; ".join(f"cdf {c}: {bench(lambda c=c: crps(c)):.2f} ms" for c in ("kleros1", "torch"))
        t_s = bench(spread_only)
        t_p = bench(published, 20)
        lines.append([name, f"{t_nll:.2f} ms", f"{t_c:.2f} ms ({t_c / t_nll:.0f}x)",
                      f"{t_c64:.2f} ms ({t_c64 / t_nll:.0f}x)", f"{t_s:.2f} ms",
                      f"{t_p:.2f} ms (forward only)", extra])
    RESULTS["C"] = table(
        "C - 4000 elements, float32, forward + backward through the head, one thread, median",
        ["head", "NLL", "CRPS (kleros cdf)", "CRPS (cdf in float64)", "D and S0 only",
         "published", "other cdfs"],
        lines,
    )


# ----------------------------------------------------------------------------------- Z


def zi_reference(kind, pi, y, mu, r):
    """60 digits: pi|y| + (1-pi)E|B-y| - pi(1-pi)mu - (1-pi)^2 D, with pieces at 60 digits."""
    with mp.workdps(60):
        p = mp.mpf(pi)
        one = 1 - p
        m = mp.mpf(mu)
        crps_b = mp.mpf(ref.hp_crps(kind, y, mu, r))  # float, but only used for y >= 1
        if kind == "poisson":
            d = m * mp.e ** (-2 * m) * (mp.besseli(0, 2 * m) + mp.besseli(1, 2 * m))
        else:
            d = mp.mpf(ref.nb_spread_quad(mu, r)[0])
        yy = mp.mpf(y)
        if y == 0:
            e_abs = m
        elif y < 0:
            e_abs = m - yy
        else:
            e_abs = crps_b + d
        return float(p * abs(yy) + one * e_abs - p * one * m - one * one * d)


def part_z() -> None:
    pis = [1e-6, 1e-3, 0.1, 0.5, 0.9, 1 - 1e-3, 1 - 1e-6]
    lines = []
    for kind, bases in (("poisson", [(v, None) for v in (1e-4, 0.3, 3.0, 1e3, 1e5)]),
                        ("nb", [(1e-3, 1.0), (1.0, 0.1), (30.0, 1e-3), (1e3, 10.0), (1e4, 1e3),
                                (1e5, 1e6)])):
        rows = []
        for (mu, r), pi in itertools.product(bases, pis):
            mu, pi = r32(mu), r32(pi)
            r = None if r is None else r32(r)
            sd = math.sqrt(mu) if kind == "poisson" else nb_sd(mu, r)
            for y in sorted({0.0, 1.0, 2.0, float(round(mu)), float(round(mu + 2 * sd)),
                             float(round(mu + 100 * sd)), -0.5}):
                rows.append((mu, r, pi, r32(y)))
        refs = np.array([zi_reference(kind, pi, y, mu, r) for mu, r, pi, y in rows])
        mu_t = torch.tensor([x[0] for x in rows], dtype=F32)
        pi_t = torch.tensor([x[2] for x in rows], dtype=F32)
        y_t = torch.tensor([x[3] for x in rows], dtype=F32)
        for cdf in ("kleros", "exact"):
            if kind == "poisson":
                parts = forms.poisson_pieces(mu_t, y_t, cdf)
            else:
                r_t = torch.tensor([x[1] for x in rows], dtype=F32)
                parts = forms.nb_pieces(mu_t, r_t, y_t, cdf)
            brief = forms.crps_zi_brief(pi_t, y_t, parts).double().numpy()
            cent = forms.crps_zi_centred(pi_t, y_t, parts).double().numpy()
            for name, got in (("brief", brief), ("centred", cent)):
                err = np.abs(got - refs) / np.abs(refs)
                for pi in pis:
                    idx = np.array([i for i, x in enumerate(rows) if x[2] == r32(pi)])
                    at0 = np.array([i for i in idx if rows[i][3] == 0.0])
                    rest = np.array([i for i in idx if rows[i][3] != 0.0])
                    lines.append([kind, cdf, name, f"{pi:g}", fmt(err[at0].max()),
                                  fmt(err[rest].max()), str(int((got[idx] < 0).sum()))])
    RESULTS["Z"] = table(
        "Z - zero-inflated score, float32 with the centred pieces, against 60 digits; "
        "relative error",
        ["base", "cdf", "composition", "pi", "y = 0", "other y", "negative"],
        lines,
    )


if __name__ == "__main__":
    parts = sys.argv[1:] or ["R", "P", "G", "C", "Z"]
    for part in parts:
        t0 = time.time()
        {"R": part_r, "P": part_p, "G": part_g, "C": part_c, "Z": part_z}[part]()
        print(f"[{part}: {time.time() - t0:.0f} s]")
    out = HERE / "results.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(RESULTS)
    out.write_text(json.dumps(old, indent=1, default=str))
