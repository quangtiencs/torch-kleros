"""Appendix A of design 0011: accuracy of the closed-form CRPS of each head.

A1  float64 against quadrature of the integral definition, with the cdf from scipy
A2  float32 against float64 on the same rounded inputs, at raw values of scale 1, 10, 30
A3  narrow distributions: the library's centred forms and the published forms, in
    float32, against the library in float64
A4  a large location (target_loc = 250000, target_scale = 0.5), float32 against float64
A5  gradients at raw values of scale 30: the CRPS against the NLL, and d CRPS / d y
A6  the gradient in raw at raw values of scale 1, float32 against float64

Run: python accuracy.py results/accuracy.json [part of a head's name ...]
"""

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import integrate, stats

import kleros

sys.path.insert(0, str(Path(__file__).parent))
import proto  # noqa: E402  (after the path of this folder)

F64, F32 = torch.float64, torch.float32
# Scores above it are not compared: float32 ends at 3.4e38, and the gradient of a score
# in a scale is the score times a factor.
REPRESENTABLE = 1e30

HEADS: dict[str, tuple[str, dict[str, object]]] = {
    "IndependentNormal": ("IndependentNormal", {}),
    "IndependentLaplace": ("IndependentLaplace", {}),
    "IndependentLogistic": ("IndependentLogistic", {}),
    "IndependentCauchy": ("IndependentCauchy", {}),
    "IndependentGumbel": ("IndependentGumbel", {}),
    "IndependentStudentT(df=3)": ("IndependentStudentT", {"df": 3.0}),
    "IndependentStudentT(df=1)": ("IndependentStudentT", {"df": 1.0}),
    "IndependentStudentT(df=0.8)": ("IndependentStudentT", {"df": 0.8}),
    "IndependentAsymmetricLaplace": ("IndependentAsymmetricLaplace", {}),
    "IndependentLogNormal": ("IndependentLogNormal", {}),
    "IndependentCensoredNormal(low=-0.5, high=1.5)": (
        "IndependentCensoredNormal",
        {"low": -0.5, "high": 1.5},
    ),
    "IndependentCensoredNormal(low=0)": ("IndependentCensoredNormal", {"low": 0.0}),
    "IndependentGamma": ("IndependentGamma", {}),
    "IndependentMixtureNormal(3)": ("IndependentMixtureNormal", {"num_components": 3}),
}


def make(label: str, **extra: object) -> kleros.layers.DistributionHead:
    name, kwargs = HEADS[label]
    return getattr(kleros.layers, name)(**kwargs, **extra)


def cast(p: dict[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {k: v.to(dtype) for k, v in p.items()}


# ---------------------------------------------------------------- A1: quadrature


def scipy_dist(label: str, head, row: dict[str, float | np.ndarray]):
    """Return the cdf and the survival function of one row, and their break points."""
    name = HEADS[label][0]
    loc, scale = row.get("loc"), row.get("scale")
    if name == "IndependentAsymmetricLaplace":
        k = row["asymmetry"]
        p0 = k * k / (1 + k * k)

        def lower(x: float) -> float:
            return p0 * math.exp((x - loc) / (scale * k))

        def upper(x: float) -> float:
            return (1 - p0) * math.exp(-(x - loc) * k / scale)

        return (
            lambda x: lower(x) if x < loc else 1 - upper(x),
            lambda x: 1 - lower(x) if x < loc else upper(x),
            (loc,),
        )
    if name == "IndependentMixtureNormal":
        w = np.exp(row["logits"] - row["logits"].max())
        w = w / w.sum()
        parts = stats.norm(row["loc"], row["scale"])
        return (
            lambda x: float((w * parts.cdf(x)).sum()),
            lambda x: float((w * parts.sf(x)).sum()),
            tuple(row["loc"]),
        )
    frozen, points = {
        "IndependentNormal": lambda: (stats.norm(loc, scale), ()),
        "IndependentLaplace": lambda: (stats.laplace(loc, scale), (loc,)),
        "IndependentLogistic": lambda: (stats.logistic(loc, scale), ()),
        "IndependentCauchy": lambda: (stats.cauchy(loc, scale), (loc,)),
        "IndependentGumbel": lambda: (stats.gumbel_r(loc, scale), (loc,)),
        "IndependentStudentT": lambda: (stats.t(head.df, loc, scale), (loc,)),
        "IndependentLogNormal": lambda: (
            stats.lognorm(scale, scale=math.exp(loc)),
            (math.exp(loc),),
        ),
        "IndependentCensoredNormal": lambda: (stats.norm(loc, scale), (loc,)),
        "IndependentGamma": lambda: (
            stats.gamma(row["concentration"], scale=scale),
            (row["concentration"] * scale,),
        ),
    }[name]()
    return frozen.cdf, frozen.sf, points


def quadrature(cdf, sf, y: float, lo: float, hi: float, points: tuple[float, ...]) -> float:
    """Integrate ``F^2`` below ``y`` and ``(1 - F)^2`` above, piece by piece."""
    knots = sorted({p for p in points if lo < p < hi} | ({y} if lo < y < hi else set()))
    edges = [lo, *knots, hi]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        f = (lambda x: cdf(x) ** 2) if b <= y else (lambda x: sf(x) ** 2)
        total += integrate.quad(f, a, b, limit=500, epsabs=0, epsrel=1e-12)[0]
    return total


def support(label: str, head) -> tuple[float, float]:
    name = HEADS[label][0]
    if name in ("IndependentLogNormal", "IndependentGamma"):
        return 0.0, math.inf
    if name == "IndependentCensoredNormal":
        return head._lo, head._hi
    return -math.inf, math.inf


def a1(label: str, rows: int = 60) -> float:
    head = make(label)
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(rows, head.input_size, dtype=F64, generator=g)
    p = head(raw)
    y = head.sample(p, generator=g)
    got = head.crps(p, y)
    lo, hi = support(label, head)
    worst = 0.0
    for i in range(rows):
        row = {k: (v[i].item() if v[i].ndim == 0 else v[i].numpy()) for k, v in p.items()}
        cdf, sf, points = scipy_dist(label, head, row)
        ref = quadrature(cdf, sf, y[i].item(), lo, hi, points)
        # A censored score can be 0: the error is relative to the scale below it.
        floor = float(scale_of({k: v[i] for k, v in p.items()}))
        worst = max(worst, abs(got[i].item() - ref) / max(ref, 1e-3 * floor))
    return worst


# ---------------------------------------------------------------- A2: float32


def relative(a: torch.Tensor, b: torch.Tensor, floor: torch.Tensor | float = 0.0) -> float:
    """Return the largest ``|a - b| / max(|b|, floor)`` over finite reference values."""
    b = b.double()
    ok = torch.isfinite(b)
    err = (a.double() - b).abs() / torch.maximum(b.abs(), torch.as_tensor(floor, dtype=F64))
    return float(err[ok].max()) if bool(ok.any()) else float("nan")


def rounded(head, p64, y64):
    """Return float32 inputs and the float64 reference computed on those same values."""
    p32, y32 = cast(p64, F32), y64.to(F32)
    y32 = torch.where(head._in_support(y32), y32, head.safe_value(p32))
    return p32, y32, head.crps(cast(p32, F64), y32.double())


def scale_of(p: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return a scale of the distribution, the floor of the relative error."""
    s = p["scale"].double()
    return s.amin(-1) if "logits" in p else s


def a2(label: str, spread: float, rows: int = 20000) -> dict[str, float]:
    head = make(label)
    g = torch.Generator().manual_seed(1)
    raw = spread * torch.randn(rows, head.input_size, dtype=F64, generator=g)
    p64 = head(raw)
    y64 = head.sample(p64, generator=g)
    p32, y32, ref = rounded(head, p64, y64)
    got = head.crps(p32, y32)
    # A score beyond the largest float32 is infinite in float32, correctly.
    finite = torch.isfinite(ref) & (ref < REPRESENTABLE)
    # The log density on the same inputs, as benchmarks/evaluate_heads.py measures it.
    lp_ref = head.log_prob(cast(p32, F64), y32.double())
    lp_ok = torch.isfinite(lp_ref)
    lp_err = (head.log_prob(p32, y32).double() - lp_ref).abs() / (1 + lp_ref.abs())
    return {
        "log_prob": float(lp_err[lp_ok].max()),
        # A censored score can be 0: its error is relative to the scale below it.
        "relative": relative(got[finite], ref[finite], floor=1e-3 * scale_of(p32)[finite]),
        "non_finite": int((~torch.isfinite(got[finite])).sum()),
        "negative": int((got[finite] < 0).sum()),
        "overflow": int((~finite).sum()),
    }


# ---------------------------------------------------------------- A3: narrow


def published(label: str, head, p, y):
    """Return the published closed form on the same inputs, in their dtype."""
    name = HEADS[label][0]
    if name == "IndependentLogNormal":
        return proto.lognormal(p["loc"], p["scale"], y)
    if name == "IndependentGamma":
        return proto.gamma(p["concentration"], p["scale"], y)
    if name == "IndependentMixtureNormal":
        return proto.mixture_normal(p["logits"], p["loc"], p["scale"], y)
    if name == "IndependentCensoredNormal":
        return proto.censored_normal(p["loc"], p["scale"], y, head._lo, head._hi)
    if name == "IndependentNormal":
        return proto.normal(p["loc"], p["scale"], y)
    if name == "IndependentLaplace":
        return proto.laplace(p["loc"], p["scale"], y)
    if name == "IndependentLogistic":
        return proto.logistic(p["loc"], p["scale"], y)
    if name == "IndependentAsymmetricLaplace":
        return proto.asymmetric_laplace(p["loc"], p["scale"], p["asymmetry"], y)
    return None


def narrow_params(label: str, head, width: float, rows: int, g: torch.Generator):
    """Return distribution parameters whose relative spread is about ``width``."""
    name = HEADS[label][0]
    n = torch.randn(rows, dtype=F64, generator=g)
    u = 0.5 + torch.rand(rows, dtype=F64, generator=g)
    if name == "IndependentGamma":
        # Relative spread 1 / sqrt(k).
        return {"concentration": u / width**2, "scale": torch.exp(n)}
    if name == "IndependentMixtureNormal":
        k = head.num_components
        return {
            "logits": torch.randn(rows, k, dtype=F64, generator=g),
            "loc": torch.randn(rows, k, dtype=F64, generator=g),
            "scale": width * (0.5 + torch.rand(rows, k, dtype=F64, generator=g)),
        }
    if name == "IndependentLogNormal":
        # At loc = 0: log y is then as accurate as y, so that the error is the formula's.
        return {"loc": torch.zeros_like(n), "scale": width * u}
    p = {"loc": n, "scale": width * u}
    if name == "IndependentAsymmetricLaplace":
        p["asymmetry"] = torch.exp(0.5 * torch.randn(rows, dtype=F64, generator=g))
    return p


def a3(label: str, width: float, rows: int = 20000) -> dict[str, float | None]:
    head = make(label)
    g = torch.Generator().manual_seed(2)
    p64 = narrow_params(label, head, width, rows, g)
    y64 = head.sample(p64, generator=g)
    p32, y32, ref = rounded(head, p64, y64)
    floor = 1e-3 * scale_of(p32)
    out: dict[str, float | None] = {"library": relative(head.crps(p32, y32), ref, floor)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        naive = published(label, head, p32, y32)
    if naive is None:
        out["published"] = None
    else:
        bad = ~torch.isfinite(naive)
        out["published"] = float("inf") if bool(bad.any()) else relative(naive, ref, floor)
        out["published_negative"] = float((naive < 0).double().mean())
    return out


# ---------------------------------------------------------------- A4: large location


def a4(label: str, rows: int = 20000) -> float | None:
    name = HEADS[label][0]
    if name in ("IndependentLogNormal", "IndependentGamma", "IndependentCensoredNormal"):
        return None  # no location in original units, or bounds that fix it
    head = make(label, target_loc=250000.0, target_scale=0.5)
    g = torch.Generator().manual_seed(3)
    raw = torch.randn(rows, head.input_size, dtype=F64, generator=g)
    p64 = head.double()(raw)
    y64 = head.sample(p64, generator=g)
    p32, y32, ref = rounded(head, p64, y64)
    return relative(head.crps(p32, y32), ref, 1e-3 * scale_of(p32))


# ---------------------------------------------------------------- A5: gradients


def a5(label: str, spread: float = 30.0, rows: int = 20000) -> dict[str, float]:
    head = make(label)
    g = torch.Generator().manual_seed(4)
    raw = (spread * torch.randn(rows, head.input_size, dtype=F32, generator=g)).requires_grad_()
    with torch.no_grad():
        p = head(raw)
        y = head.sample(p, generator=g)
        # Rows whose score exceeds the largest float32 are left out: it is infinite there.
        ref = head.crps(cast(p, F64), y.double())
        keep = torch.isfinite(ref) & (ref < REPRESENTABLE)
    y = y.requires_grad_()
    out: dict[str, float] = {"rows_left_out": int((~keep).sum())}
    for key, fn in (
        ("crps", lambda p: head.crps(p, y)[keep].sum()),
        ("nll", lambda p: -head.log_prob(p, y)[keep].sum()),
    ):
        raw.grad = None
        y.grad = None
        fn(head(raw)).backward()
        grad = raw.grad[keep]
        out[f"{key}_max_raw_gradient"] = float(grad[torch.isfinite(grad)].abs().max())
        out[f"{key}_non_finite_gradients"] = int((~torch.isfinite(grad)).any(-1).sum())
        if key == "crps":
            out["crps_max_y_gradient"] = float(y.grad[keep].abs().max())
    return out


# ---------------------------------------------------------------- A6: gradient accuracy


def a6(label: str, rows: int = 20000) -> float:
    """Return the float32 error of the gradient in raw, relative to ``1 + |gradient|``."""
    g = torch.Generator().manual_seed(5)
    raw32 = torch.randn(rows, make(label).input_size, dtype=F32, generator=g)
    grads = []
    y32 = None
    for dtype in (F32, F64):
        head = make(label).to(dtype)
        raw = raw32.detach().to(dtype).clone().requires_grad_()
        p = head(raw)
        if y32 is None:
            y32 = head.sample(p, generator=g)
        head.crps(p, y32.to(dtype)).sum().backward()
        grads.append(raw.grad.double())
    return float(((grads[0] - grads[1]).abs() / (1 + grads[1].abs())).max())


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    only = sys.argv[2:]  # substrings of the labels to rerun; the others are kept
    results: dict[str, dict[str, object]] = {}
    if only and target is not None and target.exists():
        results = json.loads(target.read_text())
    for label in HEADS:
        if only and not any(part in label for part in only):
            continue
        r: dict[str, object] = {"A1": a1(label)}
        r["A2"] = {str(s): a2(label, float(s)) for s in (1, 10, 30)}
        r["A3"] = {str(w): a3(label, w) for w in (1e-2, 1e-4, 1e-6)}
        r["A4"] = a4(label)
        r["A5"] = a5(label)
        r["A6"] = a6(label)
        results[label] = r
        print(label, json.dumps(r), flush=True)
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
