"""Exactness and serving cost of the count quantiles (design 0024).

``python counts.py TAG [--aoti] [--exact-only] [--only NAME ...]`` measures the count heads of the
installed kleros and writes ``results/counts_TAG.json``. Run it once on 0.16.0 (for
example with ``PYTHONPATH`` pointing at a worktree of that tag) as ``baseline``, and once
after each decision.

Exactness: the integer quantile ``min{k : F(k) >= q}`` against a float64 search with
SciPy's cdf (the cdf below 1/2, the survival function above), at the served levels 1e-4 to
1 - 1e-4 and at noise levels down to ``tiny`` and up to ``1 - eps/2``, in float64 and in
float32 (the reference then uses the float32 distribution parameters). For each it gives
the cases, the wrong ones, the largest distance in counts, and the largest level error:
the distance of ``q`` to ``[F(k - 1), F(k)]`` at the returned ``k``. Poisson rates stop at
1e6, above which SciPy's survival function loses accuracy.

Cost: as ``benchmarks/evaluate_heads.py`` (``mean``, q0.5, q0.9 of a small model, 1024
rows, one thread): ONNX nodes, export time, onnxruntime at 1024 rows and at one row,
eager and ``.pt2``; with ``--aoti`` also the AOTInductor compile time and latency.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import special
from torch import nn

import kleros

RESULTS = Path(__file__).parent / "results"
SERVED = [1e-4, 1e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1 - 1e-4]


def noise_levels(dtype: torch.dtype) -> np.ndarray:
    """Levels from the smallest normal float to ``1 - eps/2``, representable in ``dtype``."""
    info = torch.finfo(dtype)
    q = np.concatenate(
        [
            [info.tiny, 1e-30, 1e-20, 1e-12],
            np.logspace(-7, -1, 13),
            np.linspace(0.02, 0.98, 25),
            1 - np.logspace(-1, np.log10(info.eps / 2), 8),
        ]
    )
    q = torch.tensor(q, dtype=dtype).double().numpy()
    return np.unique(q[(q > 0) & (q < 1)])


# ------------------------------------------------------------------ references


def search(cdf, sf, q: np.ndarray, top: np.ndarray) -> np.ndarray:
    """``min{k : F(k) >= q}``, capped at ``top``, by a vectorised integer bisection.

    The upper end doubles until it qualifies; then ``(lo, hi]`` halves to one integer.
    """
    up = q > 0.5

    def ok(k):
        return np.where(up, sf(k) <= 1 - q, cdf(k) >= q) | (k >= top)

    lo = np.full(q.shape, -1.0)
    hi = np.minimum(np.ones(q.shape), top)
    for _ in range(80):
        grow = ~ok(hi)
        if not grow.any():
            break
        lo = np.where(grow, hi, lo)
        hi = np.where(grow, np.minimum(2 * hi + 1, top), hi)
    for _ in range(80):
        if np.all(hi - lo <= 1):
            break
        mid = np.floor((lo + hi) / 2)
        good = ok(mid)
        hi = np.where(good, mid, hi)
        lo = np.where(good, lo, mid)
    return hi


def level_error(cdf, sf, q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Distance of ``q`` to ``[F(k - 1), F(k)]``, each side from the tail that keeps it."""
    up = q > 0.5
    below = np.where(k < 1, 0.0, np.where(up, (1 - q) - sf(k - 1), cdf(k - 1) - q))
    above = np.where(up, sf(k) - (1 - q), q - cdf(k))
    return np.maximum(np.maximum(below, above), 0.0)


def poisson_ref(lam: np.ndarray):
    """cdf and survival of the Poisson distribution."""

    def cdf(k):
        return np.where(k < 0, 0.0, special.pdtr(np.maximum(k, 0), lam))

    def sf(k):
        return np.where(k < 0, 1.0, special.pdtrc(np.maximum(k, 0), lam))

    return cdf, sf, lam, np.full_like(lam, np.inf)


def binomial_ref(n: np.ndarray, p: np.ndarray):
    """cdf and survival of the binomial distribution."""

    def cdf(k):
        kk = np.clip(k, 0, n)
        return np.where(k < 0, 0.0, np.where(k >= n, 1.0, special.bdtr(kk, n, p)))

    def sf(k):
        kk = np.clip(k, 0, n)
        return np.where(k < 0, 1.0, np.where(k >= n, 0.0, special.bdtrc(kk, n, p)))

    return cdf, sf, n * p, n


def nb_ref(mu: np.ndarray, r: np.ndarray):
    """cdf and survival of the negative binomial distribution with mean ``mu``, shape ``r``."""
    p, p1 = r / (r + mu), mu / (r + mu)

    def cdf(k):
        return np.where(k < 0, 0.0, special.betainc(r, np.maximum(k, 0) + 1, p))

    def sf(k):
        return np.where(k < 0, 1.0, special.betainc(np.maximum(k, 0) + 1, r, p1))

    return cdf, sf, mu, np.full_like(mu, np.inf)


def inflated(ref, pi: np.ndarray):
    """cdf and survival with a point mass ``pi`` at 0."""
    cdf0, sf0, mean, top = ref

    def cdf(k):
        return np.where(k < 0, 0.0, pi + (1 - pi) * cdf0(k))

    def sf(k):
        return np.where(k < 0, 1.0, (1 - pi) * sf0(k))

    return cdf, sf, mean, top


# ------------------------------------------------------------------ exactness


def grid(name: str, dtype: torch.dtype) -> tuple[kleros.layers.DistributionHead, dict, tuple]:
    """A head, a batch of distribution parameters, and the float64 reference."""
    layers = kleros.layers
    rng = np.random.default_rng(0)
    if name in ("Poisson", "ZeroInflatedPoisson"):
        lam = np.logspace(-4, 6, 300)
        params = {"rate": lam}
        ref = poisson_ref
        args = ("rate",)
    elif name.startswith("Binomial"):
        n = float(name.split("=")[1])
        eta = np.linspace(-12, 12, 97)
        params = {"logits": eta, "total_count": np.full_like(eta, n)}
        ref = None
        args = ()
    else:
        mu = np.repeat(np.logspace(-3, 6, 28), 10)
        r = np.tile(np.logspace(-2, 4, 10), 28)
        params = {"rate": mu, "concentration": r}
        ref = nb_ref
        args = ("rate", "concentration")
    zero = name.startswith("ZeroInflated")
    if zero:
        size = next(iter(params.values())).size
        params["gate_logits"] = rng.uniform(-4, 2, size)
    head = {
        "Poisson": lambda: layers.IndependentPoisson(),
        "ZeroInflatedPoisson": lambda: layers.IndependentZeroInflatedPoisson(),
        "NegativeBinomial": lambda: layers.IndependentNegativeBinomial(),
        "ZeroInflatedNegativeBinomial": lambda: layers.IndependentZeroInflatedNegativeBinomial(),
    }.get(name, lambda: layers.IndependentBinomial(total_count=float(name.split("=")[-1])))()
    tensors = {k: torch.tensor(v, dtype=dtype) for k, v in params.items()}
    used = {k: v.double().numpy() for k, v in tensors.items()}
    if ref is None:
        logits = used["logits"]
        reference = binomial_ref(used["total_count"], 1 / (1 + np.exp(-logits)))
    else:
        reference = ref(*(used[a] for a in args))
    if zero:
        reference = inflated(reference, 1 / (1 + np.exp(-used["gate_logits"])))
    return head, tensors, reference


def exactness(name: str, dtype: torch.dtype) -> dict[str, dict[str, float]]:
    """Served and noise exactness of one head in one dtype."""
    head, params, (cdf_row, sf_row, mean, top) = grid(name, dtype)
    out = {}
    for kind in ("served", "noise"):
        if kind == "served":
            got = head.quantiles(params, SERVED).double().numpy()  # [rows, levels]
            q = np.broadcast_to(np.array(SERVED), got.shape)
        else:
            u = noise_levels(dtype)
            rows = next(iter(params.values())).shape[0]
            noise = torch.tensor(np.broadcast_to(u, (rows, u.size)).T.copy(), dtype=dtype)
            got = head.transform_noise(params, noise).double().numpy().T  # [rows, levels]
            q = np.broadcast_to(noise.double().numpy().T, got.shape)
        q = np.ascontiguousarray(q)
        rows = got.shape[0]
        exact = np.empty_like(got)
        lerr = np.empty_like(got)
        for i in range(got.shape[1]):
            qi = q[:, i]
            exact[:, i] = search(cdf_row, sf_row, qi, top)
            lerr[:, i] = level_error(cdf_row, sf_row, qi, got[:, i])
        wrong = got != exact
        out[kind] = {
            "cases": int(got.size),
            "wrong": int(wrong.sum()),
            "max_counts_off": float(np.max(np.abs(got - exact))) if rows else 0.0,
            "max_level_error": float(np.max(lerr)),
        }
    return out


# ------------------------------------------------------------------ cost


def latency(fn, repeats: int = 20) -> float:
    """Median wall time in milliseconds, after one warm-up call."""
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e3


def cost(name: str, aoti: bool) -> dict[str, float]:
    """Serving cost of one head, as benchmarks/evaluate_heads.py measures it."""
    import onnx
    import onnxruntime as ort

    head, _, _ = grid(name, torch.float32)
    head = type(head)(**{**head._constructor_kwargs(), "event_shape": 1})
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, head.input_size), head)
    model = model.eval()
    x = torch.randn(1024, 4)

    def eager() -> None:
        with torch.no_grad():
            p = model(x)
            for s in head.default_summaries():
                getattr(head, s)(p)
            head.quantiles(p, head.default_quantiles())

    out = {"eager_ms": latency(eager)}
    folder = Path(tempfile.mkdtemp())
    start = time.perf_counter()
    kleros.serving.export_onnx(model, x[:8], folder / "m.onnx")
    out["onnx_export_s"] = time.perf_counter() - start
    out["onnx_nodes"] = len(onnx.load(folder / "m.onnx").graph.node)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(folder / "m.onnx"), options)
    out["onnx_ms"] = latency(lambda: session.run(None, {"x": x.numpy()}))
    out["onnx_ms_one_row"] = latency(lambda: session.run(None, {"x": x[:1].numpy()}), 50)
    kleros.serving.export_pt2(model, x[:8], folder / "m.pt2")
    program = kleros.serving.load_pt2(folder / "m.pt2")
    out["pt2_ms"] = latency(lambda: program(x))
    if aoti:
        start = time.perf_counter()
        kleros.serving.export_pt2(model, x[:8], folder / "a.pt2", aoti=True)
        out["aoti_compile_s"] = time.perf_counter() - start
        compiled = kleros.serving.load_pt2(folder / "a.pt2")
        out["aoti_ms"] = latency(lambda: compiled(x))
    return out


HEADS = [
    "Poisson",
    "ZeroInflatedPoisson",
    "Binomial n=20",
    "Binomial n=1000",
    "NegativeBinomial",
    "ZeroInflatedNegativeBinomial",
]


def main() -> None:
    """Measure the heads named on the command line, or all, and write the results."""
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    args = sys.argv[1:]
    tag = args.pop(0)
    aoti = "--aoti" in args
    only = [a for a in args[args.index("--only") + 1 :] if not a.startswith("--")] if "--only" in args else HEADS
    path = RESULTS / f"counts_{tag}.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results["kleros"] = kleros.__version__ + (f" ({os.environ.get('GIT_REV', '')})")
    for name in only:
        entry = {}
        for dtype in (torch.float64, torch.float32):
            entry[str(dtype)[6:]] = exactness(name, dtype)
        if "--exact-only" not in args:
            entry["cost"] = cost(name, aoti)
        elif name in results and "cost" in results[name]:
            entry["cost"] = results[name]["cost"]
        results[name] = entry
        print(name, json.dumps(entry), flush=True)
        RESULTS.mkdir(exist_ok=True)
        path.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
