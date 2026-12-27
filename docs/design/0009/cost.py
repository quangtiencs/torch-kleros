"""Cost of the quantile methods of design 0009 (appendix B of the design).

Run from this folder: ``../../../.venv/bin/python cost.py results/cost.json``.

Every number comes from a fresh process (``cost.py worker ...``), one thread for torch and
onnxruntime, so that methods compare on equal terms: latency per call at N = 1, 256 and
16384 elements (median of repeats), and the growth of the peak resident memory when one
call goes from N = 256 to N = 65536 elements, per element. ONNX graphs come from
``torch.onnx.export(dynamo=True)`` with a dynamic N, under ``torch.no_grad()`` as the
exporters of kleros run.

The candidates of ``proto.py`` need kleros 0.6.0 (``PYTHONPATH`` pointing at its sources);
``library`` measures the installed kleros, ``library-b<n>`` with blocks of ``n`` terms in
the series: ``cost.py results/cost-library.json library library-b128 library-b256``.
"""

import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import torch
from torch import Tensor, nn

import proto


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

SIZES = (1, 256, 16384)
BIG = 65536


class BetaQuantile(nn.Module):
    def __init__(self, method: str) -> None:
        super().__init__()
        self.method = method

    def forward(self, a: Tensor, b: Tensor, q: Tensor) -> Tensor:
        if self.method.startswith("library"):
            from kleros.layers.heads.beta import beta_quantile

            return beta_quantile(a, b, q)[0]
        kind, steps, cdf = self.method.split("-")
        if kind == "bisect":
            if cdf == "series":
                return proto.beta_quantile_baseline(a, b, q, int(steps))
            return proto.beta_quantile_bisect_chunked(a, b, q, int(steps))
        return proto.beta_quantile_newton(a, b, q, int(steps), cdf=cdf, depth=170)[0]


class GammaQuantile(nn.Module):
    def __init__(self, method: str) -> None:
        super().__init__()
        self.method = method

    def forward(self, k: Tensor, q: Tensor) -> Tensor:
        if self.method.startswith("library"):
            import kleros

            head = kleros.layers.IndependentGamma()
            p = {"concentration": k, "scale": torch.ones_like(k)}
            return head._quantile_at(p, q[..., None])[..., 0]
        kind, steps, cdf = self.method.split("-")
        if kind == "bisect":
            return proto.gamma_quantile_bisect(k, q, int(steps), cdf)
        return proto.gamma_quantile_newton(k, q, int(steps), start="wh", cdf=cdf)


METHODS = {
    "beta": ["bisect-30-series", "bisect-30-chunked", "newton-10-chunked", "newton-10-cf"],
    "gamma": ["bisect-30-series", "bisect-30-chunked", "newton-6-chunked"],
}


def inputs(family: str, n: int, dtype: torch.dtype) -> tuple[Tensor, ...]:
    g = torch.Generator().manual_seed(0)
    q = torch.rand(n, generator=g, dtype=torch.float64).clamp(1e-4, 1 - 1e-4).to(dtype)
    if family == "beta":
        a = torch.exp(torch.empty(n, dtype=torch.float64).uniform_(-2, 7, generator=g))
        b = torch.exp(torch.empty(n, dtype=torch.float64).uniform_(-2, 7, generator=g))
        return a.to(dtype), b.to(dtype), q
    k = torch.exp(torch.empty(n, dtype=torch.float64).uniform_(-2, 5.6, generator=g))
    return k.to(dtype), q


def rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def latency(fn, repeats: int) -> float:
    fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def worker(family: str, method: str, dtype_name: str, backend: str) -> dict:
    torch.set_num_threads(1)
    if method.startswith("library-b"):
        block = int(method.removeprefix("library-b"))
        _set_math("GAMMAINC_BLOCK", block)
        _set_math("BETAINC_BLOCK", block)
    dtype = getattr(torch, dtype_name)
    module = (BetaQuantile if family == "beta" else GammaQuantile)(method).eval()
    out: dict = {}
    if backend == "eager":
        def run(args):
            with torch.no_grad():
                return module(*args)
    elif backend in ("onnx", "pt2"):
        example = inputs(family, 8, dtype)
        n = torch.export.Dim("n", min=1)
        dyn = tuple({0: n} for _ in example)
        path = os.path.join(tempfile.mkdtemp(), "m")
        t = time.perf_counter()
        with torch.no_grad():
            if backend == "onnx":
                import onnx
                import onnxruntime as ort

                torch.onnx.export(
                    module, example, path + ".onnx", dynamo=True, dynamic_shapes=dyn,
                    verbose=False,
                )
                out["export s"] = time.perf_counter() - t
                model = onnx.load(path + ".onnx")
                out["onnx nodes"] = len(model.graph.node)
                out["onnx MB"] = os.path.getsize(path + ".onnx") / 2**20
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                t = time.perf_counter()
                sess = ort.InferenceSession(
                    path + ".onnx", opts, providers=["CPUExecutionProvider"]
                )
                out["session s"] = time.perf_counter() - t
                names = [i.name for i in sess.get_inputs()]

                def run(args):
                    return sess.run(None, {k: v.numpy() for k, v in zip(names, args, strict=True)})
            else:
                ep = torch.export.export(module, example, dynamic_shapes=dyn)
                out["export s"] = time.perf_counter() - t
                out["fx nodes"] = len(ep.graph.nodes)
                prog = ep.module()

                def run(args):
                    with torch.no_grad():
                        return prog(*args)
    else:
        raise ValueError(backend)
    for n in SIZES:
        args = inputs(family, n, dtype)
        repeats = 20 if n < 16384 else 5
        out[f"ms at N={n}"] = 1e3 * latency(lambda args=args: run(args), repeats)
    small = inputs(family, 256, dtype)
    run(small)
    before = rss()
    run(inputs(family, BIG, dtype))
    out["peak bytes per element"] = (rss() - before) / BIG
    return out


def main() -> None:
    if sys.argv[1] == "worker":
        print(json.dumps(worker(*sys.argv[2:6])))
        return
    path = sys.argv[1]
    results: dict = {"torch": torch.__version__, "threads": 1}
    chosen = sys.argv[2:]
    for family, methods in METHODS.items():
        methods = chosen or methods
        for dtype in ("float32", "float64"):
            for method in methods:
                if method.endswith("-cf") and dtype == "float32":
                    continue  # rejected in float32 by appendix A
                for backend in ("eager", "pt2", "onnx"):
                    key = f"{family} {dtype} {method} {backend}"
                    proc = subprocess.run(
                        [sys.executable, "-W", "ignore", __file__, "worker", family, method,
                         dtype, backend],
                        capture_output=True, text=True, timeout=3600,
                    )
                    if proc.returncode != 0:
                        results[key] = {"error": proc.stderr.strip().splitlines()[-1][:300]}
                    else:
                        results[key] = json.loads(proc.stdout.strip().splitlines()[-1])
                    print(key, results[key], flush=True)
                    with open(path, "w") as f:
                        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
