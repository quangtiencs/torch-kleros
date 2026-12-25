"""Graph size and latency of the beta-family heads with 7 steps from ``invbetai`` and with 5
from the start of design 0038.

Run from this folder: ``../../../.venv/bin/python cost.py > results/cost.txt``. Each
measurement runs in a fresh process, one thread, as ``benchmarks/evaluate_heads.py``
(served summaries and default quantiles of 1024 rows), plus the sampling graph
(``noise_input=True``) and one beta quantile call at N = 1 and N = 4096.
"""

import os
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADS = ["IndependentBeta", "Dirichlet", "IndependentZeroOneInflatedBeta", "PowerSpherical"]


def measure(variant: str) -> None:
    import onnx
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(HERE.parent.parent.parent / "benchmarks"))
    sys.path.insert(0, str(HERE))
    import evaluate_heads
    from starts import invbetai_start

    import kleros
    from kleros.layers.heads import beta as beta_module

    if variant == "invbetai, 7 steps":
        beta_module.beta_quantile_start = invbetai_start
        beta_module.QUANTILE_STEPS = 7
    for name in HEADS:
        r = evaluate_heads.inference(name, aoti=False)
        head = evaluate_heads.make(name)
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 32), torch.nn.SiLU(), evaluate_heads.output_layer(head, 32), head
        ).eval()
        path = os.path.join(tempfile.mkdtemp(), "s.onnx")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kleros.serving.export_onnx(model, torch.randn(8, 4), path, noise_input=True)
        sampling = len(onnx.load(path).graph.node)
        print(
            f"{variant:18s} {name:31s} nodes {r['onnx_nodes']:5d}  onnx {r['onnx_ms']:6.2f} ms  "
            f"eager {r['eager_ms']:6.2f} ms  pt2 {r['pt2_ms']:6.2f} ms  "
            f"sampling graph {sampling:5d} nodes",
            flush=True,
        )
    gen = torch.Generator().manual_seed(0)
    for n, reps in ((1, 300), (4096, 20)):
        a = torch.exp(torch.empty(n).uniform_(-2, 7, generator=gen))
        b = torch.exp(torch.empty(n).uniform_(-2, 7, generator=gen))
        q = torch.rand(n, generator=gen).clamp(1e-4, 1 - 1e-4)
        times = []
        with torch.no_grad():
            for i in range(reps + 5):
                t = time.perf_counter()
                beta_module.beta_quantile(a, b, q)
                if i >= 5:
                    times.append(time.perf_counter() - t)
        print(f"{variant:18s} beta_quantile N={n:<5d} eager {statistics.median(times) * 1e3:.3f} ms")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(sys.argv[1])
    else:
        import torch

        print(f"torch {torch.__version__}; one thread; fresh process per variant")
        for variant in ("invbetai, 7 steps", "0038, 5 steps"):
            out = subprocess.run(
                [sys.executable, __file__, variant], capture_output=True, text=True, check=True
            )
            print(out.stdout, end="", flush=True)
