"""Cost of the heads that call ``_math.betainc`` (design 0042), at git refs or this tree.

Run from the repository: ``.venv/bin/python docs/design/0042/cost.py REF [REF ...]``, each
``REF`` a git ref (checked out in a temporary worktree) or ``.`` for the working tree. Each
ref is measured twice, in a fresh process, the refs alternating. Float32, one thread,
medians:

- one ``betainc`` call: its ONNX nodes, eager time at N = 1 and N = 4096;
- the served heads (``kleros.serving.export_onnx``, onnxruntime) at N = 1 and N = 1024,
  their ONNX nodes, and three quantiles in eager mode;
- the loss and its gradient on 4000 rows, ``CRPSLoss`` against ``NLLLoss``.
"""

import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HEADS = [
    ("IndependentBeta", {"event_shape": 1}),
    ("Dirichlet", {"event_shape": 3}),
    ("IndependentBinomial", {"event_shape": 1, "total_count": 20}),
    ("IndependentNegativeBinomial", {"event_shape": 1}),
]


def _median(fn, reps, warm=5):
    ts = []
    for i in range(reps + warm):
        t = time.perf_counter()
        fn()
        if i >= warm:
            ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


def measure(tag):
    import onnx
    import onnxruntime as ort
    import torch

    import kleros
    from kleros import _math

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(0)
    lines = []

    class Call(torch.nn.Module):
        def forward(self, a, b, x):
            return _math.betainc(a, b, x, 1 - x)

    path = os.path.join(tempfile.mkdtemp(), "b.onnx")
    ex = tuple(torch.rand(8, generator=gen) * 50 + 0.5 for _ in range(2)) + (
        torch.rand(8, generator=gen),
    )
    torch.onnx.export(Call(), ex, path, dynamo=True, verbose=False,
                      dynamic_shapes=({0: "n"}, {0: "n"}, {0: "n"}))
    cells = [f"{len(onnx.load(path).graph.node)} nodes"]
    with torch.no_grad():
        for n in (1, 4096):
            a = torch.exp(torch.empty(n).uniform_(-2, 7, generator=gen))
            b = torch.exp(torch.empty(n).uniform_(-2, 7, generator=gen))
            q = torch.rand(n, generator=gen)
            ms = _median(lambda: _math.betainc(a, b, q, 1 - q), 50 if n == 1 else 15)
            cells.append(f"N={n} {ms:.2f} ms")
    lines.append("betainc: " + "; ".join(cells))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    for name, kwargs in HEADS:
        head = getattr(kleros.layers, name)(**kwargs)
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, head.input_size), head).eval()
        path = os.path.join(tempfile.mkdtemp(), "h.onnx")
        kleros.serving.export_onnx(model, torch.randn(8, 4), path)
        sess = ort.InferenceSession(path, opts)
        cells = [f"{len(onnx.load(path).graph.node)} nodes"]
        for n in (1, 1024):
            feed = {sess.get_inputs()[0].name: torch.randn(n, 4, generator=gen).numpy()}
            ms = _median(lambda: sess.run(None, feed), 50 if n == 1 else 10)
            cells.append(f"ONNX N={n} {ms:.2f} ms")
            x = torch.randn(n, 4, generator=gen)
            with torch.no_grad():
                ms = _median(lambda: head.quantiles(model(x), (0.05, 0.5, 0.95)),
                             30 if n == 1 else 8)
            cells.append(f"eager quantiles N={n} {ms:.2f} ms")
        if name != "Dirichlet":
            raw = torch.randn(4000, head.input_size, generator=gen) * 0.5
            with torch.no_grad():
                y = head.sample(head(raw), generator=gen)

            def step(loss, raw=raw, y=y, head=head):
                r = raw.clone().requires_grad_()
                loss(head(r), y).backward()

            nll = _median(lambda: step(kleros.losses.NLLLoss(head)), 15, warm=3)
            crps = _median(lambda: step(kleros.losses.CRPSLoss(head)), 15, warm=3)
            cells.append(f"CRPS/NLL with gradient {crps / nll:.1f}")
        lines.append(f"{name}: " + "; ".join(cells))
    print(f"   {tag}:")
    print("\n".join("      " + line for line in lines), flush=True)


def main(refs):
    import torch

    print(f"torch {torch.__version__}, {platform.platform()}, {platform.machine()}")
    print("Cost, float32, one thread, median (a fresh process per run)", flush=True)
    trees = {}
    for ref in refs:
        if ref == ".":
            trees[ref] = ROOT
        else:
            folder = Path(tempfile.mkdtemp()) / "tree"
            subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", "-q",
                            str(folder), ref], check=True)
            trees[ref] = folder
    try:
        for _ in range(2):
            for ref, tree in trees.items():
                env = {**os.environ, "PYTHONPATH": str(tree / "src")}
                subprocess.run([sys.executable, __file__, "--measure", ref], env=env,
                               check=True)
    finally:
        for ref, tree in trees.items():
            if ref != ".":
                subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force",
                                str(tree)], check=True)


if __name__ == "__main__":
    if sys.argv[1] == "--measure":
        measure(sys.argv[2])
    else:
        main(sys.argv[1:])
