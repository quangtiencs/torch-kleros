"""Serving and training cost of the heads that design 0023 changes, before and after.

``python cost.py <label> [Head[:key=value,...] ...]`` writes ``results/cost_<label>.json``
with, per head: ONNX nodes, export time, onnxruntime latency for 1024 rows and for one
row, eager latency (``benchmarks/evaluate_heads.py``'s setting: the served summaries and
default quantiles), AOTInductor compile time and latency, and the time of one training
step (``log_prob`` and its gradient, 256 rows). Run it on the commit before the change
with ``PYTHONPATH=<worktree>/src`` for the baseline, on the same machine, back to back:
latency varies by a factor of 1.5 between runs on one machine.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import torch
from torch import nn

import kleros

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
import evaluate_heads  # noqa: E402  (the benchmark is a script, not a package)

RESULTS = Path(__file__).parent / "results"
HEADS = [
    "IndependentVonMises",
    "IndependentSkewStudentT",
    "StudentTCopulaLowRank",
    "IndependentBetaBinomial",
]


def measure(name: str) -> dict[str, float]:
    """Return the costs of one head in the evaluation setting."""
    import onnx
    import onnxruntime as ort

    head = evaluate_heads.make(name)
    torch.manual_seed(0)
    proj = evaluate_heads.output_layer(head, 32)
    model = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), proj, head).eval()
    x = torch.randn(1024, 4)

    def eager() -> None:
        with torch.no_grad():
            p = model(x)
            for s in head.default_summaries():
                getattr(head, s)(p)
            if head.default_quantiles():
                head.quantiles(p, head.default_quantiles())

    out = {"eager_ms": evaluate_heads._latency(eager)}
    folder = Path(tempfile.mkdtemp())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = time.perf_counter()
        kleros.serving.export_onnx(model, x[:8], folder / "m.onnx")
        out["onnx_export_s"] = time.perf_counter() - start
        out["onnx_nodes"] = len(onnx.load(folder / "m.onnx").graph.node)
        session = ort.InferenceSession(str(folder / "m.onnx"))
        out["onnx_ms"] = evaluate_heads._latency(lambda: session.run(None, {"x": x.numpy()}))
        one = {"x": x[:1].numpy()}
        out["onnx_b1_ms"] = evaluate_heads._latency(lambda: session.run(None, one))
        start = time.perf_counter()
        kleros.serving.export_pt2(model, x[:8], folder / "a.pt2", aoti=True)
        out["aoti_compile_s"] = time.perf_counter() - start
        compiled = kleros.serving.load_pt2(folder / "a.pt2")
        out["aoti_ms"] = evaluate_heads._latency(lambda: compiled(x))

    train = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), evaluate_heads.output_layer(head, 32), head)
    xt = torch.randn(256, 4)
    with torch.no_grad():
        y = head.sample(train(xt), ())

    def step() -> None:
        train.zero_grad()
        (-head.log_prob(train(xt), y).mean()).backward()

    out["train_step_ms"] = evaluate_heads._latency(step)
    return out


def main() -> None:
    """Measure the heads named on the command line."""
    args = sys.argv[1:]
    label = args.pop(0)
    torch.set_num_threads(4)
    path = RESULTS / f"cost_{label}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for spec in args or HEADS:
        # "Head:max_total_count=20" adds constructor arguments to the evaluation settings.
        name, _, extra = spec.partition(":")
        kwargs = dict(item.split("=") for item in extra.split(",") if item)
        saved = evaluate_heads.SETTINGS.get(name)
        evaluate_heads.SETTINGS[name] = {
            **(saved or {}),
            **{k: float(v) if "." in v else int(v) for k, v in kwargs.items()},
        }
        try:
            out[spec] = measure(name)
        finally:
            if saved is None:
                del evaluate_heads.SETTINGS[name]
            else:
                evaluate_heads.SETTINGS[name] = saved
        print(spec, json.dumps({k: round(v, 2) for k, v in out[spec].items()}), flush=True)
        RESULTS.mkdir(exist_ok=True)
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
