"""Cost of serving the candidate head of design 0010 (appendix C of the design).

Run from this folder on an idle machine:
``../../../.venv/bin/python cost.py results/cost.json``.

Every model is one linear layer and a head, exported to ONNX with the mean, the standard
deviation and three quantiles. The candidate is exported with ``torch.onnx.export`` as the
library does (``dynamo=True``); the library heads with ``kleros.serving.export_onnx``.
"""

import json
import sys
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

import kleros
import proto

LEVELS = (0.05, 0.5, 0.95)
FEATURES = 16


class Candidate(nn.Module):
    def __init__(self, num_knots: int) -> None:
        super().__init__()
        self.levels = proto.default_levels(num_knots)
        self.proj = nn.Linear(FEATURES, num_knots + 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        q = proto.fixed_params(self.proj(x), self.levels)
        return (proto.mean(q), proto.variance(q).sqrt(), *(proto.quantile_at(q, self.levels, a) for a in LEVELS))


def session(path: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options)


def latency(run, repeats: int) -> float:
    for _ in range(20):
        run()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1e6)


def graph_raw_size(eager) -> int:
    """Width of the layer that feeds the head."""
    model = eager.__self__ if hasattr(eager, "__self__") else eager
    linear = next(m for m in model.modules() if isinstance(m, nn.Linear))
    return linear.out_features


def measure(name: str, export, eager) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/model.onnx"
        export(path)
        graph = onnx.load(path).graph
        sess = session(path)
        row = {"raw_size": graph_raw_size(eager), "onnx_nodes": len(graph.node)}
        input_name = sess.get_inputs()[0].name
        for n in (1, 4096):
            x = torch.randn(n, FEATURES)
            feed = {input_name: x.numpy()}
            repeats = 2000 if n == 1 else 200
            row[f"onnxruntime_us_n={n}"] = latency(lambda: sess.run(None, feed), repeats)
            with torch.no_grad():
                row[f"eager_us_n={n}"] = latency(lambda: eager(x), repeats)
    print(name, row, flush=True)
    return row


def library(head: kleros.layers.DistributionHead):
    model = nn.Sequential(nn.Linear(FEATURES, head.input_size), head)

    def export(path: str) -> None:
        kleros.serving.export_onnx(
            model, torch.randn(8, FEATURES), path, summaries=("mean", "stddev"), quantiles=LEVELS
        )

    class Eager(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, x: torch.Tensor):
            p = self.model(x)
            return head.mean(p), head.stddev(p), head.quantiles(p, LEVELS)

    return export, Eager()


def candidate(num_knots: int):
    model = Candidate(num_knots).eval()

    def export(path: str) -> None:
        program = torch.onnx.export(model, (torch.randn(8, FEATURES),), dynamo=True, dynamic_shapes=({0: torch.export.Dim("batch")},))
        program.save(path)

    return export, model


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    path = sys.argv[1] if len(sys.argv) > 1 else "results/cost.json"
    results = {}
    for k in (5, 9, 19):
        results[f"candidate, K={k}"] = measure(f"candidate, K={k}", *candidate(k))
    heads = {
        "IndependentNormal": kleros.layers.IndependentNormal(),
        "IndependentJohnsonSU": kleros.layers.IndependentJohnsonSU(),
        "IndependentAsymmetricLaplace": kleros.layers.IndependentAsymmetricLaplace(),
        "IndependentMixtureNormal(3)": kleros.layers.IndependentMixtureNormal(num_components=3),
    }
    for name, head in heads.items():
        results[name] = measure(name, *library(head))
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
