"""Where the exported graphs of the heads are large (design 0023).

``python ops.py Head [Head ...]`` exports each head as ``benchmarks/evaluate_heads.py``
does (1024 rows, the served summaries and default quantiles) and prints the number of
ONNX nodes by op type and the share of onnxruntime's kernel time by op type.
"""

from __future__ import annotations

import collections
import json
import sys
import tempfile
import warnings
from pathlib import Path

import torch
from torch import nn

import kleros

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
import evaluate_heads  # noqa: E402  (the benchmark is a script, not a package)


def main() -> None:
    """Measure the heads named on the command line."""
    import onnx
    import onnxruntime as ort

    torch.set_num_threads(4)
    for name in sys.argv[1:]:
        head = evaluate_heads.make(name)
        torch.manual_seed(0)
        proj = evaluate_heads.output_layer(head, 32)
        model = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), proj, head).eval()
        x = torch.randn(1024, 4)
        folder = Path(tempfile.mkdtemp())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kleros.serving.export_onnx(model, x[:8], folder / "m.onnx")
        graph = onnx.load(folder / "m.onnx").graph
        ops = collections.Counter(node.op_type for node in graph.node)
        print(name, len(graph.node), dict(ops.most_common(12)))
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(folder / "profile")
        session = ort.InferenceSession(str(folder / "m.onnx"), options)
        for _ in range(5):
            session.run(None, {"x": x.numpy()})
        times: collections.Counter[str] = collections.Counter()
        for event in json.loads(Path(session.end_profiling()).read_text()):
            if event.get("cat") == "Node" and event["name"].endswith("_kernel_time"):
                times[event["args"]["op_name"]] += event["dur"]
        total = sum(times.values())
        print("  time share", {k: round(v / total, 3) for k, v in times.most_common(8)})


if __name__ == "__main__":
    main()
