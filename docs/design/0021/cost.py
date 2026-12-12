"""Serving cost of the heads that design 0021 changes, before and after (design 0021).

``python cost.py <label> [--aoti] [Head[:key=value,...] ...]`` writes ``results/cost_<label>.json`` with the
measurements of ``benchmarks/evaluate_heads.py`` (``inference``): ONNX nodes and size,
export time, eager and onnxruntime latency for 1024 rows, and the AOTInductor compile time
with ``--aoti``. Run it on the commit before the change with
``PYTHONPATH=<worktree>/src`` for the baseline, on the same machine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
import evaluate_heads  # noqa: E402  (the benchmark is a script, not a package)

RESULTS = Path(__file__).parent / "results"
HEADS = [
    "IndependentMixtureStudentT",
    "IndependentBinomial",
    "IndependentPoisson",
    "IndependentZeroInflatedPoisson",
    "IndependentNegativeBinomial",
    "IndependentZeroInflatedNegativeBinomial",
    "IndependentMixtureNormal",
    "IndependentMixtureLaplace",
    "IndependentMixtureLogistic",
    "IndependentMixtureLogNormal",
    "MixtureMultivariateNormalDiag",
    "IndependentVonMises",
    "IndependentGamma",
    "IndependentBeta",
    "Dirichlet",
]


def main() -> None:
    args = sys.argv[1:]
    label = args.pop(0)
    aoti = "--aoti" in args
    names = [a for a in args if a != "--aoti"] or HEADS
    torch.set_num_threads(4)
    path = RESULTS / f"cost_{label}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for spec in names:
        # "Head:max_stddev=100" adds constructor arguments to the evaluation settings.
        name, _, extra = spec.partition(":")
        kwargs = dict(item.split("=") for item in extra.split(",") if item)
        saved = evaluate_heads.SETTINGS.get(name)
        evaluate_heads.SETTINGS[name] = {
            **(saved or {}),
            **{k: float(v) if "." in v else int(v) for k, v in kwargs.items()},
        }
        try:
            r = evaluate_heads.inference(name, aoti)
        finally:
            if saved is None:
                del evaluate_heads.SETTINGS[name]
            else:
                evaluate_heads.SETTINGS[name] = saved
        out[spec] = {k: r[k] for k in r if k.endswith(("_ms", "_s", "_kb", "nodes"))}
        print(spec, json.dumps({k: round(v, 2) for k, v in out[spec].items()}), flush=True)
        RESULTS.mkdir(exist_ok=True)
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
