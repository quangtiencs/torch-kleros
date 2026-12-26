"""CRPSLoss against NLLLoss, with the gradient, per head (design 0042).

Run with the tree on PYTHONPATH: ``PYTHONPATH=<tree>/src .venv/bin/python
docs/design/0042/crps.py TAG``. 4000 rows, raw outputs of scale 0.5, float32, one thread,
the median of 15 runs.
"""

import statistics
import sys
import time
import warnings

import torch

import kleros

HEADS = [
    ("IndependentNormal", {"event_shape": 1}),
    ("IndependentLaplace", {"event_shape": 1}),
    ("IndependentLogistic", {"event_shape": 1}),
    ("IndependentCauchy", {"event_shape": 1}),
    ("IndependentAsymmetricLaplace", {"event_shape": 1}),
    ("IndependentBernoulli", {"event_shape": 1}),
    ("IndependentGumbel", {"event_shape": 1}),
    ("IndependentMixtureNormal", {"event_shape": 1, "num_components": 3}),
    ("IndependentCensoredNormal", {"event_shape": 1, "low": 0.0}),
    ("IndependentLogNormal", {"event_shape": 1}),
    ("IndependentStudentT", {"event_shape": 1, "df": 4.0}),
    ("IndependentGamma", {"event_shape": 1}),
    ("IndependentBinomial", {"event_shape": 1, "total_count": 20}),
    ("IndependentNegativeBinomial", {"event_shape": 1}),
    ("IndependentZeroInflatedNegativeBinomial", {"event_shape": 1}),
    ("IndependentBeta", {"event_shape": 1}),
    ("IndependentZeroOneInflatedBeta", {"event_shape": 1}),
    ("IndependentHurdleGamma", {"event_shape": 1}),
    ("IndependentVonMises", {"event_shape": 1}),
]


def _median(fn, reps=15, warm=3):
    ts = []
    for i in range(reps + warm):
        t = time.perf_counter()
        fn()
        if i >= warm:
            ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main(tag):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(0)
    cells = []
    for name, kwargs in HEADS:
        head = getattr(kleros.layers, name)(**kwargs)
        raw = torch.randn(4000, head.input_size, generator=gen) * 0.5
        with torch.no_grad():
            y = head.sample(head(raw), generator=gen)

        def step(loss, head=head, raw=raw, y=y):
            r = raw.clone().requires_grad_()
            loss(head(r), y).backward()

        nll = _median(lambda head=head: step(kleros.losses.NLLLoss(head)))
        crps = _median(lambda head=head: step(kleros.losses.CRPSLoss(head)))
        cells.append(f"{name.replace('Independent', '')} {crps / nll:.1f}")
    print(tag, "; ".join(cells), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
