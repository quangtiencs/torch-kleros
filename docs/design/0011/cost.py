"""Appendix C of design 0011: the cost of one training step with each loss.

Run from this folder on an idle machine: ``python cost.py results/cost.json``. One step is
the loss of 4000 rows and its backward pass through the head, in float32 on one thread;
the backbone is left out, because it is the same for every loss. The median of 200 steps.
"""

import json
import statistics
import sys
import time

import torch

import kleros
from fit import FAMILIES, LOSSES, make_loss

ROWS, REPEATS = 4000, 200
# Their quantiles are a root search: five steps are enough to time them.
SLOW = {"IndependentGamma", "IndependentMixtureNormal"}


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/cost.json"
    torch.set_num_threads(1)
    results: dict[str, dict[str, float]] = {}
    for family in FAMILIES.values():
        head = getattr(kleros.layers, family.head)(**family.kwargs)
        name = type(head).__name__
        torch.manual_seed(0)
        raw = torch.randn(ROWS, head.input_size, requires_grad=True)
        with torch.no_grad():
            y = head.sample(head(raw))
        results[name] = {}
        for kind in LOSSES:
            loss_fn = make_loss(kind, head, slow=True)
            if loss_fn is None:
                continue
            repeats = 5 if kind.startswith("pinball") and name in SLOW else REPEATS
            times = []
            for _ in range(repeats + 3):
                start = time.perf_counter()
                (grad,) = torch.autograd.grad(loss_fn(head(raw), y), raw)
                times.append(time.perf_counter() - start)
            results[name][kind] = 1000 * statistics.median(times[3:])
        print(name, {k: round(v, 3) for k, v in results[name].items()}, flush=True)
        with open(path, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
