"""Non-finite losses and gradients at raw x10 and x30 (design 0041), against float64.

Run from the repository: ``.venv/bin/python docs/design/0041/extremes.py [Head ...]``, the
output in ``docs/design/0041/results/``. The rows are those of
``benchmarks/evaluate_heads.py`` (``stability``): the same seed, targets and raw draws.

For each head, at raw x10 and x30:

1. Rows whose float32 loss is not finite, and of these, how many have a float64 loss
   beyond the largest float32 number (there inf is the correct float32 value).
2. Rows whose float32 loss is finite and whose gradient in the raw values is not: the
   backward node where the first non-finite value appears (its forward line, from anomaly
   mode), and the largest float64 gradient of the same row.
"""

import collections
import copy
import math
import re
import sys
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
warnings.filterwarnings("ignore")

import evaluate_heads as E  # noqa: E402

F32MAX = torch.finfo(torch.float32).max
HEADS = [
    "IndependentBeta", "IndependentGamma", "IndependentNegativeBinomial",
    "IndependentZeroInflatedNegativeBinomial", "IndependentZeroOneInflatedBeta",
    "IndependentHurdleGamma", "IndependentKumaraswamy", "IndependentLogLogistic",
    "IndependentDagum", "IndependentTweedie", "IndependentAsymmetricLaplace",
    "IndependentSkewStudentT", "IndependentJohnsonSU", "StudentTCopulaLowRank",
    "GaussianCopulaLowRank", "MultivariateNormalTriL", "IndependentGumbel",
    "IndependentWeibull", "IndependentRightCensoredWeibull",
]


def origin(loss_fn, head, raw, y):
    """The first backward node whose gradients in are finite and out are not."""
    with torch.autograd.detect_anomaly(check_nan=False):
        loss = loss_fn(head(raw), y).sum()
    found, seen, stack = [], set(), [loss.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)

        def hook(grad_in, grad_out, node=node):
            if found or not all(t is None or torch.isfinite(t).all() for t in grad_out):
                return
            bad = [t for t in grad_in if t is not None and not torch.isfinite(t).all()]
            if bad:
                tb = node.metadata.get("traceback_", "")
                tb = "".join(tb) if isinstance(tb, list) else tb
                lines = re.findall(r'src/kleros/(\S+)", line (\d+), in (\w+)\n\s*(.*)', tb)
                f, n, fn, code = lines[-1] if lines else ("?", "?", "?", "?")
                kind = "nan" if any(torch.isnan(t).any() for t in bad) else "inf"
                found.append(f"{type(node).__name__} ({kind}), {f}:{n} {fn}: {code.strip()}")

        node.register_hook(hook)
        stack.extend(fn for fn, _ in node.next_functions)
    loss.backward()
    return found[0] if found else "(not found)"


def measure(name):
    head = E.make(name)
    g = torch.Generator().manual_seed(0)
    p32 = head(torch.randn(E.raw_shape(head, 1024), generator=g))
    with torch.no_grad():
        y = head.sample(p32, generator=g)
    y = y[E._valid_rows(head, p32, y)]
    loss_fn = E.per_sample_loss(head)
    h64 = copy.deepcopy(head).double()
    l64 = E.per_sample_loss(h64)
    y64 = y.double()
    print(f"== {name} ({len(y)} rows)")
    for scale in (10, 30):
        raw = (torch.randn(E.raw_shape(head, y.shape[0]), generator=g) * scale).requires_grad_()
        loss = loss_fn(head(raw), y)
        finite = torch.isfinite(loss)
        (grad,) = torch.autograd.grad(torch.where(finite, loss, 0.0).sum(), raw)
        with torch.no_grad():
            ref = l64(h64(raw.detach().double()), y64)
        over = ~finite & (~torch.isfinite(ref) | (ref.abs() > F32MAX))
        others = ref[~finite & ~over]
        line = f"   x{scale}: loss not finite {int((~finite).sum())}, float64 beyond float32 {int(over.sum())}"
        if others.numel():
            line += f"; float64 loss of the others {float(others.min()):.2g} to {float(others.max()):.2g}"
        bad = (finite & ~torch.isfinite(grad).reshape(grad.shape[0], -1).all(-1)).nonzero()
        line += f"; finite loss, gradient not: {len(bad)}"
        print(line, flush=True)
        by = collections.defaultdict(list)
        for i in bad.flatten().tolist():
            r = raw.detach()[i : i + 1]
            r64 = r.double().requires_grad_()
            (g64,) = torch.autograd.grad(l64(h64(r64), y64[i : i + 1]).sum(), r64)
            key = origin(loss_fn, head, r.clone().requires_grad_(), y[i : i + 1])
            by[key].append(float(g64.abs().max()))
        for key, ms in sorted(by.items(), key=lambda kv: -len(kv[1])):
            small = sum(m <= 1e6 for m in ms)
            cell = "inf" if not all(map(math.isfinite, ms)) else f"{min(ms):.0e} to {max(ms):.0e}"
            print(f"      {len(ms)} x {key[:110]}; float64 |grad| {cell}"
                  + (f"; {small} at most 1e6" if small else ""), flush=True)


if __name__ == "__main__":
    print(f"torch {torch.__version__}")
    for name in sys.argv[1:] or HEADS:
        measure(name)
