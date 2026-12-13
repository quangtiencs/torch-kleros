"""Accuracy of the Student's t tail and its inverse (design 0023, D2).

``python student_t_tail.py <label>`` writes ``results/student_t_tail_<label>.json``: for
each ``df`` and dtype, the largest relative error of ``standard_from_log_tail`` against
SciPy's ``isf`` over 4000 log tails from ``log(tiny)`` to ``log(1/2)`` (where SciPy's
quantile is representable and below 1e15 for ``df < 2``, beyond which SciPy's own ``isf``
is wrong), and both functions against mpmath beyond the smallest float. Run it with
``PYTHONPATH=<worktree>/src`` on the commit before the change for the baseline.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mpmath
import torch
from scipy import stats

from kleros.layers.heads.student_t import standard_from_log_tail, standard_log_tail

RESULTS = Path(__file__).parent / "results"
DFS = (0.3, 1.0, 2.0, 4.0, 10.0, 30.0, 100.0, 300.0, 1000.0)


def _exact_t(log_tail: float, df: float) -> float:
    """Return ``t`` with ``log P(T > t) = log_tail`` from mpmath, 40 digits."""
    mpmath.mp.dps = 40

    def f(u: mpmath.mpf) -> mpmath.mpf:
        x = df / (df + mpmath.e ** (2 * u))
        return mpmath.log(0.5 * mpmath.betainc(df / 2, 0.5, 0, x, regularized=True)) - log_tail

    return float(mpmath.e ** mpmath.findroot(f, -log_tail / df))


def main() -> None:
    """Measure the inverse against SciPy and mpmath and write the results."""
    label = sys.argv[1]
    out: dict[str, dict[str, float]] = {}
    for df in DFS:
        for dtype in (torch.float64, torch.float32):
            info = torch.finfo(dtype)
            lt = torch.linspace(
                math.log(info.tiny) * 0.999, math.log(0.5), 4000, dtype=torch.float64
            )
            ref = torch.as_tensor(stats.t.isf(torch.exp(lt).numpy(), df))
            ok = torch.isfinite(ref) & (ref > 0) & (ref < 0.25 * info.max)
            if df < 2:
                ok &= ref < 1e15
            got = standard_from_log_tail(lt.to(dtype), df).double()
            err = ((got - ref).abs() / ref)[ok].max().item()
            out[f"df={df} {dtype}"] = {"inverse_vs_scipy": err}
            print(f"df={df:7} {str(dtype):14s} inverse vs scipy {err:.1e}", flush=True)
    # Beyond the smallest float, against mpmath (df = 5).
    deep = {torch.float64: (-800.0, -2000.0), torch.float32: (-120.0, -300.0)}
    for dtype, tails in deep.items():
        for lt in tails:
            exact = _exact_t(lt, 5.0)
            got = standard_from_log_tail(torch.tensor([lt], dtype=dtype), 5.0).item()
            back = standard_log_tail(torch.tensor([exact], dtype=dtype), 5.0).item()
            row = {"exact_t": exact, "t": got, "log_tail_at_exact_t": back}
            out[f"df=5 {dtype} log_tail={lt}"] = row
            print(
                f"df=5 {dtype} log tail {lt}: exact t {exact:.4e}, got {got:.4e}; "
                f"log tail at the exact t {back:.6g}",
                flush=True,
            )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"student_t_tail_{label}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
