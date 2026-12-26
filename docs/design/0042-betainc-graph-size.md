# 0042 — The size of `betainc`'s graph: the methods a caller never selects, and `bgrat`

- **Status**: accepted 2026-12-26; D1 implemented
- **Prototypes**: measured; `cost.py` next to this file (the heads that call `betainc`, at
  git refs), its output in `results/`
- **Date**: 2026-12-26
- **Follows**: designs 0038, 0039 and 0040, each measured against the one before; the rule
  of designs 0023 and 0024: accuracy never worse, latency at one row not worse than about
  1.5 times
- **Amends**: `_math.betainc` and `_math.betainc_at` (arguments `a_at_least_one`,
  `b_at_least_one`); the cdf of `IndependentBinomial` and `IndependentNegativeBinomial`,
  and the CRPS of the latter

## Context

Designs 0038 to 0040 each kept the latency at one row within 1.5 times of the design
before. Against release 0.24.0, before all three, they add up. One `betainc` call grows
from 659 to 1599 ONNX nodes, and the served heads that call it, at one row (float32, one
thread, onnxruntime; `results/d1.txt`, the median of two runs, Apple M2, torch 2.15.0):

| head | ONNX nodes | ONNX, 1 row (ms) | eager quantiles, 1 row (ms) |
|---|---|---|---|
| `IndependentBeta` | 3757 → 6102 | 0.91 → 1.44 | 3.9 → 6.0 |
| `Dirichlet` | 3751 → 6096 | 1.00 → 1.51 | 4.0 → 6.0 |
| `IndependentBinomial` | 2407 → 4298 | 0.57 → 1.00 | 2.5 → 4.3 |
| `IndependentNegativeBinomial` | 4355 → 6237 | 1.05 → 1.48 | 4.6 → 6.4 |

At 1024 rows every head is as fast or faster, except two served in onnxruntime: the
binomial head (18.6 → 24.7 ms) and the negative binomial head (40.4 → 46.5 ms).

`betainc` builds every method and selects among them with `where`: the series, `bgrat`,
the continued fraction and Paulson's approximation. Two callers know that some of them
are never selected:

- The binomial head evaluates `I_q(n − k, k + 1)` with whole `n` and `k < n`: both shapes
  are at least 1, so neither the series (`min(a, b) < 1`) nor `bgrat` (`b < 1`) applies.
- The negative binomial head evaluates `I_p(r, k + 1)` for its cdf and
  `I_p(r + 1, n)`, `n ≥ 1`, for its CRPS: `b ≥ 1`, so `bgrat` never applies, and in the
  second neither does the series.

Their graphs still hold both, about 690 nodes for `bgrat` and 550 for the series, at
every call.

## D1 — Shapes of at least 1, stated by the caller

`betainc` and `betainc_at` take two keyword arguments, `a_at_least_one` and
`b_at_least_one`, facts about the shapes that the caller guarantees. With
`b_at_least_one`, `bgrat` is not built; with both, the series is not built either. Where
the shapes hold, every row selected the continued fraction or Paulson's approximation
before, so the result and its gradient are the same bits (a test over both dtypes, the
ends `x = 0` and 1 included). Where a caller breaks its guarantee, rows with a shape below
1 take the continued fraction: a wrong answer, not an error, as for `series_only`.

The binomial head passes both, and the negative binomial head passes `b_at_least_one` to
its cdf and both to its CRPS. The beta, Dirichlet and zero-one-inflated beta heads have
shapes on both sides of 1 and pass neither.

Results (`results/d1.txt`), v0.24.0 → before D1 → after:

| head | ONNX nodes | ONNX, 1 / 1024 rows (ms) | eager quantiles, 1 / 1024 rows (ms) |
|---|---|---|---|
| `IndependentBinomial` | 2407 → 4298 → 2754 | 0.57 / 18.6 → 1.00 / 24.7 → 0.65 / 17.0 | 2.5 / 16.8 → 4.3 / 12.4 → 2.7 / 8.2 |
| `IndependentNegativeBinomial` | 4355 → 6237 → 4858 | 1.05 / 40.4 → 1.48 / 46.5 → 1.18 / 40.4 | 4.6 / 40.1 → 6.4 / 35.7 → 4.9 / 33.5 |

Against 0.24.0 at one row, the binomial head now costs 1.14 times as much served and 1.08
times in eager mode, the negative binomial head 1.12 and 1.07 times; at 1024 rows both
are as fast or faster. The time of `CRPSLoss` with its gradient, against `NLLLoss`, falls
from about 15 to 13.5 times for the negative binomial head.

The beta and Dirichlet heads do select `bgrat`, and stay at about 1.5 to 1.6 times 0.24.0
at one row: D1 does not reach them.

## References

1. DiDonato, A. R. and Morris, A. H. (1992). Algorithm 708: Significant digit computation
   of the incomplete beta function ratios. *ACM Transactions on Mathematical Software*
   18(3), 360–373. doi:10.1145/131766.131776.
