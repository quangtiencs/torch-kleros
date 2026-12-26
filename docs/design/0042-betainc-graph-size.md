# 0042 — The size of `betainc`'s graph: the methods a caller never selects, and `bgrat`

- **Status**: accepted 2026-12-26; D1 and D2 implemented
- **Prototypes**: measured; next to this file, `cost.py` (the heads that call `betainc`, at
  git refs), `bgrat.py` (D2 against D1: accuracy and graph) and `crps.py` (the cost of
  `CRPSLoss`), their output in `results/`
- **Date**: 2026-12-26
- **Follows**: designs 0038, 0039 and 0040, each measured against the one before; the rule
  of designs 0023 and 0024: accuracy never worse, latency at one row not worse than about
  1.5 times
- **Amends**: `_math.betainc` and `_math.betainc_at` (arguments `a_at_least_one`,
  `b_at_least_one`); the cdf of `IndependentBinomial` and `IndependentNegativeBinomial`,
  and the CRPS of the latter; `_math._lgamma1p` and `_math._log_gammaincc_below_one`, the
  parts of `bgrat`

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
for the negative binomial heads, from 16.9 to 13.5 times and from 32 to 26 times for the
zero-inflated one (`crps.py`, `results/crps.txt`: 0.24.0 against D2, 4000 rows, one
thread); those of the beta, zero-one-inflated beta, hurdle gamma and von Mises heads do
not move (21, 20, 19 and 17 times). Design 0026 had measured 20 to 37 times for the
group on another setup; the user guide now gives it as 13 to 40 times.

The beta and Dirichlet heads do select `bgrat`, and stay at about 1.5 to 1.6 times 0.24.0
at one row: D1 does not reach them.

## D2 — `bgrat` without Python loops

Of the 690 nodes of `bgrat` in a float32 call, most came from loops that the exporter
unrolls, one set of nodes per term: `lgamma(1 + b)` (182 nodes: Horner's scheme for 40
terms of its zeta series up to `b = 1/2`, Lanczos above), `lgamma(b)` (92, Lanczos again)
and the series of `Q(b, z)` below `z = 2` (12 terms in float32, 20 in float64). The
continued fraction of `bfrac` has 64 steps but costs 26 nodes for its coefficients,
because it works along one axis. D2 does the same:

- `lgamma(1 + b) = lgamma(2 + b) − log1p(b)`, with
  `lgamma(2 + b) = (1 − γ) b + Σ_{k ≥ 2} (−1)^k (ζ(k) − 1) b^k / k`, whose terms fall as
  `2^−k` up to `b = 1`: one series for all of `0 < b ≤ 1`, 24 terms in float32 and 48 in
  float64, without Lanczos. `ζ(k) − 1` is summed from 2, so that the coefficients keep
  their digits. Near `b = 0`, `(1 − γ) b − b` keeps the relative accuracy of `−γ b`.
- `lgamma(b) = lgamma(1 + b) − log b`, instead of a second Lanczos sum.
- The series of `Q(b, z)`, its terms `(−z)^n / (n! (b + n))` along one axis.

Powers are `exp(k log b)`: with `pow`, the 48 terms of the first cost 1.38 ms at 4096
rows in eager mode, and `betainc` grew from 6.5 to 7.6 ms; with `exp`, 0.17 ms.

Accuracy (`results/d2.txt`), D1 → D2, against mpmath:

| | float64 | float32 |
|---|---|---|
| `lgamma(1 + b)`, relative, `b ≤ 1/2` | 3.6e-14 → 6.5e-15 | 1.9e-7 → 6.0e-7 |
| `lgamma(1 + b)`, absolute, `1/2 < b ≤ 1` | 2.9e-15 → 2.8e-15 | 1.7e-6 → 1.7e-7 |
| `I_x(a, b)` where `bgrat` applies, relative, max | 4.0e-14 → 4.0e-14 | 1.1e-5 → 1.1e-5 |

`I_x(a, b)` keeps its accuracy: the float32 error of `lgamma(1 + b)` near `b = 1/2`, about
4 ulp, is far below that of the rest of `bgrat`. Over 200 000 points of the whole domain,
results differ only where `bgrat` applies, by at most 1.1e-13 relative in float64 and
1.5e-5 in float32 (the error of float32 itself); the gradient is finite everywhere.

Cost (`results/d2_cost.txt`, the median of two runs), v0.24.0 → D1 → D2:

| | ONNX nodes | 1 row (ms) | 1024 rows (ms) |
|---|---|---|---|
| one `betainc` call (eager; 4096 rows) | 659 → 1599 → 1296 | 0.64 → 1.57 → 1.28 | 9.7 → 6.5 → 6.2 |
| `IndependentBeta`, ONNX | 3757 → 6102 → 5619 | 0.91 → 1.43 → 1.34 | 48.0 → 40.1 → 38.6 |
| `IndependentBeta`, eager quantiles | | 3.77 → 6.1 → 5.6 | 51.0 → 21.4 → 21.2 |
| `Dirichlet`, ONNX | 3751 → 6096 → 5613 | 1.00 → 1.51 → 1.41 | 117.4 → 81.2 → 81.8 |
| `Dirichlet`, eager quantiles | | 3.87 → 6.15 → 5.6 | 147.4 → 54.2 → 54.6 |

At one row the beta head now costs 1.47 times 0.24.0 served and 1.48 times for its
quantiles in eager mode, the Dirichlet head 1.41 and 1.45 times: within the rule again,
with a small margin. At 1024 rows both stay two to three times faster than 0.24.0.

## Limits

The rest of `bgrat` is recurrences, which cannot be summed along an axis: the
coefficients `d_n` (40 nodes in float32), the terms `J_n` and Legendre's continued
fraction of `Q(b, z)` (101 nodes, a pairwise product of 8 steps). One `betainc` call
still has about twice the nodes of 0.24.0; it is what the continued fraction and `bgrat`
cost, and they keep the tails relative (designs 0039 and 0040). `gammainc` sums the same
zeta series of `lgamma(1 + a)` by Horner's scheme (`_log_gammaincc_small_a`); it was
not part of this design.

## References

1. DiDonato, A. R. and Morris, A. H. (1992). Algorithm 708: Significant digit computation
   of the incomplete beta function ratios. *ACM Transactions on Mathematical Software*
   18(3), 360–373. doi:10.1145/131766.131776.
