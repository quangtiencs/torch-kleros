# 0023 — Smaller graphs for the heads that serve slowly

- **Status**: implemented
- **Prototypes**: measured (code and results in `0023/`)
- **Date**: proposed, accepted and implemented 2026-12-13
- **Source**: Hill's algorithm for the von Mises cdf (Hill [1]); the Chebyshev form of
  the Student's t cdf of design 0021 (D3). No code is taken from another library
- **Follows**: designs 0009 (root finders) and 0021 (special functions), with the same
  rule: accuracy never worse, eager faster, latency at one row not worse than about 1.5
  times
- **Amends**: `SPEC.md` §9.10 (the von Mises quantiles); `CATALOG.md`, the von Mises,
  skew Student's t and beta-binomial rows and "Special functions"

On 2026-12-13 the user asked to keep making the heads with large exported graphs faster
while keeping their accuracy high. Prototypes were measured first; decisions, all
accepted the same day:

- Q1 (a): D1, D2 and D3, one commit each.
- Q2 (a): `IndependentVonMises` loses `bisection_steps` (breaking), as design 0009 did
  for five heads.
- Q3 (a): the float32 von Mises quantiles keep a largest level error of about 2e-7
  against 1.5e-7 for 30 bisection steps; both are the rounding of the float32 cdf, and
  every percentile up to 99.9 improves (D1).
- Q4 (a): the beta-binomial head keeps NaN beyond its table and warns in the losses and
  on export, as the binomial head does (`SPEC.md` §8.7).
- Q5 (a): the next round is Temme's expansion of `betainc`. Prototyped the same day and
  then declined by the user: it reached 1e-13 relative where Paulson's approximation gives
  1e-3 to 1e-2 in the tails (`h = ab/(a+b) > 1000`), but an unrolled graph computes both
  branches of every `betainc` call, so graphs grow (by an estimated 30 to 50 % for the
  negative binomial) and serving slows, while the series could not be shortened in
  exchange (its swap at `x = 1/2` needs its 512 terms). Not to be proposed again.

## Where the graphs are large

`ops.py` exports each head as `benchmarks/evaluate_heads.py` does (1024 rows, served
summaries and default quantiles) and profiles onnxruntime by op type.

| Head | ONNX nodes | onnxruntime | what makes the graph |
|---|---|---|---|
| IndependentZeroInflatedNegativeBinomial | 17 783 | 148 ms | 30 integer-bisection steps x one `betainc` (566 nodes each) |
| IndependentNegativeBinomial | 17 751 | 168 ms | same |
| IndependentPoisson, ZIP | 10 500 | 70 ms | 30 steps x one `gammainc` (310 nodes) |
| IndependentVonMises | 9 868 | 30 ms | 30 bisection steps x 52 sines, unrolled (Mul/Div/Sin = 90 % of the time) |
| IndependentSkewStudentT | 5 594 | 36 ms | 8 Newton steps x the 512-term `betainc` series (CumSum 30 % of the time) |
| IndependentBeta, ZOIB, Dirichlet | 3 360 | 28-68 ms | 7 Halley steps x `betainc` |
| IndependentTruncatedNormal | 3 364 | 9 ms | three quantile paths (narrow quadrature, `ndtri_log`, far-tail Mills) |
| IndependentBetaBinomial | 1 257 | 59 ms | small graph, but a table of `max_total_count + 1 = 1001` masses per row |

The count heads already have `max_stddev=` (0021, D6: 3 to 3.5 times smaller graphs); the
evaluation runs them without it. This design takes the three heads where a structural
change removes most of the work without losing digits.

## D1. Von Mises: Newton on the vectorised series, closed form above the switch

Today: `_math.bisect`, 30 steps, each step evaluates Hill's series as 52 unrolled
`sin(n d)` terms, so the graph holds 1 560 sines per level.

Proposed:

- **Above the switch** (`k >= 50`) the cdf is `Phi(b sin(d/2))` exactly, so the quantile
  is closed form: `d = 2 asin(clamp(z / b, -1, 1))` with `z` the normal quantile of the
  level (Python `statistics.NormalDist` for served levels, as 0009 does; `_math.ndtri`
  for noise).
- **Below**: the coefficients `c_n = (r_1 ... r_n) / n` depend only on `k`, so they are
  computed once into a `[..., 52]` tensor; one cdf evaluation is
  `0.5 + d/2pi + sum(c * sin(d n)) / pi`, a handful of nodes. Safeguarded Newton with the
  closed-form density `exp(-2k sin^2(d/2)) / (2pi i0e(k))` (always positive; the
  derivative of the series is not, in its rounding noise), 6 evaluations.
- **Start**: the normal approximation with the exact `i0e(k)`; for a level below 1/2 also
  the convex bound `-pi + q / f(-pi)` (F is convex on `[-pi, 0]`, so this lies at or
  beyond the root, where Newton converges monotonically), the smaller of the two; mirrored
  above 1/2.
- **Result**: the evaluated point with the smallest residual, not the last unevaluated
  step. Needed in the far tails: below a level of about 1e-14 (float64) or 1e-7 (float32)
  the series is rounding noise, and a plain Newton step there jumped back to the middle
  of the bracket (measured errors up to 1e-2 before this rule).
- `cdf` uses the same vectorised series.

Accuracy, `max |F(Q(q)) - q|` against the float64 series, 703 concentrations from 1e-8
to 1e7, 310 levels including `tiny`, 1e-30, 1e-12 and `1 - eps/2` (`vonmises.py`):

| | k < 50 | k >= 50 |
|---|---|---|
| float64, bisection 30 (today) | 8.1e-9 | 3.6e-6 |
| float64, proposed | **5.0e-16** | **1.1e-16** |
| float32, bisection 30 (today) | 1.49e-7 | 3.7e-6 |
| float32, proposed | 1.94e-7 | **1.9e-7** |

float32 below the switch, by percentile (the float64 root rounded to float32 gives
3.2e-9 / 1.8e-8 / 1.9e-8 / 1.9e-8: both methods sit on the float32 cdf's own rounding,
and the float32 series differs from the float64 one by up to 1.15e-7 at the same angle):

| | median | p99 | p99.9 | max |
|---|---|---|---|---|
| bisection 30 | 2.1e-8 | 7.1e-8 | 9.2e-8 | 1.49e-7 |
| proposed | **5.8e-9** | **4.5e-8** | **7.4e-8** | 1.94e-7 |

These are the library's numbers (`results/vonmises.json`). Mirroring the levels above
1/2 and folding `1/2 - q` into the sum of the series moved the percentiles below those of
the prototype; the largest error stays the float32 series' own (Q3).

Cost (`cost.py`, back to back, 4 threads):

| | ONNX nodes | onnxruntime 1024 | onnxruntime B=1 | eager | export |
|---|---|---|---|---|---|
| today | 9 868 | 30.9 ms | 1.79 ms | 7.8 ms | 38 s |
| proposed | **754** | **2.4 ms** | **0.13 ms** | **1.7 ms** | **2.8 s** |

`bisection_steps` no longer means anything (Q2).

## D2. Student's t tails from the Chebyshev form

`student_t.standard_log_tail(t, df)` and `standard_from_log_tail(log_tail, df)` evaluate
the 512-term `betainc` series; the inverse runs 8 Newton steps of it. `df` is a Python
float in every caller, so the Chebyshev form of 0021 (D3) applies:
`log P(T > t) = (df/2) log w + log h(s)`, with `h` positive and analytic on the closed
interval, so its absolute Chebyshev tolerance is a relative one for the tail. Two
details the prototype needed: `log w` and `t / sqrt(df + t^2)` are formed from
`r = sqrt(df)/t` beyond `t = sqrt(df)` (`t^2` overflows float32 at 1.8e19), and so is the
density in the Newton slope. Where `student_t_cdf_chebyshev` returns `None` (float64
above about `df = 200`), today's code stays.

Callers: `IndependentSkewStudentT` (quantiles, `transform_noise`, cdf),
`StudentTCopulaLowRank` (`log_prob` in training, scores), `IndependentStudentT`
(`_standard_log_cdf_pair`, `_standard_from_log_pair`).

Accuracy of the inverse, max relative error of `t` against SciPy over log tails from
`log(tiny)` to `log(1/2)` (`student_t_tail.py`):

| df | float64 today | float64 proposed | float32 today | float32 proposed |
|---|---|---|---|---|
| 2 | 3.0e-14 | 2.9e-14 | 5.1e-6 | 5.1e-6 |
| 4 | 4.4e-14 | 1.6e-14 | 2.8e-6 | 2.7e-6 |
| 10 | 1.1e-8 | **5.9e-12** | 1.6e-5 | **1.5e-6** |
| 30 | 7.2e-10 | **1.1e-14** | 1.5e-5 | **2.2e-6** |
| 100 | 4.3e-11 | **1.9e-14** | 1.6e-5 | **6.2e-6** |

4 Newton steps reach these numbers; 6 and 8 change nothing. For `df <= 1.5` and
`t < 1e15` both are at rounding; beyond, SciPy's own `isf` is wrong, so the table stops
at `df = 2`.

An accuracy bug of today's code, found on the way: for `df < 10`, `standard_log_tail`
is floored at `log(tiny)`, so its inverse returns about `2e307` for every log tail below
`-708` (float64) or `-87` (float32). Against mpmath, `df = 5`:

| log tail | exact `t` | today | proposed |
|---|---|---|---|
| -700 | 9.92e60 | 9.92e60 | 9.92e60 |
| -800 | 4.81e69 | **2.1e307** | 4.81e69 |
| -2000 | 8.19e173 | **2.3e307** | 8.19e173 |

The copula reaches such tails: `_t_scores_from_normal` takes `log_ndtr(-|z|)` of normal
scores. In the evaluation setting with 10 % of targets scaled by 1e3, the copula's
`log_prob` changes by up to 7.7 (relative) in float64 on 74 of 2048 rows, all of them
outliers; the other rows agree to 1.2e-13. Gradients stay finite.

Cost:

| | ONNX nodes | onnxruntime 1024 | B=1 | eager | export |
|---|---|---|---|---|---|
| SkewStudentT today | 5 594 | 36 ms | 0.97 ms | 15.8 ms | 17 s |
| SkewStudentT proposed | **1 038** | **2.7 ms** | **0.18 ms** | **1.2 ms** | **3.1 s** |
| StudentTCopulaLowRank, one training step (256 rows) | | | | 19.0 → **6.2 ms** | |

The copula's exported graph does not change (2 009 nodes): its served outputs do not
pass through these functions.

## D3. Beta-binomial: the table as long as the constructor's `total_count`

The cdf and quantiles sum a table of `max_total_count + 1` masses (default 1000) for every
row, even with `total_count=20` given to the constructor. As 0021 (D2) did for the
binomial's bisection steps: `max_total_count=None`, the new default, takes the largest
`total_count` given to the constructor, or 1000 when there is none. Same results (the
masses beyond `n` are already zero); per-row `total_count` above it already returns NaN.

| `total_count=20` | ONNX nodes | onnxruntime 1024 | eager |
|---|---|---|---|
| table of 1001 (today) | 1 257 | 59 ms | 52 ms |
| table of 21 | 1 257 | **4.8 ms** | **3.6 ms** |

## Implementation

Commits 39d518a (D1), f62d3a2 (D2) and 3b9b500 (D3). `cost.py`, on the commit before D1
(`baseline`) and after D3 (`after`), back to back, 4 threads (`results/cost_*.json`):

| Head | ONNX nodes | onnxruntime 1024 | B=1 | eager | AOTI compile | AOTI | export |
|---|---|---|---|---|---|---|---|
| IndependentVonMises | 9 868 → **737** | 28.6 → **2.4 ms** | 1.41 → **0.12 ms** | 7.9 → **1.5 ms** | 67 → **12 s** | 5.7 → **2.0 ms** | 37 → **2.8 s** |
| IndependentSkewStudentT | 5 594 → **1 042** | 37.4 → **2.6 ms** | 1.05 → **0.19 ms** | 16.1 → **1.5 ms** | 32 → **8.5 s** | 12.6 → **1.5 ms** | 17 → **2.7 s** |
| IndependentBetaBinomial (`total_count=20`) | 1 257 | 47.2 → **5.4 ms** | 0.29 → 0.20 ms | 50.9 → **3.1 ms** | 6.7 → 6.6 s | 13.7 → **1.6 ms** | 2.7 → 2.6 s |
| StudentTCopulaLowRank | 2 009 | 27.4 → 28.3 ms | 0.43 → 0.49 ms | 15.5 → 13.4 ms | 13 s | 8.8 ms | 5.5 → 4.8 s |

A training step (`log_prob` and its gradient, 256 rows) of `StudentTCopulaLowRank` falls
from 16.1 to **6.5 ms**; those of the other three heads do not use the changed code and
stay equal (0.06 to 0.1 ms, measured again over 7 x 200 steps, since one step is within
the noise of `cost.py`). The copula's served graph does not use the tail, so its served
costs are unchanged within the factor of 1.5 between runs.

## Not in this round

- **Count heads** (the largest graphs): one `betainc` is 566 nodes and 2.4 ms per 2048
  elements; the steps are already cut by `max_stddev`. A `betainc` with `a` and `x` fixed
  across the bisection would hoist one Stirling remainder and the `x` logs, an estimated
  10 to 15 % of a step; not measured.
- **Temme's expansion of `betainc`** (deferred by 0021): accuracy above `ab/(a+b) = 1000`,
  where Paulson's approximation is 1.1e-6 absolute and wrong in relative terms in the
  tails. Declined after a prototype (Q5).
- **A defect of `betainc` found by that prototype**, still open: after the swap at
  `x > 1/2` the series can stop before it has summed past its peak without the truncation
  guard noticing, so `betainc(10100, 101, 0.95332)` is 3.0e-7 instead of 1.0e-100 (within
  the documented absolute error of 2e-6). The lower tail also loses its relative accuracy
  there when `a >> b`.
- **`IndependentTruncatedNormal`** (3 364 nodes, 9 ms): three quantile paths, each needed
  in its own region; not studied.

## Checked during implementation

- AOTInductor compile time of the changed heads (0009's lesson): 5.6 times shorter for
  the von Mises head, 3.8 times for the skew Student's t, unchanged for the others.
- `tests/layers/heads/test_crps.py`, `tests/test_losses.py` and the contract tests,
  filtered to the changed heads, with their export round-trips.
- Gradients of `standard_log_tail` on a grid of `t` from 0 to the largest float, both
  dtypes, wherever the Chebyshev form exists (`test_log_tail_gradient_is_finite`). The
  first version took `sqrt(df) / t`, whose gradient is `0 * inf` in float32 beyond
  `t = 1e37`; `log r = log sqrt(df) - log t` fixed it.
- `benchmarks/evaluate_heads.py --only` for the changed heads and for
  `IndependentStudentT` and `IndependentMixtureStudentT`, which share the Chebyshev helper:
  every verdict is unchanged (stable, or stable to raw x10 for the skew Student's t and the
  copula; convergence fast, moderate for the mixture). The convergence steps in the table
  moved for some heads (von Mises 75 to 125, skew Student's t 250 to 350, Student's t 425
  to 475), but the commit before D1 gives the same numbers as after D3: the previous
  entries were stale, not changed by this design.

## References

1. Hill, G. W. (1977). Algorithm 518: Incomplete Bessel function I0. The von Mises
   distribution. *ACM Transactions on Mathematical Software* 3(3), 279–284.
