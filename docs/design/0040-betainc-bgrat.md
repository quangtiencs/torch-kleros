# 0040 — The incomplete beta function for a large and a small shape: TOMS 708's `bgrat`

- **Status**: accepted 2026-12-26; implemented
- **Prototypes**: measured; `bgrat.py` next to this file (the incomplete gamma function it
  needs, its terms, the tails, the sampling defect, cost), its output in `results/`
- **Date**: 2026-12-26
- **Follows**: design 0039 (its Limits: the series where a shape is below 1), design 0038
  (D1, the same gamma limit as a start of the quantile), and the rule of designs 0023 and
  0024: accuracy never worse, latency at one row not worse than about 1.5 times
- **Amends**: `_math.betainc` and `_math.betainc_at`; `CATALOG.md`, the row of `betainc`
  in "Special functions"; `TECHNIQUES.md`

## Context

After design 0039, `betainc` keeps the series where `min(a, b) < 1`, with the symmetry
`I_x(a, b) = 1 − I_{1−x}(b, a)` at `x > 1/2`. For `b < 1 ≤ a` the lower tail of a large
`a` lies beyond 1/2, so it is `1 − I`, which rounds to 0 in float32 below a level of
about 1e-7: the beta quantile then bisects `log 0`. 1 to 11 in 2 million float32 samples
of `Beta(1000, 0.5)`, `Beta(1e4, 0.9)`, `Beta(50, 0.2)` and `Beta(10, 0.001)` fell more
than 3 standard deviations from their quantile (table A4). 0039 showed that the
continued fraction does not converge there.

TOMS 708 takes this case to `bgrat` (DiDonato and Morris, 1992): with
`ν = a + (b − 1)/2` and `z = −ν log x`, as `a` grows `ν(−log X)` tends to `Gamma(b)` (the
limit of design 0038, D1), and

`I_x(a, b) = M (Q(b, z) + r Σ_{n ≥ 1} d_n J_n)`,
`M = Γ(a + b) / (Γ(a) ν^b)`, `r = z^b e^{−z} / Γ(b)`,

with `J_n` by a recurrence in `(log x)²/4` and `1/(4ν²)` and `d_n` by one in `b`. The
result keeps the relative accuracy of `Q(b, z)`, the upper tail of the gamma
distribution, which this library has (`log_gammainc_pair`).

## Decision

**D1 — `bgrat` for `b < 1 ≤ a` beyond 1/2.** `betainc_at` prepares, for `b < 1` and `a`
from `BETAINC_BGRAT_MIN` (3 in float32, 8 in float64), `log M`, `lgamma(b)`,
`lgamma(1 + b)` and the coefficients `d_n`, all independent of `x`; at `y = 1 − x < 1/2`
the result is `exp` of the log of the expansion, which replaces the series there. Only
that orientation: where `b` is the large shape, the series computes `I_x` below 1/2
directly, and beyond, `I` is near 1 (`bgrat` would then give `1 − w`, which loses the tail
below 1/2 that the series has: 5e-4 relative in float64 in a first version). TOMS 708
shifts `a` up to 15 by `bup` first; with `a ≥ 3`, 4 terms reach the float32 floor and with
`a ≥ 8`, 8 terms the float64 one (table A2), so no shift is needed. Below `a = 3` the
expansion fails (an error of order 1), and the series stays.

**D2 — `Q(b, z)` for `b < 1`, cheaper than `log_gammainc_pair`.** That function covers
`a` up to 300 and beyond (Temme's expansion), and with it one `betainc` grew from 906 to
2756 ONNX nodes, a served beta head 2.1 times slower at one row. `bgrat` needs `b < 1`
only: below `z = 2`, `Q = −expm1(e) − e^e b T`, `e = b log z − lgamma(1 + b)`,
`T = Σ (−z)^n / (n! (b + n))` (12 terms in float32, 20 in float64), both terms of order
`b` where `Q` is, as in `_log_gammaincc_small_a`; from `z = 2`, Legendre's continued
fraction (8 steps in float32, 64 in float64), its convergents by the pairwise product of
2×2 matrices of design 0039, factored out as `_continuant_product`, so that its graph
grows with the log of its steps. `lgamma(1 + b)` comes from its zeta series up to
`b = 1/2` (relative near 0), from Lanczos above, computed once per call. `log M` takes
seven terms of the Stirling series (`_stirling_series`) instead of `stirling_rem`, whose
float32 shifts cost about 190 nodes each: for `a ≥ 3` the series is within 8e-10.

## Appendix A — Measurements (`bgrat.py`)

Apple M2, torch 2.15.0; scipy, or mpmath at 30 digits, as the reference.

**A1. `log Q(b, z)`, `b < 1`** (`results/accuracy.txt`), relative to `max(1, |log Q|)`:
float64 1.6e-14 below `z = 2` and 4.2e-16 above; float32 2.0e-6 and 3.8e-7 (2.5e-7 with
16 steps of the fraction instead of 8).

**A2. `bgrat` by its terms**, relative error of `I_x(a, b)`, `b` from 1e-4 to 1, `y` from
1e-12 to 1/2:

| `a` | dtype | 3 | 4 | 6 | 8 | 12 terms |
|---|---|---|---|---|---|---|
| [1, 3) | both | 0.21 | 1.0 | 88 | 2.9e4 | 5.7e10 |
| [3, 8) | float64 | 2.7e-5 | 7.2e-6 | 1.6e-6 | 1.1e-6 | 8.1e-6 |
| [3, 8) | float32 | 3.2e-5 | 1.4e-5 | 1.4e-5 | 1.4e-5 | 1.4e-5 |
| [8, 15) | float64 | 3.4e-7 | 1.2e-8 | 4.3e-11 | 4.7e-13 | 5.8e-14 |
| [8, 15) | float32 | 1.1e-5 | 1.1e-5 | 1.1e-5 | 1.1e-5 | 1.1e-5 |
| [15, 1e6) | float64 | 9.3e-8 | 1.6e-9 | 6.5e-13 | 4.4e-13 | 4.4e-13 |
| [15, 1e6) | float32 | 1.4e-5 | 1.4e-5 | 1.4e-5 | 1.4e-5 | 1.4e-5 |

In float64 on `[3, 8)` the expansion stops at 1e-6, worse than the series, whose `1 − I`
loses about 1e-16 absolutely on tails that are not tiny there: hence 8 in float64.

**A3. Results below 1/2 where a shape is below 1**, shapes from 1e-4 to 1e7 (float32:
below 1e5), `x` logit-uniform in [−40, 40]; before → after:

| | absolute error | relative error | relative, `max(a, b) ≥ 3` |
|---|---|---|---|
| float64 | 7.7e-13 → 7.7e-13 | 1.6e19 → 1.5e-9 | 1.6e19 → 1.5e-9 |
| float32 | 8.4e-6 → 7.6e-6 | 9.4e13 → 3.0e-2 | 9.4e13 → 1.4e-5 |

The bounds of `CATALOG.md` (absolute) do not move: 1.3e-5 and 1.2e-5 in float32, 2e-7
and 2e-12 in float64.

**A4. The sampling defect** (`results/sampling.txt`): float32 draws, 2 million per shape,
more than 3 standard deviations from scipy's quantile of the same uniform.

| shape | before | after |
|---|---|---|
| Beta(1000, 0.5) | 3 | 0 |
| Beta(1e4, 0.9) | 4 | 0 |
| Beta(50, 0.2) | 1 | 0 |
| Beta(10, 0.001) | 11 | 0 |
| Beta(5, 0.01) | 0 | 0 |
| Beta(1173, 65) | 0 | 0 |

The gradients of `I` in `a`, `b` and `x` are finite on 20 000 points of each orientation
and dtype, shapes from 1e-5 to 1e7; those of `log I` in `a` and `b` agree with central
differences within 1e-7 relative (step 1e-6, float64).

## Appendix B — Cost (`results/cost.txt`)

Float32, one thread, median of two runs in fresh processes; before → after.

| | before (0039) | after |
|---|---|---|
| one `betainc`: ONNX nodes | 906 | 1599 |
| one `betainc`, N = 1 / 1024, eager (ms) | 0.85 / 1.96 | 1.57 / 2.85 |
| `beta_quantile`, N = 1 / 1024, eager (ms) | 4.05 / 8.84 | 5.98 / 11.31 |
| served `IndependentBeta`: ONNX nodes | 4319 | 6102 |
| served, onnxruntime, N = 1 / 1024 (ms) | 1.13 / 35.5 | 1.49 / 40.4 |

At one row the served head costs 1.32 times as much and one quantile in eager mode 1.48
times: inside the rule, with no margin. The first version, with `log_gammainc_pair`
and `stirling_rem`, cost 2756 nodes per `betainc` and 2.0 to 2.1 times at one row. The
Student's t heads call the series alone (`series_only`, design 0039) and do not pay.

The heads that call the full `betainc`, from `benchmarks/evaluate_heads.py` (served
summaries and default quantiles of 1024 rows, 4 threads), before → after:

| head | ONNX nodes | ONNX (ms) | eager (ms) | `.pt2` (ms) |
|---|---|---|---|---|
| `IndependentBeta` | 4322 → 6105 | 34.5 → 40.3 | 13.6 → 16.4 | 16.6 → 20.6 |
| `Dirichlet` | 4316 → 6099 | 67.0 → 83.3 | 29.8 → 43.3 | 32.6 → 41.9 |
| `IndependentZeroOneInflatedBeta` | 4523 → 6306 | 35.5 → 41.3 | 14.0 → 16.8 | 17.1 → 21.1 |
| `IndependentBinomial` | 2918 → 4301 | 19.0 → 27.9 | 8.2 → 11.8 | 10.2 → 13.0 |
| `IndependentNegativeBinomial` | 4861 → 6240 | 47.9 → 43.0 | 16.3 → 22.3 | 19.6 → 22.4 |
| `IndependentZeroInflatedNegativeBinomial` | 5072 → 6451 | 39.3 → 43.8 | 16.6 → 23.2 | 19.9 → 22.8 |

Times at this size move by tens of percent between runs (the negative binomial head's
ONNX time fell; the AOTInductor time of the zero-one-inflated beta head and the `.pt2`
time of the beta-binomial head, whose graph did not change, rose two- to threefold).
The binomial head always has both shapes of at least 1, so it pays for the series and
`bgrat` without using them: a flag like `series_only` that keeps the continued fraction
alone would remove that, and is not part of this design.

## Limits

In float32 with `b < 1` and `a < 3`, a lower tail beyond 1/2 is still `1 − I`: there
`bgrat` does not converge, and TOMS 708 would first shift `a` by `bup`, 20 terms of a
recurrence. Tails there are large unless `b` is tiny (relative error 3e-2 at worst on the
grid of A3, absolute 8e-6). Paulson's approximation above the switch keeps an absolute
accuracy only, as before.

**Addendum (2026-12-26, review after design 0042).** The same holds in float64 below
`a = 8`, which this section left out: for `b < 1 ≤ a < 8` beyond 1/2 the result is
`1 − I`, accurate to 2.1e-14 absolute, so a lower tail below that is lost (`b` below
about 1e-12; at `a = 3`, `b = 1e-20`, `x = 0.75` it gives 4.1e-15 for 3.6e-21). Outside
that region, a result below 1/2 where a shape is below 1 is relative to 2.0e-13 in
float64 and 1.3e-5 in float32 for shapes down to 1e-30 (against mpmath, 3000 points;
`test_betainc_relative_where_a_shape_is_below_one`), better than the 1.5e-9 of A3,
whose grid stopped at `b = 1e-4`.

## References

1. DiDonato, A. R. and Morris, A. H. (1992). Algorithm 708: Significant digit computation
   of the incomplete beta function ratios. *ACM Transactions on Mathematical Software*
   18(3), 360–373. doi:10.1145/131766.131776.
