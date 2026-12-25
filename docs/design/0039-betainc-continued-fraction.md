# 0039 — The incomplete beta function from TOMS 708's continued fraction

- **Status**: accepted 2026-12-26; implemented
- **Prototypes**: measured; `betainc.py` next to this file (accuracy, the sampling defect,
  the choices, cost), its output in `results/`
- **Date**: 2026-12-26
- **Follows**: design 0001 (Q7, Paulson's approximation above `ab/(a + b) = 1000`),
  design 0009 (D5, the series in blocks of 128; the region where DLMF's continued fraction
  failed), design 0023 (its open defect of `betainc`), design 0038 ("Limits", the defect
  of float32 sampling), and the rule of designs 0023 and 0024: accuracy never worse,
  latency at one row not worse than about 1.5 times
- **Amends**: `_math.betainc` and `_math.betainc_at` (and their argument `series_only`);
  `CATALOG.md`, the row of `betainc` in "Special functions"; `TECHNIQUES.md`

## Context

`_math.betainc` summed the positive series `2F1(a + b, 1; a + 1; x)` in 512 terms after
the symmetry `I_x(a, b) = 1 − I_{1−x}(b, a)` at `x > 1/2`, up to `h = ab/(a + b) = 1000`,
and took Paulson's approximation above. Two defects follow from the symmetry:

1. **A tail beyond `x = 1/2` is `1 − I`.** For a skewed beta, say `Beta(1173, 65)` with
   its mean at 0.947, the lower tail at `x = 0.9` is `1 − I_{0.1}(65, 1173)`, which keeps
   only an absolute accuracy, and below a level of about 1e-7 rounds to 0 in float32. The
   quantile solver (design 0038) then works on `log 0`: Halley's step is NaN and the
   bracket is halved from the end of the dtype's range. 10 in 2 million float32 samples
   of `Beta(1173, 65)` landed more than 3 standard deviations from their quantile
   (table A2). In float64, design 0023 found `betainc(10100, 101, 0.95332)` = 3.0e-7
   instead of 1.0e-100; since then it returned 0.
2. **The error near the switch.** At `h` near 1000 the series still needs terms after
   512, and Paulson's approximation is at its coarsest: 6e-6 in float64, 6e-5 in float32
   (`CATALOG.md` before this design).

TOMS 708 (DiDonato and Morris, 1992), which scipy's `betainc` and Boost's `ibeta`
descend from, evaluates `I_x(a, b)` for `a, b > 1` from the side of the mean where `x`
lies, so the smaller of `I` and `1 − I` is the one computed, by a continued fraction
(`bfrac`) whose coefficients use `λ = a − (a + b)x`, the distance from the mean. Design
0009 had rejected DLMF's continued fraction 8.17.22 for its convergence at
`max(a, b)` from 1e5 to 1e6; `bfrac`'s convergents are another form, and they converge
there (table A1).

## Decision

**D1 — Three methods, one prefactor.** `betainc_at(a, b)` prepares:

- for `min(a, b) ≥ 1` and `h` up to the switch: `bfrac`, with its coefficients in both
  orientations, `(a, b)` and `(b, a)`, since the side depends on `x`. At `x`, with `λ`
  formed from `x` below 1/2 and from `y` above, where each carries its digits, `λ > 0`
  gives `I_x(a, b)` directly and `λ < 0` gives `1 − I_y(b, a)` with `|λ|`;
- for `min(a, b) < 1`: the series, as before, with the symmetry at `x > 1/2`;
- above the switch: Paulson's approximation, as before (its centred log ratio from fix
  `1b2054e`).

The prefactor `x^a y^b / B(a, b)` is symmetric in `(a, x) ↔ (b, y)`, so one centred
evaluation serves the series and the fraction in either orientation. A caller whose
`min(a, b)` is below 1 by construction passes `series_only=True`, and only the series is
built: the Student's t cdf, `betainc(ν/2, ½, …)`, in `layers/heads/student_t.py` and
`student_t_learned_df.py`. Its results are those of the full function, bit for bit.

The fraction is evaluated as the product `M_N ⋯ M_1` of the 2×2 matrices
`M_n = [[β_n, α_n], [1, 0]]`, whose first column gives the numerators and denominators of
the convergents. The product is reduced pairwise in `log₂ N` levels of the same
elementwise operations, so a graph grows with `log N`, not with `N`; each level divides
the four entries of each product by the largest, a factor that cancels in the ratio and
is detached from the gradient. The coefficients `α_n = k_n x²`,
`β_n = n + l_n x + e_n (1 + λ + n(1 + y))` keep the parts `k_n, l_n, e_n` that depend on
`a, b` only, computed once per call of `betainc_at`, so a root finder evaluates per step
only the terms in `x`.

**D2 — Steps and switch per dtype.** Float32: 64 steps, the switch at 1000, as before.
Float64: 256 steps, the switch at 3e4. 32 steps leave 1.3e-4 in float32 and 128 leave
9.1e-6 in float64 below their switch; 64 and 256 reach the floor, 1.8e-6 and 1.4e-12,
which twice as many steps do not lower (table A3). In float64 Paulson's error falls with
`h`, from 5.2e-6 above 1000 to 1.7e-7 above 3e4; in float32 it is 3e-6 to 2e-5 at every
switch, the rounding of float32, so the switch stays where the fraction needs fewest steps.

**D3 — The series, shorter.** Where `min(a, b) < 1` the terms that matter end early: a
term still growing at `n` means `x(a + b) > n`, `x` far beyond a mean below `1/(a + b)`,
where the tail is below `e^{−n}`. 64 terms reach the float32 floor and 128 the float64 one
(table A3; 512 lost more to the cancellation in float32). `log_betainc_lower` and
`_betainc_float` keep the series of 512 terms: their callers use it at `x ≤ 1/2`, where it
keeps the relative accuracy of a tail far below the smallest float.

**Not adopted: the fraction where a shape is below 1.** It would remove the remaining
`1 − I` (Limits), but with `min(a, b) < 1 ≤ max(a, b)` its error falls only as `1/N`:
2.5e-3 after 64 steps and 1.6e-4 after 1024 in float32 (table A3). TOMS 708 uses other
expansions there (`bgrat`, `bpser`, `apser`).

## Appendix A — Measurements (`betainc.py`)

Apple M2, torch 2.15.0, scipy as the reference, from the side of `x` where the input
carries its digits; float32 inputs rounded once.

**A1. Absolute error, maximum** (`results/accuracy.txt`). The grids of
`tests/test_accuracy_claims.py` and the region of 0009 where DLMF's fraction failed; by
the branch of the new code, before → after.

| grid | all | series | fraction | Paulson |
|---|---|---|---|---|
| float32, 9 sd around the mean | 4.6e-5 → 1.2e-5 | 5.8e-6 → 5.8e-6 | 4.6e-5 → 1.9e-6 | 1.2e-5 → 1.2e-5 |
| float32, any `x` | 9.2e-5 → 1.1e-5 | 9.2e-5 → 1.1e-5 | 9.2e-5 → 2.1e-6 | 3.7e-6 → 3.7e-6 |
| float32, `max(a, b)` in [1e5, 1e6) | 3.6e-5 → 5.5e-6 | | 3.6e-5 → 1.6e-6 | 5.5e-6 → 5.5e-6 |
| float64, 9 sd around the mean | 5.7e-6 → 1.6e-7 | 8.0e-13 → 8.0e-13 | 5.7e-6 → 1.6e-12 | 1.6e-7 → 1.6e-7 |
| float64, `max(a, b)` in [1e5, 1e6) | 5.1e-6 → 6.7e-13 | | 5.1e-6 → 6.7e-13 | |

No NaN. `betainc(10100, 101, 0.95332)` in float64: 0 before, 1.001e-100 after, as scipy.
The gradients in `a` and `b` agree with central differences to the order of the step
squared (3e-8 relative at a step of 1e-6, float64); the gradient in `x` is the density.

**A2. The sampling defect** (`results/sampling.txt`): float32 draws, 2 million per
shape, more than 3 standard deviations from scipy's quantile of the same uniform.

| shape | before | after |
|---|---|---|
| Beta(1173, 65) | 10 | 0 |
| Beta(100, 5) | 5 | 0 |
| Beta(30, 2) | 3 | 0 |
| Beta(1000, 0.5) | 3 | 3 |
| Beta(1e4, 0.9) | 4 | 4 |
| Beta(50, 0.2) | 1 | 1 |
| Beta(2, 2) | 0 | 0 |

The draws that remain have a shape below 1 (Limits).

**A3. Choices** (`results/choices.txt`).

| | | |
|---|---|---|
| float32 fraction, `h ≤ 1000` | 32 / 64 / 128 steps | 1.3e-4 / 1.8e-6 / 1.8e-6 |
| float64 fraction, `h ≤ 3e4` | 128 / 256 / 512 steps | 9.1e-6 / 1.4e-12 / 1.4e-12 |
| float32 Paulson just above `h` | 1e3 / 3e3 / 1e4 / 3e4 | 5.8e-6 / 3.3e-6 / 6.8e-6 / 1.6e-5 |
| float64 Paulson just above `h` | 1e3 / 3e3 / 1e4 / 3e4 | 5.2e-6 / 1.7e-6 / 5.1e-7 / 1.7e-7 |
| float32 series, `min(a, b) < 1`, any `x` | 32 / 64 / 128 / 256 terms | 1.1e-5 / 5.7e-6 / 1.1e-5 / 3.1e-5 |
| float64 series, `min(a, b) < 1`, any `x` | 32 / 64 / 128 / 256 terms | 1.4e-5 / 1.6e-9 / 6.0e-13 / 6.0e-13 |
| fraction where `min(a, b) < 1 ≤ max(a, b)`, float32 | 64 / 256 / 1024 steps | 2.5e-3 / 6.3e-4 / 1.6e-4 |
| the same, float64 | 64 / 256 / 1024 steps | 2.5e-3 / 6.2e-4 / 6.6e-5 |

## Appendix B — Cost

Apple M2, torch 2.15.0. One call of `betainc` in float32, shapes log-uniform in
`[e⁻², e⁷]`, one thread, median (`results/cost.txt`):

| | before | after | `series_only` |
|---|---|---|---|
| ONNX nodes | 689 | 906 | 547 |
| N = 1, eager / onnxruntime (ms) | 0.65 / 0.15 | 0.84 / 0.21 | 0.52 / 0.12 |
| N = 4096, eager / onnxruntime (ms) | 9.8 / 9.2 | 5.2 / 9.5 | 2.1 / 1.4 |

At one row a call costs about 1.3 times as much; at 4096 rows eager halves, since 64
steps replace 512 terms. The heads, from `benchmarks/evaluate_heads.py` (served summaries
and default quantiles of 1024 rows, 4 threads), before → after:

| head | ONNX nodes | ONNX (ms) | eager (ms) | `.pt2` (ms) |
|---|---|---|---|---|
| `IndependentBeta` | 3448 → 4322 | 38.1 → 34.5 | 14.7 → 13.6 | 22.7 → 16.6 |
| `Dirichlet` | 3442 → 4316 | 64.5 → 67.0 | 34.3 → 29.8 | 36.7 → 32.6 |
| `IndependentZeroOneInflatedBeta` | 3649 → 4523 | 31.6 → 35.5 | 15.1 → 14.0 | 23.2 → 17.1 |
| `IndependentBinomial` | 2469 → 2918 | 16.2 → 19.0 | 7.5 → 8.2 | 9.1 → 10.2 |
| `IndependentNegativeBinomial` | 4413 → 4861 | 34.9 → 47.9 | 15.6 → 16.3 | 18.5 → 19.6 |
| `IndependentZeroInflatedNegativeBinomial` | 4624 → 5072 | 35.7 → 39.3 | 15.8 → 16.6 | 18.8 → 19.9 |

The Student's t heads call `betainc(ν/2, ½)` with `series_only=True` (D1): their graphs
keep their size, and a call costs 1.6 to 4.3 times less than with the fraction built
for nothing (float32 and float64, N = 1 and 4096, eager). The rows of
`StudentTCopulaLowRank` and `MultivariateStudentTLowRank` changed in the rerun for other
reasons: the copula's had been measured before `b893f57` grew the gamma quantile of its
marginal (2416 nodes with the code before this design too), and the convergence of the
second is 875 steps with the code before this design too, not the recorded 400.

## Limits

Where `min(a, b) < 1` the series remains, and with it `1 − I` for a tail beyond
`x = 1/2`: float32 samples of `Beta(1000, 0.5)`, `Beta(1e4, 0.9)` and `Beta(50, 0.2)` at
levels from 2e-7 to 1.3e-6 still land off, 1 to 4 in 2 million (table A2), as before. An
expansion for a large and a small shape, such as TOMS 708's `bgrat`, would fix them; it
is not written. Paulson's approximation above the switch keeps an absolute accuracy only,
as before.

## References

1. DiDonato, A. R. and Morris, A. H. (1992). Algorithm 708: Significant digit computation
   of the incomplete beta function ratios. *ACM Transactions on Mathematical Software*
   18(3), 360–373. doi:10.1145/131766.131776.
2. Paulson, E. (1942). An approximate normalization of the analysis of variance
   distribution. *Annals of Mathematical Statistics* 13(2), 233–235.
