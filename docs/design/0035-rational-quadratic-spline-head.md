# 0035 — Rational-quadratic spline head: a smooth quantile function

- **Status**: accepted, implemented
- **Date**: 2026-12-23
- **Source**: the monotone rational-quadratic spline of Gregory and Delbourgo [1], the
  transform of the neural spline flows of Durkan, Bekasov, Murray and Papamakarios [2].
  The closed forms of its integrals are derived here. No code is taken from another library
- **Amends**: nothing; it reuses the levels and tails of design 0010

`IndependentSplineQuantile` (design 0010) assumes no family but has a step density:
maximum likelihood does not train it, and `log_prob` is fit for comparing models, not for
reading a density. The user asked (2026-12-23) for density estimation beyond the fixed
families, and chose a one-dimensional spline flow among the candidates.

## Decisions

- **D1 — A spline of the quantile function, from a uniform base.** The head keeps the
  knots, levels and exponential tails of `IndependentSplineQuantile` and replaces each
  straight piece by a monotone rational-quadratic piece. The usual neural spline flow
  maps a normal base through the spline instead. That base was prototyped first and
  rejected: its mean, standard deviation and entropy have no closed form, and
  Gauss–Legendre quadrature of `Q(Φ(z))φ(z)` with a fixed number of nodes erred by 1e-2 to
  1e-1 in standardised units once the knot derivatives moved away from the slopes of the
  pieces. From a uniform base, every integral over a piece is closed form (D4).
- **D2 — Distribution parameters.** `loc`, `gaps`, `left_scale`, `right_scale` as in 0010,
  then `derivative_ratios` of shape `(*event_shape, K − 2)`, `positive_exp`, no role. The
  inner derivatives are `d_i = ρ_i·√(s_{i−1}·s_i)`, a ratio to the geometric mean of the
  slopes of the two pieces, so that the ratio is scale-free and needs no standardisation;
  the outer ones are `d_1 = s_l/a_1` and `d_K = s_r/(1 − a_K)`, the slopes of the tails,
  so the density is continuous at the outer knots. `2K` raw values per element. At zero
  raw output every ratio is `1 + min_positive` and the slopes are equal: the head equals
  `IndependentSplineQuantile` to within `min_positive` (tested).
- **D3 — Clamp of `log δ` to `[−40, 40]`.** With `δ₀ = d_i/s_i` and `δ₁ = d_{i+1}/s_i`,
  raw values of scale 10 give ratios of `e^{±60}` and more. The integrals of D4 are
  accurate up to `δ ≈ e^{40}` in float64; beyond it the piece is already a step to float
  precision, so the clamp changes no value that float32 or float64 can show.
- **D4 — Closed forms of every integral of a piece.** With `R(ξ)` the normalised piece,
  `A = (2 + δ₀ + δ₁)/4`, `r = 1 − 1/A` (so `1 − r = 1/A` exactly) and `Δ = (δ₀ − δ₁)/2`,
  `R − ½ = (u/2 + Δ(1 − u²)/4)/(A(1 − r u²))` with `u = 2ξ − 1`. Five integrals over
  `u ∈ [−1, 1]`, `P`, `M₁₁`, `M₁₂`, `T` and `L` (the mean log of the denominator), are each
  computed by one of three branches: a power series in `r` for `0 ≤ r ≤ ½` (26 terms in
  float32, 56 in float64), a series in `q = 1 − A` with positive terms for `r < 0`, and
  the closed form in `atanh(√r)/√r` for `r > ½`. Then
  `E R = ½ + ΔP/(4A)`, `∫(R − ½)² = (4M₁₂ + Δ²T)/(16A²)`, `∫ξR = ¼ + M₁₁/(4A) + ΔP/(8A)` and
  `∫log R' = −log A + J − 2L`, with `J = ½∫log(1 + bu + ru²)du`, `b = −Δ/A`, from the
  real roots of the quadratic (per root a series or a closed form), from its power sums
  for complex roots with `r ≤ ½`, or from a complex closed form in real arithmetic. The
  partial integral `∫_ξ^1 R` gives the expected excess; the deficit is its mirror, the
  piece reflected with `δ₀` and `δ₁` swapped.
- **D5 — The CRPS** is `E|Y − y| − ∫₀¹(2a − 1)Q(a)da`: the first term the excess plus the
  deficit at `y`, the second per piece from `E R` and `∫ξR`, per tail closed form. It is
  clamped at 0 against rounding.
- **D6 — The inverse of a piece** is the root of `(1 − b)ξ² + bξ − ρ = 0`,
  `b = δ₀ − ρ(δ₀ + δ₁ − 2)`, taken as `2ρ/(b + √(b² + 4(1 − b)ρ))` for `b ≥ 0` and
  `(√(…) − b)/(2(1 − b))` below, so that nothing cancels.
- **D7 — Served quantiles are made non-decreasing.** A level inside a piece starts from the
  knot nearer to `loc` and is clamped to the other knot, as in 0010; in float32 two
  levels of the same steep piece could still round one ulp backwards, so `_quantiles`
  takes the running maximum over the levels in increasing order.
- **D8 — Both losses.** `NLLLoss` and `CRPSLoss` train the head. The training section of
  the user guide reports the local optimum of maximum likelihood from a zero start
  (Measurements, M3).

## Measurements

macOS arm64, torch 2.15.0, float64 unless stated.

- **M1 — The integrals of D4 against mpmath** (40 digits, `tests/layers/heads/
  test_rational_quadratic_spline.py::test_bin_integrals_match_mpmath`): 56 pairs of
  derivatives, 40 of them log-uniform in `[e^{−18}, e^{18}]`, every branch exercised. The
  mean, second moment, first moment and partial integral are within `5e-12` absolute;
  the integral of `log R'` within `5e-12` times `1 + |log δ₀| + |log δ₁|`. The largest
  error seen was `3.9e-11` on the log slope at `δ₀ = 2.2e7`, `δ₁ = 2.7e-4`.
- **M2 — The head against scipy quadrature of a reference spline written from Durkan's
  formulas** (`test_moments_entropy_tails_and_crps_match_quadrature`): mean, standard
  deviation, entropy, excess, deficit, CRPS and both CVaRs within `1e-9` relative at raw
  spreads 0.5 and 2, and `1e-7` at raw spread 5, where scipy's quadrature of the steep
  pieces is the error (M1 checks the pieces themselves there).
- **M3 — Training on a two-mode target** (`0.3·N(−2, 0.3²) + 0.7·N(1, 0.5²)`, 20 000
  samples, one distribution for all, Adam at learning rate 0.05, batch 1024, float32;
  entropy of the target 1.183 nats). Mean NLL on the training samples:

  | Knots | NLL, 800 steps | CRPS, 600 steps | CRPS 400 then NLL 400 |
  |---|---|---|---|
  | 9 | 1.216 | 1.201 | 1.192 |
  | 19 | 1.229 | 1.597 | 1.179 |

  With NLL alone, the share of samples below each fitted quantile missed its level by up
  to 0.08 with 9 knots and 0.14 with 19 (0.36 below the fitted median): the knots stay
  near where the zero start put them, and maximum likelihood bends the pieces around the
  gap between the modes. L-BFGS in float64 on the NLL stopped at 1.214 (9 knots) and
  1.225 (19 knots) from the zero start, and at 1.198 and 1.185 from the true quantiles,
  so the gap is a local optimum, not a limit of the family. The CRPS places the knots at the
  quantiles; NLL then shapes the pieces.
- **M4 — Evaluation benchmark** (`benchmarks/evaluate_heads.py`): stable at raw x30;
  convergence slow. The teacher, a spline of this family at raw outputs of about ±1.5, has
  derivative ratios from 0.03 to 21 and gaps from 0.04 to 3.5 within one input: many sharp
  modes. The threshold is 10 % of the initial excess NLL of 1.59 to 1.74, so about 0.17.
  Variants of the benchmark's task, each with seeds 0, 1 and 2, test excess NLL after 2000
  steps (median of the seeds, per-seed range in brackets):

  | Variant | Excess at 2000 steps |
  |---|---|
  | as in the benchmark (NLL, Adam at 3e-3, 8000 samples) | 0.201 (0.162 to 0.235) |
  | CRPS for the first 250 steps, then NLL | 0.219 (0.162 to 0.221) |
  | CRPS for the first 500 steps, then NLL | 0.218 (0.167 to 0.225) |
  | learning rate 1e-2 | 0.239 (0.191 to 0.278) |
  | learning rate 1e-3 | 0.257 (0.197 to 0.258) |
  | AdamW, weight decay 1e-4 | 0.203 (0.183 to 0.260) |
  | student with 9 knots (teacher 19) | 0.226 (0.203 to 0.268) |
  | student with 5 knots (teacher 19) | 0.312 (0.246 to 0.320) |
  | 32 000 training samples | 0.198 (0.177 to 0.205) |
  | the network fitted by MSE to the teacher's 38 raw outputs | 0.085 (0.056 to 0.111) |

  No variant reaches the threshold in 2000 steps. The last row learns from the teacher's
  distribution parameters, more than any target tells, and its excess is still 0.157 to
  0.223 after 500 steps: no loss makes this task fast, because the network needs more
  than 500 steps to learn 38 sharp functions of the input. Learning them from one target
  per input is slower again: each inner piece, 0.05 of the probability, gets the gradient
  of about one target in 20. At 2000 steps the training excess (0.139 to 0.188) is close to the test
  excess, and four times the samples do not help yet; later the training set limits:
  seed 0 with 8000 samples reaches a training excess of 0.064 after 8000 steps with
  the test excess at 0.175. With 32 000 samples and 8000 steps, all three seeds remove
  90 % of the excess, at steps 2275, 6025 and 3925 (best test excess 0.114 to 0.154).

- **M5 — float32.** The `wide` errors of the benchmark (raw spread 3) come from steep
  pieces: the float32 error of `log_prob` stays below `4·eps` times its slope in `y` times
  `|y − loc| + stddev`, and that of the cdf below `4·eps` times the density times the
  same, plus `1e-4` relative and `1e-5` absolute (`test_float32_matches_float64`).
- **M6 — Export.** 274 ONNX nodes against 70 for `IndependentSplineQuantile` (benchmark,
  serving mean and two quantiles); the three branches of D4 are evaluated for every
  piece.

## Not in this design

- A normal or logistic base (D1), and splines of several dimensions (autoregressive or
  coupling flows).
- Learned levels: the levels stay constants of the head, so that quantiles are found in
  Python without a comparison in the graph.
- Power-law tails beyond the outer knots.

## References

1. J. A. Gregory and R. Delbourgo, "Piecewise rational quadratic interpolation to
   monotonic data", IMA Journal of Numerical Analysis 2(2), 123–130, 1982.
   doi:10.1093/imanum/2.2.123
2. C. Durkan, A. Bekasov, I. Murray and G. Papamakarios, "Neural spline flows",
   NeurIPS 2019. arXiv:1906.04032
