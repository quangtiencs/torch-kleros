# 0041 — Non-finite losses and gradients at extreme raw values

- **Status**: accepted 2026-12-26 (Q1 to Q4: (a)); D1 and D4 implemented; D2 prototyped
  and not kept (its own criterion)
- **Prototypes**: measured; `extremes.py` next to this file, its output in `results/`
- **Date**: 2026-12-26
- **Follows**: the special-function experiments planned after release 0.24.0
  (experiment 4: "Gamma, Beta and NegativeBinomial lose 0.2 to 1.5 % finite gradients at
  raw x30; find the op"); the verdicts of `benchmarks/evaluate_heads.py`
- **Would amend**: `IndependentSkewStudentT._log_prob`; possibly `_math.phi_ratio` and
  `IndependentNegativeBinomial._log_prob`; `docs/user_guide/evaluation.rst`

## Context

`benchmarks/evaluate_heads.py` draws raw values 10 and 30 times wider than a standard
normal and counts the rows whose float32 loss, and whose gradient in the raw values, is
finite. A head is "stable" when both are finite on every row at x30, "stable to raw x10"
when only at x10. 19 heads lose rows at x30, the three of the plan among them, and three
(`IndependentGumbel`, `IndependentWeibull`, `IndependentRightCensoredWeibull`) lose
losses at x10 already.

A non-finite value is a defect only where the exact value is finite and representable.
`extremes.py` therefore computes every such row again in float64, from the same float32
raw values and targets, and for a non-finite gradient finds the backward node where the
first non-finite value appears (a hook on every node of the graph, its forward line from
anomaly mode). At raw x30 a positive distribution parameter reaches its floor
`min_positive` (1e-6, relative to `target_scale`) or `exp(80)`.

## Findings (`results/extremes.txt`)

**F1 — Non-finite losses are correct, except in the skew Student's t head.** In every
head but one, a loss that is not finite in float32 is beyond the largest float32 number
(3.4e38) in float64, or within rounding of it (1.7e38 to 3.3e38, 3 rows each in
`MultivariateNormalTriL` and `GaussianCopulaLowRank`): Gumbel 230 rows, Weibull 211,
Johnson's SU 82, Dagum 10. `IndependentSkewStudentT` is the exception: 58 of 1024 rows at
x30 have an infinite float32 loss and a float64 loss of 240 to 550. There `u = z γ`
(left of `loc`) with an asymmetry `γ` of 1e12 to 5.5e34, and `u * u` in
`log1p(u² / ν)` overflows, although the log, about `2 log |u|`, is small.

**F2 — Most non-finite gradients are too large to be any use.** Of the 189 rows at x30
whose loss is finite and gradient is not, 178 have a float64 gradient between 1e13 and
1e39, mostly above 1e25: a scale on its floor 1e-6 with the target 10 to 100 standard
units away, or a shape near `exp(80)`. Their first non-finite value is an intermediate
derivative, `1/scale²` in a division (`(y − loc)/scale`, `r/d` in Woodbury, the
triangular solve of `MultivariateNormalTriL`), or `k · phi_ratio` of the gamma head,
before `sigmoid(raw)` or `exp` scales it down. Each head forms it in its own way;
making them finite would mean rewriting each density in terms of `log scale`, and the
gradient obtained, at least 1e13, would still wreck any step it entered. The three heads
of the plan are of this kind: `IndependentBeta` (2 rows, 7e26 to 1e33),
`IndependentGamma` (4, 2e28 to 7e34), and 13 of the 15 rows of
`IndependentNegativeBinomial` (1e13 to 2e26).

**F3 — 11 rows are real defects of the gradient.** The float64 gradient is 3e-16 to 2,
the float32 one inf or nan; in each row a shape is beyond 1e21:

| head | rows | first non-finite value | cause |
|---|---|---|---|
| `IndependentNegativeBinomial` | 2 | `log(prob1)` | `prob1 = mu/(r + mu)` subnormal (`r` 2e33, `mu` 1e-6): `1/prob1` overflows |
| `IndependentZeroInflatedNegativeBinomial` | 2 | `log(prob1)` | as above |
| `IndependentZeroInflatedNegativeBinomial` | 4 | `phi_ratio`, `num / den` (nan) | `den = b/s` near 1e-25: `den²` underflows in the derivative of the division |
| `IndependentTweedie` | 3 | `phi_ratio`, `log(num)` | `num = λ y / μ` subnormal (`μ` 1e33): `1/num` overflows |

A nan or inf in one row makes the gradient of every weight non-finite, and
`torch.nn.utils.clip_grad_norm_` cannot repair it: an infinite norm scales every gradient
by 0, which leaves nan where it was inf, and a nan norm makes every gradient nan (torch
2.15.0). These 11 rows would be finite after a fix, but none of the
three heads would change verdict: 13, 2 and 8 rows of F2 remain in them.

## Proposed decisions

**D1 — The skew Student's t density in logs far from `loc`.** For `|u|` above `√ν · 1e4`
(say), `log1p(u²/ν) = 2 (log |z| ± log γ) − log ν + log1p(ν/u²)`, with `log |u|` formed
from `log |z|` and `log γ`, so that neither `u` nor `u²` is formed there. A few nodes in
`_log_prob` only, not in the served quantiles. The 58 rows of F1 would be finite; if no
other row is lost, the head becomes "stable" (now "stable to raw x10").

**D2 — The 11 rows of F3**, prototyped first and kept only at a negligible cost:
`log(prob1)` of the negative binomial heads as `log mu − log(r + mu)`, which stays normal
where `prob1` is subnormal; and in `phi_ratio`, the ratio and its log formed so that no
derivative squares `den` or divides by a subnormal `num` (for example `no_grad_below_normal`
on `num`, which `_math` already applies to quantiles that underflowed: the true gradient
through it is below 1e-13 in these rows). `phi_ratio` is in the density of the gamma,
beta, negative binomial and Tweedie heads and in every `betainc`, so it reruns most
heads, and each node it gains is paid in every one of them.

**D3 — No change for the rows of F2**, and the verdicts keep their meaning: "stable to
raw x10" says that at x30 some rows have gradients beyond what float32 can carry, not a
defect.

**D4 — The evaluation page says so.** One sentence in `docs/user_guide/evaluation.rst`:
where a head is "stable to raw x10", its non-finite gradients at x30 are, but for a few
rows of shapes beyond 1e21, larger than 1e13 in exact arithmetic (design 0041).

## Questions

- **Q1.** D1 for `IndependentSkewStudentT`: (a) yes, one `fix(heads)` commit,
  recommended: a wrong loss at parameters the constraint allows; (b) no.
- **Q2.** D2: (a) prototype it, keep it if the served graphs grow by no more than a few
  nodes and no head's latency moves beyond noise, recommended; (b) the negative binomial
  `log(prob1)` only, which touches no shared code; (c) no, the 11 rows need shapes
  beyond 1e21.
- **Q3.** D3: (a) no change to the heads of F2, recommended; (b) rewrite their densities
  in `log scale`, head by head.
- **Q4.** D4: (a) the sentence on the evaluation page, recommended; (b) also a column in
  the evaluation table: the share of rows at x30 whose float64 gradient is below 1e6 and
  float32 one is not finite (the defects alone); (c) neither.

## Decisions

On 2026-12-26 the user accepted (a) for Q1 to Q4.

**D1, implemented.** `_log_prob` takes `log1p(u²/ν)` from `log |u|` beyond
`|u| = 1e4 √ν` (`_LOG_FAR`); `log |u|` is formed from `log |y − loc|`, `log scale` and
`log γ`, with safe arguments on the side not taken. Nearer, the result is the same bits
as before (checked on 4096 rows per `df` of 1, 4 and 30 and per dtype: only rows beyond
the switch differ); across the switch it is continuous within the change of the density
itself. The 58 rows of F1 are finite, within 5.4e-7 relative of float64, their gradients
within 1.8e-7 (relative to `1 + |g|`); `tests/layers/heads/test_skew_student_t.py`
checks loss and gradients against float64 for `df` of 1, 4 and 30, with the asymmetry
over the whole range of its constraint, where the old code gave inf on 117 of 512 rows.
The head is now "stable", its served graph unchanged (1042 nodes).

**D2, prototyped and not kept** (`d2.py`, `results/d2.txt`). V1 (`log(prob1)` as
`log mu − log(r + mu)`) and V2 (`no_grad_below_normal` on `num` in the log of
`phi_ratio`) together make 7 of the 11 rows finite (none alone does it for the negative
binomial), but not correct: the Tweedie gradients are 0 and −0.96 where float64 gives 1
and −1.9, one zero-inflated row gives 0.90 for 9e-6. V2 drops the gradient of
`log num`, which is not negligible there: `num` is subnormal because a shape is beyond
1e21, while `d log num / d raw` is of order 1. A gradient finite and wrong is worse than
`nan`, which at least shows. The 4 nan rows of the zero-inflated head, from `den²` in
the derivative of `num / den`, need V3 (`phi_ratio(x s, a)` in `log_beta_prefactor`),
which changes every `betainc` and, in these heads, makes 13 rows of F2 finite while the
gradient of others grows to 4e5 times its float64 value. Neither meets the criterion of
Q2 (a). The prototype also shows that where a shape is beyond 1e21, float32 gradients
that are finite are not accurate either: up to 0.5 (Tweedie), 6 (zero-inflated) and 5e3
(negative binomial) relative to `1 + |g|`, in the rows of F3 and others. Exact gradients
there would need these densities written in logs of their parameters.

**D3**: no change. **D4, implemented.** "Reading the results" in
`docs/user_guide/evaluation.rst` now says what the gradients at x30 are, and no longer
that gradient clipping removes the overflow, which `clip_grad_norm_` does not.

## Limits

The rows are those of the benchmark: one seed, 1024 rows per head, raw values from a
normal distribution. Raw values on a grid near the edges of each constraint might find
more rows of F1 or F3; the record does not claim there are none. Heads whose rows are all
finite at x30 were not searched.
