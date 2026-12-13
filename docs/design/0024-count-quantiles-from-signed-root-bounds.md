# 0024 — Count quantiles from signed-root bounds

- **Status**: accepted 2026-12-13 (decisions below)
- **Prototypes**: measured; `bounds.py`, `gamma_start.py` and `stirling.py` next to this
  file, `counts.py` (exactness and cost of the count heads against 0.16.0) with D1
- **Date**: 2026-12-13
- **Source**: the two-sided bounds of Zubkov and Serov [1] (binomial) and of Harremoës
  [2] (Poisson, Corollary 3; negative binomial against gamma, Theorem 7.1). No code is
  taken from another library. Started from a comparison with GluonTS (below)
- **Follows**: designs 0009, 0021 (D6) and 0023, with their rule: accuracy never worse,
  eager faster, latency at one row not worse than about 1.5 times
- **Amends**: `SPEC.md` §9.10 ("Integer quantiles"); `CATALOG.md`, the rows of
  `IndependentPoisson`, `IndependentNegativeBinomial`, `IndependentZeroInflatedPoisson`,
  `IndependentZeroInflatedNegativeBinomial`, `IndependentBinomial`, `IndependentGamma`
  and "Special functions"

## Decisions (2026-12-13)

- Q1 (a): adopt D1 (Poisson and zero-inflated Poisson), D2 (binomial) and D3 (negative
  binomial and zero-inflated negative binomial), one commit each.
- Q2 (a): remove `bisection_steps` and `max_stddev` from the five heads, a breaking
  change as in design 0009.
- Q3 (a): first make the gamma quantile converge above the median of small shapes, in
  its own commit, since D3 starts from it (section "Q3").
- Q4 (yes): the float32 Stirling remainder below 10 from five shifts, for `log_prob` and
  the other training-path uses only; the series of `betainc` and `gammainc` keep theirs
  (section "Q4").

## Context

The user asked how GluonTS designs its count distributions and what kleros could borrow
to make the ONNX graphs smaller, faster and more accurate. GluonTS serves no count
quantile inside a graph: its PyTorch negative binomial calls `scipy.stats.nbinom.cdf/ppf`
on the CPU (`.detach().cpu().numpy()`), its MXNet negative binomial has no `cdf`, and its
forecasts take 100 samples and empirical quantiles. Its `log_prob` uses uncentred
`lgamma` differences, which lose accuracy for large counts in float32 (0.94 absolute at
mean 1e6, concentration 1e4, against 2.9e-5 for the centred form of kleros). Its scaling
(Poisson `rate * scale`, negative binomial `logits + log(scale)`) is the scale-only
standardisation kleros already has. Nothing of it reduces a graph.

The graphs of the count heads are large because the integer bisection unrolls one cdf
per step: Poisson 22 + 349 nodes per step, negative binomial 47 + 590, 30 steps by
default. Design 0021 (D6) measured a Cornish–Fisher start with verification and
fallback (the fallback is always computed, so nothing is saved) and declined a measured
but unproven narrow bracket (its option b). This design rests on proven bounds instead.

## The bounds

With `G(x) = sgn(x − mean) · sqrt(2 D(x))`, the signed root of twice the divergence
between the member of the family with mean `x` and the distribution at hand:

- Binomial (Zubkov–Serov [1]): `F(k − 1) ≤ Φ(G(k)) ≤ F(k)` for every integer `k`, with
  `D(x) = n KL(x/n ‖ p)`.
- Poisson (Harremoës [2], Corollary 3): the same, with `D(x) = x log(x/λ) − x + λ`.
- Negative binomial (Harremoës [2], Theorem 7.1): no such bound against `Φ` (it fails in
  general, [2], Discussion); against the gamma distribution with the same shape `r` and
  mean `μ`: if `G_Γ(x) = G_NB(m)` then `P(M < m) ≤ P(X ≤ x) ≤ P(M ≤ m)`.

Let `x` solve `G(x) = z`, with `z = Φ⁻¹(q)` (for the negative binomial, `G_NB(x) =
G_Γ(x_q)` with `x_q` the gamma quantile). Then the quantile `k* = min{k : F(k) ≥ q}` is
`⌈x⌉ − 1` or `⌈x⌉`: for `k ≥ x`, `F(k) ≥ Φ(G(k)) ≥ q`; for `k + 1 < x`,
`F(k) ≤ Φ(G(k + 1)) < q`. So one cdf evaluation would decide; two cover the rounding of
`x`.

Checked numerically in float64 against SciPy (`bounds.py`, `results/bounds.json`; levels
1e-30 to 1 − 1e-15, a violation fails an inequality by more than 1e-12 relative):

| Family | Cases | Outside `{⌈x⌉ − 1, ⌈x⌉}` |
|---|---|---|
| Binomial, `n` 1 to 100 (all), 150 to 1e5; `p` 1e-6 to 1 − 1e-6 | 1 185 030 | 0 |
| Poisson, `λ` 1e-4 to 1e6 | 269 874 | 0 |
| Negative binomial, `μ` 1e-3 to 1e7, `r` 1e-3 to 1e6, counts below `2^24` | 425 694 | 13, all with `r < 0.02`, `μ > 1e6` and a gap below 1e-7 relative, the accuracy of SciPy's `betainc` and `gammainccinv` there |

Above `λ = 2e6`, SciPy's `pdtrc` is off by up to 2 % in the upper tail: its 187
disagreements with the bound up to `λ = 5e6` sided with the bound when summed directly
in mpmath, as did every one of 1 776 earlier checks up to `1e7`.

## D1. Poisson and the zero-inflated Poisson

`x` is found by safeguarded Newton (`_math.newton_bisect`) in `v = sqrt(x)`, where `G`
is nearly linear, from `v = sqrt(λ)`, in the bracket
`[sqrt(max(λ + z√λ, 0)), (z + sqrt(z² + 4λ))/2]` (from `(u − 1)²/(2u) ≤ φ(u) ≤
(u − 1)²/2` on either side). `D` is evaluated in the offset `t = (v − √λ)(v + √λ)/λ`,
as `λ ψ(t)` with `ψ(t) = (1 + t) log1p(t) − t` (series below `|t| = 0.1`), so nothing
cancels. Four steps, then one Newton step in the offset `w = x − λ` restores the last
digits in float32 (the square root alone loses about `2x·eps`). When `z ≤ −sqrt(2λ)` the
root is below 0 and `k* = 0`. The integer bisection then runs 2 steps on
`(⌈x − ½⌉ − 2, ⌈x + ½⌉]`. `max_stddev` and `bisection_steps` lose their purpose.

Implemented as `_math.poisson_signed_root` and `_math.count_quantile_pick`. `counts.py`
(`results/counts_baseline.json` for 0.16.0, `results/counts_d1.json`): the served levels
are exact in float64 and wrong at the same three float32 cases as before (q = 1e-4, level
error 4e-8); at the noise levels the largest distance falls from 29 051 counts (float64;
7 579 in float32) to 2, for the zero-inflated head from 128 to 2. In
`benchmarks/evaluate_heads.py` the Poisson head shrinks from 10 496 to 1 121 nodes, eager
from 26.8 to 2.7 ms, onnxruntime from 71.4 to 5.2 ms and AOTInductor from 19.6 to 2.1 ms;
the zero-inflated head likewise (10 529 to 1 322 nodes, 67.3 to 5.7 ms in onnxruntime).

Root accuracy of the prototype (`λ` 1e-4 to `2^24`, `q` 1e-37 to 1 − 6e-8): float64
3.7e-9 for `x ≥ 4`, 1e-2 below (where only `⌈x⌉` matters); float32 within the margin.

## D2. Binomial

As D1, mirrored so that the root lies below the mean (`G_{n,p}(x) = −G_{n,1−p}(n − x)`),
`D = m ψ(w/m) + (n − m) ψ(−w/(n − m))` with `m = np`, `w = x − m`; 6 Newton steps in
`sqrt(x)` and one in `w`; 2 bisection steps capped at `n`. The steps no longer depend on
`n`, so `bisection_steps` and the constructor `total_count` lose this use (the warning
above the derived bound goes away).

Implemented as `_math.binomial_signed_root`. `counts.py` (`results/counts_d2.json`): the
served levels match 0.16.0 for 20 and 1000 trials in both dtypes; at the noise levels of
1000 trials the largest distance falls from 244 counts (float64; 120 in float32) to 2 (3),
and the largest level error from 1e-5 to 4e-6 in float32. In `benchmarks/evaluate_heads.py`
(20 trials) the graph shrinks from 3 092 to 2 217 nodes, eager from 9.1 to 4.6 ms,
onnxruntime from 22.6 to 9.4 ms and AOTInductor from 11.5 to 3.9 ms.

## D3. Negative binomial and the zero-inflated negative binomial

The gamma quantile `x_q` (shape `r`, scale `μ/r`) comes from the gamma head's Newton
(design 0009); `G_Γ(x_q) = √r · sgn · sqrt(2 φ(x_q/μ))` with `φ(u) = u − 1 − log u`
(`_math.phi_ratio`). Then 4 Newton steps in `sqrt(m)` from `sqrt(x_q)` solve
`G_NB(m) = G_Γ(x_q)`, and 2 bisection steps with `betainc` pick `k*`. The divergence

  `D_NB(m) = m log(m/μ) − (m + r) log((m + r)/(μ + r))`

cancels in two regimes, so it takes one of two forms:
`−r log1p(t) − (m + r) log1p(β)` with `t = m/μ − 1`, `β = −(r/(μ + r)) t/(1 + t)` where
`r ≤ μ` (no `μ/r` cancellation), and `μ ψ(t) − (μ + r) ψ(μ t/(μ + r))` where `r > μ` (no
`r/μ` cancellation). Its slope is `log1p(r (m − μ)/(μ (m + r)))`; the difference of two
logs it replaces lost every digit in float32 when `r ≪ μ`.

Implemented as `_math.negative_binomial_signed_root`, from `gamma_quantile_at`, the gamma
head's solver moved to a function of `layers/heads/gamma.py` so that the negative binomial
head need not hold a gamma head (its `state_dict` is unchanged); the gamma quantile takes
no gradient. `_math.count_bracket`, `_math.count_bisection_steps` and
`layers/heads/_count.py` (the `max_stddev` checks and warning) go, and so does the
`q_high` argument of the zero-inflated heads' `_base_quantile_at`.

The divergence and its slope first used `torch.log1p`. ONNX has no `Log1p`, and the
exporter writes `log(1 + x)` (`SPEC.md` §8.8), so in onnxruntime the divergence lost its
digits wherever `μ/r` or `r/μ` is extreme: the round trip of the contract tests gave the
median 1 instead of 258 at `μ = 258.6`, `r = 3e10`. `_math.log1p` fixes it, and also
replaces `torch.log1p` in the slopes of D1 and D2, where it only slowed Newton in
onnxruntime; their graphs grow from 1 121 to 1 156 nodes (Poisson) and from 2 217 to
2 315 (binomial).

In `benchmarks/evaluate_heads.py` the negative binomial graph shrinks from 17 751 to
4 008 nodes, eager from 53.5 to 9.5 ms, onnxruntime from 168 to 21.5 ms, AOTInductor from
114 to 7.1 ms and its compilation from 327 to 43 s; the zero-inflated head from 17 783 to
4 219 nodes, 65.5 to 9.7 ms eager, 148 to 22.5 ms in onnxruntime and 50 to 6.7 ms in
AOTInductor. Verdicts are unchanged (stable to raw ×10, fast).

With the far-tail start of Q3 (below), against 0.16.0 (`counts_baseline.json`), wrong
cases and largest level error:

| Head | float64 served | float64 noise | float32 served | float32 noise |
|---|---|---|---|---|
| Negative binomial | 24 → 24, 3.3e-7 → 3.3e-7 | 710 → 718, 1.1e-6 → 1.1e-6 | 330 → 322, 1.1e-5 → 1.1e-5 | 1 340 → 1 450, 2.8e-5 → 2.2e-5 |
| Zero-inflated negative binomial | 7 → 7, 2.2e-7 → 2.2e-7 | 520 → 492, 1.2e-6 → 1.2e-6 | 250 → 246, 1.2e-5 → 1.2e-5 | 918 → 914, 1.2e-5 → 1.2e-5 |

Both versions stop at the accuracy of `betainc`: the largest level errors come from
concentrations near 2 000 with means near 1e6, where `ab/(a + b)` of the incomplete beta
function exceeds 1 000 and Paulson's approximation, 1.1e-6 absolute, replaces the series
(design 0023). The counts of the wrong cases are those of the
heavy tails, where a level error of one ulp is millions of counts: at
`q = 1 − 1.1e-16` and `r = 0.01`, 2.4e10 against 2.9e9, with a level error of 1.1e-16.

## Results

Measured on the prototypes, before the decisions; D1 to D3 above give the numbers of the library,
from `counts.py` and `benchmarks/evaluate_heads.py`. Exactness of the
integer quantiles against a search with SciPy (mpmath sums where SciPy fails). Served
levels 1e-4 to 1 − 1e-4; noise from `tiny` to `1 − eps/2`.

| Head | Levels in [1e-4, 1 − 1e-4] | Extreme noise levels |
|---|---|---|
| Poisson | wrong at the same cases as now (float64 0, float32 75 of 5 200 against 78), off by at most 1–2: the rounding of the float32 cdf | now up to 119 437 counts off (q ≤ 1e-7 or q ≈ 1, where the cdf cannot resolve q and Cantelli bisection drifts to an end); prototype at most 2 from the proven set |
| Binomial | identical to now (float64 1, float32 14 of 5 096) | now up to 14 540 off; prototype at most 3 |
| Negative binomial | level error (the distance of q to `[F(k − 1), F(k)]`) float64 1.6e-7 for both; float32 1.1e-5 for both, relative 3.9e-2 against 7.2e-2, 91 cases above 1e-3 relative against 111 | as Poisson |
| Zero-inflated Poisson and negative binomial | identical to the current heads on 4 000 random rows, served and noise, both dtypes | — |

Cost (as `benchmarks/evaluate_heads.py`: `mean`, q0.5, q0.9, 1024 rows, one
thread):

| Head | ONNX nodes | onnxruntime ms | at 1 row | eager ms | export s |
|---|---|---|---|---|---|
| Poisson | 10 496 → 1 105 | 70.4 → 5.6 | 1.97 → 0.21 | 49.8 → 4.0 | 44 → 2.1 |
| Binomial, n = 20 | 3 092 → 2 171 | 23.5 → 12.4 | 0.52 → 0.37 | 16.9 → 7.9 | 7.4 → 5.1 |
| Binomial, n = 1000 | 6 127 → 2 171 | 47.6 → 12.0 | 1.00 → 0.36 | 33.9 → 8.0 | 19.6 → 4.9 |
| Negative binomial | 17 751 → 3 836 | 142 → 24 | 2.93 → 0.68 | 100 → 18 | 108 → 10.7 |
| Zero-inflated Poisson | 10 529 → 1 309 | 78.4 → 6.7 | 1.97 → 0.24 | 52.5 → 4.1 | 47 → 2.8 |
| Zero-inflated negative binomial | 17 783 → 4 043 | 152 → 27 | 2.90 → 0.72 | 100 → 18 | 113 → 11.7 |

AOTInductor:

| Head | compile s | latency ms |
|---|---|---|
| Poisson | 164 → 30 | 52.7 → 4.1 |
| Binomial, n = 1000 | 227 → 35 | 30.1 → 6.5 |
| Negative binomial | 279 → 43 | 96.9 → 16.1 |

## Hoisting the row terms out of the steps: not proposed

Of one `betainc(r, k + 1, p, 1 − p)` (559 nodes), the terms that depend only on the row
are at most 112 (20 %); of one `gammainc(k + 1, λ)`, none. With D1 to D3 each level
evaluates the cdf twice, so hoisting saves at most about 220 of the 3 836 nodes of the
negative binomial. It would pay only with the 30-step bisection.

## Q4. The float32 Stirling remainder

`stirling_rem(a)` for `a < 10` subtracts two numbers near `lgamma(a)` after a Lanczos sum
whose terms (676, −1259, 771, …) cancel in float32: absolute error 4.2e-6 on `[1, 10)`,
1.1e-6 below. Measured options (`stirling.py`):

| Option | `[1, 10)` | `(0, 1)` | ONNX nodes |
|---|---|---|---|
| now | 4.2e-6 | 1.1e-6 | 106 |
| Lanczos as a ratio of polynomials (all coefficients positive) | 8.7e-7 | 1.1e-6 | about 115 |
| five shifts by `r(a) = r(a + 1) + atanh(t)/t − 1`, `t = 1/(2a + 1)` (a positive series), then the asymptotic series at `a + 5`; float32 only | 1.4e-8 | 6.0e-7 | 276 |

With the third, the float32 `log_prob` error falls from 16 to 4 ulps (negative
binomial), 19 to 5 (binomial), 10 to 4 (Poisson). Inside `betainc` it would add about
2 000 nodes to the negative binomial (three calls per evaluation) for no gain, the float32
series being accurate to 2.5e-5 there. So: the new remainder for `log_prob` and the
other training-path uses, the current one inside the series.

Implemented as `_math.stirling_rem`, with the old form kept as `_math._stirling_rem_lanczos`
for `gammainc`, `log_gammainc_pair`, `betainc` and the quantiles of the gamma, beta and
beta-binomial heads, whose exported graphs keep their node counts. In
`benchmarks/evaluate_heads.py` the float32 `log_prob` error of the twelve heads that use the
remainder falls by 3 to 10 times (`Dirichlet` 4e-6 to 6e-7, `IndependentNegativeBinomial`
2e-6 to 3e-7), with every verdict unchanged. On the way: `_math.lgamma` has a gradient of 0
at exactly `x = 0.5`, where it clamps (not fixed here).

## Q3. Gamma quantiles above the median of small shapes

Below a shape of 1 and above the median, Wilson–Hilferty falls short of the root, and
Newton on `P(k, x) − q` then climbs about one unit of `x` per step, since the residual
`Q(x) − (1 − q)` and the slope `x f(x)` in `log x` are about equal there. The fix starts
from the root of the leading term of the large-`x` expansion,
`Γ(k, x) ≤ x^{k−1} e^{−x}` for `k < 1` (Olver et al. [3], §8.11(i)), which lies beyond the
quantile: three fixed-point steps of `x = L + (k − 1) log x` with
`L = −log((1 − q) Γ(k))`, taken where it lies beyond Wilson–Hilferty.

`gamma_start.py`, shapes 1e-3 to 316, largest relative error of `x` and of the tail
`min(q, 1 − q)` against SciPy; "far" is 1e-12 to 1 − 1e-12 in float64, 1e-7 to 1 − 1e-7
in float32:

| Variant | ONNX nodes | float64 served | float64 far | float32 served | float32 far |
|---|---|---|---|---|---|
| Wilson–Hilferty (0.16.0) | 2 006 | x 2e-5, tail 1e-4 | x 0.7, tail 8e8 | x 4e-3, tail 3e-2 | x 7, tail 2e3 |
| right-tail start (adopted) | 2 120 | x 5e-10, tail 8e-9 | x 0.7, tail 8e8 | x 3e-3, tail 3e-2 | x 7, tail 2e3 |
| and Newton on `log P − log q`, `log(1 − q) − log Q` | 8 131 | x 2e-12, tail 1e-12 | x 2e-13, tail 8e-13 | x 8e-4, tail 2e-4 | x 2e-2, tail 0.2 |

The float32 served errors are those of the float32 cdf near `x = 0`, within the special
tier in level. The log residual also settles the levels beyond 1 − 1e-6, but `log_gammainc_pair`
quadruples the graph; those levels come only from noise, so it is not adopted. In
`benchmarks/evaluate_heads.py`, `IndependentGamma` grows from 2 009 to 2 123 nodes and
`IndependentHurdleGamma` from 2 211 to 2 329; their verdicts are unchanged.

### The far right tail

Measuring D3 on the library, `counts.py` found the extreme noise levels of the
negative binomial still far off in float64: beyond about 1 − 1e-6 Wilson–Hilferty lies
units of `x` from the gamma quantile for any shape, and six Newton steps on the cdf
overshoot or crawl (shape 1, q = 1 − 3e-10: 9.9 instead of 22). The tail start therefore
uses three terms of the expansion,
`x^{k−1}e^{−x}(1 + (k − 1)/x + (k − 1)(k − 2)/x²)/Γ(k)`, by four fixed-point steps, and
applies for any shape where its root lies beyond `2(k + 1)`, as well as where it did
before. Over shapes 1e-3 to 100 and levels 1 − 1e-4 to 1 − 1e-10 the largest relative
error of the tail falls from 6e6 to 5e-3:

| Variant | ONNX nodes | float64 served | float64 far | float32 served | float32 far |
|---|---|---|---|---|---|
| right-tail start (above) | 2 120 | x 5e-10, tail 8e-9 | x 0.7, tail 8e8 | x 3e-3, tail 3e-2 | x 7, tail 2e3 |
| three terms, any shape beyond `2(k + 1)` (adopted) | 2 160 | x 5e-10, tail 8e-9 | x 7e-2, tail 1 | x 3e-3, tail 3e-2 | x 5, tail 9 |

What remains of "far" is the level 1 − 1e-12 in float64 (1 − 1e-7 in float32), where the
residual of the cdf is below its rounding; only the log residual above settles it. In
`benchmarks/evaluate_heads.py`, `IndependentGamma` grows from 2 123 to 2 163 nodes and
`IndependentHurdleGamma` from 2 329 to 2 369; their verdicts are unchanged.

## Found on the way

- Extreme-level `transform_noise` of the count heads is off by up to about 1e5 counts now
  (above). Samples in float32 draw such levels with probability about 1e-7 each.
- `IndependentGamma` in float64: concentration 0.01 at q = 0.9999 was off by 5.2e-6
  relative (Newton not converged); beyond 1 − 1e-6 the error grows to 60 % at
  concentration 1e-3. Within the special tier in level terms (`SPEC.md` §9.10), but the
  negative binomial of D3 inherited it: float64 quantiles off by up to 20 counts at
  3e6 for `r = 0.01`, q = 0.9999 (level error still below 1.6e-7). Q3 fixes the served
  levels.
- `SPEC.md` §9.10 says integer quantiles "may be off by one" near a jump. For heavy
  tails (negative binomial, `r ≤ 0.1`, float32) the current heads are off by thousands
  of counts while the level error stays within the tier: the wording should say "within
  the tier in level", not "by one".
- SciPy's `poisson.ppf` and `pdtrc` are wrong for `λ` above about 5e6 in the upper tail
  (checked by direct summation in mpmath).

## Questions as asked

- Q1. Adopt D1 to D3 (one commit each)?
- Q2. Remove `bisection_steps` and `max_stddev` from the five heads (breaking, as design
  0009 did), or keep them as no-ops for this release?
- Q3. The NB path depends on the gamma quantile: fix its far-tail convergence first
  (`QUANTILE_STEPS` or a log-tail Newton) or accept the inherited tier?
- Q4. Float32 Stirling remainder for `log_prob` only?

## References

1. Zubkov, A. M. and Serov, A. A. (2013). A complete proof of universal inequalities for
   the distribution function of the binomial law. *Theory of Probability and Its
   Applications* 57(3). arXiv:1207.3838
2. Harremoës, P. (2016). Bounds on tail probabilities for negative binomial
   distributions. *Kybernetika* 52(6), 943–966. arXiv:1601.05179
3. Olver, F. W. J., Lozier, D. W., Boisvert, R. F. and Clark, C. W. (eds.) (2010). *NIST
   Handbook of Mathematical Functions*. Cambridge University Press. §8.11(i).
