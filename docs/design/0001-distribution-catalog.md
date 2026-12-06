# 0001 — Distribution catalog

- **Status**: accepted
- **Date**: proposed 2026-11-27, accepted 2026-11-28
- **Amends**: `SPEC.md` §2, §5, §6, §7, §8, §9, §10, §13, §14, §16

This document designs every distribution head planned for Kleros, in four groups, and the
changes to `SPEC.md` they need. It is accepted: every question is decided (§6, §7). Its rules
still become binding only when they move into `SPEC.md`, in the same commit as the code that
implements them (AGENTS.md, "Commits"); until then `SPEC.md` wins.

Kleros runs on PyTorch only. TensorFlow Probability (TFP) and NumPyro were read for the names of
distribution parameters and for conventions; they are not dependencies, not even for tests.
Test references stay `torch.distributions` first and scipy second (§16, `[stats]`).

Contents: 1 Groups · 2 Conventions from other libraries · 3 Cross-cutting changes (D1–D12) ·
4 Catalog · 5 Milestones · 6 Questions · 7 Decisions · 8 Usage · 9 Documentation and examples ·
References · Appendix A Measurements · Appendix B Experiments

---

## 1. Groups

| Group | Heads | Needs |
|---|---|---|
| **A** — already in §13 | `IndependentNormal`, `IndependentLaplace`, `IndependentLogNormal`, `IndependentStudentT`, `IndependentMixtureNormal` | nothing new |
| **B** — closed form, fits the current SPEC | `IndependentLogistic`, `IndependentGumbel`, `IndependentCauchy`, `IndependentAsymmetricLaplace`, `IndependentJohnsonSU`, `IndependentBernoulli` | constraint `logits_sigmoid` (D2) |
| **C** — needs SPEC changes | `IndependentWeibull`, `IndependentGamma`, `IndependentBeta`, `IndependentPoisson`, `IndependentNegativeBinomial`, `IndependentCategorical`, `IndependentTruncatedNormal`, `IndependentCensoredNormal` | scale-only standardisation (D3), integer targets (D4), ONNX-safe special functions (D7), new quantile strategies (D8), new summaries (D10) |
| **D** — larger design | `MultivariateNormalTriL`, `MultivariateNormalLowRank`, `MixtureMultivariateNormalDiag`, `IndependentHurdleLogNormal`, `IndependentHurdleGamma`, `IndependentZeroInflatedPoisson`, `IndependentZeroInflatedNegativeBinomial`, `IndependentMixtureLaplace`, `IndependentMixtureLogistic`, `IndependentMixtureLogNormal`, `IndependentMixtureStudentT`, `Dirichlet`, `IndependentVonMises` | joint heads (D5), constraint `lower_cholesky` (D2), multi-part noise shapes (D9) |

## 2. Conventions from other libraries

Constructor arguments read from TFP 0.25.0 (numpy substrate) and NumPyro 0.22.0 by
introspection, and from `torch.distributions` in torch 2.15.0.

| Family | `torch.distributions` | TFP | NumPyro |
|---|---|---|---|
| Normal, Laplace, Logistic, Gumbel, Cauchy | `loc, scale` | `loc, scale` | `loc, scale` |
| StudentT | `df, loc, scale` | `df, loc, scale` | `df, loc, scale` |
| AsymmetricLaplace | — | — | `loc, scale, asymmetry`; `AsymmetricLaplaceQuantile(loc, scale, quantile)` |
| JohnsonSU | — | `skewness, tailweight, loc, scale` | — |
| Weibull | `scale, concentration` | `concentration, scale` | `scale, concentration` |
| Gamma | `concentration, rate` | `concentration, rate \| log_rate` | `concentration, rate` |
| Beta | `concentration1, concentration0` | same | same; `BetaProportion(mean, concentration)` |
| Bernoulli, Categorical | `logits \| probs` | `logits \| probs` | separate `*Logits`, `*Probs` classes |
| Poisson | `rate` | `rate \| log_rate` | `rate` |
| NegativeBinomial | `total_count, logits \| probs` | same | `NegativeBinomial2(mean, concentration)`; `GammaPoisson(concentration, rate)` |
| Truncated / censored | — | `TruncatedNormal(loc, scale, low, high)` | `TwoSidedTruncatedDistribution(base, low, high)`, `LeftCensoredDistribution` |
| Hurdle / zero-inflated | — | `ZeroInflatedNegativeBinomial` | `HurdleLogNormal(gate, loc, scale)`, `ZeroInflatedPoisson(gate, rate)`, `*Logits(base, gate_logits)` |
| MVN | `loc, covariance_matrix \| precision_matrix \| scale_tril`; `LowRankMultivariateNormal(loc, cov_factor, cov_diag)` | `MultivariateNormalTriL(loc, scale_tril)`, `MultivariateNormalDiagPlusLowRank` | as torch |
| Mixture | `MixtureSameFamily(mixture_distribution, component_distribution)` | `(mixture_distribution, components_distribution)` | `(mixing_distribution, component_distribution)` |
| Dirichlet, VonMises | `concentration`; `loc, concentration` | same | same |

NumPyro's `asymmetry` is scipy's `kappa` (`scipy.stats.laplace_asymmetric`): log densities agree
to float32 rounding.

## 3. Cross-cutting changes

### D1. Names (§4)

- `Independent<Family>` for heads whose event elements are independent. Joint heads (D5) drop
  the prefix: `MultivariateNormalTriL`, `MixtureMultivariateNormalDiag`, `Dirichlet`.
- Distribution-parameter names follow `torch.distributions` where they exist, because torch is
  the test reference and the target of `to_torch`.
- Regression heads use the mean or a scale as distribution parameter where that is what the
  network should learn (GLM practice); `to_torch` converts.
- **No distribution parameter is called `mean`**: it would clash with `head.mean()`, the
  summary `"mean"` and the output `"params.mean"`.
- Probabilities enter as logits (`logits`, `gate_logits`), never as probabilities, so the raw
  output is unconstrained. `init_bias_` accepts the probs alias (D2).

### D2. Constraints (§5)

Add to the constraint table:

| Constraint | Forward (raw → value) | Inverse (for `init_bias_`) | Raw size |
|---|---|---|---|
| `logits_sigmoid` | identity; consumers apply `sigmoid` / `logsigmoid` | `log(p) − log1p(−p)`; needs `0 < p < 1`; probs alias | `prod(shape)` |
| `unit_interval` | `m + (1 − 2m)·sigmoid(x)` with `m = min_positive` | `logit((v − m)/(1 − 2m))`; needs `m < v < 1 − m` | `prod(shape)` |
| `positive_exp` | `exp(min(x, 80)) + min_positive` (log link) | `log(v − min_positive)`; needs `v > min_positive` | `prod(shape)` |
| `lower_cholesky` | lower triangle from the raw block; diagonal `softplus(x) + min_positive` | diagonal `inverse_softplus(v − min_positive)`; needs a lower-triangular matrix with diagonal `> min_positive` | `n(n + 1)/2` for shape `(..., n, n)` |

- **Raw size**: `ParamSpec` gains no field; the constraint gives the raw size of a shape. Every
  existing constraint has raw size `prod(shape)`, so existing layouts do not change.
- **`lower_cholesky` layout**: the raw block lists the lower triangle row by row, in
  `torch.tril_indices(n, n)` order: `[L00, L10, L11, L20, L21, L22, ...]`. Golden layout tests
  pin it.
- **Which positive constraint** (decision Q1, §7): `positive` (softplus) for distribution
  parameters with role `scale`, which standardisation keeps near 1; `positive_exp` for unitless
  positive distribution parameters without a role (`concentration`, `asymmetry`, `tailweight`)
  and for count rates, which span orders of magnitude. The cap at 80 keeps `exp` finite in
  float32; its gradient is zero only beyond `exp(80) ≈ 5.5e34`.
- **Probs alias** extends to `logits_sigmoid`: `logits` → `probs`, `gate_logits` → `gate_probs`.
- `unit_interval` keeps values away from 0 and 1 so that `log v` and `log1p(−v)` stay finite in
  float32 (`sigmoid` reaches exactly 1.0 for `x > 17`).

### D3. Standardisation kinds (§7)

Today every head with a `location` or `scale` distribution parameter owns both buffers. That
breaks heads on `y > 0`, where shifting by `target_loc` leaves the support. The base class
derives the kind from the roles in `param_specs()`:

| Kind | When | Buffers | `estimate_target_stats_(y)` |
|---|---|---|---|
| affine | some distribution parameter has role `location` | `target_loc`, `target_scale` | population mean and std, as today |
| scale-only | role `scale` but no `location` | `target_scale` | **mean of `y`** over observed entries; needs mean `> 0` (decision Q2) |
| none | no role | none | `TypeError`, as today |

- Scale-only heads reject `target_loc=` with `TypeError`, saying that the head is scale-only.
- For continuous heads of both kinds the NLL offset `Σ log target_scale` holds unchanged,
  because `y` is divided by `target_scale` in both.
- Count heads (Poisson, NegativeBinomial) are scale-only on `rate`: `y` stays an integer and is
  never transformed; only the distribution parameter is multiplied (`rate = target_scale · v`).
  There is no NLL offset for them, because no Jacobian applies to a probability mass. §7 states
  this.
- Heads with a target transform apply it first, as today (`log y` for LogNormal and the hurdle
  log-normal, on observed positive entries only).

### D4. Supports and integer targets (§6, §8, §10)

- Each head documents its support: real, positive, `[low, high]`, `(0, 1)`, non-negative
  integers, `{0, 1}`, `{0, …, K − 1}`, `[−π, π)`, the simplex, or `[0, ∞)` with an atom at 0.
- Discrete heads accept `y` in any real or integer dtype. They compute in the compute dtype of
  §8 and check integrality in `NLLLoss(validate=True)`. A non-integer `y` has `log_prob = −inf`.
- `safe_value` returns a fixed in-support value for heads without a `location`: `0` for counts,
  Bernoulli, categorical and hurdle heads.
- Mixed heads (censored, hurdle) mix a mass and a density in `log_prob`: an atom contributes
  `log P(y = atom)`, other points contribute `log density`. This is the standard likelihood for
  these models; the docstrings say so.

### D5. Joint heads (§6, §9, §10)

A **joint head** has `joint_ndims = 1`: its last event dim is one random vector (MVN,
Dirichlet). Rules:

| Method | Shape for a joint head |
|---|---|
| `log_prob`, `pdf`, `nll` | `[B..., *event_shape[:-1]]` (joint), then `nll` sums the rest |
| `cdf`, `mean`, `stddev`, `quantile` | `[B..., *event_shape]`: **marginal** per element |
| `quantiles` | `[B..., *event_shape, S]`, marginal |

- `train_nll` is per joint vector, `[B..., *event_shape[:-1]]`.
- **Masks**: MVN heads accept per-element masks and use the exact marginal of the observed
  elements (TriL: masked covariance, then Cholesky, on the training path; LowRank: zero rows of
  `cov_factor`, set `scale_diag = 1` and the residual to 0, then add back `½ log 2π` per masked
  element). Dirichlet accepts only per-vector masks; a per-element mask is a `ValueError`.
- A joint cdf does not exist in closed form; `cdf` is the marginal cdf, and the docs say that
  calibration of joint heads is checked per margin.

### D6. ONNX-safe operations (§8)

Add to the serving-path list: `sqrt`, `pow`, `floor`, `sin`, `cos`, `atan`, `argmax`. Each is a
single standard ONNX operator. `lgamma`, `digamma`, `erfinv`, `erfc`, `gammainc` and `betainc`
stay forbidden as torch ops; D7 provides ONNX-safe replacements.

### D7. Special functions in `_math.py`

All built from arithmetic, `exp`, `log`, `log1p`, `expm1`, `sqrt`, `erf`, `cumsum`, `where`,
`clamp` and reductions. Series lengths are module constants, not user options. Measured in eager
torch against scipy (Appendix A); ONNX export and onnxruntime parity are verified when each is
implemented.

| Function | Method | Float32 accuracy (measured) |
|---|---|---|
| `lgamma(x)`, `x > 0` | Lanczos (g = 7, n = 9); `lgamma(x + 1) − log x` below 0.5 | rel 1.8e-6 |
| `stirling_rem(a)` = `lgamma(a) − Stirling(a)` | series in `1/a` for `a ≥ 10`, direct below | used only inside the next two |
| `gammainc(a, x)` (regularised lower) | centred prefactor `−a·φ(x/a) − ½ log 2πa − r(a)` with `φ(r) = r − 1 − log r` (`phi_ratio`: `log1p` near 1, a direct log below ½); vectorised power series for `a < 300`: 256 terms, one `log` per term ratio, `cumsum`, summed in log space; Wilson–Hilferty [4] for `a ≥ 300`; truncation guard (below) | abs ≤ 2.7e-6 for `a < 300`, ≤ 1.8e-5 above |
| `betainc(a, b, x, 1 − x)` (regularised) | same centred prefactor; positive series `₂F₁(a + b, 1; a + 1; x)`, 512 terms, built like `gammainc`'s, after the symmetry `I_x(a, b) = 1 − I_{1−x}(b, a)` when `x > ½`; Paulson's cube-root normal approximation [5], centred with `expm1`, when `h = ab/(a + b) > 1000`; truncation guard (decision Q7) | abs ≤ 2.5e-5 for `min(a, b) < 1e5`; ≤ 8.3e-5 above, the float32 floor of `y` |
| `ndtri(p)` | bisection on `Φ` (`erf`), 30 steps, symmetric in the tails | limited by `erf` saturation: §9 floor |
| `weibull_moments(k)` | `Γ(1 + 1/k)` via `lgamma`; variance via `expm1` of a ζ-series in `1/k` for `k ≥ 4` (no cancellation) | rel ≤ 2.5e-6 for all `k` |
| `student_t_ppf(q, df)` | pure Python `math`, because `df` is a hyper-parameter (§5): bisection on `asinh(t)` over `[−340, 340]`, 110 steps, on the float64 Student-t cdf from the `betainc` algorithm (decision Q8) | rel ≤ 3e-12, `df` from 0.3 to 1e6 |

- `betainc` takes `x` and `1 − x` separately, so callers that know `1 − x` exactly (Student-t
  `t²/(ν + t²)`, NegativeBinomial `μ/(r + μ)`) never round it.
- **One `log` per term ratio**: `log(x·(s + n)/(a + 1 + n))`, not `log x + log(s + n) −
  log(a + 1 + n)`. In float32, `log(s + n)` alone has an ulp of 1e-6 at `s = 1e6`, and `cumsum`
  adds those errors up over hundreds of terms.
- **Truncation guard**: when the last term is still above `1e-7` of the sum, the peak of the
  terms lies beyond the series length. That happens only far above the mean (more than 10
  standard deviations for `gammainc` with `a < 300`, more than 5 for `betainc` with
  `h ≤ 1000`), so the result is 1. Without the guard both functions return values near 0 there
  (Appendix A), which breaks brackets and the cdf of counts.
- Float64 inputs give about 1e-14 except where an approximation applies: Wilson–Hilferty (abs ≤
  1.8e-5 at `a = 300`, shrinking like `1/a`) and Paulson (≤ 1.7e-6 at `h = 1000`, shrinking like
  `1/h`).
- Graph cost: one `gammainc` is a `[..., 256]` tensor, one `betainc` a `[..., 512]` tensor plus
  the Paulson branch (`where` evaluates both). One bisection quantile with 30 steps costs 30 such
  evaluations. The user guide states this.

### D8. Quantile strategies (§9)

Every head uses exactly one, stated in §13:

1. **Closed form**: `z` from Python (`statistics.NormalDist`, or `math`) and elementwise ops on
   the distribution parameters. Includes piecewise forms with `where` (asymmetric Laplace,
   Bernoulli) and `clamp` (censored normal).
2. **`ndtri` form**: a closed form that needs `Φ⁻¹` of a level that depends on the distribution
   parameters (truncated normal, hurdle log-normal). Uses `_math.ndtri`.
3. **Bisection on an ONNX-safe cdf**, as in §9 today, extended:
   - may bisect in a transformed coordinate: `log y` for positive heads, `logit y` for `(0, 1)`;
   - **brackets**: component min/max for mixtures (as today); for positive heads with finite
     variance, the Cantelli bound `hi = μ + σ·√(q/(1 − q))`; for Gamma, `lo = θ·(q·Γ(k + 1))^{1/k}`
     (from `P(k, x) ≤ x^k/Γ(k + 1)`), times `1 − 1e-6`; for `(0, 1)`, the fixed logit bracket
     `[logit(1e-30), logit(1 − 1e-7)]`.
   - *Amended by design 0009*: the gamma family finds the root by safeguarded Newton and
     the beta family by safeguarded Halley, inside the same brackets (the beta bracket now
     ends at the least subnormal), with a fixed number of steps; mixtures and von Mises
     still bisect.
4. **Integer bisection** for counts: `Q(q) = min{k : F(k) ≥ q}`, bisection on integers between
   Cantelli brackets (floored and ceiled), `bisection_steps` iterations (30 covers ranges up to
   2³⁰). `F(k)` from `gammainc` (Poisson) or `betainc` (NegativeBinomial).

**Accuracy tiers** (replaces the single bisection bound of §9):

| Tier | Heads | `|F(Q(q)) − q|` for `q ∈ [1e-4, 1 − 1e-4]`, float32 and float64 (decision Q3) |
|---|---|---|
| exact | closed-form heads | rounding only |
| `erf` | `ndtri` form, bisection on `erf`-based cdfs | ≤ 1e-5 (as today) |
| special | Gamma, Beta, counts, Student-t mixtures, Dirichlet, VonMises | ≤ 1e-4 |

For counts the answer is an integer; when `q` lies within the tier tolerance of a jump `F(k)`,
`Q(q)` may be off by one. Tests use levels away from the jumps.

### D9. Sampling (§9)

- `transform_noise` may be **inverse-cdf sampling**: `base_noise` draws `U(0, 1)` and
  `transform_noise` applies the head's quantile function. It is ONNX-safe whenever the quantile
  is, so `noise_input=True` works for every head.
- `rsample` must have the distribution of `sample` and be differentiable. It may use a
  differentiable training-path formula for the same map (for example `torch.special.ndtri`
  instead of `_math.ndtri`); results agree within the quantile tier.
- Multi-part noise: each part declares its own trailing shape. `MultivariateNormalLowRank` uses
  `{"eps_factor": [..., rank], "eps_diag": [..., E]}`. §6 says parts are
  `[*sample_shape, B..., *part_shape]`.
- **Implicit reparameterisation** (decision Q4, §7): Gamma, Beta and Dirichlet have `rsample`,
  as in torch, TFP and NumPyro. Gamma uses `torch.distributions.Gamma(...).rsample(...,
  generator=)` (implicit gradients, available since torch 2.14). Beta and Dirichlet are built
  from log-space Gamma draws, as TFP does: `log G(a) = log G(a + 1) + log(U)/a`, then
  `sigmoid(log G₁ − log G₂)` or `softmax(log G)`, which does not underflow for small
  concentrations and supports `generator=` (torch's own `Beta.rsample` and
  `Dirichlet.rsample` do not). For these heads `sample` is `rsample` without gradients;
  `transform_noise(base_noise)` stays the ONNX-safe inverse cdf for serving and agrees with
  `sample` in distribution, not draw by draw. §9 states this exception.
- No `rsample` (`NotImplementedError`, documented) for discrete heads, VonMises, mixtures and
  hurdle heads: their samples are not differentiable in the distribution parameters, or no
  stable implicit gradient exists in torch.

### D10. Summaries (§14)

| Summary | Meaning | Heads |
|---|---|---|
| `mean`, `stddev`, `pNN` | as today; marginal for joint heads | most |
| `probs` | class probabilities, `[B..., *E, K]` | `IndependentCategorical` |
| `mode` | most probable class, `int64`, `[B..., *E]` | `IndependentCategorical` |
| `circular_stddev` | `√(−2 log(I₁(κ)/I₀(κ)))` | `IndependentVonMises` |

A head lists the summaries it supports; others raise `ValueError` listing them (as today).
`mean` and `stddev` raise `ValueError` when they do not exist (Cauchy; Student-t with small
`df`).

### D11. Exceptions to "every head" rules (§9)

- `cdf`: every head except nominal ones. `IndependentCategorical.cdf` raises
  `NotImplementedError`, because labels have no order.
- `to_torch`: heads without a `torch.distributions` equivalent raise `NotImplementedError`
  (asymmetric Laplace, Johnson SU, censored, hurdle and zero-inflated heads). Writing torch
  `Distribution` subclasses would re-implement `torch.distributions`, a non-goal (§1).

### D12. Hyper-parameters

New Python-valued hyper-parameters: `low`, `high` (truncated, censored; original units, at least
one given, `low < high`), `rank` (low-rank MVN), `num_categories`. Series lengths and switch
points stay private constants (D7).

## 4. Catalog

Defaults unless stated: `loc` is `real` / `location`, `scale` is `positive` / `scale`, `logits`
is `logits_softmax`, `gate_logits` is `logits_sigmoid`; shapes are `E` = `event_shape`.
"Std." is the standardisation kind (D3). "Ref." is the test reference.

### Group A (unchanged, already in §13)

`IndependentNormal`, `IndependentLaplace`, `IndependentLogNormal`, `IndependentStudentT`,
`IndependentMixtureNormal`, as specified in §13. One change (decision Q8):
`IndependentStudentT` no longer needs scipy. Its quantile constants come from
`_math.student_t_ppf`, and its cdf, `_math.betainc(ν/2, ½, ν/(ν + t²), t²/(ν + t²))` mirrored for
`t > 0`, is ONNX-safe. scipy stays a test reference only.

### Group B

| Head | Params | Std. | cdf | Quantile | Noise → sample | `rsample` | mean, stddev | Ref. |
|---|---|---|---|---|---|---|---|---|
| `IndependentLogistic` | `loc`, `scale` | affine | `sigmoid(z)` | `loc + scale·log(q/(1 − q))` | `ε = log(u/(1 − u))`; `loc + scale·ε` | yes | `loc`, `scale·π/√3` | scipy `logistic` |
| `IndependentGumbel` | `loc`, `scale` | affine | `exp(−exp(−z))` | `loc − scale·log(−log q)` | `ε = −log(−log u)`; `loc + scale·ε` | yes | `loc + γ·scale`, `scale·π/√6` | torch `Gumbel` |
| `IndependentCauchy` | `loc`, `scale` | affine | `½ + atan(z)/π` | `loc + scale·tan(π(q − ½))`, tan in Python | `ε = tan(π(u − ½))`; `loc + scale·ε` | yes | do not exist | torch `Cauchy` |
| `IndependentAsymmetricLaplace` | `loc`, `scale`, `asymmetry` (E, `positive_exp`, no role) | affine | piecewise `exp` | `p₀ = κ²/(1 + κ²)`; `q ≤ p₀`: `loc + scale·κ·log(q/p₀)`, else `loc − (scale/κ)·log((1 − q)(1 + κ²))` | `u ~ U(0,1)`; quantile | yes | `loc + scale(1/κ − κ)`, `scale·√(1 + κ⁴)/κ` | scipy `laplace_asymmetric(kappa)` |
| `IndependentJohnsonSU` | `loc`, `scale`, `skewness` (E, real, no role), `tailweight` (E, `positive_exp`, no role) | affine | `Φ(γ + δ·asinh((y − loc)/scale))` | `loc + scale·sinh((z_q − γ)/δ)` | `ε ~ N(0,1)`; same map | yes | closed form (Notes) | scipy `johnsonsu(a=γ, b=δ)` |
| `IndependentBernoulli` | `logits` (E, `logits_sigmoid`) | none | step | `[q > 1 − p]` | `u`; `[u > 1 − p]` | no | `p`, `√(p(1 − p))` | torch `Bernoulli` |

Notes:

- **Default summaries**: `mean`, `p50`, `p90`, except Cauchy (`p50`, `p90`) and Bernoulli
  (`mean`).
- **`IndependentAsymmetricLaplace`**: `loc` is the `p₀`-quantile, not the median. With `κ` fixed,
  the NLL is the pinball loss at level `p₀` up to scale, which links it to quantile regression
  (decision Q5: no fixed-level option in v1). All formulas were checked against scipy
  (Appendix A).
- **`IndependentJohnsonSU`**: `Y = loc + scale·sinh((Z − γ)/δ)` with `Z ~ N(0, 1)`. With
  `w = exp(1/δ²)`: `mean = loc − scale·√w·sinh(γ/δ)`,
  `var = ½·scale²·(w − 1)(w·cosh(2γ/δ) + 1)`. Positive `γ` gives negative skew. `asinh` is
  computed as `sign(t)·log1p(|t| + t²/(1 + √(1 + t²)))`. In float32, `mean` and `stddev`
  overflow when `tailweight < 0.107`; quantiles do not.
- **`IndependentBernoulli`**: `log_prob` is `−binary_cross_entropy_with_logits`. `safe_value` is 0.
  `init_bias_(proj, probs=0.3)` works through the alias.

### Group C

| Head | Params | Std. | Support | cdf | Quantile | Noise → sample | `rsample` | mean, stddev | Ref. |
|---|---|---|---|---|---|---|---|---|---|
| `IndependentWeibull` | `scale`, `concentration` (E, `positive_exp`, no role) | scale-only | `y > 0` | `−expm1(−(y/λ)^k)` | `λ·exp(log(c_q)/k)`, `c_q = −log1p(−q)` in Python | `u`; quantile | yes | `weibull_moments` (D7) | torch `Weibull` |
| `IndependentGamma` | `concentration` (E, `positive_exp`, no role), `scale` | scale-only | `y > 0` | `gammainc(k, y/θ)` | bisection in `log y`, Gamma bracket (D8) | `u`; quantile (serving); implicit sampler for `sample` (D9) | yes (implicit) | `kθ`, `√k·θ` | torch `Gamma(rate = 1/scale)` |
| `IndependentBeta` | `proportion` (E, `unit_interval`, no role), `concentration` (E, `positive_exp`, no role) | none | `0 < y < 1` | `betainc(pc, (1 − p)c, y, 1 − y)` | bisection in `logit y` | `u`; quantile (serving); log-space Gammas for `sample` (D9) | yes (implicit) | `p`, `√(p(1 − p)/(1 + c))` | torch `Beta` |
| `IndependentPoisson` | `rate` (E, `positive_exp`, `scale`) | scale-only (D3) | integers `≥ 0` | `1 − gammainc(⌊y⌋ + 1, λ)` | integer bisection | `u`; quantile | no | `λ`, `√λ` | torch `Poisson` |
| `IndependentNegativeBinomial` | `rate` (E, `positive_exp`, `scale`), `concentration` (E, `positive_exp`, no role) | scale-only (D3) | integers `≥ 0` | `betainc(r, ⌊y⌋ + 1, r/(r + μ), μ/(r + μ))` | integer bisection | `u`; quantile | no | `μ`, `√(μ + μ²/r)` | torch `NegativeBinomial(total_count = r, logits = log(μ/r))` |
| `IndependentCategorical(num_categories=K)` | `logits` (E, K) | none | `{0, …, K − 1}` | none (D11) | none | `u`; `min(Σ_j [cumsum(probs)_j < u], K − 1)` | no | none; summaries `probs`, `mode` | torch `Categorical` |
| `IndependentTruncatedNormal(low=, high=)` | `loc`, `scale` of the parent normal | affine | `[low, high]` | `(Φ(z) − Φ(α))/(Φ(β) − Φ(α))` | `ndtri` form: `loc + scale·Φ⁻¹(Φ(α) + q·Z)` | `u`; quantile | yes (`torch.special.ndtri`) | closed form (Notes) | scipy `truncnorm` |
| `IndependentCensoredNormal(low=, high=)` | `loc`, `scale` of the latent normal | affine | `[low, high]`, atoms at the bounds | `Φ(z)` inside, 1 at `high` | `clamp(loc + scale·z_q, low, high)` | `ε ~ N(0,1)`; `clamp(loc + scale·ε, low, high)` | yes | closed form (Notes) | scipy `norm` + formula |

Notes:

- **Default summaries**: `mean`, `p50`, `p90`; Categorical: `probs`.
- **`IndependentWeibull`**: the scale-only standardisation divides `y` and `scale` by
  `target_scale`. `safe_value` is `scale`.
- **`IndependentGamma`**: parameterised by `scale` (not `rate`) so that the role `scale` applies;
  `to_torch` passes `rate = 1/scale`. Float32 resolves `y` only above the float32 tiny value, so
  levels below `Q(1e-4)` of a Gamma with `concentration < 0.1` underflow (documented floor).
- **`IndependentBeta`**: mean-precision parameterisation of beta regression [1]:
  `α = proportion·concentration`, `β = (1 − proportion)·concentration` (decision Q1). `y` equal to 0 or
  1 has `log_prob = −inf`; the docs point to the usual `(y(n − 1) + ½)/n` squeeze. Float32
  cannot resolve `y` within `6e-8` of 1, so quantiles above that are rounding-limited. The cdf
  meets the special tier for every `concentration` (decision Q7); in float32, concentrations
  above 1e5 reach the floor set by the resolution of `y`.
- **`IndependentPoisson`, `IndependentNegativeBinomial`**: `rate` is the mean (NB2, as NumPyro's
  `NegativeBinomial2`); this differs from NumPyro's `GammaPoisson(concentration, rate)`, whose
  `rate` is the Gamma rate. `log_prob` uses `torch.lgamma` (training path). `safe_value` is 0.
- **`IndependentCategorical`**: `y` holds class indices of exact shape `[B..., *E]`. `mode` is
  `argmax(logits)`.
- **`IndependentTruncatedNormal`**: `α = (low − loc)/scale`, `β = (high − loc)/scale`,
  `Z = Φ(β) − Φ(α)`. `mean = loc + scale·(φ(α) − φ(β))/Z`,
  `var = scale²·(1 + (αφ(α) − βφ(β))/Z − ((φ(α) − φ(β))/Z)²`. `log Z` uses `log_ndtr` and the
  tail symmetry on the training path. In float32 the serving cdf saturates when the interval lies
  beyond about 5 standard deviations from `loc` (no `erfc`), which the docs state.
  `safe_value` is `clamp(loc, low, high)`.
- **`IndependentCensoredNormal`** (Tobit): `y == low` contributes `log Φ(α)`, `y == high`
  contributes `log Φ(−β)`, other `y` the normal density. The comparison is exact, so users pass
  clipped data. `mean = low·Φ(α) + high·Φ(−β) + Z·m_T`;
  `var = Φ(α)(low − m)² + Φ(−β)(high − m)² + Z·(v_T + (m_T − m)²)` (centred), with `m_T`, `v_T`
  the truncated-normal moments above.

### Group D

| Head | Params | Std. | Quantile | Noise → sample | `rsample` | Ref. |
|---|---|---|---|---|---|---|
| `MultivariateNormalTriL` | `loc` (E), `scale_tril` (E, E, `lower_cholesky`, `scale`) | affine | marginal closed form, `σᵢ = ‖Lᵢ‖` | `ε ~ N(0, I)`; `loc + L ε` | yes | torch `MultivariateNormal(scale_tril)` |
| `MultivariateNormalLowRank(rank=R)` | `loc` (E), `cov_factor` (E, R, real, `scale`), `scale_diag` (E) | affine | marginal closed form, `σᵢ = √(Σ_r W²ᵢᵣ + dᵢ²)` | `{"eps_factor", "eps_diag"}`; `loc + Wε_f + d ⊙ ε_d` | yes | torch `LowRankMultivariateNormal(cov_diag = d²)` |
| `MixtureMultivariateNormalDiag(num_components=K)` (joint over the last dim) | `logits` (K, one set per vector), `loc`, `scale` (E, K) | affine | marginal: bisection, component min/max bracket | `{"u": [..., *E[:-1]], "eps": [..., *E]}`; one component per vector, then `loc_k + scale_k·ε` | no | torch `MixtureSameFamily(Categorical, Independent(Normal, 1))` |
| `IndependentHurdleLogNormal` | `gate_logits`, `loc`, `scale` (of `log y` for `y > 0`) | affine on `log y`, `y > 0` only | `q ≤ π`: 0, else `exp(loc + scale·Φ⁻¹((q − π)/(1 − π)))` (`ndtri` form) | `u`; quantile | no | formula |
| `IndependentHurdleGamma` | `gate_logits`, `concentration` (`positive_exp`), `scale` | scale-only, `y > 0` only | `q ≤ π`: 0, else Gamma quantile of `(q − π)/(1 − π)` | `u`; quantile | no | formula |
| `IndependentZeroInflatedPoisson` | `gate_logits`, `rate` (`positive_exp`, `scale`) | scale-only | integer bisection on `π + (1 − π)F(k)` | `u`; quantile | no | formula |
| `IndependentZeroInflatedNegativeBinomial` | `gate_logits`, `rate` (`positive_exp`, `scale`), `concentration` (`positive_exp`) | scale-only | as above | `u`; quantile | no | formula |
| `IndependentMixtureLaplace`, `…Logistic`, `…LogNormal`, `…StudentT(df=)` (`num_components=K`) | `logits`, `loc`, `scale` (E, K) | affine (LogNormal: on `log y`) | bisection, component min/max bracket | `{"u", "eps"}`, as `IndependentMixtureNormal` | no | torch `MixtureSameFamily` (scipy for Logistic) |
| `Dirichlet` (`event_shape = (..., K)`, joint over the last dim) | `concentration` (E, `positive_exp`, no role) | none | marginal: bisection on `Beta(αᵢ, α₀ − αᵢ)` | serving: per-component Gamma inverse cdf, normalised; `sample`: `softmax` of log-space Gammas (D9) | yes (implicit) | torch `Dirichlet` |
| `IndependentVonMises` | `loc` (E, real, no role), `concentration` (E, `positive_exp`, no role) | none | circular, bisection on `(loc − π, loc + π]` | `u`; quantile | no | torch `VonMises` |

Notes:

- **Default summaries**: MVN: `mean`, `stddev`, `p50`, `p90` (marginal); hurdle and
  zero-inflated heads and mixtures, joint or not: `mean`, `p50`, `p90`; Dirichlet: `mean`;
  VonMises: `mean`.
- **MVN heads** (D5): `event_shape` is one int `E ≥ 2`. For `scale_tril`, the role `scale`
  multiplies row `i` by `target_scale[i]` (the §7 rule that appends trailing size-1 dims gives
  exactly this). The raw size of `MultivariateNormalTriL` is `E + E(E + 1)/2`, so the user guide
  recommends `MultivariateNormalLowRank` above `E ≈ 30`. `safe_value` is `loc`.
- **`MixtureMultivariateNormalDiag`** (decision Q6): a mixture over the whole vector with
  diagonal components, the mixture density network of [2]. `log_prob` is
  `logsumexp_k(log π_k + Σᵢ log N(yᵢ | μᵢₖ, σᵢₖ))`. Each margin is a mixture of normals with the
  shared weights, so `cdf`, `quantile` and the exact bracket are those of
  `IndependentMixtureNormal`. Per-element masks are exact: masked elements leave the sum over
  `i`. The raw size is `K(1 + 2E)`. `safe_value` is `loc[..., 0]`. Full-covariance components
  are left out: their raw size is `K(E + E(E + 1)/2)`, and more diagonal components approximate
  them.
- **Hurdle heads**: `π = sigmoid(gate_logits)` is `P(y = 0)`. Continuous bases have no mass at
  0, so hurdle and zero-inflated coincide; the name "hurdle" is used for them. Moments are
  centred: `var = (1 − π)·Var X + π(1 − π)·(E X)²`.
- **Zero-inflated counts**: zeros come from the gate or the base. ZIP: `mean = (1 − π)λ`,
  `var = (1 − π)λ(1 + πλ)`; ZINB: `var = (1 − π)μ(1 + μ/r + πμ)`.
- **Mixtures of other families** share a private base with `IndependentMixtureNormal` (file
  `layers/heads/_mixture.py`). Each component cdf must be ONNX-safe: Laplace and Logistic in
  closed form, LogNormal via `erf` in `log y`, Student-t via `betainc(ν/2, ½, ·, ·)` with
  constant `ν`. The bracket of §13 stays exact for any continuous components. `safe_value` is
  the first component's location (LogNormal: `exp(loc[..., 0].clamp(-80, 80))`).
- **`Dirichlet`**: `y` must be positive and sum to 1 within `1e-6·K` on the last dim. Sampling
  through Gamma inverse cdfs (serving, `transform_noise`) is ONNX-safe but costly; the docs say
  so.
- **`IndependentVonMises`**: `log_prob = κ·cos(y − μ) − log 2π − log(i0e(κ)) − κ` (training
  path). The ONNX-safe cdf uses the series `Σₙ (Iₙ(κ)/I₀(κ))·sin(n(y − μ))/n`, with Bessel
  ratios from a fixed-length backward recurrence, and a wrapped-normal approximation for large
  `κ`; this needs a prototype before implementation. `mean` is `loc` wrapped to `[−π, π)` using
  `atan` and `where` (ONNX has no `atan2`). `y` outside `[−π, π)` is out of support.

## 5. Milestones

Each head is one `feat(heads)` commit with its §13 entry, tests, docstring, API entry, user-guide
section and gallery updates (AGENTS.md, "Adding a layer"; §9 lists the pages). A milestone is
merged when the suite, the examples and the docs build pass.

1. **M1 — base and group A**: package skeleton (`pyproject.toml` with `pre-commit` in `[dev]`),
   Sphinx skeleton (`conf.py`, glossary, API pages), `DistributionHead`, `ParamSpec`,
   constraints, standardisation, `NLLLoss`, `export_onnx`; then Normal, Laplace, LogNormal,
   StudentT (with scipy, as §13 states today), MixtureNormal.
2. **M2 — group B**: `logits_sigmoid`; Logistic, Gumbel, Cauchy, AsymmetricLaplace, JohnsonSU,
   Bernoulli.
3. **M3 — special functions and group C**: `_math.lgamma`, `gammainc`, `betainc`, `ndtri`,
   `weibull_moments`, `student_t_ppf`, each tested against scipy and through an ONNX
   round-trip; scale-only standardisation, integer targets, quantile tiers, new summaries;
   StudentT moves to `_math` (decision Q8); then Weibull, Gamma, Beta (`unit_interval`),
   Poisson, NegativeBinomial, Categorical, TruncatedNormal, CensoredNormal.
4. **M4 — group D**: mixtures of other families; hurdle and zero-inflated heads; joint heads
   (MVN TriL with `lower_cholesky`, MVN LowRank, `MixtureMultivariateNormalDiag`, Dirichlet);
   VonMises after its prototype.

## 6. Questions

All nine are decided; §7 gives the evidence for each.

| # | Question | Decision |
|---|---|---|
| Q1 | Beta parameterisation | **decided** (§7): `proportion` (`unit_interval`) + `concentration` (`positive_exp`) |
| Q2 | Statistic for scale-only `estimate_target_stats_` | **decided** (§7): arithmetic mean of observed `y` |
| Q3 | Tier "special" tolerance | **decided** (§7): `|F(Q(q)) − q| ≤ 1e-4` in float32 and float64 |
| Q4 | `rsample` for Gamma, Beta, Dirichlet | **decided** (§7): yes, implicit reparameterisation in v1 |
| Q5 | Fixed-level asymmetric Laplace (`quantile=τ`, like NumPyro's `AsymmetricLaplaceQuantile`) | **decided** (§7): not in v1 |
| Q6 | Joint mixture density network (shared weights across the event, Bishop 1994 [2]) | **decided** (§7): add `MixtureMultivariateNormalDiag` in M4 |
| Q7 | `betainc` for large shape values (large counts in NegativeBinomial, very concentrated Beta) | **decided** (§7): swap at `x > ½`, truncation guard, Paulson branch for `h > 1000` |
| Q8 | Student-t without scipy | **decided** (§7): `_math.student_t_ppf` in pure Python, ONNX-safe cdf; `[stats]` only for tests |
| Q9 | Names `rate` (count mean), `proportion`, `scale_diag` | **decided** (§7): as proposed |

## 7. Decisions

Each decision compares what `torch.distributions` (2.15.0), TFP (0.25.0) and NumPyro (0.22.0)
implement, then picks the option that trains most stably and deploys most simply. Experiments
are in Appendix B.

### Q1 — Beta: `proportion` (`unit_interval`) and `concentration` (`positive_exp`)

| Library | Distribution parameters | Notes from the source |
|---|---|---|
| torch | `Beta(concentration1, concentration0)` | built on `Dirichlet`; `log_prob` stacks `[y, 1 − y]`; `lgamma(a) + lgamma(b) − lgamma(a + b)` loses absolute precision in float32 for large `a + b` |
| TFP | `Beta(concentration1, concentration0)` | `xlog1py` for `log(1 − y)`; `lbeta` cancels the large Stirling terms explicitly, as our centred prefactor does |
| NumPyro | `Beta(concentration1, concentration0)`, `BetaProportion(mean, concentration)` | `BetaProportion` maps to `α = μφ`, `β = (1 − μ)φ` and cites [1] |

Beta regression with an MLP, four links, 5 seeds (Appendix B, E1). With precision `φ ∈ [3, 20]`
all four reach the same test NLL. With `φ ∈ [3, 500]`, lr 1e-3:

| Link | Excess test NLL | Steps to < 0.05 | Max gradient norm |
|---|---|---|---|
| `α, β` softplus (torch-style) | 0.126 ± 0.008 | never | 2.4 |
| `α, β` exp | 0.034 ± 0.009 | 880 | 25.8 |
| `μ` sigmoid, `φ` softplus | 0.049 ± 0.009 | 1675 (4 of 5 runs) | 104.9 |
| **`μ` sigmoid, `φ` exp** | **0.024 ± 0.003** | **800** | **13.4** |

**Decision**: `proportion` + `concentration` with a log link. It trains best and with half the
gradient norm of the next option. It is also the simplest to deploy: `proportion` is the mean,
`init_bias_(proportion=y.mean())` is meaningful, and `to_torch` is one line. The softplus links
fail because the network must output values up to 500 linearly, while the log link needs
`log 500 ≈ 6`. This generalises: unitless positive distribution parameters use `positive_exp`
(D2).

### Q2 — scale-only standardisation: `target_scale = mean(y)`

None of the three libraries standardises targets: all expect users to rescale `y` themselves,
which Kleros forbids (§4.5). So the choice is decided by experiment (E2): Gamma regression with
`y` scaled by `c ∈ {1e-3, 1, 1e4}` and Poisson regression with mean counts `c ∈ {0.5, 50, 5000}`,
3 seeds.

| `target_scale` | Gamma, `c = 1e4` (softplus link) | Poisson, `c = 0.5` | Poisson, `c = 5000` (log link) |
|---|---|---|---|
| none (1) | 31.4 (fails) | 0.006 | 0.945 |
| **mean** | **0.021** | **0.006** | **0.078** |
| geometric mean | 0.019 | undefined (zeros) | undefined |
| median | 0.019 | diverged 3/3 (median = 0) | 0.079 |
| std | 0.021 | 0.006 | 0.077 |

(Excess test NLL over the true model, nats.) Without standardisation, large magnitudes fail. With
it, every statistic gives the same Gamma result at every `c`, as scale equivariance predicts.
**Decision**: the mean. It is defined for data with zeros (median and geometric mean are not), it
does not fail on constant data (std does), and it makes the standardised mean 1, so
`init_bias_(rate=1)` or `init_bias_(scale=1/k)` starts at the right level. DeepAR uses the same
mean scaling for counts [3].

The same experiment shows that the log link trains count rates better at large counts (Poisson
`c = 5000`: 0.078 with `exp`, 0.176 with softplus), hence `positive_exp` for `rate`.

### Q3 — accuracy tier "special": `|F(Q(q)) − q| ≤ 1e-4`, float32 and float64

| Implementation (float32) | `gammainc`, `a = 1e3` | `gammainc`, `a = 1e5` | `betainc`, `(2000, 3000)` | ONNX-safe |
|---|---|---|---|---|
| torch `special.gammainc` (Cephes) | 8.0e-7 | 9.2e-6 | — (torch has no `betainc`) | no |
| JAX `scipy.special` (used by NumPyro) | 3.2e-4 | 4.5e-2 | 4.2e-4 | no |
| TFP (`tf.math.igamma`, `tf.math.betainc`) | not measured | not measured | not measured | no |
| **Kleros `_math` (D7)** | **5.5e-6** | **4.8e-6** | **2.3e-6** | **yes** |

(Max abs error over `x ∈ [Q(1e-4), Q(1 − 1e-4)]`, with the D7 algorithms as decided in Q7. TFP
was not measured: its JAX substrate does not import with JAX 0.12.) No reference library has an
ONNX-safe incomplete gamma or beta. Ours is worse than torch's Cephes but better than what NumPyro
gets in float32 at large shape values. **Decision**: a tolerance of 1e-4 for both dtypes, which
leaves a factor 4 over the worst measured error (2.5e-5, away from the float32 floor of `y`) for
onnxruntime differences. Float64 does not tighten it, because the Wilson–Hilferty branch
(`a ≥ 300`) and the Paulson branch (Q7) are limited to about 2e-5 by the approximation, not by
rounding. The tolerance is far below what calibration can detect: a cdf shift of 1e-4 needs
about 10⁸ observations to show in a PIT histogram. Eager and ONNX use the same `_math` code,
so the exported graph matches eager results; using torch's Cephes in eager mode would break
that.

### Q4 — `rsample` for Gamma, Beta, Dirichlet: yes, by implicit reparameterisation

| Library | Gamma | Beta | Dirichlet |
|---|---|---|---|
| torch | `rsample(generator=)`; implicit gradient (`_standard_gamma`) | `rsample` via `Dirichlet`, no `generator` | `rsample` via `_sample_dirichlet`, no `generator` |
| TFP | `FULLY_REPARAMETERIZED`, implicit partials; log-space draws on XLA | `sigmoid(log G₁ − log G₂)` from log-space Gammas | from Gammas |
| NumPyro | `reparametrized_params = ["concentration", "rate"]` (`jax.random.gamma`) | from `Dirichlet` | `jax.random.dirichlet`, clipped to `[tiny, 1 − eps]` |

Checks in torch 2.15 (E4): the gradients are correct (`dE[X]/da = 1.000` and
`dE[log X]/da` = trigamma within Monte Carlo error, for `a` from 0.05 to 50); `Gamma.rsample`
compiles with `torch.compile(fullgraph=True)` and runs on MPS; `generator=` exists since torch
2.14. Log-space Gamma draws pass a KS test against `scipy.stats.loggamma` for `a` down to 0.002,
where torch's `Beta.sample` is biased (`P(X < 1e-10)` = 0.451 against the exact 0.478).
**Decision**: `rsample` in v1 (D9), built on the public `torch.distributions.Gamma.rsample`
plus the log-space construction for Beta and Dirichlet. It enables sample-based losses (for
example CRPS) for these heads at no serving cost, since serving keeps the inverse-cdf
`transform_noise`.

### Q5 — fixed-level asymmetric Laplace: not in v1

| Library | Asymmetric Laplace |
|---|---|
| torch | none |
| TFP | none |
| NumPyro | `AsymmetricLaplace(loc, scale, asymmetry)`; `AsymmetricLaplaceQuantile(loc, scale, quantile)`, the likelihood of Bayesian quantile regression [7] |

With `asymmetry` fixed to `κ = √(τ/(1 − τ))`, `loc` is the τ-quantile and the NLL is
`log scale` plus the pinball loss of [6] divided by `scale·√(τ(1 − τ))`, up to a constant. E7 fits the 0.9-quantile of
`y = sin x₀ + σ(x)·ε` with right-skewed log-normal noise, 3 seeds:

| Model | Mean abs error of the 0.9-quantile | Coverage `P(y ≤ q̂)` |
|---|---|---|
| **`IndependentAsymmetricLaplace`, `asymmetry` learned, `quantile(0.9)`** | **0.127** | 0.902 |
| fixed-level ALD (`loc`, `scale`) | 0.153 | 0.892 |
| pinball loss on a point output, no head | 0.146 | 0.894 |
| `IndependentNormal`, `quantile(0.9)` | 0.206 | 0.909 |

**Decision**: no `quantile=` option in v1. The fixed-level head is the pinball-loss estimator
with a learned weight `1/scale`, and E7 shows the same accuracy, so it adds nothing over a loss
that needs no head. Worse, its other quantiles, its cdf and its samples follow a shape fixed by
τ, not learned, so everything it serves except the τ-quantile is wrong. The head with a learned
`asymmetry` already gives the most accurate 0.9-quantile here. If users ask for it later, it is
a constructor option `quantile=τ` that drops `asymmetry` from `param_specs()`, so the default
layout does not change.

### Q6 — joint mixture density network: `MixtureMultivariateNormalDiag` in M4

| Library | Mixture over a vector |
|---|---|
| torch | `MixtureSameFamily(Categorical, Independent(Normal, 1))`, by composition |
| TFP | `MixtureSameFamily(Categorical, MultivariateNormalDiag)` |
| NumPyro | `MixtureSameFamily`, as torch |

All three build it by composition; none maps a network output to it. E8 fits `y ∈ R²` with two
modes at `±(m(x), m(x))`, 3 seeds:

| Head, `K = 2` | Excess test NLL (nats per vector) |
|---|---|
| **joint mixture, diagonal components** | **0.038 ± 0.015** |
| per-element mixture (`IndependentMixtureNormal(event_shape=2)`) | 0.722 ± 0.016 |

The per-element mixture loses about `log 2 = 0.693` nats, the mutual information between the
two elements: it puts mass on four modes instead of two. No head of the catalog can fit this
data. **Decision**: add the joint head (Group D). D5 already gives its rules, and its margins are
mixtures of normals, so cdf, quantile, bracket and serving cost are those of
`IndependentMixtureNormal`. Full-covariance components are deferred, because their raw size grows
with `E²`.

### Q7 — `betainc` for large shape values: Paulson branch, plus two fixes

| Library | Incomplete beta | ONNX-safe |
|---|---|---|
| torch | none (`torch.special` has no `betainc`) | — |
| TFP | `tf.math.betainc` (not measured, as in Q3) | no |
| NumPyro | `jax.scipy.special.betainc`: 4.2e-4 at `(2000, 3000)` in float32 (Q3) | no |

Measuring the whole `(a, b)` plane from 0.1 to 1e6 (E5) showed that the proposal's claim, "abs ≤
1.3e-5 for `a + b ≤ 5000`", was wrong. Its test cases had missed two defects:

1. **Swap rule.** The Numerical Recipes rule `x > (a + 1)/(a + b + 2)` suits the continued
   fraction, not the series: when one shape value is small, the swapped series converges like
   `(1 − x)ⁿ`, with `1 − x` close to 1. The error was 5.9e-2 at `(2, 1000)` and 0.28 at
   `(5, 1e5)`, both common in NegativeBinomial cdfs. Swapping at `x > ½` bounds the ratio of
   the tail terms by ½.
2. **Far tails.** Far above the mean, the terms peak beyond the series length, and both
   `betainc` and `gammainc` returned values near 0 instead of 1. `gammainc(0.1, 107)` had error
   1.0 in float32. Brackets and count cdfs evaluate exactly these points. The truncation guard
   (D7) returns 1 there.

When both shape values are large (`h = ab/(a + b) > 1000`), the series needs more than 512
terms, because its terms decay over a width of about `√h`. The options, as max abs error in
float64 to isolate the algorithm:

| Option | `(1e4, 1e4)` | `(1e5, 1e5)` | `(1e6, 1e6)` | Graph |
|---|---|---|---|---|
| series, 512 terms | 1.7e-4 | 1.3e-1 | 3.6e-1 | — |
| series, 2048 terms | 3.0e-13 | 2.6e-6 | 7.4e-2 | 4× larger |
| **Paulson's approximation [5], centred** | **2.5e-7** | **2.5e-8** | **2.5e-9** | about 20 ops |

**Decision**: the series (swap at `x > ½`, guard) for `h ≤ 1000` and Paulson's approximation
above. Paulson treats `Beta(a, b)` through `F(2a, 2b)` with the Wilson–Hilferty cube root, so
its error shrinks like `1/h` while the series cost grows like `√h`. Writing its numerator with
`expm1` removes the `1 − 1` cancellation. Over the grid of E5 the worst error is 2.5e-5 in
float32 for `min(a, b) < 1e5`, 8.3e-5 at `(1e5, 1e6)` (the float32 floor of `y`), and 1.7e-6 in
float64. Over the whole interval `x ∈ [1e-30, 1 − 1e-30]` it is 6.1e-5 in float32 (after
subtracting the effect of rounding `x`) and 3.4e-6 in float64. All of these are within the
special tier.

### Q8 — Student-t without scipy: yes

| Library | Student-t cdf | Student-t quantile |
|---|---|---|
| torch | none: `cdf` raises `NotImplementedError` | none: `icdf` raises `NotImplementedError` |
| TFP | `tf.math.betainc` | not checked |
| NumPyro | `0.5·(1 + sign(z) − sign(z)·betainc(ν/2, ½, ν/(ν + z²)))` | none |

None of these is ONNX-safe.

§13 today takes the quantile constants from `scipy.stats.t.ppf` and computes the research cdf
with scipy. With D7, both come from `_math` (E6):

- Quantile constants by float64 bisection on `asinh(t)`, 110 steps: relative error ≤ 3e-12
  against `scipy.stats.t.ppf` for `df` from 0.3 to 1e6 and levels from 1e-4 to `1 − 1e-4`, far
  inside the `rtol=1e-6` of reference tests. Bisection on `t` or `atan(t)` loses relative
  accuracy in the tails (1.4e-4 at `df = 0.3`); the bracket `±340` keeps `t²` finite.
- ONNX-safe cdf: max abs error 8.9e-7 in float32 and 5.6e-11 in float64.

**Decision**: `_math.student_t_ppf` in pure Python, because a constant of the hyper-parameter
`df` must not be traced into an exported graph (§5); it mirrors the torch `betainc`, and tests
compare the two. The cdf moves to the serving path, which Student-t mixtures (M4) and
calibration in ONNX need. `IndependentStudentT` no longer needs `[stats]`; scipy stays a test
reference.

### Q9 — names `rate`, `proportion`, `scale_diag`: as proposed

| Name | torch | TFP | NumPyro | Reason |
|---|---|---|---|---|
| `rate`, the mean count | `Poisson(rate)`, the mean | `Poisson(rate)` | `Poisson(rate)`; `GammaPoisson(rate)` is the Gamma rate | torch's meaning; one name for every count head, so the role `scale` and `init_bias_(rate=...)` read the same everywhere. The NegativeBinomial docstring states the difference from `GammaPoisson` |
| `proportion` | — | — | `BetaProportion(mean)` | `mean` is reserved (D1) |
| `scale_diag` | `cov_diag`, a variance | `scale_diag`, a standard deviation | `cov_diag` | a standard deviation has the role `scale` like every other scale; `to_torch` passes `cov_diag = scale_diag²` |

`cov_factor` keeps torch's name. **Decision**: the names as proposed.

## 8. Usage

These snippets use the API of `SPEC.md` plus this document. They are not runnable until their
milestone lands; then each becomes a doctest or a gallery script (§9). `x`, `y`, `y_train` and
`counts` are tensors of the shapes in the comments, and `model` ends in `proj` and `head` as in
`SPEC.md` §3.

**Group B: skewed residuals, closed-form quantiles**

```python
import torch.nn as nn
import kleros

head = kleros.layers.IndependentJohnsonSU(event_shape=1).estimate_target_stats_(y_train)
proj = nn.Linear(64, head.input_size)                  # 4 distribution parameters per element
model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), proj, head)
loss_fn = kleros.losses.NLLLoss(head)

params = model(x)            # {"loc", "scale", "skewness", "tailweight"}, each [B, 1]
loss = loss_fn(params, y)    # y: exactly [B, 1]
head.quantiles(params, (0.05, 0.5, 0.95))              # [B, 1, 3]
```

**Group B: binary targets**

```python
head = kleros.layers.IndependentBernoulli(event_shape=1)   # no standardisation
proj = nn.Linear(64, head.input_size)
head.init_bias_(proj, probs=0.3)                       # the probs alias of logits (D2)
head.mean(model(x))                                    # P(y = 1), [B, 1]
```

**Group C: positive targets, scale-only standardisation**

```python
head = kleros.layers.IndependentGamma(event_shape=1).estimate_target_stats_(y_train)
head.target_scale            # mean of y_train; there is no target_loc (D3)
proj = nn.Linear(64, head.input_size)
head.init_bias_(proj, concentration=2.0, scale=head.target_scale / 2)   # mean = target_scale
params = model(x)            # {"concentration": [B, 1], "scale": [B, 1]}
head.rsample(params, (16,))  # [16, B, 1], differentiable (D9), e.g. for a CRPS loss
```

**Group C: proportions**

```python
head = kleros.layers.IndependentBeta(event_shape=1)    # y in (0, 1); no standardisation
proj = nn.Linear(64, head.input_size)
head.init_bias_(proj, proportion=y_train.mean(), concentration=10.0)
params = model(x)            # {"proportion": [B, 1], "concentration": [B, 1]}
```

**Group C: counts**

```python
head = kleros.layers.IndependentNegativeBinomial(event_shape=1).estimate_target_stats_(counts)
params = model(x)            # {"rate": [B, 1], "concentration": [B, 1]}, rate = mean count
loss = kleros.losses.NLLLoss(head)(params, counts)     # integer counts, any dtype
head.quantiles(params, (0.5, 0.9))                     # integer-valued, [B, 1, 2]
```

**Group C: classes, bounds and censoring**

```python
head = kleros.layers.IndependentCategorical(event_shape=(), num_categories=5)
kleros.serving.export_onnx(model, x[:8], "classifier.onnx", summaries=("probs", "mode"))
# ONNX outputs: "probs" [B, 5] and "mode" [B] (int64); Categorical has no quantiles (D11)

head = kleros.layers.IndependentCensoredNormal(event_shape=1, low=0.0, high=100.0)
# y equal to 0.0 or 100.0 counts as "at or beyond the bound": pass the clipped readings as they are
```

**Group D: joint heads**

```python
head = kleros.layers.MixtureMultivariateNormalDiag(event_shape=2, num_components=3)
params = model(x)            # {"logits": [B, 3], "loc": [B, 2, 3], "scale": [B, 2, 3]}
head.log_prob(params, y)     # [B]: one joint density per vector (D5)
head.quantile(params, 0.9)   # [B, 2]: per-margin quantiles

head = kleros.layers.MultivariateNormalLowRank(event_shape=50, rank=4).estimate_target_stats_(y_train)
noise = head.base_noise(params, (100,))     # {"eps_factor": [100, B, 4], "eps_diag": [100, B, 50]}
samples = head.transform_noise(params, noise)          # [100, B, 50]
```

**Serving with drawn noise**

```python
kleros.serving.export_onnx(
    model, x[:8], "beta.onnx", quantiles=(0.1, 0.5, 0.9), noise_input=True,
)
# input "noise": U(0, 1) of shape [S, B, 1]; output "sample" by the inverse cdf (D9)
```

## 9. Documentation and examples

Every head ships with the three kinds of pages of AGENTS.md ("Documentation"). This section fixes
what each page says, so that docs land with the code and none is written as an afterthought.

**Docstrings** follow the AGENTS.md template. For the heads of this document, Notes always give:
the density or mass function; each distribution parameter with its constraint and link (D2); the
support (D4); the standardisation kind (D3); when `mean` and `stddev` exist; the quantile
strategy and its accuracy tier (D8); whether `rsample` exists and how (D9); the summaries
(D10); exceptions (D11); and the float32 floors this document states (Gamma with
`concentration < 0.1`, Beta near 1, TruncatedNormal beyond 5 standard deviations, JohnsonSU
moments for `tailweight < 0.107`). Examples run as doctests with a fixed seed and show shapes.

**User guide** (`docs/user_guide/`), one page per topic or family:

| Page | Content | Sources here |
|---|---|---|
| `choosing_a_head.rst` | a decision table from the target (real, positive, `(0, 1)`, counts, classes, bounded, censored, many zeros, vectors, angles) to the head | §1, §4 |
| `standardisation.rst` | affine, scale-only and none; why counts scale only `rate` | D3, Q2 |
| `links.rst` | constraints as inverse links; `positive` against `positive_exp` | D2, Q1 |
| `quantiles.rst` | the four strategies, the accuracy tiers, graph cost, float32 floors | D7, D8, Q3, Q7 |
| `sampling.rst` | noise, inverse-cdf sampling, implicit reparameterisation | D9, Q4 |
| `joint_heads.rst` | joint `log_prob` against marginal summaries; masks; calibration per margin | D5, Q6 |
| one page per family group | real-valued (A, B), positive, proportions, counts and zero-inflation, classes, bounded and censored, mixtures, multivariate, circular | §4 notes |

**Gallery** (`examples/`), each a complete task that compares alternatives:

| Script | Task | Compares | Milestone |
|---|---|---|---|
| `plot_heavy_tails.py` | regression with outliers | Normal, Student-t, Laplace: NLL and PIT histograms | M1 |
| `plot_mixture_normal.py` | bimodal regression | Normal against MixtureNormal | M1 |
| `plot_onnx_export.py` | export and serve in onnxruntime | eager against ONNX summaries and noise samples | M1 |
| `plot_skewed_noise.py` | skewed residuals | Normal, AsymmetricLaplace, JohnsonSU (the setting of E7) | M2 |
| `plot_binary_calibration.py` | binary classification | Bernoulli reliability diagram; `init_bias_(probs=...)` | M2 |
| `plot_positive_targets.py` | durations and amounts | LogNormal, Gamma, Weibull; scale-only standardisation | M3 |
| `plot_beta_regression.py` | proportions | the four links of E1 (reproduces Q1) | M3 |
| `plot_count_regression.py` | overdispersed counts | Poisson against NegativeBinomial; mean scaling (E2) | M3 |
| `plot_censored_targets.py` | clipped sensor readings | Normal on clipped `y`, TruncatedNormal, CensoredNormal | M3 |
| `plot_multiclass.py` | classification | Categorical `probs` and `mode` summaries | M3 |
| `plot_zero_inflated.py` | intermittent demand | NegativeBinomial, ZINB, HurdleLogNormal | M4 |
| `plot_multivariate.py` | correlated targets | independent Normal, MVN TriL, MVN LowRank | M4 |
| `plot_mixture_density_network.py` | multimodal 2-D targets | per-element against joint mixture (reproduces E8) | M4 |
| `plot_compositions.py` | shares that sum to 1 | Dirichlet | M4 |
| `plot_wind_direction.py` | angles | Normal on angles against VonMises | M4 |

**API reference** (`docs/api/`): every head in the `kleros.layers` autosummary page and every new
constraint in `kleros.constraints`. **Glossary**: the new terms joint head, scale-only
standardisation, accuracy tier, inverse-cdf sampling and implicit reparameterisation join
`SPEC.md` §2 and `docs/glossary.rst` in M3 and M4, when the code that uses them lands.

## References

1. Ferrari, S. and Cribari-Neto, F. (2004). Beta regression for modelling rates and
   proportions. *Journal of Applied Statistics* 31(7), 799–815. doi:10.1080/0266476042000214501
2. Bishop, C. M. (1994). Mixture density networks. Technical report NCRG/94/004, Aston
   University.
3. Salinas, D., Flunkert, V., Gasthaus, J. and Januschowski, T. (2020). DeepAR:
   probabilistic forecasting with autoregressive recurrent networks. *International Journal
   of Forecasting* 36(3), 1181–1191. doi:10.1016/j.ijforecast.2019.07.001
4. Wilson, E. B. and Hilferty, M. M. (1931). The distribution of chi-square. *Proceedings of
   the National Academy of Sciences* 17(12), 684–688. doi:10.1073/pnas.17.12.684
5. Paulson, E. (1942). An approximate normalization of the analysis of variance distribution.
   *Annals of Mathematical Statistics* 13(2), 233–235. doi:10.1214/aoms/1177731608
6. Koenker, R. and Bassett, G. (1978). Regression quantiles. *Econometrica* 46(1), 33–50.
   doi:10.2307/1913643
7. Yu, K. and Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability
   Letters* 54(4), 437–447. doi:10.1016/S0167-7152(01)00124-9

## Appendix A — Measurements

Prototypes in eager torch 2.15.0 (float32 unless stated), against scipy 1.18.1, over
`x ∈ [Q(1e-4), Q(1 − 1e-4)]` (400 points plus the level points).

**Closed forms (float64, max abs error vs scipy)**: asymmetric Laplace quantile 4.4e-16;
Johnson SU mean, std and quantile 2.7e-16; Gumbel 0; Logistic 2.2e-16; Cauchy quantile 5.3e-13
(relative). Truncated-normal mean and variance match scipy to 1e-12. Censored-normal, hurdle
log-normal, ZIP and ZINB moments match 2·10⁶ Monte Carlo draws within sampling error.

**`gammainc`** (max abs error, the algorithm of D7):

| a | 0.05 | 0.1 | 0.3 | 1 | 5 | 30 | 100 | 299 | 300 | 1e3 | 1e4 | 1e5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| float32 | 3.4e-7 | 3.1e-7 | 3.4e-7 | 6.4e-7 | 1.1e-6 | 1.1e-6 | 1.8e-6 | 2.7e-6 | 1.8e-5 | 5.5e-6 | 2.2e-6 | 4.8e-6 |
| float64 | 7.8e-16 | 1.0e-15 | 6.7e-16 | 1.9e-15 | 1.7e-15 | 1.4e-15 | 3.8e-15 | 7.3e-15 | 1.8e-5 | 5.2e-6 | 5.1e-7 | 5.1e-8 |

Float32 points with `x < 1e-30` are left out: they underflow (`a = 0.05` at low levels). From
`a = 300`, Wilson–Hilferty is used. Over `x ∈ [1e-30, 1e7]` (E5) the error is ≤ 1.7e-5 in
both dtypes; without the truncation guard it was 1.0 (`gammainc(0.1, 107)` in float32,
`gammainc(0.1, 418)` in float64).

**`betainc`** (max abs error, float32 | float64): `(2, 5)` 2.2e-6 | 1.7e-15; `(0.3, 20)`
4.0e-7 | 1.1e-15; `(20, 20)` 1.3e-7 | 2.7e-15; `(200, 300)` 4.9e-6 | 7.9e-15; `(900, 100)`
3.3e-6 | 5.1e-15; `(2000, 3000)` 2.3e-6 | 1.2e-6 (Paulson); `(2, 1000)` 5.5e-7 | 2.1e-14 (5.9e-2
with the proposal's swap rule); `(1e4, 1e4)` 2.2e-6 | 2.5e-7 (1.9e-4 before); `(5, 1e5)` 1.1e-6 |
2.4e-12 (0.28 before). Over the 12 × 12 grid of E5, from 0.1 to 1e6: ≤ 2.5e-5 in float32 for
`min(a, b) < 1e5`, ≤ 8.3e-5 above (the float32 floor of `y`), ≤ 1.7e-6 in float64.

**Student-t** (E6): `student_t_ppf` relative error ≤ 3e-12 against `scipy.stats.t.ppf`; cdf abs
error ≤ 8.9e-7 (float32) and 5.6e-11 (float64).

**Weibull stddev** (relative error, float32): ≤ 2.5e-6 for `k` from 0.3 to 1e5. The naive
`Γ(1 + 2/k) − Γ(1 + 1/k)²` gives 8e-3 at `k = 200` and 100 % at `k = 1000`.

**Gamma bracket**: `Q(q)/(θ·(q·Γ(k + 1))^{1/k}) ≥ 1 − 7e-14` and Cantelli `hi/Q(q) ≥ 1.05` for
`k ∈ {0.05, …, 400}`, `q ∈ [1e-4, 1 − 1e-4]`.

## Appendix B — Experiments

Run with torch 2.15.0 on CPU in float32, Adam, batch 256, 2000 steps, MLP `4 → 64 → 64 → out`
with SiLU, inputs `x ~ U(−2, 2)⁴`, 4000 training and 4000 test points. "Excess NLL" is the mean
test NLL minus that of the true model.

- **E1 (Q1)**: `μ(x) = sigmoid(2.5 sin x₀ + x₁)`, `φ(x)` log-uniform-like in `[3, φ_max]` through
  `tanh(x₂)`; `y ~ Beta(μφ, (1 − μ)φ)` clamped to `[1e-6, 1 − 1e-6]`. Four links × lr
  {1e-3, 3e-3} × 5 seeds. A first run with `φ ≥ 1` was discarded: clamping put atoms at the
  bounds that the true model does not have, so excess NLL could be negative.
- **E2 (Q2)**: Gamma with mean `c·exp(x₀)` and shape `exp(0.5 + 0.5x₁)`, concentration link
  `exp`; Poisson with rate `c·exp(x₀)`. Scale or rate link softplus and exp, lr 3e-3, 3 seeds.
- **E3 (Q3)**: as Appendix A, for `torch.special.gammainc` and `jax.scipy.special` 0.12.1.
- **E4 (Q4)**: 4·10⁵ draws in float64 for the gradient checks, 2·10⁵ in float32 for the KS and
  tail checks.
- **E5 (Q7)**: `betainc` on a 12 × 12 grid of `(a, b)` from 0.1 to 1e6, at 409 levels from
  `1e-4` to `1 − 1e-4`, against `scipy.special.betainc`; the reference takes the upper tail from
  the exact `1 − x` (`1 − I_{1−x}(b, a)`), because `x` rounds to 1 there. Then over
  `logit(x) ∈ [−69, 69]`, 4001 points, subtracting in float32 the cdf change caused by rounding
  `x` and `1 − x`. `gammainc` likewise over `x ∈ [1e-30, 1e7]`, 3001 points.
- **E6 (Q8)**: `df ∈ {0.3, 0.5, 1, 2, 3, 4, 10, 30, 100, 1e3, 1e4, 1e6}`, 13 levels from `1e-4`
  to `1 − 1e-4`; cdf on 801 points over `[Q(1e-4), Q(1 − 1e-4)]`.
- **E7 (Q5)**: `y = sin x₀ + (0.3 + 0.2x₁²)·ε` with `ε = exp(0.8Z) − exp(0.32)`, `Z ~ N(0, 1)`;
  8000 training and 8000 test points, 3000 steps, lr 3e-3, 3 seeds. A first run with Gumbel
  noise was discarded: its 0.9-quantile is within 2 % of the normal one, so it could not
  separate the models.
- **E8 (Q6)**: `y = s·(m, m) + 0.2·N(0, I₂)` with `s = ±1` at probability ½ and
  `m = 1 + ½ sin x₀`; `K = 2`; 8000 training and 8000 test points, 3000 steps, lr 3e-3, 3 seeds.

The scripts are prototypes outside the repository; the tests of M3 reproduce the accuracy
claims, and the gallery reproduces E1 (`plot_beta_regression.py`) and E8
(`plot_mixture_density_network.py`).
