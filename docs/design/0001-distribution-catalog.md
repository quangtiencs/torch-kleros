# 0001 — Distribution catalog

- **Status**: proposed
- **Date**: 2026-11-27
- **Amends**: `SPEC.md` §2, §5, §6, §7, §8, §9, §10, §13, §14

This document designs every distribution head planned for Kleros, in four groups, and the
changes to `SPEC.md` they need. It is a proposal: nothing here is a rule until it is moved into
`SPEC.md`, in the same commit as the code that implements it (AGENTS.md, "Commits").

Kleros runs on PyTorch only. TensorFlow Probability (TFP) and NumPyro were read for the names of
distribution parameters and for conventions; they are not dependencies, not even for tests. Test references stay
`torch.distributions` first and scipy second (§16, `[stats]`).

Contents: 1 Groups · 2 Conventions from other libraries · 3 Cross-cutting changes (D1–D12) ·
4 Catalog · 5 Milestones · 6 Open questions · Appendix A Measurements

---

## 1. Groups

| Group | Heads | Needs |
|---|---|---|
| **A** — already in §13 | `IndependentNormal`, `IndependentLaplace`, `IndependentLogNormal`, `IndependentStudentT`, `IndependentMixtureNormal` | nothing new |
| **B** — closed form, fits the current SPEC | `IndependentLogistic`, `IndependentGumbel`, `IndependentCauchy`, `IndependentAsymmetricLaplace`, `IndependentJohnsonSU`, `IndependentBernoulli` | constraint `logits_sigmoid` (D2) |
| **C** — needs SPEC changes | `IndependentWeibull`, `IndependentGamma`, `IndependentBeta`, `IndependentPoisson`, `IndependentNegativeBinomial`, `IndependentCategorical`, `IndependentTruncatedNormal`, `IndependentCensoredNormal` | scale-only standardisation (D3), integer targets (D4), ONNX-safe special functions (D7), new quantile strategies (D8), new summaries (D10) |
| **D** — larger design | `MultivariateNormalTriL`, `MultivariateNormalLowRank`, `IndependentHurdleLogNormal`, `IndependentHurdleGamma`, `IndependentZeroInflatedPoisson`, `IndependentZeroInflatedNegativeBinomial`, `IndependentMixtureLaplace`, `IndependentMixtureLogistic`, `IndependentMixtureLogNormal`, `IndependentMixtureStudentT`, `Dirichlet`, `IndependentVonMises` | joint heads (D5), constraint `lower_cholesky` (D2), multi-part noise shapes (D9) |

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
  the prefix: `MultivariateNormalTriL`, `Dirichlet`.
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
| `lower_cholesky` | lower triangle from the raw block; diagonal `softplus(x) + min_positive` | diagonal `inverse_softplus(v − min_positive)`; needs a lower-triangular matrix with diagonal `> min_positive` | `n(n + 1)/2` for shape `(..., n, n)` |

- **Raw size**: `ParamSpec` gains no field; the constraint gives the raw size of a shape. Every
  existing constraint has raw size `prod(shape)`, so existing layouts do not change.
- **`lower_cholesky` layout**: the raw block lists the lower triangle row by row, in
  `torch.tril_indices(n, n)` order: `[L00, L10, L11, L20, L21, L22, ...]`. Golden layout tests
  pin it.
- **Probs alias** extends to `logits_sigmoid`: `logits` → `probs`, `gate_logits` → `gate_probs`.
- `unit_interval` keeps values away from 0 and 1 so that `log v` and `log1p(−v)` stay finite in
  float32 (`sigmoid` reaches exactly 1.0 for `x > 17`).

### D3. Standardisation kinds (§7)

Today every head with a `location` or `scale` distribution parameter owns both buffers. That
breaks heads on `y > 0`, where shifting by `target_loc` leaves the support. The base class
derives the kind from the roles in `param_specs()`:

| Kind | When | Buffers | `fit_target_stats_(y)` |
|---|---|---|---|
| affine | some distribution parameter has role `location` | `target_loc`, `target_scale` | population mean and std, as today |
| scale-only | role `scale` but no `location` | `target_scale` | **mean of `y`**; needs mean `> 0` |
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

Add to the serving-path list: `sqrt`, `pow`, `floor`, `sin`, `cos`, `atan`, `argmax`. Each is a single standard ONNX operator. `lgamma`, `digamma`, `erfinv`, `erfc`,
`gammainc` and `betainc` stay forbidden as torch ops; D7 provides ONNX-safe replacements.

### D7. Special functions in `_math.py`

All built from arithmetic, `exp`, `log`, `log1p`, `expm1`, `sqrt`, `erf`, `cumsum`, `where`,
`clamp` and reductions. Series lengths are module constants, not user options. Measured in eager
torch against scipy (Appendix A); ONNX export and onnxruntime parity are verified when each is
implemented.

| Function | Method | Float32 accuracy (measured) |
|---|---|---|
| `lgamma(x)`, `x > 0` | Lanczos (g = 7, n = 9); `lgamma(x + 1) − log x` below 0.5 | rel 1.8e-6 |
| `stirling_rem(a)` = `lgamma(a) − Stirling(a)` | series in `1/a` for `a ≥ 10`, direct below | used only inside the next two |
| `gammainc(a, x)` (regularised lower) | centred prefactor `−a·φ(x/a) − ½ log 2πa − r(a)` with `φ(r) = r − 1 − log r` computed via `log1p` near 1; vectorised power series (256 terms, `cumsum` of log terms) for `a < 300`; Wilson–Hilferty above | abs ≤ 2e-5 for `a ≥ 0.1` |
| `betainc(a, b, x, 1 − x)` (regularised) | same centred prefactor; positive series `₂F₁(a + b, 1; a + 1; x)`, 512 terms; symmetry `I_x(a, b) = 1 − I_{1−x}(b, a)` when `x > (a + 1)/(a + b + 2)` | abs ≤ 1.3e-5 for `a + b ≤ 5000` |
| `ndtri(p)` | bisection on `Φ` (`erf`), 30 steps, symmetric in the tails | limited by `erf` saturation: §9 floor |
| `weibull_moments(k)` | `Γ(1 + 1/k)` via `lgamma`; variance via `expm1` of a ζ-series in `1/k` for `k ≥ 4` (no cancellation) | rel ≤ 2.5e-6 for all `k` |

- `betainc` takes `x` and `1 − x` separately, so callers that know `1 − x` exactly (Student-t
  `t²/(ν + t²)`, NegativeBinomial `μ/(r + μ)`) never round it.
- Float64 inputs give accuracy near 1e-14 except where an algorithm switch applies (Wilson–
  Hilferty: abs ≤ 2e-5 at `a = 300`, shrinking with `a`).
- Graph cost: one `gammainc` is a `[..., 256]` tensor; one bisection quantile with 30 steps costs
  30 such evaluations. The user guide states this.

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
4. **Integer bisection** for counts: `Q(q) = min{k : F(k) ≥ q}`, bisection on integers between
   Cantelli brackets (floored and ceiled), `bisection_steps` iterations (30 covers ranges up to
   2³⁰). `F(k)` from `gammainc` (Poisson) or `betainc` (NegativeBinomial).

**Accuracy tiers** (replaces the single bisection bound of §9):

| Tier | Heads | `|F(Q(q)) − q|` for `q ∈ [1e-4, 1 − 1e-4]`, float32 |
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
- No `rsample` (`NotImplementedError`, documented) for heads whose quantile is not
  differentiable in closed form: discrete heads, Gamma, Beta, Dirichlet, VonMises, mixtures, and
  hurdle heads. See open question Q4.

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
`IndependentMixtureNormal`, as specified in §13. One proposed change: with `_math.betainc`,
`IndependentStudentT.cdf` becomes ONNX-safe and no longer needs scipy (Q8).

### Group B

| Head | Params | Std. | cdf | Quantile | Noise → sample | `rsample` | mean, stddev | Ref. |
|---|---|---|---|---|---|---|---|---|
| `IndependentLogistic` | `loc`, `scale` | affine | `sigmoid(z)` | `loc + scale·log(q/(1 − q))` | `ε = log(u/(1 − u))`; `loc + scale·ε` | yes | `loc`, `scale·π/√3` | scipy `logistic` |
| `IndependentGumbel` | `loc`, `scale` | affine | `exp(−exp(−z))` | `loc − scale·log(−log q)` | `ε = −log(−log u)`; `loc + scale·ε` | yes | `loc + γ·scale`, `scale·π/√6` | torch `Gumbel` |
| `IndependentCauchy` | `loc`, `scale` | affine | `½ + atan(z)/π` | `loc + scale·tan(π(q − ½))`, tan in Python | `ε = tan(π(u − ½))`; `loc + scale·ε` | yes | do not exist | torch `Cauchy` |
| `IndependentAsymmetricLaplace` | `loc`, `scale`, `asymmetry` (E, positive, no role) | affine | piecewise `exp` | `p₀ = κ²/(1 + κ²)`; `q ≤ p₀`: `loc + scale·κ·log(q/p₀)`, else `loc − (scale/κ)·log((1 − q)(1 + κ²))` | `u ~ U(0,1)`; quantile | yes | `loc + scale(1/κ − κ)`, `scale·√(1 + κ⁴)/κ` | scipy `laplace_asymmetric(kappa)` |
| `IndependentJohnsonSU` | `loc`, `scale`, `skewness` (E, real, no role), `tailweight` (E, positive, no role) | affine | `Φ(γ + δ·asinh((y − loc)/scale))` | `loc + scale·sinh((z_q − γ)/δ)` | `ε ~ N(0,1)`; same map | yes | closed form (Notes) | scipy `johnsonsu(a=γ, b=δ)` |
| `IndependentBernoulli` | `logits` (E, `logits_sigmoid`) | none | step | `[q > 1 − p]` | `u`; `[u > 1 − p]` | no | `p`, `√(p(1 − p))` | torch `Bernoulli` |

Notes:

- **Default summaries**: `mean`, `p50`, `p90`, except Cauchy (`p50`, `p90`) and Bernoulli
  (`mean`).
- **`IndependentAsymmetricLaplace`**: `loc` is the `p₀`-quantile, not the median. With `κ` fixed,
  the NLL is the pinball loss at level `p₀` up to scale, which links it to quantile regression
  (Q5). All formulas were checked against scipy (Appendix A).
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
| `IndependentWeibull` | `scale`, `concentration` (E, positive, no role) | scale-only | `y > 0` | `−expm1(−(y/λ)^k)` | `λ·exp(log(c_q)/k)`, `c_q = −log1p(−q)` in Python | `u`; quantile | yes | `weibull_moments` (D7) | torch `Weibull` |
| `IndependentGamma` | `concentration` (E, positive, no role), `scale` | scale-only | `y > 0` | `gammainc(k, y/θ)` | bisection in `log y`, Gamma bracket (D8) | `u`; quantile | no | `kθ`, `√k·θ` | torch `Gamma(rate = 1/scale)` |
| `IndependentBeta` | `proportion` (E, `unit_interval`, no role), `concentration` (E, positive, no role) | none | `0 < y < 1` | `betainc(pc, (1 − p)c, y, 1 − y)` | bisection in `logit y` | `u`; quantile | no | `p`, `√(p(1 − p)/(1 + c))` | torch `Beta` |
| `IndependentPoisson` | `rate` | scale-only (D3) | integers `≥ 0` | `1 − gammainc(⌊y⌋ + 1, λ)` | integer bisection | `u`; quantile | no | `λ`, `√λ` | torch `Poisson` |
| `IndependentNegativeBinomial` | `rate`, `concentration` (E, positive, no role) | scale-only (D3) | integers `≥ 0` | `betainc(r, ⌊y⌋ + 1, r/(r + μ), μ/(r + μ))` | integer bisection | `u`; quantile | no | `μ`, `√(μ + μ²/r)` | torch `NegativeBinomial(total_count = r, logits = log(μ/r))` |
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
  `α = proportion·concentration`, `β = (1 − proportion)·concentration` (Q1). `y` equal to 0 or
  1 has `log_prob = −inf`; the docs point to the usual `(y(n − 1) + ½)/n` squeeze. Float32
  cannot resolve `y` within `6e-8` of 1, so quantiles above that are rounding-limited. The cdf is
  accurate for `concentration ≤ 5000` (Q7).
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
| `IndependentHurdleLogNormal` | `gate_logits`, `loc`, `scale` (of `log y` for `y > 0`) | affine on `log y`, `y > 0` only | `q ≤ π`: 0, else `exp(loc + scale·Φ⁻¹((q − π)/(1 − π)))` (`ndtri` form) | `u`; quantile | no | formula |
| `IndependentHurdleGamma` | `gate_logits`, `concentration`, `scale` | scale-only, `y > 0` only | `q ≤ π`: 0, else Gamma quantile of `(q − π)/(1 − π)` | `u`; quantile | no | formula |
| `IndependentZeroInflatedPoisson` | `gate_logits`, `rate` | scale-only | integer bisection on `π + (1 − π)F(k)` | `u`; quantile | no | formula |
| `IndependentZeroInflatedNegativeBinomial` | `gate_logits`, `rate`, `concentration` | scale-only | as above | `u`; quantile | no | formula |
| `IndependentMixtureLaplace`, `…Logistic`, `…LogNormal`, `…StudentT(df=)` (`num_components=K`) | `logits`, `loc`, `scale` (E, K) | affine (LogNormal: on `log y`) | bisection, component min/max bracket | `{"u", "eps"}`, as `IndependentMixtureNormal` | no | torch `MixtureSameFamily` (scipy for Logistic) |
| `Dirichlet` (`event_shape = (..., K)`, joint over the last dim) | `concentration` (E, positive, no role) | none | marginal: bisection on `Beta(αᵢ, α₀ − αᵢ)` | per-component Gamma inverse cdf, normalised | no | torch `Dirichlet` |
| `IndependentVonMises` | `loc` (E, real, no role), `concentration` (E, positive, no role) | none | circular, bisection on `(loc − π, loc + π]` | `u`; quantile | no | torch `VonMises` |

Notes:

- **Default summaries**: MVN: `mean`, `stddev`, `p50`, `p90` (marginal); hurdle and
  zero-inflated heads and mixtures: `mean`, `p50`, `p90`; Dirichlet: `mean`; VonMises: `mean`.
- **MVN heads** (D5): `event_shape` is one int `E ≥ 2`. For `scale_tril`, the role `scale`
  multiplies row `i` by `target_scale[i]` (the §7 rule that appends trailing size-1 dims gives
  exactly this). The raw size of `MultivariateNormalTriL` is `E + E(E + 1)/2`, so the user guide
  recommends `MultivariateNormalLowRank` above `E ≈ 30`. `safe_value` is `loc`.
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
  through Gamma inverse cdfs is ONNX-safe but costly; the docs say so.
- **`IndependentVonMises`**: `log_prob = κ·cos(y − μ) − log 2π − log(i0e(κ)) − κ` (training
  path). The ONNX-safe cdf uses the series `Σₙ (Iₙ(κ)/I₀(κ))·sin(n(y − μ))/n`, with Bessel
  ratios from a fixed-length backward recurrence, and a wrapped-normal approximation for large
  `κ`; this needs a prototype before implementation. `mean` is `loc` wrapped to `[−π, π)` using
  `atan` and `where` (ONNX has no `atan2`). `y` outside `[−π, π)` is out of support.

## 5. Milestones

Each head is one `feat(heads)` commit with its §13 entry, tests, docs and gallery updates.

1. **M1 — base and group A**: package skeleton (`pyproject.toml` with `pre-commit` in `[dev]`),
   `DistributionHead`, `ParamSpec`, constraints, standardisation, `NLLLoss`, `export_onnx`; then
   Normal, Laplace, LogNormal, StudentT, MixtureNormal.
2. **M2 — group B**: `logits_sigmoid`; Logistic, Gumbel, Cauchy, AsymmetricLaplace, JohnsonSU,
   Bernoulli.
3. **M3 — special functions and group C**: `_math.lgamma`, `gammainc`, `betainc`, `ndtri`,
   `weibull_moments`, each tested against scipy and through an ONNX round-trip; scale-only
   standardisation, integer targets, quantile tiers, new summaries; then Weibull, Gamma, Beta
   (`unit_interval`), Poisson, NegativeBinomial, Categorical, TruncatedNormal, CensoredNormal.
4. **M4 — group D**: mixtures of other families; hurdle and zero-inflated heads; joint heads with
   `lower_cholesky` (MVN TriL, MVN LowRank, Dirichlet); VonMises after its prototype.

## 6. Open questions

| # | Question | Proposal |
|---|---|---|
| Q1 | Beta parameterisation | `proportion` + `concentration` (beta regression), not torch's `concentration1`/`concentration0` |
| Q2 | Statistic for scale-only `fit_target_stats_` | arithmetic mean of `y` (works with zeros, matches the mean parameterisation) |
| Q3 | Tier "special" tolerance | accept 1e-4 in float32; 1e-8 in float64 |
| Q4 | `rsample` for Gamma, Beta, Dirichlet | not in v1; later through torch's implicit reparameterisation on the training path |
| Q5 | Fixed-level asymmetric Laplace (`quantile=τ`, like NumPyro's `AsymmetricLaplaceQuantile`) | add as a constructor option of `IndependentAsymmetricLaplace` only if wanted for quantile regression |
| Q6 | Joint mixture density network (shared weights across the event, Bishop 1994 [2]) | defer; `IndependentMixture*` covers per-element mixtures |
| Q7 | `betainc` beyond `a + b = 5000` (large counts in NegativeBinomial, very concentrated Beta) | add a normal-approximation branch, validated like Wilson–Hilferty, in M3 |
| Q8 | Student-t without scipy | compute `t.ppf` levels in Python float64 with `_math.betainc`; drop `[stats]` from the head |
| Q9 | Names `rate` (count mean), `proportion`, `scale_diag` | as proposed |

## References

1. Ferrari, S. and Cribari-Neto, F. (2004). Beta regression for modelling rates and
   proportions. *Journal of Applied Statistics* 31(7), 799–815. doi:10.1080/0266476042000214501
2. Bishop, C. M. (1994). Mixture density networks. Technical report NCRG/94/004, Aston
   University.

## Appendix A — Measurements

Prototypes in eager torch 2.15.0 (float32 unless stated), against scipy 1.18.1, over
`x ∈ [Q(1e-4), Q(1 − 1e-4)]` (400 points plus the level points).

**Closed forms (float64, max abs error vs scipy)**: asymmetric Laplace quantile 4.4e-16;
Johnson SU mean, std and quantile 2.7e-16; Gumbel 0; Logistic 2.2e-16; Cauchy quantile 5.3e-13
(relative). Truncated-normal mean and variance match scipy to 1e-12. Censored-normal, hurdle
log-normal, ZIP and ZINB moments match 2·10⁶ Monte Carlo draws within sampling error.

**`gammainc`** (max abs error):

| a | 0.05 | 0.1 | 0.3 | 1 | 5 | 30 | 100 | 299 | 300 | 1e3 | 1e4 | 1e5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| float32 | 1.3e-2 | 6.9e-5 | 8.2e-7 | 1.9e-6 | 2.6e-6 | 3.7e-6 | 1.0e-5 | 2.0e-5 | 1.8e-5 | 5.6e-6 | 2.1e-6 | 4.8e-6 |
| float64 | 1.7e-15 | 1.3e-15 | 2.1e-15 | 4.2e-15 | 4.9e-15 | 8.7e-15 | 2.1e-14 | 3.2e-14 | 1.8e-5 | 5.2e-6 | 5.1e-7 | 5.1e-8 |

At `a = 0.05` the lower levels underflow float32. From `a = 300`, Wilson–Hilferty is used.

**`betainc`** (max abs error, float32 with 512 terms | float64): `(2, 5)` 1.5e-6 | 1e-15;
`(0.3, 20)` 2.8e-7 | 1e-15; `(20, 20)` 2.3e-7 | 2.5e-15; `(200, 300)` 1.7e-6 | 6.7e-15;
`(900, 100)` 6.9e-6 | 8.7e-7; `(2000, 3000)` 1.3e-5 | 6.7e-9; `(1e4, 1e4)` 1.9e-4 | 1.7e-4.
Cases with mass within float resolution of 1 — `(20, 0.3)`, `(1.5, 0.2)`, `(0.1, 0.1)` — are
limited by the representation of `y`, not by the algorithm.

**Weibull stddev** (relative error, float32): ≤ 2.5e-6 for `k` from 0.3 to 1e5. The naive
`Γ(1 + 2/k) − Γ(1 + 1/k)²` gives 8e-3 at `k = 200` and 100 % at `k = 1000`.

**Gamma bracket**: `Q(q)/(θ·(q·Γ(k + 1))^{1/k}) ≥ 1 − 7e-14` and Cantelli `hi/Q(q) ≥ 1.05` for
`k ∈ {0.05, …, 400}`, `q ∈ [1e-4, 1 − 1e-4]`.
