# Kleros layer catalog

Part of the specification: `SPEC.md` holds the rules every layer follows, this file what
each layer is. Where the code and this file disagree, this file wins. Every public layer of
`kleros.layers` has its entry here, added in the same change that adds its code;
`tests/test_spec.py` checks that each is named and that the distribution parameters of
every head are listed.

Contents: Layers (heads, ordinal, binomial and bounded integer heads, directional heads, last-layer heads,
Bayesian modules, spectral layers, almost-orthogonal layers, numerical embeddings, random
features, ensemble layers, the average of the members, nested features) · Special functions

---

## Layers

An entry states: params (shape, constraint, role), the target transform if any, how quantiles and
`transform_noise` are computed, whether `rsample` exists, overrides of `safe_value` or
`train_nll`, extra summaries, and restrictions. The closed form of `crps` of every head with
`has_crps` is in `SPEC.md` §9.5, the limits of each in its Notes. The closed forms of
`entropy` (`has_entropy`, also the summary `"entropy"`) and of `expected_excess`,
`upper_cvar` and `lower_cvar` (`has_cvar`) are in `SPEC.md` §9.15 and §9.16; §9.17 gives every
other head the reason it has none: no closed form, not defined, not implemented by a recorded
decision, or no meaning.

Unless stated otherwise, `loc` is `real` / `location`, `scale` is `positive` / `scale`, and `logits`
is `logits_softmax` with no role.

| Head | Params (shape) | Quantile | Noise → sample | `rsample` |
|---|---|---|---|---|
| `IndependentNormal` | `loc`, `scale` (E) | closed form, `statistics.NormalDist` | `ε ~ N(0,1)`; `loc + scale·ε` | yes |
| `IndependentLaplace` | `loc`, `scale` (E) | closed form, `z = −sign(q − ½)·log(1 − 2·abs(q − ½))` | `ε ~ Laplace(0,1)`; `loc + scale·ε` | yes |
| `IndependentLogNormal` | `loc`, `scale` (E) of `log y` | `exp` of the Normal quantile | `ε ~ N(0,1)`; `exp(loc + scale·ε)` | yes |
| `IndependentStudentT(df=)` | `loc`, `scale` (E) | closed form, `_math.student_t_ppf` in Python | `ε ~ StudentT(df)`; `loc + scale·ε` | yes |
| `IndependentStudentTLearnedDf` | `loc`, `scale` (E), `df` (E, `source="head"`: `ν = 2 + 1e-6 + exp(θ_max − softplus(θ_max − θ))`, `θ_max = log(1000 − 2 − 1e-6)`) | closed form, `_math.student_t_ppf` in Python for the head's current `ν`, frozen by the exporters | `ε ~ StudentT(ν)` of the head's current `ν`; `loc + scale·ε`. `sample` and `rsample` draw directly (implicit reparameterisation of the gamma) | yes |
| `IndependentStable` | `loc`, `scale` (E), `alpha`, `beta` (E, `source="head"`: `α = ¼ + 7/4·sigmoid(θ_α)`, `β = tanh(θ_β)`) | `loc + scale·z_q`, `z_q` from 64 steps of float64 bisection of the cdf in `asinh z` in Python for the head's current `α`, `β`, cached, frozen by the exporters | `U ~ U(−π/2, π/2)`, `W ~ Exp(1)`; standard S0 Chambers–Mallows–Stuck of the head's current `α`, `β`; `loc + scale·X`. `sample` and `rsample` draw directly, with the gradient in `α` and `β` | yes |
| `IndependentMixtureNormal(num_components=K)` | `logits`, `loc`, `scale` (E, K) | bisection | `{"u": U(0,1), "eps": N(0,1)}`; component `k = min(Σ_j [cumsum(probs)_j < u], K − 1)` via `gather`, then `loc_k + scale_k·ε` | no |
| `IndependentLogistic` | `loc`, `scale` (E) | closed form, `loc + scale·log(q/(1 − q))` | `ε = log(u) − log1p(−u)`, `u ~ U(0,1)` kept in the open interval; `loc + scale·ε` | yes |
| `IndependentGumbel` | `loc`, `scale` (E) | closed form, `loc − scale·log(−log q)` | `ε = −log(−log u)`, `u ~ U(0,1)` kept in the open interval; `loc + scale·ε` | yes |
| `IndependentCauchy` | `loc`, `scale` (E) | closed form, `loc + scale·tan(π(q − ½))`, tan in Python | `ε ~ Cauchy(0,1)`; `loc + scale·ε` | yes |
| `IndependentAsymmetricLaplace` | `loc`, `scale`, `asymmetry` (E; `asymmetry` is `positive_exp`, no role) | closed form, piecewise around `p₀ = κ²/(1 + κ²)` | `{"neg": Exp(1), "pos": Exp(1)}`; `loc + scale·(pos/κ − κ·neg)` | yes |
| `IndependentJohnsonSU` | `loc`, `scale`, `skewness`, `tailweight` (E; `skewness` real and `tailweight` `positive_exp`, no roles) | closed form, `loc + scale·sinh((z_q − skewness)/tailweight)`, `statistics.NormalDist` | `ε ~ N(0,1)`; `loc + scale·sinh((ε − skewness)/tailweight)` | yes |
| `IndependentSplineQuantile(num_knots=19, levels=None)` | `loc` (E), `gaps` (E, K − 1; `positive`, `scale`), `left_scale`, `right_scale` (E; `positive`, `scale`) | closed form: the piece of each level is found in Python, `loc + offset_i + gaps_i·share`, or a tail with the logarithm of a constant | `u ~ U(0,1)` kept in the open interval; `Q(u)`, every piece adding its clamped share | yes |
| `IndependentRationalQuadraticSpline(num_knots=19, levels=None)` | `loc` (E), `gaps` (E, K − 1; `positive`, `scale`), `left_scale`, `right_scale` (E; `positive`, `scale`), `derivative_ratios` (E, K − 2; `positive_exp`, no role) | closed form: the piece of each level is found in Python, then the rational-quadratic piece at its share from the knot nearer to `loc`, or a tail with the logarithm of a constant | `u ~ U(0,1)` kept in the open interval; `Q(u)` | yes |
| `IndependentHistogram(bounds=, num_bins=64, spacing="uniform", tails=None)` | `logits` (E, K) | closed form: the first bin whose cumulative mass reaches `q`, found with a comparison and a sum, then linear within it; in a tail the inverse survival function of its generalised Pareto distribution | `u ~ U(0,1)` kept in the open interval; `Q(u)` | no |
| `IndependentBernoulli(link="logit", temperature=1.0)` | `logits` (E, `logits_sigmoid`) | closed form, `[logits > −logit(q)]` | `u ~ U(0,1)`; `[u ≥ 1 − p]` | no |
| `IndependentWeibull` | `scale`, `concentration` (E; `concentration` is `positive_exp`, no role) | closed form, `scale·exp(log(c_q)/k)`, `c_q = −log1p(−q)` in Python | `E ~ Exp(1)`; `scale·E^(1/k)` | yes |
| `IndependentLogLogistic` | `scale`, `concentration` (E; `concentration` is `positive_exp`, no role) | closed form, `scale·exp(logit(q)/β)`, `logit q` in Python | `L = log u − log1p(−u)`, `u ~ U(0,1)`; `scale·exp(L/β)` | yes |
| `IndependentDagum` | `scale`, `concentration`, `shape` (E; `concentration` and `shape` are `positive_exp`, no role) | closed form, `scale·exp(t_q/a)`, `t_q = log s − log1mexp(log s)`, `log s = log(q)/p` | `log U`, `U ~ U(0,1)`, then the quantile at that level | yes |
| `IndependentLevy` | `scale` (E) | closed form, `scale/a_q²`, `a_q = −Φ⁻¹(q/2)` in Python (`statistics.NormalDist`) | `Z ~ N(0,1)`; `scale/Z²` | yes |
| `IndependentGamma` | `concentration` (E, `positive_exp`, no role), `scale` (E) | safeguarded Newton in `log y` (6 steps, Wilson–Hilferty start; above the median, the root of the right-tail asymptote `x^{k−1}e^{−x}(1 + (k − 1)/x + (k − 1)(k − 2)/x²)/Γ(k)` where it lies beyond `2(k + 1)`, or for `k < 1` beyond Wilson–Hilferty), bracket `θ(qΓ(k + 1))^{1/k}` to Cantelli `θ(k + √k·√(q/(1 − q)))` | `u ~ U(0,1)`; inverse cdf. `sample` and `rsample` draw directly (implicit reparameterisation) | yes |
| `IndependentBeta` | `proportion` (E, `unit_interval`), `concentration` (E, `positive_exp`); no roles | safeguarded Halley in `logit y` (5 steps, `invbetai` start with a gamma limit and a power-law bound, design 0038), bracket from the dtype's least subnormal to its mirror, cdf from `y` and `1 − y` | `u ~ U(0,1)`; inverse cdf. `sample` and `rsample`: `sigmoid(log G_α − log G_β)` from log-space gamma draws | yes |
| `IndependentKumaraswamy` | `concentration1`, `concentration0` (E, `positive_exp`); no roles | closed form, `exp(log1mexp(log1p(−q)/b)/a)`, `log1p(−q)` in Python | `log U`, `U ~ U(0,1)`, as the log survival level of the quantile | yes |
| `IndependentPoisson` | `rate` (E, `positive_exp`, `scale`) | the root `x` of `G(x) = Φ⁻¹(q)`, `G(x) = sgn(x − λ)√(2(x log(x/λ) − x + λ))`, by 4 safeguarded Newton steps in `√x` and one in `x − λ`, then 2 steps of integer bisection on `(⌈x − ½⌉ − 2, ⌈x + ½⌉]` (design 0024) | `u ~ U(0,1)`; inverse cdf. `sample` uses `torch.poisson` | no |
| `IndependentNegativeBinomial` | `rate` (E, `positive_exp`, `scale`), `concentration` (E, `positive_exp`) | the gamma quantile `x_q` (shape `r`, mean `μ`), then the root `m` of `G(m) = G_Γ(x_q)` for the signed roots of twice the divergences, by 4 safeguarded Newton steps in `√m`, then 2 steps of integer bisection on `(⌈m − ½⌉ − 2, ⌈m + ½⌉]` (design 0024) | `u ~ U(0,1)`; inverse cdf. `sample` draws `Gamma(r, r/μ)`, then Poisson | no |
| `IndependentCategorical(num_categories=K, temperature=1.0)` | `logits` (E, K) | none: labels have no order (`NotImplementedError`) | `u ~ U(0,1)`; `min(Σ_j [cumsum(probs)_j < u], K − 1)` | no |
| `IndependentTruncatedNormal(low=, high=)` | `loc`, `scale` (E) of the parent normal | closed form, `loc + scale·ndtri_log(log(Φ(α) + qZ), log(Φ(−β) + (1 − q)Z))`, levels formed in log space; quadrature on narrow intervals | `u ~ U(0,1)`; quantile, also for `sample` and `rsample` | yes |
| `IndependentCensoredNormal(low=, high=)` | `loc`, `scale` (E) of the latent normal | closed form, `clamp(loc + scale·z_q, low, high)` | `ε ~ N(0,1)`; `clamp(loc + scale·ε, low, high)` | yes |
| `IndependentMixtureLaplace(num_components=K)`, `IndependentMixtureLogistic`, `IndependentMixtureLogNormal`, `IndependentMixtureStudentT(df=)` | `logits`, `loc`, `scale` (E, K) | bisection, component min/max bracket | `{"eps": standard component noise, "u": U(0,1)}`, as `IndependentMixtureNormal` | no |
| `IndependentHurdleLogNormal` | `gate_logits` (E, `logits_sigmoid`), `loc`, `scale` (E) of `log y` for `y > 0` | `q ≤ π`: 0, else `exp(loc + scale·ndtri((q − π)/(1 − π), (1 − q)/(1 − π)))` | `u ~ U(0,1)`; quantile. `sample` draws the gate and the base | no |
| `IndependentHurdleGamma` | `gate_logits`, `concentration` (`positive_exp`), `scale` (E) | `q ≤ π`: 0, else the gamma quantile of `(q − π)/(1 − π)` | `u ~ U(0,1)`; quantile. `sample` draws the gate and the base | no |
| `IndependentTweedie(power=)` | `rate` (E, `positive_exp`, `scale`: the mean), `event_rate` (E, `positive_exp`, no role) | none: the cdf is a series of incomplete gamma functions, and a root finder over it would multiply its graph (`NotImplementedError`) | none (`base_noise` and `transform_noise` raise `NotImplementedError`). `sample` draws `N ~ Poisson(λ)`, then `Gamma(Nα, γ)` | no |
| `IndependentZeroInflatedPoisson` | `gate_logits`, `rate` (E, `positive_exp`, `scale`) | 0 if `q ≤ π`, else the base's quantile at `(q − π)/(1 − π)`, with `Φ⁻¹` of that level from both of its tails | `u ~ U(0,1)`; inverse cdf. `sample` draws the gate and the base | no |
| `IndependentZeroInflatedNegativeBinomial` | `gate_logits`, `rate` (`positive_exp`, `scale`), `concentration` (`positive_exp`) | 0 if `q ≤ π`, else the base's quantile at `(q − π)/(1 − π)`, with `Φ⁻¹` of that level from both of its tails | as the zero-inflated Poisson head | no |
| `MultivariateNormalTriL` | `loc` (E), `scale_tril` (E, E, `lower_cholesky`, role `scale`: row `i` times `target_scale[i]`) | marginal closed form, `σ_i = ‖L_i·‖` | `ε ~ N(0, I)`; `loc + L ε` | yes |
| `MultivariateNormalLowRank(rank)` | `loc` (E), `cov_factor` (E, R, role `scale`), `scale_diag` (E, `positive`); `Σ = W Wᵀ + diag(d²)` | marginal closed form, `σ_i = √(‖W_i·‖² + d_i²)` | noise parts `factor` `(R,)`, `diag` `(E,)`; `loc + W ε₁ + d ⊙ ε₂` | yes |
| `MultivariateStudentTTriL(df=)` | as `MultivariateNormalTriL` | marginal closed form, `t_ν(loc_i, σ_i)`, `σ_i = ‖L_i·‖` | noise parts `eps` `(E,)`, `w` `()` (`Gamma(ν/2, ν/2)`, one per vector); `loc + L ε / √w` | yes |
| `MultivariateStudentTLowRank(df=, rank=)` | as `MultivariateNormalLowRank` | marginal closed form, `σ_i = √(‖W_i·‖² + d_i²)` | noise parts `factor` `(R,)`, `diag` `(E,)`, `w` `()`; `loc + (W ε₁ + d ⊙ ε₂) / √w` | yes |
| `GaussianCopulaLowRank(marginal=, rank=)` | the marginal's, then `cov_factor` (E, R, `real`, no role), `scale_diag` (E, `positive`, no role); `C` from the unit rows of `[W, d]` | the marginal's | noise parts `factor` `(R,)`, `diag` `(E,)`; `z = W̃ε₁ + d̃ ⊙ ε₂`, `y_i = F_i⁻¹(Φ(z_i))` | no |
| `StudentTCopulaLowRank(marginal=, df=, rank=)` | as `GaussianCopulaLowRank` | the marginal's | noise parts `factor` `(R,)`, `diag` `(E,)`, `w` `()` (`Gamma(ν/2, ν/2)`); `t = (W̃ε₁ + d̃ ⊙ ε₂)/√w`, `z_i = Φ⁻¹(T_ν(t_i))`, `y_i = F_i⁻¹(Φ(z_i))` | no |
| `MixtureMultivariateNormalDiag(num_components)` | `logits` (K), `loc`, `scale` (E, K) | marginal bisection, as `IndependentMixtureNormal` | noise parts `u` `()` (one component per vector), `eps` `(E,)` | no |
| `Dirichlet` | `concentration` (E, `positive_exp`, no role) | marginal `Beta(α_i, α₀ − α_i)` quantile, as `IndependentBeta` | `u ~ U(0,1)` of shape `(E − 1,)`; stick-breaking beta quantiles. `sample`/`rsample`: log-gamma draws, softmax | yes (implicit) |
| `AnyOrderCategorical(num_categories=C, hidden_size=64)` | `context` (H = `hidden_size`, `real`, no role); the conditioner's weights `embedding`, `hidden`, `output` are the head's own (design 0037) | none: labels have no order (`NotImplementedError`) | `u ~ U(0,1)` of shape `(E,)`; label `i` from the inverse cdf of its conditional given the labels before it, at `u_i`; `E` passes in sequence | no |
| `IndependentVonMises` | `loc` (E, real, no role), `concentration` (E, `positive_exp`, no role) | on `(m − π, m + π]`, `m = wrap(loc)`: closed form `2 asin(z_q/b)` for `κ ≥ 50`; below, safeguarded Newton on the series (6 evaluations, the best one kept), levels above ½ mirrored (design 0023) | `u ~ U(0,1)`; quantile. `sample`: `torch.distributions.VonMises` (inversion when given a generator) | no |
| `IndependentSkewStudentT(df=)` | `loc`, `scale`, `asymmetry` (E; `asymmetry` `positive_exp`, no role) | safeguarded Newton on the active half-t tail (`standard_from_log_tail`: 4 steps on the Chebyshev tail, 8 on `betainc` where it has no coefficients), implicit gradient | `{"u": U(0,1), "t": StudentT(df)}`; `loc + scale·where(u < p₀, −|t|/γ, γ|t|)` | no |
| `Wishart(df=, event_shape=(..., p, p))` | `scale_tril` `(..., p, p)` (`lower_cholesky`, no role) | none: SPD matrices have no order (`NotImplementedError`) | Bartlett factor `A`; `(L A)(L A)ᵀ` | yes |
| `InverseWishart(df=, event_shape=(..., p, p))` | `scale_tril` `(..., p, p)` (`lower_cholesky`, no role) | none: SPD matrices have no order (`NotImplementedError`) | `B = A⁻ᵀ` from Bartlett factor `A`; `(L B)(L B)ᵀ` | yes |
| `IndependentRightCensoredWeibull(uncensored=1.0)` | `scale`, `concentration` (`positive_exp`), `uncensored` (`source="known"`) (E) | closed form of the latent Weibull, `scale·exp(log(c_q)/k)` | `E ~ Exp(1)`; `scale·E^(1/k)` | yes |
| `IndependentRightCensoredLogNormal(uncensored=1.0)` | `loc`, `scale` (of `log y`), `uncensored` (`source="known"`) (E) | closed form of the latent LogNormal, `exp(loc + scale·z_q)` | `ε ~ N(0,1)`; `exp(loc + scale·ε)` | yes |
| `IndependentDiscreteLaplace` | `rate_pos`, `rate_neg` (E; `positive_exp`, no role) | closed form integer quantiles (exact tier, no bisection) | `{"neg": Exp(1), "pos": Exp(1)}`; `⌊−pos/log p₊⌋ − ⌊−neg/log p₋⌋` | no |
| `IndependentZeroOneInflatedBeta` | `gate_logits` `(E, 3)` (`logits_softmax`), `proportion` (`unit_interval`), `concentration` (`positive_exp`); no roles | 0 for `q ≤ p₀`, 1 for `q ≥ p₀ + p_mid`, safeguarded Halley beta quantile in between | `u ~ U(0,1)`; inverse cdf. `sample` draws gate + log-space gammas | no |

Notes:

- **`IndependentLogNormal`**: `y > 0`; target transform `log y`, so its statistics describe
  `log y`. `mean = exp(loc + scale²/2)`, which is not `exp(median)`. `safe_value` is
  `exp(loc.clamp(-80, 80))`.
- **`IndependentStudentT`**: `df > 0`, fixed: a learned `df` would need the gradient of the
  incomplete beta function in `df`. `mean` needs `df > 1` and `stddev` needs `df > 2`, otherwise
  `ValueError`. Its cdf is ONNX-safe: the tail `exp(standard_log_tail(|z|))` mirrored above
  the median, from the Chebyshev form where it has coefficients for `ν` and the dtype and from
  Hill's transform in float32 beyond; otherwise `_math.betainc(ν/2, ½, ν/(ν + z²), z²/(ν + z²))`
  (float64 above `ν ≈ 270`). No extra is needed (design 0001, Q8).
- **`IndependentStudentTLearnedDf`** (design 0013): `ν` is the head's weight `df_raw`, one per
  element, shared by every row, starting at 5; `2 < ν < 1000`, so `mean` and `stddev` always
  exist. The normalising constant is `lgamma((ν + 1)/2) − lgamma(ν/2) − ½ log(νπ)` below
  `ν = 20` and its series `−½ log 2π − 1/(4ν) + 1/(24ν³) − 1/(20ν⁵)` from 20 on. Quantiles are
  computed in Python on every call, never cached; the exporters enter `_export_constants`,
  which freezes `ν` as Python floats. The cdf is that of `IndependentStudentT` with a tensor
  `ν`. The CRPS is that of `IndependentStudentT` with a tensor `ν`, the beta ratio of its
  constant from the normalising constant at `ν` and `2ν − 1`, its gradient in `ν` that of the
  incomplete beta function (design 0045). `base_noise` depends on the head's `ν`, a weight that is constant in an
  exported graph. The expected excess is that of `IndependentStudentT` with the tensor `ν`; the
  tail means are its Python constants for the current `ν`, with the gradient in `ν` of
  `t + E[(T − t)⁺]/(1 − α)` at the fixed quantile `t` (Rockafellar–Uryasev), which the
  quantiles lack (design 0045).
- **`IndependentStable`** (design 0028): the α-stable distribution in Nolan's S0
  parameterisation, a location-scale family continuous in `α` and `β`. `α` and `β` are the
  head's weights `alpha_raw` and `beta_raw`, one per element, shared by every row, starting at
  `α = 1.5`, `β = 0`, or at McCulloch's quantile estimates of `estimate_alpha_beta_` (a table of
  the ratios `(q₉₅ − q₀₅)/(q₇₅ − q₂₅)` and `(q₉₅ + q₀₅ − 2q₅₀)/(q₉₅ − q₀₅)` on a grid of 36 `α` and
  11 `β`, built from the head's own quantiles on first use, inverted by linear interpolation).
  `α ≥ ¼` keeps float32 draws and quantiles far from overflow (at `α = 0.1`
  draws overflow). `log_prob` and the cdf are Nolan's
  integral over an angle in the variable `s = log(φ/ψ)`, rewritten without `1/(α − 1)` and with
  the angles from `atan2`, by Gauss–Legendre (8 nodes in float32, 16 in float64) on 20 pieces:
  where its exponent `u` crosses 10 levels (40 steps of bisection without gradient) and at 9
  fixed points. Each tail of the cdf is integrated directly. Near the Cauchy distribution
  (`ρ = |α − 1 + 2iβ/π|` below 1e-2 in float32 and 3e-4 in float64 for `log_prob`, 1e-4 for the
  cdf) a second-order expansion in `α − 1 + 2iβ/π` of the characteristic function replaces
  it. Error budget against mpmath: design 0028 and the Notes of the class. `mean`, `stddev`, the
  entropy, the CVaR, the CRPS and the KL divergence are not served, and `to_torch` raises
  `NotImplementedError`; the default summaries are `p50` and `p90`. Affine standardisation
  whose statistics are the median and half the interquartile range (SPEC §7.2). `base_noise`
  depends on the head's `α` and `β`, constant in an exported graph. `safe_value` is `loc`, in
  the support also at the bound of `|β| = 1`, `α < 1`.
- **`IndependentMixtureNormal`**: a mixture **per element**, not over the whole vector.
  `safe_value` is `loc[..., 0]`. Quantile bracket per level: with `c_k = loc_k + scale_k·z_q`,
  `lo = min_k c_k`, `hi = max_k c_k`. This is exact: at `lo` every component cdf is ≤ q, at `hi`
  it is ≥ q.
- **`IndependentLogistic`**: the cdf is `exp(−softplus(−z))`, which keeps relative accuracy in
  the lower tail in ONNX (`sigmoid` underflows there in onnxruntime). `to_torch` builds a
  `TransformedDistribution` of `Uniform(0, 1)`.
- **`IndependentGumbel`**: `loc` is the mode; `mean = loc + γ·scale` (Euler–Mascheroni `γ`),
  `stddev = scale·π/√6`.
- **`IndependentCauchy`**: `mean` and `stddev` do not exist and raise `ValueError`. The cdf is
  `½ + atan(z)/π`, computed as `atan(−1/z)/π` for `z < 0` (relative accuracy in the lower
  tail).
- **`IndependentAsymmetricLaplace`**: scipy's `laplace_asymmetric` with `kappa = asymmetry`.
  `loc` is the `p₀`-quantile, not the median. `log p₀ = −softplus(−2 log κ)` and
  `log(1 − p₀) = −softplus(2 log κ)`, so nothing overflows for extreme `κ`. `to_torch` raises
  `NotImplementedError`: torch has no equivalent family.
- **`IndependentJohnsonSU`**: scipy's `johnsonsu(a=skewness, b=tailweight)`. With
  `w = exp(1/tailweight²)`: `mean = loc − scale·√w·sinh(skewness/tailweight)`,
  `var = ½·scale²·(w − 1)(w·cosh(2·skewness/tailweight) + 1)`, `w − 1` from `_math.expm1`,
  both in log space where a factor would overflow, so that they overflow only where they leave
  the float range (in float32 the stddev below `tailweight ≈ 0.106` at zero skewness);
  quantiles overflow only when the quantile itself exceeds the float32 range. `to_torch` raises
  `NotImplementedError`. The expected excess is the excess of the log-normal `scale·V/2`,
  `V = exp((Z − skewness)/tailweight)`, plus the deficit of `scale/(2V)`, at
  `scale·e^{±u}/2`, `u = asinh((k − loc)/scale)` (`lognormal_excess_and_deficit`); the tail
  means are Rockafellar–Uryasev or the closed form in log space, whichever loses fewer digits
  per element, `±inf` beyond the float range; not served by the exporters, whose
  `upper_cvar=` and `lower_cvar=` raise (no light enough graph). No entropy: it needs
  `E[log cosh((Z − skewness)/tailweight)]` (design 0045).
- **`IndependentSplineQuantile`** (design 0010): a piecewise-linear quantile function with
  an exponential tail on each side, `Q(a) = k_1 + s_l·log(a/a_1)` below the first level,
  linear between the knots `k_i` at the levels `a_i`, `Q(a) = k_K − s_r·log((1 − a)/(1 − a_K))`
  above the last. The levels are constants of the head: `i/(K + 1)` for an odd
  `num_knots = K ≥ 3` (default 19), or `levels=`, at least 2, increasing, inside (0, 1).
  `loc` is the knot at the level nearest to 0.5 (`loc_level`; the lower one of a tie),
  `gaps` are the differences of consecutive knots, and `left_scale`, `right_scale` the
  tail scales: `K + 2` raw values per element, in the layout `loc`, `gaps` (row-major, the
  piece index fastest), `left_scale`, `right_scale`.
  - Every formula works with `y − loc` and the offsets of the knots from `loc`, sums of
    the gaps outwards from the anchor, never with differences of knots, which are `0/0`
    in float32 when a gap is at `min_positive`.
  - **Trained with `CRPSLoss`**: `has_crps`; `NLLLoss` raises `TypeError` (SPEC §10), because
    the gradient of a piecewise-constant density only narrows the piece that holds `y`.
    The CRPS splits each piece at `y` clamped into it, with `t = clamp((y − k_i)/g_i, 0, 1)`
    and `f = a_i + (a_{i+1} − a_i)·t`:
    `g_i·[t·(a_i² + a_i·f + f²) + (1 − t)·((1 − f)² + (1 − f)(1 − a_{i+1}) + (1 − a_{i+1})²)]/3`,
    and a tail adds `a_1²·s_l/2 + d + 2·a_1·s_l·expm1(−d/s_l)` with `d ≥ 0` the distance of
    `y` beyond the outer knot. Its gradient in `y` is bounded by 1.
  - `log_prob` (for evaluation) reads a table of `K + 1` values, the two tails and
    `log((a_{i+1} − a_i)/g_i)`, at the number of knots at or below `y` (`gather`); the
    density at a knot is that of the piece to its right. The cdf sums the left tail, the
    clamped share of every piece and the right tail, without a branch.
  - `mean = loc + a_1·(o_1 − s_l) + Σ (a_{i+1} − a_i)(o_i + g_i/2) + (1 − a_K)(o_K + s_r)`
    with `o_i` the offsets; the variance is a sum of non-negative terms around the mean,
    `(a_{i+1} − a_i)(u² + uv + v²)/3` per piece with `u, v` its ends minus the mean and
    `a_1·((o_1 − s_l − mean)² + s_l²)` per tail. Both always exist.
  - Quantiles are of the exact tier and cannot cross: a level inside a piece starts from
    the knot nearer to `loc` and is clamped to the other one. `safe_value` is `loc`.
    `to_torch` and `kl_divergence` raise `NotImplementedError`.
- **`IndependentRationalQuadraticSpline`** (design 0035): the knots, levels and tails of
  `IndependentSplineQuantile`, joined by monotone rational-quadratic pieces (Gregory and
  Delbourgo; the transform of neural spline flows, here from a uniform base) instead of
  straight lines, so that the density is continuous and the head trains with `NLLLoss`.
  On the piece `[a_i, a_{i+1}]` of width `w_i`, gap `g_i` and slope `s_i = g_i/w_i`,
  `Q = k_i + g_i·(ξ² + δ₀ξ(1 − ξ))/(1 + (δ₀ + δ₁ − 2)ξ(1 − ξ))`, `ξ = (a − a_i)/w_i`, with
  `δ₀ = d_i/s_i` and `δ₁ = d_{i+1}/s_i` the derivatives of `Q` at the knots over the slope.
  `2K` raw values per element, in the layout `loc`, `gaps`, `left_scale`, `right_scale`,
  `derivative_ratios` (the piece or knot index fastest).
  - The inner derivatives are `d_i = ρ_i·√(s_{i−1}·s_i)`, `ρ = derivative_ratios`; the outer
    ones `d_1 = s_l/a_1` and `d_K = s_r/(1 − a_K)` match the tails, so the density
    `1/Q'(F(y))` is continuous everywhere. `log δ` is clamped to `[−40, 40]`. At `ρ = 1` and
    equal slopes every piece is straight: the head equals `IndependentSplineQuantile` up to
    `min_positive`.
  - The cdf and `log_prob` invert the piece that holds `y` as the stable root of a
    quadratic, `ξ = 2ρ/(b + √(b² + 4(1 − b)ρ))` with `b = δ₀ − ρ(δ₀ + δ₁ − 2)` and `ρ` the
    share of the gap below `y`, and `log Q' = log s + log(δ₁ξ² + 2ξ(1 − ξ) + δ₀(1 − ξ)²) −
    2 log(denominator)`.
  - Every integral over a piece is closed form in `A = (2 + δ₀ + δ₁)/4`, `r = 1 − 1/A` and
    `Δ = (δ₀ − δ₁)/2`: a power series in `r` (26 terms in float32, 56 in float64) for
    `0 ≤ r ≤ ½`, one in `q = 1 − A ∈ (0, ½]` with positive terms for `r < 0`, and the
    closed form through `atanh(√r)/√r` for `r > ½` (the partial integral of the excess
    uses `atan(√−r)/√−r` for `r < −½`). `E R = ½ + Δ·P/(4A)` gives the
    mean, `∫(R − ½)² = (4·M₁₂ + Δ²T)/(16A²)` the variance as a sum of non-negative terms
    around the mean, `∫ξR = ¼ + M₁₁/(4A) + Δ·P/(8A)` the Gini term of the CRPS, and
    `∫log R' = −log A + J − 2L` the entropy, `J` half the integral of the log of the
    numerator over `u = 2ξ − 1` from its real or complex roots. The partial integral
    `∫_ξ^1 R` gives `expected_excess` and, mirrored, the deficit. Against mpmath, in
    float64 for derivatives from `1e-8` to `1e8`, every integral of a piece is within
    `5e-12`, the log slope within `5e-12·(1 + |log δ₀| + |log δ₁|)` (design 0035).
  - **Trained with `NLLLoss`**, or `CRPSLoss`, which is closed form: `E|Y − y|` (the excess
    plus the deficit at `y`) minus `∫(2a − 1)Q(a)da`. From a zero start, maximum likelihood
    can settle with the knots off their levels where the target has a gap between modes;
    a few epochs of `CRPSLoss` first place them (design 0035).
  - Quantiles are of the exact tier and cannot cross: a level inside a piece starts from
    the knot nearer to `loc` and is clamped to the other one, and the served levels are
    made non-decreasing. `safe_value` is `loc`. `to_torch` and `kl_divergence` raise
    `NotImplementedError`.
- **`IndependentHistogram`** (designs 0017, 0032): `K = num_bins ≥ 2` bins with edges
  `b_0 < … < b_K` and widths `w_k = b_{k+1} − b_k`, density `π_k / w_k` in bin `k`,
  `π = softmax(logits)`, 0 outside `[b_0, b_K]` (`log_prob = −inf`). `K` raw values per
  element, the bin index fastest. The edges are the float32 buffer `edges` of shape
  `(E, K + 1)`; `low` and `high` are its outer edges. A `state_dict` with the buffers `low`
  and `high` of the heads before design 0032 loads into equal bins between them.
  - **Bounds** are required: `bounds=(low, high)`, scalars or tensors of shape E, finite,
    `high > low`; or `bounds="auto"`, which leaves `edges` at NaN until
    `estimate_target_stats_(y, mask)` sets the range of the observed targets widened by 5 %
    on each side, or, with `robust=True`, their 0.5 % and 99.5 % quantiles (interpolated as
    `robust=True` of SPEC §7), with no margin. Until then `forward` and every method raise
    `RuntimeError` naming the fix; the check is a Python flag, set again by
    `load_state_dict`. `bounds=None` raises `ValueError` naming both options. With fixed
    bounds `estimate_target_stats_` raises `TypeError`, as for heads without a role (SPEC §7);
    `logits` has no role, so there is no standardisation.
  - **`spacing`**: `"uniform"` (default) cuts the range into equal bins; `"quantile"` puts
    the inner edges at the `j/K` quantiles of the observed targets and the outer edges at
    the range, and needs `bounds="auto"` (`ValueError` otherwise). Edges that coincide in
    float32 (repeated targets) raise `ValueError` naming the flat element and the fixes.
  - **`tails="gpd"`** (design 0032) replaces the first and the last bin by tails: below
    `b_1` the density is `π_0·g_0(b_1 − y)` and above `b_{K−1}` it is
    `π_{K−1}·g_1(y − b_{K−1})`, each `g` a generalised Pareto density with scale `σ` and
    shape `ξ ∈ [0, 0.75]` (`ξ = 0` the exponential), in the float32 buffers `tail_scale`
    and `tail_shape` of shape `(E, 2)`, left then right. The support is the real line.
    `estimate_target_stats_` fits each tail to the distances of the observed targets
    beyond its inner edge by the estimator of Zhang and Stephens: a fitted `ξ < 0` becomes
    the exponential with `σ` the mean distance, `ξ > 0.75` is clamped and `σ` refitted by
    maximum likelihood (bisection on the score). With fewer than 10 distances, or fixed
    bounds, `ξ = 0` and `σ = w/log 2` with `w` the width of the outer bin: half of the
    tail mass lies within one bin width. With `L = log1p(ξd/σ)/ξ` (`d/σ` at `ξ = 0`), the
    survival function is `S(d) = e^{−L}`, `log g = −log σ − (1 + ξ)L`, the inverse
    survival `σ·expm1(−ξ log r)/ξ`, `E D = σ/(1 − ξ)`, `Var D = σ²/((1 − ξ)²(1 − 2ξ))`
    (`inf` for `ξ ≥ ½`), `E min(D, x) = −σ/(1 − ξ)·expm1(−(1 − ξ)L(x))` and
    `E(D − x)⁺ = σ/(1 − ξ)·e^{−(1 − ξ)L(x)}`.
  - **`train_nll`** is the cross-entropy `−Σ_k t_k log π_k` of a target `t` over the bins,
    plus `log w_j` of the bin `j` of `y`, or `−log g(d)` in a tail, so that `"none"`,
    one-hot, equals `−log_prob`. Without tails `y` is clamped into `[low, high]` first. The
    targets use the position in bin units, `u = j + (y − b_j)/w_j`, linear in each bin and
    extended linearly beyond the outer edges: `"two_hot"` splits the mass between the two
    bins whose centres `i + ½` surround `u`, which keeps the mean in bin units;
    `"gaussian"` (default) gives bin `i` the mass of `N(u, smoothing_width²)` in
    `[i, i + 1)`, normalised over `[0, K]`, or with tails with the mass below 1 and above
    `K − 1` in the tails. Smoothing is not a proper score for the histogram: it trains a
    distribution wider by about the smoothing, as a regulariser. Without tails the loss
    warns once (SPEC §10) with the number of targets outside the bounds.
  - The bin of `y` is `j`, the number of inner edges at or below it (a comparison and a
    sum). The cdf is the exclusive cumulative sum at `j` plus `π_j·clamp((y − b_j)/w_j,
    0, 1)`, and `π_0·S(b_1 − y)` or `1 − π_{K−1}·S(y − b_{K−1})` in a tail. The quantile
    is the first bin whose cumulative mass reaches `q`, linear within it, or the inverse
    survival function of a tail at `q/π_0` or `(1 − q)/π_{K−1}`; exact tier, no crossing.
    The mean and the variance sum each piece's centre and variance, relative to the
    middle edge: `b_k + w_k/2` and `w_k²/12` for a bin, `b_1 − E D` or `b_{K−1} + E D` and
    `Var D` for a tail. The CRPS splits each bin at `y` clamped into it, with
    `t = clamp((y − b_k)/w_k, 0, 1)`, `F_k` the cdf at its left edge,
    `G_k = 1 − F_{k+1}` from a reversed cumulative sum, `f = F_k + π_k t` and
    `g = G_k + π_k (1 − t)`: `w_k·[t(F_k² + F_k f + f²) + (1 − t)(g² + g G_k + G_k²)]/3`,
    plus the distance of `y` beyond a bound; each tail adds
    `π²σ/(2 − ξ) + d − 2π·E min(D, d)`, `d` the distance of `y` beyond its inner edge (0
    on the other side). `safe_value` is the middle of `[low, high]`; without tails
    `_to_support` clamps samples into `[low, high]`. `to_torch` raises
    `NotImplementedError`.
- **`IndependentBernoulli`**: no standardisation (no role). `link` maps the raw output
  `η` to `logits = logit(p)`: `"logit"` (identity, default), `"probit"` (`p = Φ(η)`,
  via `_math.log_ndtr_safe`), `"cloglog"` (`p = 1 − exp(−e^η)`, capped at `η = 80`) or
  `"cauchit"` (`p = ½ + atan(η)/π`). `y` in any real, integer or bool dtype; values other
  than 0 and 1 have `log_prob = −inf`. `log_prob` is `−binary_cross_entropy_with_logits`;
  `p = exp(−softplus(−logits))` and `1 − p` likewise, so rare events keep relative
  accuracy in ONNX. The cdf is a step. `crps` is the Brier score `(y − p)²` on `{0, 1}`
  (`t(1 − p)² + (1 − t)p² + max(−y, 0) + max(y − 1, 0)` with `t = clamp(y, 0, 1)`).
  `logits = logit_scale * ℓ / temperature + logit_bias` after the link (buffers, the
  identity after construction); `fit_calibration_(raw, y)` fits the temperature on held-out
  rows, `method="platt"` the scale and bias per element (SPEC §11.11, designs 0029, 0034).
  `safe_value` is 0. `init_bias_(proj, probs=...)` works through the alias, inverted
  through `link`.
- **`IndependentWeibull`**: `y > 0`, scale-only standardisation. The cdf is
  `−expm1(−(y/scale)^k)` with `_math.expm1`; `mean` and `stddev` come from
  `_math.weibull_moments`. `safe_value` is `scale`.
- **`IndependentLogLogistic`**: `y > 0`, scale-only standardisation, whose statistic is the
  geometric mean of `y`, an estimate of the median that exists where the mean does not
  (SPEC §7.2); `log y` is logistic
  with location `log scale` and scale `1/β`, `β` = `concentration`, the tail index
  (`P(Y > y) ~ (y/scale)^(−β)`). With `t = β·log(y/scale)`, the cdf is `sigmoid(t)` and
  `log_prob` is `log β − log y + logsigmoid(t) + logsigmoid(−t)`. `mean` exists for `β > 1`
  and `stddev` for `β > 2`; elsewhere they are `inf`, element by element, so the default
  summaries are none and `p50`, `p90` are served (design 0031, D2). `expected_excess` and
  `upper_cvar` are `inf` where the mean is; `lower_cvar` stays finite, the incomplete
  beta function of a parameter `1 − 1/β ≤ 0` (designs 0033, 0045), `inf` only beyond the
  float range. No KL divergence; the CRPS is not implemented, by decision (SPEC §9.5).
  `safe_value` is `scale`.
- **`IndependentDagum`**: `y > 0`, the Dagum (Burr III) distribution, `F = sigmoid(t)^p` with
  `t = a·log(y/scale)`, `a` = `concentration` (the upper tail index), `p` = `shape` (the
  lower tail decays as `y^(a·p)`); `shape = 1` is the log-logistic head. Scale-only
  standardisation with the geometric mean, as the log-logistic head. `log_prob` is
  `log(a·p) − log y + p·logsigmoid(t) + logsigmoid(−t)`. `mean` (`a > 1`) from
  `lgamma(p + c) − lgamma(p)` centred with Stirling's formula, `stddev` (`a > 2`) from
  second differences of `lgamma` summed as positive series; both `inf` elsewhere, so the
  default summaries are none. The tail integrals are incomplete beta functions for
  `shape < 10` and an expansion in incomplete gamma functions from there, up to
  `−log ℓ = shape` (a series in `−log ℓ / shape`, convergent below 2π); the excess is
  their Rockafellar–Uryasev form. Accuracy and its corners in the Notes (design 0031,
  D4). Without a mean, `lower_cvar` stays finite for `shape <= 20` (designs 0033, 0045),
  NaN above. No KL divergence; the CRPS is not implemented, by decision (SPEC §9.5).
  `safe_value` is `scale`.
- **`IndependentLevy`**: `y > 0`, the Lévy distribution with location 0 (the stable
  distribution with `α = ½`, `β = 1`; the inverse gamma with shape ½ and scale `scale/2`,
  which `to_torch` returns). Scale-only standardisation, whose statistic is the harmonic mean
  `n/Σ(1/y)`, the maximum-likelihood scale, not the mean of `y`, which does not exist
  (SPEC §7.2). The location is not a distribution parameter: the support would depend on it,
  and a target below it has an infinite NLL. `log_prob` is `−(r − log r)/2 − log y − log√(2π)`
  with `r = scale/y`, `log r` from `log scale − log y` where `r` leaves the float range; the
  cdf is `2·_math.ndtr(−√r)`, relative in the lower tail. `mean` and `stddev` do not exist
  and raise `ValueError`; the default summaries are `p50` and `p90`. `crps` is infinite
  (`1 − F` decays as `y^(−½)`), so `has_crps` is `False`. `expected_excess` and `upper_cvar`
  raise `ValueError` (no mean); `lower_cvar` is `scale·T₁(a)/a` (SPEC §9.16). `safe_value`
  is `scale`.
- **`IndependentGamma`**: `y > 0`, scale-only. `log_prob` is centred:
  `−log y − k·φ(z/k) + ½log(k/2π) − r(k)` with `z = y/θ`. The cdf is `_math.gammainc`; quantiles
  meet the special tier. `sample` and `rsample` use `torch.distributions.Gamma.rsample`
  (`generator=` supported); `transform_noise` agrees with them in distribution only (design
  0001, D9). `to_torch` passes `rate = 1/scale`. `safe_value` is the mean.
- **`IndependentBeta`**: mean-precision parameterisation, `α = proportion·concentration`,
  `β = (1 − proportion)·concentration` (design 0001, Q1). No standardisation. `log_prob` is
  `_math.log_beta_prefactor(α, β, y, 1 − y) − log y − log(1 − y)` (centred). `y` equal to 0 or
  1 has `log_prob = −inf`. Quantiles meet the special tier; float32 cannot resolve `y` within
  `6e-8` of 1. Log-space gamma draws, `log G(a) = log G(a + 1) + log(U)/a`, neither underflow
  for small concentrations nor lose `generator=`. `safe_value` is `proportion`.
- **`IndependentKumaraswamy`**: `0 < y < 1`, `F = 1 − (1 − y^a)^b` with `a` =
  `concentration1` and `b` = `concentration0`, the names and order of
  `torch.distributions.Kumaraswamy`; raw 0 gives the uniform distribution. No
  standardisation. The beta distribution's shapes with a closed-form cdf, quantiles and
  `rsample`: no root finding. `log_prob` is `log(ab) + (a − 1)log y + (b − 1)log(1 − y^a)`,
  `log(1 − y^a) = log1mexp(a·log y)`, so both tails keep their relative accuracy; `y` equal
  to 0 or 1 has `log_prob = −inf`. With `c = 1/a`, `mean = Γ(1 + c)Γ(1 + b)/Γ(1 + b + c)`
  (`log B` centred with Stirling's formula); `stddev` from the second differences of
  `lgamma` summed as positive terms up to `c = 2`, the logs of the moments above it, and a
  series in `b` below `b = 0.1`, where those cancel. Entropy in closed form. The excess is
  one positive term, `mean·I_{1−k^a}(b + 1, c)`; the tail means are incomplete beta
  functions below `concentration0 = 10` and the expansion in incomplete gamma functions of
  `IndependentDagum` from there, while `c ≤ b^(2/3)` and `−log v ≤ 1` (the series beyond). Accuracy and its corners in the Notes
  (design 0031, D5). No KL divergence; the CRPS is not implemented, by decision (SPEC §9.5).
  `safe_value` is the median.
- **`IndependentPoisson`**: counts in any dtype; non-integer or negative `y` has
  `log_prob = −inf`. Scale-only on `rate`: `y` is never transformed and there is no NLL offset
  (a mass has no Jacobian). `log_prob` is centred, `−k·φ(λ/k) − ½log(2πk) − r(k)` for `k ≥ 1`
  and `−λ` for `k = 0`. The cdf is `1 − gammainc(⌊y⌋ + 1, λ)`. Quantiles rest on the bound
  `F(k − 1) ≤ Φ(G(k)) ≤ F(k)` (Harremoës, 2016, Corollary 3), at any `λ` and level; where `q`
  lies within the accuracy of the cdf of a jump of `F`, the neighbouring count can come out.
  Float32 represents counts exactly up to `2^24`.
  `safe_value` is 0.
- **`IndependentNegativeBinomial`**: NB2, `rate` = mean `μ`, `concentration` = `r`,
  `var = μ + μ²/r`; `rate` differs from NumPyro's `GammaPoisson` rate. Scale-only on `rate`, as
  for Poisson. `log_prob = log_beta_prefactor(r, k + 1, p, 1 − p) − log(k + r) − log(1 − p)` with
  `p = r/(r + μ)`, `1 − p = μ/(r + μ)` (centred). The cdf is `betainc(r, ⌊y⌋ + 1, p, 1 − p)`.
  Quantiles rest on `F(k − 1) ≤ F_Γ(x_k) ≤ F(k)` for every integer `k`, with `x_k` the gamma
  point of the same signed root, `G_Γ(x_k) = G(k)` (Harremoës, 2016, Theorem 7.1): the root
  `m` of `G(m) = G_Γ(x_q)` then gives `F(⌈m⌉) ≥ q > F(⌈m⌉ − 2)`, at any `μ`, `r` and level;
  the gamma quantile takes no gradient. The bound fails by less than 1e-7 in level for `r < 0.02` and `μ > 1e6`
  (design 0024), within the accuracy of the cdf. `to_torch` passes `total_count = r`,
  `logits = log(μ/r)`. `safe_value` is 0. The expected excess and deficit come from the
  gamma-Poisson dual as the beta excess of `IndependentBeta`, positive terms; the lower tail
  mean counts the values below the quantile with the head of concentration `r + 1`, without
  the cancellation of Rockafellar–Uryasev at a spike at 0 (design 0045). No entropy (an
  infinite series).
- **`IndependentCategorical`**: `y` holds class indices of exact shape `[B..., *E]` in any
  dtype; other values have `log_prob = −inf`. No standardisation. `cdf`, `cdf_below` and `quantiles`
  raise `NotImplementedError`; `mean` and `stddev` do not exist. Summaries `probs` (`[B..., *E, K]`)
  and `mode` (`argmax`, `int64`), both head methods; the default is `probs`. `safe_value` is 0.
  `logits = logit_scale * ℓ / temperature + logit_bias` (buffers, the identity after
  construction); `fit_calibration_(raw, y)` fits the temperature on held-out rows,
  `method="vector"` a scale and bias per element and class (SPEC §11.11, designs 0029, 0034).
- **`IndependentTruncatedNormal`**: `low`, `high` are Python floats in original units (at least
  one; `None` for an open side; `low < high`). `α = (low − loc)/scale`, `β = (high − loc)/scale`,
  `Z = Φ(β) − Φ(α)` in one of three forms (both bounds below the median, both above, across),
  `log Z` from `log_ndtr` with sanitised branch inputs on the training path. In float32 the
  moments and quantiles lose precision when the interval keeps less than about 0.1 % of the
  parent mass, and `Z` underflows below about 1e-38. `safe_value` is
  `clamp(loc, low, high)`. `to_torch` raises `NotImplementedError`.
- **`IndependentCensoredNormal`** (Tobit): `y == low` contributes `log Φ(α)`, `y == high`
  contributes `log Φ(−β)`, other `y` the normal density; the comparison is exact, so users pass
  clipped data. The cdf is `Φ(z)` on `[low, high)` and 1 from `high`. The variance is the
  centred second moment of the clipped variable, the integral of `(y − mean)²` over the
  interval plus each bound's point mass times its squared distance to the mean, so no large
  moments cancel; narrow intervals use quadrature. `safe_value` is `clamp(loc, low, high)`. `to_torch` raises
  `NotImplementedError`.
- **Mixtures of other families** share a private base with `IndependentMixtureNormal`
  (`layers/heads/_mixture.py`). Component cdfs are ONNX-safe: Laplace and logistic in closed
  form, log-normal via `ndtr` of `log y`, Student's t via the cdf of `IndependentStudentT`.
  Inside the quantile bisection the Student's t cdf is a Chebyshev series fitted once for `ν`
  (`student_t_cdf_cheb`, design 0021). The log-normal mixture lives on `log y` (transform, Jacobian and statistics as for
  `IndependentLogNormal`). Moments exist when the components' do. `to_torch` builds a
  `MixtureSameFamily`.
- **Hurdle and zero-inflated heads** share a private base (`layers/heads/_zero.py`): a gate
  `π = sigmoid(gate_logits)` and a base head whose distribution parameters follow
  `gate_logits` in the raw layout. `P(0) = π + (1 − π)·P_c(0)`, `P(y) = (1 − π)·P_c(y)`;
  continuous bases have `P_c(0) = 0` (hurdle). Hurdle heads standardise over `y > 0` only.
  Moments are centred: `var = (1 − π)·Var_c + π(1 − π)·E_c²`. `safe_value` is 0. `to_torch`
  raises `NotImplementedError`. `init_bias_` accepts `gate_probs=`. The expected excess and
  deficit are the base's weighted by the gate; the zero-inflated negative binomial head's
  lower tail mean is its base's form, the zeros adding no count (design 0045).
- **`IndependentTweedie(power=p)`**, `1 < p < 2` fixed: the sum of `N ~ Poisson(λ)` gamma
  amounts of shape `α = (2 − p)/(p − 1)` and scale `γ = μ/(λα)`, with `μ` = `rate` (the
  mean) and `λ` = `event_rate`; `P(0) = e^{−λ}`, with no gate. `λ` instead of the
  dispersion `φ = μ^{2−p}/(λ(2 − p))` keeps the standardisation scale-only, over every `y`,
  zeros included (design 0031, D7). `log_prob` is the log-sum of 128 centred terms
  `log Pois(j; λ) + log Gamma(y; jα, γ)` around the mode `j* = λ(y/μ)^{2−p}` of the series
  (Dunn and Smyth), stepping by `h > 1` where they spread over more than 128 integers; the
  cdf is `e^{−λ} + Σ_j Pois(j; λ)·P(jα, y/γ)` over 128 terms that a first pass places,
  256 incomplete gamma functions per element. `stddev = μ/√(λ(2 − p))`. No quantiles, no
  noise: an exported graph serves `mean`, `stddev` and the distribution parameters, and
  `sample` draws directly. No entropy, CRPS, KL divergence or tail risk. `safe_value` is
  the mean. `to_torch` raises `NotImplementedError`. Accuracy in the Notes.
- **Joint heads** (`joint_ndims = 1`, SPEC §6): `MultivariateNormalTriL` takes `event_shape = E ≥ 2`
  only. `log_prob` uses `solve_triangular` and the log of the diagonal; with a per-element mask
  the loss uses the masked covariance `M Σ M + (I − M)`, the exact marginal of the observed
  elements, through the QR decomposition of `[M L, I − M]ᵀ` (never `L Lᵀ`, whose condition number
  is squared). `to_torch` returns `MultivariateNormal`.
- `MultivariateNormalLowRank` evaluates `log_prob` with the Woodbury identity in `O(E R²)`:
  the capacitance factor comes from the QR decomposition of `[I; D⁻¹W]`, and the quadratic form
  is the sum of squares `‖r̃ − W̃z‖² + ‖z‖²`, never a difference. With a mask, unobserved
  elements get `W = 0`, `d = 1` and residual 0, which gives the exact marginal.
- `MultivariateStudentTTriL` and `MultivariateStudentTLowRank` (design 0004) have a fixed
  `df`. `log_prob` is `log Γ((ν + n)/2) − log Γ(ν/2) − (n/2) log(νπ) − log|L| −
  (ν + n)/2 · log1p(m/ν)`, with `m` and `log|L|` from the triangular solve or the
  Woodbury form of the normal heads; `log1p(m/ν)` is `2 log s + log1p(‖u/s‖²/ν + s⁻² − 1)` from
  the whitened residual `u`, `s = max(1, maxᵢ|uᵢ|)` (a constant for autograd), so it stays finite
  where `m` itself overflows float32; `n` is `E`, or the number of observed elements under a
  mask, whose sub-vector is a multivariate t with the same `ν` (exact marginal). Element `i`
  is `t_ν(loc_i, σ_i)`: `mean` for `ν > 1`, `stddev` `σ_i √(ν/(ν − 2))` for `ν > 2`;
  default `mean`, or nothing for `ν ≤ 1`. `to_torch` raises `NotImplementedError`.
- `GaussianCopulaLowRank` (design 0004) wraps a marginal head of `event_shape = (E,)`,
  `E ≥ 2`, one of Normal, LogNormal, Logistic, Laplace, Gumbel, Weibull, Cauchy,
  StudentT, Gamma (`TypeError` for the others). It owns the standardisation, by the
  marginal's roles; a marginal with its own statistics raises `ValueError`. `log_prob` is
  `Σ log f_i − ½‖u‖² + ½‖z‖² − log|C|^½` with `u` from the Woodbury whitening of the
  scores `z`; a mask uses the observed sub-copula (exact). The scores come from two
  private hooks of the marginal families: `_normal_score(p, y) = Φ⁻¹(F(y))` from
  `ndtri_log(log F, log(1 − F))`, each log accurate in its own tail (closed forms;
  `standard_log_tail` for Student-t: its Chebyshev form where fitted, `betainc` at small
  `x` otherwise; `log_gammainc_pair` for Gamma: series, a small-`a` form of `Q`, and
  Legendre's continued fraction above `a + √a + 1`), and `_from_normal_score(p, w) =
  F⁻¹(Φ(w))` (closed forms; safeguarded Newton, `newton_bisect`, on the log of the smaller
  tail: Student-t in `asinh t`, four steps on its Chebyshev form and eight without it
  (design 0023); Gamma in `log x`, eight steps). Never `ndtri(F)`: from `F` alone every
  score beyond about 5 is wrong in float32. `cdf`, quantiles and summaries are the marginal's,
  but `entropy`, which is joint: the marginal entropies plus `log √det C ≤ 0` (design 0045).
- `StudentTCopulaLowRank` couples the same continuous marginals through a Student's t copula
  with fixed `df > 0` and unit-row correlation `C`, giving symmetric tail dependence. Scores
  `t_i = T_ν⁻¹(Φ(z_i))` come from the marginal's tail-accurate normal scores by safeguarded
  Newton on the log tail with exact chain-rule gradients `φ(z_i)/t_ν(t_i)`. `log_prob` uses
  Woodbury whitening and `_log1p_maha`; a mask gives the exact observed sub-copula. `cdf`,
  quantiles and summaries are the marginal's, but `entropy`, which is joint: the marginal
  entropies plus `log √det C + H_E(ν) − E·H_1(ν)`, the constant not 0 for `C = I`, where
  uncorrelated t scores are not independent (design 0045). The Student's t log tail (`standard_log_tail`)
  keeps its relative accuracy for every `df`: the Chebyshev form (`student_t_log_tail_cheb`,
  design 0023) where `student_t_cdf_chebyshev` has coefficients (float32 up to `df` of about 1900,
  float64 up to about 270), four Newton steps for its inverse. Otherwise, below `df = 10`,
  the incomplete beta series; from `df = 10` on, Hill's transform (ACM 395) at `t² < df`,
  where the series would cancel, and the series without its symmetry, in log space,
  beyond; eight Newton steps.
- `MixtureMultivariateNormalDiag` shares the weights across the vector: `log_prob` is
  `logsumexp_k(log π_k + Σ_i log N(y_i | μ_ik, σ_ik))`; a mask drops unobserved elements from the
  sum (exact marginal). Marginal methods use the per-element mixture with the same weights.
- `Dirichlet` is joint (`joint_ndims = 1`) over the last dim of `event_shape = (..., E)`, `E ≥ 2`. Its support is shares in `(0, 1]` that sum to 1
  within `1e-6·E`; for a partially observed vector, the observed shares sum to at most 1
  (`_in_support_observed`). `log_prob` is centred: `−Σ α_i φ(y_i α₀/α_i) + ½(Σ log α_i − log α₀)`
  plus Stirling remainders, with `φ(r) = r − 1 − log r` (direct form for `r > 2`). With a mask,
  the observed shares and their remainder follow `Dirichlet(α_O, Σ_{i∉O} α_i)`. `safe_value`
  is the mean.
- `AnyOrderCategorical` (design 0037) is joint (`joint_ndims = 1`) over `event_shape = E`,
  `E ≥ 2` labels in `0, ..., C − 1`; it owns a conditioner, a two-layer network that maps
  `context` and the observed labels (a "not observed" token for the others) to the logits of
  every label. `log_prob` is the chain `Σ_i log p(y_i | y_<i)` in the order of the labels:
  exact, `E` passes batched in one. `train_nll` in training mode is the chain in a random
  order per row (the any-order, masked-diffusion objective), and `−log_prob` in eval mode;
  with a mask, `NLLLoss` takes the chain over the observed labels (a random order in training
  mode). `probs` (default summary) is one pass with no label observed, and
  `conditional_probs(p, y, observed)` one pass given the observed ones, ONNX-safe, its check
  of the observed labels eager only: the conditioner's answers, equal to the chain's
  marginal for the first label only. `safe_value` is 0. No
  entropy, KL, CVaR, CRPS, cdf or quantiles; `to_torch` raises. The memory of `log_prob`
  and the loss grows as `E²·(C + 1)` per row, the one-hot inputs of the conditioner; the
  constructor warns above 250,000.
- `IndependentVonMises`: `log_prob = −2κ sin²((y − μ)/2) − log(2π i0e(κ))` (centred, periodic:
  every finite `y` is in the support). Summaries `mean` (`loc` wrapped to `[−π, π)` with
  `floor`) and `circular_stddev` (`√(−2 log(I₁/I₀))`); `stddev` does not exist. cdf, quantiles
  and samples cut the circle opposite `m = wrap(loc)` (as scipy): `cdf(y) = ½ + G(wrap(y − m))`.
  The cdf is Hill's algorithm (ACM 518): 52-term series with backward Bessel ratios below
  `κ = 50`, `ndtr(2√κ sin(d/2)/i0e·√(2πκ))` above; error ≤ 3e-6 ("erf" tier). The series'
  coefficients `r₁⋯rₙ/n` are formed once per `κ`, so one evaluation is a product with
  `sin(n d)` and a sum. Quantiles reach the cdf's rounding: 1e-15 (float64), 2e-7 (float32).
  `safe_value` is `m`. `_math.log1p` replaces `log1p`, which ONNX lacks.
- **`IndependentSkewStudentT`**: two-piece Student's t (Fernández & Steel, 1998) with fixed
  `df > 0` and learned `asymmetry` `γ > 0`; `γ = 1` recovers `IndependentStudentT`. `mean`
  exists for `df > 1` and `stddev` (centred, `(M₂ − M₁²)(γ − γ⁻¹)² + M₂`) for `df > 2`.
  Quantiles meet the special tier. The Student's t tail (`standard_log_tail`, shared with
  `IndependentStudentT` scores and `StudentTCopulaLowRank`) is `student_t_log_tail_cheb`
  where `student_t_cdf_chebyshev` has coefficients for `df` and the dtype, so it keeps its
  relative accuracy below the smallest float (design 0023). `to_torch` raises
  `NotImplementedError`.
- **`Wishart` and `InverseWishart`**: joint (`joint_ndims = 2`) over `(..., p, p)` SPD
  matrices (`p ≥ 2`) with fixed `df > p − 1`. `log_prob` uses `cholesky_ex` and triangular
  solves (`‖L⁻¹ L_Y‖_F²` for Wishart, `‖L_Y⁻¹ L‖_F²` for InverseWishart); non-SPD or
  asymmetric targets get `−inf`, and a partial mask puts a matrix out of support.
  `InverseWishart` `mean` exists for `df > p + 1` and `stddev` for `df > p + 3`. Both have
  closed-form centred KL divergences and `rsample` via Bartlett factors; every sample is
  symmetrised and gets `100·eps·max(diag)` added to its diagonal, a shift of every sample, not
  only of those that rounding left singular (an exception to SPEC §9.3). `safe_value` is `I_p`
  for `InverseWishart` and `t·I_p` for `Wishart`, `t = tiny / eps` of the dtype (about
  `1e-31` in float32): its `log_prob` has the trace term `t·‖L⁻¹‖_F²`, which with `I_p`
  overflows when `scale_tril` is ill-conditioned.
  No standardisation role: `min_positive` is an absolute floor on the diagonal of
  `scale_tril`, and `init_bias_(proj, scale_tril=...)` starts the head at the data's scale.
- **`IndependentRightCensoredWeibull` and `IndependentRightCensoredLogNormal`**: survival
  heads with a known `uncensored ∈ {0, 1}` indicator (`source="known"`). Its constructor
  default `1.0` lets serving run without an indicator input, since no summary depends on it;
  a training call that forgets `head(raw, uncensored=...)` falls back to it, so the loss warns
  once (SPEC §10) when no observed target of the batch is censored. `uncensored == 1` contributes
  the log density and `uncensored == 0` the log survival function (`−(y/λ)^k` for Weibull;
  `_math.log_ndtr(−z)` for LogNormal). Summaries, quantiles, samples and KL are those of the
  latent uncensored survival time. `to_torch` raises `NotImplementedError`.
- **`IndependentDiscreteLaplace`**: asymmetric discrete Laplace on `ℤ` (Kozubowski & Inusah,
  2006), the difference of two independent geometric variables of means `rate_pos` and
  `rate_neg`. No standardisation (signed targets). Closed-form PMF, CDF, integer quantiles,
  moments and `transform_noise`. `safe_value` is 0; `to_torch` raises `NotImplementedError`.
  No location parameter: the mode is always 0 and `stddev >= |mean|`.
- **`IndependentZeroOneInflatedBeta`**: proportions on closed `[0, 1]` (Ospina & Ferrari,
  2010), with a 3-way `gate_logits` `(E, 3)` for `(0, (0, 1), 1)` and beta `proportion` and
  `concentration`. Centred variance; Halley beta quantiles in the interior (special tier).
  `safe_value` is `proportion`; `init_bias_` accepts `gate_probs=`; `to_torch` raises
  `NotImplementedError`.

**Default summaries** (SPEC §14): `mean`, `p50`, `p90` for every head above, except
`IndependentStudentT` and `IndependentSkewStudentT`, which drop `mean` when `df <= 1` and do
not support `stddev` when `df <= 2`, `IndependentCauchy`, which serves `p50` and `p90` only,
`IndependentBernoulli`, which serves `mean` only, `Wishart`, which serves `mean` only (no
quantiles), and `InverseWishart`, which serves `mean` only, and nothing when `df <= p + 1`
(`stddev` needs `df > p + 3`).

**Ordinal, binomial and bounded integer heads** (designs 0003, 0036)

| Head | Params (shape) | Quantile | Noise → sample | `rsample` |
|---|---|---|---|---|
| `IndependentOrdinalLogistic(num_categories=K)` | `loc` (E, real, no role), `cutpoints` (E, K − 1, `source="head"`: `c_0 = θ_0`, `c_k = c_{k−1} + softplus(θ_k) + 1e-6`) | closed form: count of `c_k − loc < logit(q)` | `u ~ U(0,1)`; quantile | no |
| `IndependentBinomial(total_count=None)` | `logits` (E, `logits_sigmoid`), `total_count` (E, `source="known"`) | the root `x` of `G(x) = Φ⁻¹(q)`, `G(x) = sgn(x − np)√(2n·KL(x/n ‖ p))`, solved below the mean (mirrored through `G_{n,p}(x) = −G_{n,1−p}(n − x)`) by 6 safeguarded Newton steps in `√x` and one in `x − np`, then 2 steps of integer bisection capped at `n` (design 0024) | `u`; quantile. `sample` uses `torch.binomial` | no |
| `IndependentBetaBinomial(total_count=None, max_total_count=None)` | `proportion` (E, `unit_interval`), `concentration` (E, `positive_exp`), `total_count` (E, known); no roles | exact: count of the cumulative mass over `0, …, max_total_count`; NaN above | `u`; quantile. `sample` draws `p` from the beta (log-space gammas), then `torch.binomial` | no |
| `IndependentMixtureDiscretizedLogistic(num_components=K, low=, high=)` | `logits`, `loc`, `scale` (E, K) | exact: count of the cut points `k + ½`, `low ≤ k < high`, whose cdf is below `q` | `u ~ U(0,1)`; quantile | no |

Notes:

- **`IndependentOrdinalLogistic`**: `P(y <= k) = σ(c_k − loc)`. `log_prob` is
  `log(σ(a) − σ(b))` as `b + log expm1(a − b) − softplus(a) − softplus(b)`, mirrored where
  `a + b > 0`, never a difference of sigmoids. Summaries `probs`, `mode`; default `probs` and
  the quantile `p50`; no `mean` or `stddev`. `estimate_class_cutpoints_(y)` sets the cutpoints
  to the training class shares (each count plus 0.5). `to_torch` returns a `Categorical`.
  `safe_value` is 0.
- **`IndependentBinomial`**: `log_prob` is `log_beta_prefactor(k + 1, n − k + 1, p, 1 − p) −
  log p − log(1 − p) − log(n + 1)`, with `p` clamped at the smallest normal float and the exact
  log difference added back only where it underflows. The cdf is `betainc(n − k, k + 1, 1 − p,
  p)`. Probabilities on the serving path use `exp(−softplus(−x))`. `mean` `np`, `stddev`
  `√(np(1 − p))`; default `mean`. `safe_value` is 0. The expected excess is `n·E[(p − B)⁺]`,
  `B ~ Beta(j, n − j)`, `j = ⌊k⌋ + 1`, plus `(j − k)·P(Y ≥ j)`; the deficit the same through
  `n − Y`; the lower tail mean from `n − 1` trials as the negative binomial head's (design
  0045). No entropy, by decision: its exact sum over `n + 1` values needs a bound on
  `total_count` in the graph (`SPEC.md` §9.17).
- **`IndependentBetaBinomial`**: `α = πc`, `β = (1 − π)c`. `log_prob` is
  `−c KL(π ‖ p̃) − (n + 2) KL(p₁ ‖ p̃) − log p̃ − log(1 − p̃) − log(n + 1)` plus moderate
  logarithms and Stirling remainders, `p̃ = (k + α)/(n + c)`, `p₁ = (k + 1)/(n + 2)`. `mean`
  `nπ`, `stddev` `√(nπ(1 − π)(c + n)/(c + 1))`; default `mean`. `to_torch` raises
  `NotImplementedError`. `safe_value` is 0. `max_total_count=None` is the largest constructor
  `total_count` (1000 without one), derived again by `load_state_dict`; a per-row
  `total_count` above a derived bound warns in the losses and on export (design 0023).
  `entropy`, `expected_excess` and the tail means sum over the cdf's table of
  `max_total_count + 1` masses, positive terms, NaN above it as the cdf (SPEC §9.15, §9.16).
- **`IndependentMixtureDiscretizedLogistic`** (design 0036): the integers `low, …, high`, two
  Python ints with `low < high`; each component puts on `k` the logistic mass of its cell
  `[k − ½, k + ½]`, and its tails beyond the range on `low` and `high` (Salimans et al.,
  2017). `loc` and `scale` are in the units of `y` and standardised as for
  `IndependentMixtureLogistic` (affine), so the cells have width 1 whatever the
  statistics; `log_prob` is a log mass, without the offset of SPEC §7.8. A cell's log
  mass is `log σ(a) + log σ(−b) + log expm1(1/s)` up to `1/s = 1`, and above from the side
  away from the peak, `log σ(−a) + log(1 − e^δ)`, its mirror, or
  `log1p(−σ(a) − σ(−b))` around the peak; every `log σ` from `log1p(e^{−|x|})`. Against
  mpmath, relative to `max(1, |log P|)`: within 4e-7 in float32 and 1e-13 in float64
  (`tests/layers/heads/test_discretized_logistic.py`).
  `mean` is `low + Σ_{k<high} (1 − F(k))`, `stddev` the centred sum over the masses; default
  `mean`. `to_torch` raises `NotImplementedError`. `safe_value` is the rounded mean of the
  component locations, clamped to the range. The cdf, quantiles, moments, `entropy`,
  `expected_excess`, the tail means and `crps` evaluate every component at all
  `high − low + 1` values: cost and graph size grow with `K·(high − low + 1)`.

**Directional heads** (design 0005): joint (`joint_ndims = 1`) over the last dim of
`event_shape = (..., E)`, `E ≥ 2`, for unit vectors; leading dims index independent
directions.

| Head | Params (shape) | Quantile | Noise → sample | `rsample` |
|---|---|---|---|---|
| `PowerSpherical` | `loc` (E, `unit_vector`), `concentration` (`event_shape[:-1]`, `positive_exp`); no roles | none: no order (`NotImplementedError`) | `{"u": U(0,1) (...), "v": N(0,I) (..., E − 1)}`; `s` and `1 − s` from the beta quantile of `Beta(β + κ, β)`, `β = (E − 1)/2`, `t = 2s − 1`, then the frame step. `sample`/`rsample`: `s` from log-space gamma draws | yes (implicit) |
| `VonMisesFisher` | as `PowerSpherical` | none: no order | `{"z": Beta(β, β) (..., 16), "u": U(0,1) (..., 16), "v": N(0,I) (..., E − 1)}`; Wood's rejection on 16 candidates, the first accepted one (the last if none, probability < 1.2e-8), then the frame step | no |

Notes:

- **Support**: finite `y` with `|‖y‖² − 1| <= 1e-6 · E`. A direction is observed whole: with a
  mask, a partially observed vector is out of support (`_in_support_observed`) and its
  `_log_prob_observed` is `−inf`. `safe_value` is `loc`; `to_torch` raises.
- **`PowerSpherical`**: `log_prob = κ log((1 + t)/2) − (E − 1) log 2 − β log π + lgamma(α + β) −
  lgamma(α)`, `t = μᵀy`, `α = β + κ`, with `log((1 + t)/2) = log1p(−‖y − μ‖²/4)` where
  `‖y − μ‖² < 2` and `2 log(‖y + μ‖/2)` otherwise, and the `lgamma` difference with Stirling
  remainders (`β log(α + β) − α φ((α + β)/α) − ½ log1p(β/α) + rem(α + β) − rem(α)`). The density
  is 0 at `y = −μ`. Moments: `R = κ/(κ + E − 1)`, `E[1 − t²] = 4αβ/((α + β)(α + β + 1))`,
  `Var(t) = E[1 − t²]/(α + β)`. `kl_divergence_uniform`: `κ(ψ(α) − ψ(α + β)) + lgamma(α + β) −
  lgamma(α) − (E − 1) log 2 − β log π + log|S^{E−1}|`, centred with Stirling's series.
- **`VonMisesFisher`**: `log_prob = −κ‖y − μ‖²/2 − (E/2) log 2π − g_ν(κ)`, `ν = E/2 − 1`,
  `g_ν = _math.log_bessel_iv_scaled`. Moments from `_math.bessel_ratio_moments`: `R = A`,
  `Var(t) = A'`, `E[1 − t²] = (E − 1)A/κ`. Wood's sampler without cancellation:
  `κb = m/(2 + √(4 + (m/κ)²))`, `m = E − 1`, `1 − w = 2bz/den`, `1 + w = 2(1 − z)/den`,
  `den = (1 − z) + bz`, accepted when `2κb(1 − 2z)/((1 + b)den) + m(log1p((1 − b)z/den) − log 2
  + log1p(b)) >= log u`.
- **Summaries**: `mean = R μ` (inside the ball) and the per-coordinate `stddev`
  `√(Var(t) μᵢ² + E[1 − t²] Σ_{j≠i} μⱼ²/(E − 1))`, with `Σ_{j≠i}` from exclusive prefix and
  suffix sums (no cancellation). Default: `mean`.
- **Frame step**: `x₀ = [−σt, √(1 − t²) v/‖v‖]`, then the Householder reflection with
  `u = e₁ + σμ`, `σ = sign(μ₁)` (`+1` at 0), which maps `e₁` to `−σμ`; `‖u‖² >= 2`. The result
  is normalised.

**Last-layer heads** (design 0002; `layers/last_layer/`). Input: features `φ` of size
`in_features`, `φ̃ = [φ, 1]` with `bias=True`. Prior scales `s = (prior_scale, …,
bias_prior_scale)`; `prior_scale=None` means `1/√in_features`. Posterior covariance of a weight
row `D_s L̃ L̃ᵀ D_s` with `L̃` lower triangular (`covariance="dense"`, packed as
`lower_cholesky`) or diagonal, diagonal `softplus + 1e-6`, `L̃ = init_scale·I` at the start.
The KL is `½[Σ φ(c d̃²) + c Σ L̃_ik² + ‖m ⊘ s‖²]` per row. No `rsample` for the categorical
heads; no cdf or quantiles for them (labels have no order).

| Head | Params (shape) | `train_nll` | Predictive (`log_prob`, summaries) | Noise → sample |
|---|---|---|---|---|
| `VariationalRegressionNormal(in_features=, event_shape=(), covariance="dense", shared_covariance=True, bias=True, prior_scale=None, bias_prior_scale=1.0, init_scale=0.1)` | `loc` (E, location), `noise_scale` (E, `positive`, scale), `epistemic_scale` (E, `positive`, scale) | `−log N(y \| loc, noise) + ½(epistemic/noise)²` | `N(loc, √(noise² + epistemic²))`; quantiles closed form | `ε ~ N(0,1)`; `rsample` yes |
| `VariationalRegressionStudentT(in_features=, num_train=, kl_weight=1.0, noise_prior_concentration=1.0, noise_prior_rate=0.01, …)` | as the Normal head | the Normal head's plus `−½(ψ(α) − log α)`, `α = a₀ + num_train/(2 kl_weight)` | `t_{2α}(loc, √(noise² + epistemic²))`; `df = 2α` constant, quantiles closed form | `ε ~ t_df`; `rsample` yes |
| `SparseGPRegressionNormal(in_features=, event_shape=(), num_inducing=50)` | as the Normal head, plus `ood_score` and `ood_rank` (`()`, `real`, no role; `ood_rank` NaN until estimated) | as the Normal head, `epistemic = σ_f` | as the Normal head | as the Normal head |
| `SparseGPClassificationCategorical(in_features=, num_categories=K, num_inducing=50, expected_nll="jensen")` | `logits` (K, `logits_softmax`) `= μ`, `epistemic_scale` (`()`, `positive`) `= σ_f`, `ood_score` (`()`, `real`), `feature_log_density` and `ood_rank` (`()`, NaN until estimated and in training mode); no roles | `"jensen"`: `CE(μ, y) + ½σ_f²`; `"delta"`: `CE(μ, y) + ½σ_f² Σ_k p_k(1 − p_k)`, `p = softmax(μ)` | mean field `softmax(μ/√(1 + λ_K σ_f²))` | as the discriminative head, `event_shape = ()` |
| `VariationalDiscriminativeClassificationCategorical(in_features=, num_categories=K, event_shape=(), covariance="dense", bias=True, prior_scale=None, bias_prior_scale=1.0, init_scale=0.1)` | `logits` (E, K, `logits_softmax`), `epistemic_scale` (E, `positive`); no roles | `CE(logits, y) + ½ epistemic²` | mean field `softmax(logits/√(1 + λ_K v))`, `λ_K = (π/8)K/(K − 1)`, `v = epistemic²` | `{"eps": N(0,1) (E, K), "u": U(0,1) (E)}`: logits drawn, then the inverse cdf (exact predictive) |
| `VariationalGenerativeClassificationCategorical(in_features=, num_categories=K, class_probs=None, prior_scale=1.0, init_scale=0.1)` | `logits` (K) `= log π + log N(φ \| m, Σ + S)`, `bound_logits` (K), `feature_log_density` (`()`, NaN until estimated and in training mode); no roles | `logsumexp(logits) − bound_logits_y` | `softmax(logits)`, exact | `u ~ U(0,1)`; inverse cdf |

Notes:

- **Regression heads**: with `shared_covariance=True` the rows share `L̃`, scaled per output by
  `c_j = exp(γ_j − mean γ)` (`cov_log_scale`); otherwise one `L̃` per output. `noise_scale` is
  `softplus(noise_rho) + min_positive` in standardised units. Summaries `mean`, `stddev`,
  `noise_stddev`, `epistemic_stddev`; defaults `mean`, `p5`, `p50`, `p90`. The Student-t head
  fixes its Gamma shape at the closed-form optimum, so its `df` grows with `num_train`; its KL
  adds `a₀ log σ² + b₀/σ²` plus a constant. `safe_value` is `loc`.
- **Sparse GP heads** (designs 0006, 0014): one isotropic kernel
  `k(φ, φ') = σ₀² ρ(‖φ − φ'‖/ℓ)`, `kernel={"rbf", "matern32", "matern52"}, default="rbf"`:
  `ρ(r) = exp(−r²/2)`, `(1 + √3 r) exp(−√3 r)` or `(1 + √5 r + 5r²/3) exp(−√5 r)`, the
  Matérn ones with `r = √max(r², 1e-30)` so that their gradient at `r = 0` is 0, not NaN;
  learned `ℓ` and `σ₀²` (`softplus + 1e-6`, both starting at 1), `M = num_inducing` inducing points `Z` (a parameter), and per latent function
  `j` a constant `c_j` and a whitened mean `m_j`; one whitened covariance `S = L_S L_Sᵀ`
  (`lower_cholesky`, starting at `I`) shared by every latent function. With
  `a = L⁻¹ k(Z, φ)`: `μ_j = c_j + aᵀ m_j`, `σ_f² = max(0, σ₀² − ‖a‖² + ‖L_Sᵀ a‖²)` and
  `ood_score = min(1, σ_f²/σ₀²)`. KL `J/2 (tr S − M − log|S|) + ½ Σ_j ‖m_j‖²`, centred as
  `factor_kl`. The regression head has `J = prod(event_shape)` latent functions in
  standardised units and the noise of the regression heads; summaries `mean`, `stddev`,
  `noise_stddev`, `epistemic_stddev`, `ood_score`; defaults `mean`, `p5`, `p50`, `p90`.
  `safe_value` is `loc`. The classification head has `J = K` latent functions, the logits,
  and `event_shape = ()`; `expected_nll` changes `train_nll` only. Summaries `probs`, `mode`,
  `entropy` (`−Σ_k p_k log p_k` of the mean-field `probs`), `ood_score` (and
  `feature_log_density`, fitted by `estimate_feature_density_` with the estimator of the
  generative head and the class shares of its batches as prior); default `probs`.
  `safe_value` is 0. **OOD rank** (design 0006, Q3, Q6): `estimate_ood_reference_(batches)`
  stores `R = 1001` quantiles (levels `0, 1/1000, …, 1`, linear interpolation between order
  statistics in float64) of the raw score `r` on validation features as the buffer
  `ood_reference`: `r = ood_score` for regression, `r = −feature_log_density` for
  classification, which raises until `estimate_feature_density_` has run and drops the
  reference when it runs again. Then `ood_rank = ½(mean(r > ref) + mean(r ≥ ref))`, the
  mid-rank, computed with comparisons and a mean only (no `searchsorted`, SPEC §8); NaN until
  estimated, and in training mode for classification. `ood_rank` is then a supported
  summary of both heads.
- **Discriminative head**: one covariance for all `E·K` rows (design 0002, Q1). Summaries
  `probs`, `mode` (`argmax logits`), `epistemic_stddev`; default `probs`. `safe_value` is 0.
- **Generative head**: diagonal `Σ` (point estimate, floor 1e-6) and diagonal `S_k`; fixed class
  prior `π`; `event_shape = ()`. Log densities are computed directly from `φ − m_k`, never in
  the expanded form. `estimate_feature_density_(batches)` fits per-class means and full
  covariances by maximum likelihood after training (centred batch merges in float64, jitter
  `1e-4` times the mean variance) and stores means, inverse Cholesky factors and log
  normalisers as buffers; `feature_log_density` is then a supported summary, computed with one
  matmul per class in `eval` mode. Summaries `probs`, `mode` (and `feature_log_density`);
  default `probs`. `safe_value` is 0.
- **Posterior fit** (SPEC §11.7; designs 0016, 0020): `fit_posterior_` writes the optimum of
  the bound for fixed features, in whitened coordinates. Regression:
  `A_j = G_j/(β σ_j²) + I`, mean `A_j⁻¹ b_j/(β σ_j²)`, covariance `A_j⁻¹` (shared: a fixed
  point of `c_j`); the noise, with `fit_noise=True`, `σ_j² = (R_j + 2β b₀)/(n_j + 2β a₀)`
  (`a₀ = b₀ = 0` for the Normal heads). Discriminative: `C⁻¹ = I + G/(β E K)`; the GP
  classifier: `S⁻¹ = I + G_a/(β K)`; their means by majorize-minimize steps with the fixed
  matrix `G_e/2 + β diag(prior)` on the `K − 1` directions orthogonal to `1` (Böhning's bound
  `½(I − 11ᵀ/K)`) and the penalty alone on `1`, accelerated by SQUAREM (an extrapolation kept
  only when it lowers the bound), stopped at a relative change of the bound below `tol`.
  The generative head has none.

**Bayesian modules**

| Module | Replaces | Parameters | Sampling |
|---|---|---|---|
| `BayesianLinear(in_features=, out_features=, bias=True, prior_scale=None, init_scale=0.1)` | `nn.Linear` | `weight_loc`, `weight_rho` `[out, in]`; `bias_loc`, `bias_rho` `[out]` | local reparameterisation |
| `BayesianConv1d`, `BayesianConv2d(in_channels=, out_channels=, kernel_size=, stride=1, padding=0, dilation=1, groups=1, bias=True, prior_scale=None, init_scale=0.1)` | `nn.Conv1d`, `nn.Conv2d` | `weight_*` `[out, in / groups, *kernel]`, `bias_*` `[out]`; `fan_in = in / groups · prod(kernel)` | local reparameterisation: `conv(x, μ)`, `conv(x², σ²)`; the positions of one sample are drawn independently, so the loss is not an unbiased estimate of the ELBO |
| `BayesianEmbedding(num_embeddings=, embedding_dim=, prior_scale=1.0, init_scale=0.1)` | `nn.Embedding` | `weight_loc`, `weight_rho` `[num, dim]`; means start from the prior | each looked-up row drawn, a new draw per lookup, also for an index repeated within one sample (not the ELBO of the table there); KL over the whole table |

**Spectral layers** (design 0006, D8; `layers/spectral/`). Each divides its weight by
`max(1, σ̂ / coeff)`: weights whose Lipschitz constant `σ̂` is already below `coeff` are left
unchanged (soft normalisation, as in DUE), unlike `torch.nn.utils.spectral_norm`, which always
divides by `σ̂`. `coeff` is a finite float `> 0`, required. The power iteration that estimates
`σ̂` runs in training mode only, without gradient, `n_power_iterations` steps per forward pass
(default 1) and 15 when the layer is built or reset; `σ̂ = uᵀ A v` carries the gradient. In
`eval` mode the stored vectors are used as they are, so the layer is deterministic and exports
to ONNX and `.pt2` like the plain layer. `σ̂` is computed in at least float32 with autocast
off (SPEC §8). The vectors are buffers, saved in the `state_dict`. Power iteration
approaches `σ` from below, so the bound is approximate: one step per training step lags the
changing weights and can leave the norm a few percent above `coeff`.

| Layer | Replaces | Buffers | `σ̂` |
|---|---|---|---|
| `SpectralLinear(in_features=, out_features=, coeff=, bias=True, n_power_iterations=1)` | `nn.Linear` | `weight_u` `[out]`, `weight_v` `[in]` | spectral norm of `weight` |
| `SpectralConv1d`, `SpectralConv2d(in_channels=, out_channels=, kernel_size=, input_size=, coeff=, stride=1, padding=0, dilation=1, groups=1, bias=True, n_power_iterations=1)` | `nn.Conv1d`, `nn.Conv2d` | `weight_u` `[1, out, *output_size]`, `weight_v` `[1, in, *input_size]` | operator norm of the convolution on inputs of spatial size `input_size`, by the convolution and its adjoint (`torch.nn.grad.conv*d_input`); another input size raises `ValueError` |
| `SpectralBatchNorm1d`, `SpectralBatchNorm2d(num_features=, coeff=, eps=1e-5, momentum=0.1, affine=True)` | `nn.BatchNorm1d`, `nn.BatchNorm2d` | `running_mean`, `running_var`, `num_batches_tracked` | `max_j abs(γ_j) / sqrt(running_var_j + eps)`: the slope of the `eval`-mode map; `γ` is divided, the batch statistics still normalise in training; `momentum=None` is not supported |

**Almost-orthogonal layers** (design 0030; `layers/spectral/aol.py`), after Prach and
Lampert (ECCV 2022). Each rescales the input columns (channels) of its weight `P` so that
its Lipschitz constant is at most `coeff` by a theorem, not an estimate: for every weight,
at every step, and for a convolution on inputs of every size. The layer applies
`coeff · P D` with `D` diagonal, `D_ii = (Σ_j |PᵀP|_ij + ε)^(−1/2)` and `ε = 1e-6`, which
only lowers `D`. When the columns of `P` are orthogonal, `P D` has orthonormal columns
and the bound is tight. `coeff` is a finite float `> 0`, default 1 (the layer of the
paper); unlike the spectral layers the bound always applies, also to weights whose
norm is below `coeff`.
No buffers and no mode: the rescaled weight is recomputed from `weight` at every forward
pass, in at least float32 with autocast off (SPEC §8), then rounded to the dtype of the
weight, and under `torch.autocast` to the autocast dtype by the product or convolution that
follows. The bound is for the exact rescaled weight: rounding an `m × n` weight can raise
its norm by up to about a factor `1 + u √min(m, n)`, `u` the unit roundoff, which is
negligible in float32 but lets float16 and bfloat16 layers, and float32 layers under
autocast to either, exceed `coeff` slightly. In an ONNX graph the
rescaling acts on constants that onnxruntime folds into the plain weight. The bias starts
at zero. `weight_init`, one of `"orthogonal"` (default), `"repeated"` and `"balanced"`,
sets the start of a narrowing weight (fewer outputs than inputs); otherwise the three are
the same orthogonal draw. Neither start is better everywhere (design 0030): `"repeated"`
helped a classifier made of a stack of narrowing layers but not a regression, and
`"orthogonal"` suits a network that narrows only at its last layer.

| Layer | Replaces | `D` | Start |
|---|---|---|---|
| `AOLLinear(in_features=, out_features=, coeff=1.0, bias=True, weight_init="orthogonal")` | `nn.Linear` | one scale per input feature, from `PᵀP` | `nn.init.orthogonal_`: `coeff` times an isometry when `out_features ≥ in_features`. Otherwise `"orthogonal"` draws orthonormal rows, which `D` shrinks: a random draw starts below `coeff`; `"repeated"` gives each input a direction of an orthogonal matrix drawn with replacement (the authors' code), `"balanced"` in groups of equal size: `D = I` and every nonzero singular value is `coeff` |
| `AOLConv1d`, `AOLConv2d(in_channels=, out_channels=, kernel_size=, coeff=1.0, stride=1, padding=0, dilation=1, groups=1, bias=True, weight_init="orthogonal")` | `nn.Conv1d`, `nn.Conv2d` | one scale per input channel, `d_i = (Σ_j Σ_t \|Σ_o (P_oi ⋆ P_oj)(t)\| + ε)^(−1/2)`: the kernel of `AᵀA` (`A` the convolution), from a convolution of the kernel with itself over the `(2k − 1)^d` offsets `t`, within each group | per group the matrix that `weight_init` draws for `AOLLinear`, at tap `(k − 1) // 2`, zeros elsewhere: `coeff` times an isometry for an odd `kernel_size`, stride 1, padding `dilation · (k − 1) // 2` and `out_channels ≥ in_channels`; a narrowing group starts tight with `"repeated"` or `"balanced"` |

- **Bound** (design 0030): Theorem 1 of the paper for `AOLLinear`; Lemma 2 for a
  convolution of stride 1 with full zero padding, extended to every stride, zero padding,
  dilation and groups, because each makes the layer that convolution followed by a
  restriction of its output, or splits it into such convolutions. `padding` takes numbers
  only (zero padding); no `input_size`.

**Numerical embeddings** (design 0007; `layers/embeddings/`), ported from
`rtdl_num_embeddings` 0.0.12 (Gorishniy et al., NeurIPS 2022; Apache 2.0, its notice in
`LICENSE`). Input `[B..., num_features]`, any batch shape; output
`[B..., num_features, embedding_dim]` (the encoding: `[B..., num_features · num_bins]`); the
attribute `output_shape` is the output shape without the batch dims. Parameter names are
those of `rtdl_num_embeddings`, so the weights of its linear and periodic embeddings load;
those of `PiecewiseLinearEmbeddings` need their rows moved around the padding (below) and
the bin edges set with `estimate_bins_`. The input is cast to the dtype of the
weights; the periodic phase `2π c x`, its cosine and sine, and the piecewise-linear offsets
are computed in `promote_types(x.dtype, weight or buffer dtype, float32)` with autocast off
(SPEC §8). Deterministic: no mode changes the output.

| Layer | Map of one feature `x_i` | Weights, start |
|---|---|---|
| `LinearEmbeddings(num_features=, embedding_dim=)` | `w_i x_i + b_i` | `weight`, `bias` `[F, d]`, uniform `±1/√d` |
| `LinearReLUEmbeddings(num_features=, embedding_dim=32)` | `ReLU(w_i x_i + b_i)` | `linear` as above |
| `PeriodicEmbeddings(num_features=, embedding_dim=24, num_frequencies=48, frequency_init_scale=0.01, activation=True, lite=)` | `ReLU(W_i [cos(2π c_i x_i), sin(2π c_i x_i)] + b_i)`; no ReLU with `activation=False`; `W, b` shared by every feature with `lite=True`, which needs `activation=True` | `periodic.weight` `c` `[F, k]`, `N(0, σ²)` truncated at `±3σ`; `linear` `[F, 2k, d]` and `[F, d]` (or `nn.Linear(2k, d)`), uniform `±1/√(2k)` |
| `PiecewiseLinearEncoding(num_features=, num_bins=48)` | `ple(x_i) ∈ R^num_bins` below | none |
| `PiecewiseLinearEmbeddings(num_features=, embedding_dim=, num_bins=48, activation=False, version="B")` | `"B"`: `w_i x_i + b_i + φ(V_i ple(x_i))`; `"A"`: `φ(V_i ple(x_i) + c_i)`; `φ` = ReLU if `activation` | `linear0` (`"B"`) as `LinearEmbeddings`; `linear.weight` `V` `[F, num_bins, d]`, zero for `"B"` (no bias), uniform `±1/√num_bins` for `"A"` (bias `c`) |

- **Bin edges**: `estimate_bins_` (SPEC §11) sorts each feature in float64 and takes the quantiles
  at levels `0, 1/num_bins, …, 1` by linear interpolation between order statistics (the
  result of `torch.quantile`, without its limit of `2²⁴` rows), casts them to the buffer
  dtype, and merges equal ones, so a feature has `T ≤ num_bins` bins. Buffers:
  `bin_edges` `[F, num_bins + 1]` (the last edge repeated after the `T + 1` used),
  `bin_counts` `[F]` (long), `bins_estimated` (bool). The affine map and the clamp bounds are
  derived, not saved, and rebuilt by `load_state_dict`, so a new layer of the same
  `num_bins` loads a trained one (SPEC §15). No tree-based bins: they would need scikit-learn.
- **Encoding** `ple(x)`: component `t` of a feature with edges `b_0 < … < b_T` is
  `clamp((x − b_{t−1}) / (b_t − b_{t−1}), l_t, u_t)`, centred, with `l = 0` and `u = 1` except
  `l_1 = −∞` and `u_T = +∞`; a single bin is not clamped (min-max scaling). The first
  `T − 1` bins fill the first components, the last bin the last component, and the
  components between are 0 (padding). `rtdl_num_embeddings` drops the padding of the
  encoding; here it is kept, so that the size is fixed. Exported with `Sub`, `Mul`, `Max`,
  `Min`.

**Random features** (designs 0012, 0014; `layers/random_features/`), after Rahimi and Recht
(NeurIPS 2007). Input `[B..., in_features]`, any batch shape; output `[B..., out_features]`.
The inner product of two outputs estimates the kernel `ρ(‖x − x'‖ / ℓ)` of the sparse GP
heads (`kernel=`, default `"rbf"`) of the two inputs, without bias; with independent
frequencies its variance would be `(1 + k(2Δ) − 2k(Δ)²) / out_features`, and the orthogonal
draw lowers it. Deterministic: no mode changes the output, and nothing is drawn after
construction.

| Layer | Map | Buffers | Weights, start |
|---|---|---|---|
| `RandomFourierFeatures(in_features=, out_features=, kernel="rbf", lengthscale=None)` | `√(2/R) [cos z, sin z]`, `z = Ω (x − c) / ℓ`, `R` = `out_features` (even) | `frequencies` `Ω` `[R/2, in_features]` from the spectral density of the kernel, orthogonal in blocks, redrawn by `reset_parameters()`; `input_loc` `c` `[in_features]`, 0; `lengthscale_initialised` (bool) | `lengthscale_rho` `[]`, `ℓ = softplus(ρ) + 1e-6`: the argument, or set by `estimate_lengthscale_` (SPEC §11) |

- **A cosine and a sine per frequency**, not one cosine with a random phase: every output
  has norm exactly 1, so the estimate is exact for `x = x'`, and its variance is lower for
  every pair of inputs (design 0012, D2).
- **Norm 1, not order 1 per feature**: a weight vector `N(0, I)` on the output is then a draw
  of a Gaussian process of amplitude 1, so a last-layer head on top takes `prior_scale=1.0`;
  its default `1/√in_features` assumes outputs `√R` times larger and triggers W1 of design
  0002. The same model with outputs of order 1 and the default prior converges more slowly
  under Adam (design 0012, D3).
- **Orthogonal frequencies** (design 0014, D4): each block of `in_features` rows of `Ω` has
  the directions of the reduced QR factor `Q` of a standard normal matrix, with the signs of
  `R`'s diagonal moved into `Q`; the last block is cut. Lengths are independent: `χ` with
  `in_features` degrees of freedom, times `√(2ν/u)`, `u ~ χ²(2ν)`, for a Matérn kernel of
  smoothness `ν` (its spectral density is a standard Student's t with `2ν` degrees of
  freedom). Every row keeps its distribution, so the estimate stays unbiased. Drawn in
  float64 from the global generator.
- **The frequencies are never trained**: a model that moves its frequencies fits the data
  with them and is no longer an estimate of the kernel. The lengthscale, one scalar, is a
  parameter trained by the loss of the model, as for the sparse GP heads;
  `lengthscale_rho.requires_grad_(False)` fixes it.
- **Centred phase**: `input_loc` is subtracted before the projection. The kernel does not
  depend on it; in float32 it keeps the error of an output 10 times smaller for inputs
  centred 250 spreads from 0 (SPEC §8). The phase, its cosine and its sine are computed in
  `promote_types(x.dtype, buffer dtype, float32)` with autocast off and returned in that
  dtype. Exported with `Sub`, `MatMul`, `Cos`, `Sin`, `Concat`, `Mul`.
- **Limits**: a Bayesian linear layer on `R` outputs has `R` directions of uncertainty.
  Once the training rows have filled them, its epistemic spread is small everywhere,
  also far from the data, where a Gaussian process returns to its prior; the sparse GP
  heads keep that property. One lengthscale for every input dim.

**Ensemble layers** (design 0008; `layers/ensemble/`), ported from `tabm` 0.0.3 (Gorishniy
et al., ICLR 2025; Apache 2.0, its notice in `LICENSE`). The member dim is dim −2 (SPEC §6).
Parameter names are those of `tabm`, and a seed draws the same weights, so its backbone and
output weights load. Deterministic in `eval` mode (dropout only in training).

| Name | Map | Weights, start |
|---|---|---|
| `TabMBackbone(in_features=, feature_sizes=1, ensemble_size=32, num_layers=3, hidden_size=512, dropout=0.1, activation="relu", sharing="batch", scaling_init="auto", per_member_batches=False)` | `[B..., in]` → `[B..., k, hidden]`: `num_layers` blocks `linear → activation → Dropout` per member. `sharing="batch"` (TabM): BatchEnsemble layers `s_i ⊙ (W (r_i ⊙ h)) + b_i`; `"mini"` (TabM-mini): `r_i ⊙ x`, then a shared MLP of `nn.Linear` | `"batch"`: `blocks.l.0.weight` `W` `[out, in]` and `bias` (equal in every member) uniform `±1/√in`, `r` `[k, in]` random in the first layer and 1 after, `s` `[k, out]` 1; `"mini"`: `affine.weight` `[k, in]` random, `nn.Linear` defaults |
| `LinearEnsemble(in_features=, out_features=, ensemble_size=, bias=True)` | `[B..., k, in]` → `[B..., k, out]`, `x_i W_i + b_i`; the `proj` before a head | `weight` `[k, in, out]`, `bias` `[k, out]`, uniform `±1/√in` |
| `select_members_(model, indices)` | keeps members `indices` (distinct, in `[0, k)`) of every `TabMBackbone` and `LinearEnsemble` of `model` at once, in place, and sets `ensemble_size` of every `EnsembleAverageDistribution`; returns `model` | — |

- **First scaling**: one draw per member and feature block (`feature_sizes`: an int, or one
  size per feature summing to `in_features`): `"random-signs"` (±1) or `"normal"`;
  `scaling_init="auto"` takes `"normal"` when some feature size is above 1 (embeddings).
  The members differ only there at the start (`tabm_init=True` of `tabm`).
- **Activations**: `"relu"` (TabM), `"leaky_relu"` (slope 0.01), `"gelu"`, `"silu"`; all
  export to ONNX. `tabm-packed`, other activations and normalisation layers are not
  provided.
- **Per-member batches**: with `per_member_batches=True` the input is `[B..., k, in]` in
  training mode, row `i` of dim −2 for member `i`, and `[B..., in]` in `eval` mode. Dim −2
  must equal `ensemble_size`, otherwise `ValueError`.
- **Summaries are per member** after a member head: an exported model returns
  `[B..., k, ...]`. `EnsembleAverageDistribution` serves the average distribution instead.

**Average of the members** (design 0018; `layers/heads/ensemble_average.py`).
`EnsembleAverageDistribution(member=, ensemble_size=)` wraps the head of one member and is
the average distribution `p(y | x) = (1/k) Σ_i p_i(y | x)` of the `k` members, independent
across elements like the member, and across vectors for joint members.

| Head | Params (shape) | Quantile | Noise → sample | `rsample` |
|---|---|---|---|---|
| `EnsembleAverageDistribution(member=, ensemble_size=)` | the member's, without roles, `[B..., k, ...]` | from a view head (below) | parts `member` and the member's (below) | no |

- **Members**: `IndependentCategorical`, `IndependentOrdinalLogistic`,
  `IndependentBernoulli`, `IndependentHistogram`, `IndependentNormal`, `IndependentLaplace`,
  `IndependentLogistic`, `IndependentLogNormal`, `IndependentStudentT`, the five
  `IndependentMixture*` heads, `MixtureMultivariateNormalDiag`, `MultivariateNormalTriL`,
  `MultivariateNormalLowRank`, `MultivariateStudentTTriL`, `MultivariateStudentTLowRank`
  (the exact classes). Any other head raises `TypeError` naming them.
- **Layout and state**: `param_specs()` is the member's without roles, so `input_size` is
  the member's and the head owns no buffers. `forward` checks raw `[B..., k, input_size]`
  and applies the member, with per-row statistics and known values `[B..., ...]` repeated
  for every member. The member is a submodule: its buffers and weights are in the
  `state_dict` as `member.*`; `estimate_target_stats_` and `init_bias_` call the member's.
  `select_members_` sets `ensemble_size` of every such head in the model.
- **Formulas**: `log_prob` = `logsumexp_i log p_i(y) − log k` (joint for joint members);
  `cdf` = mean of the members' cdfs, and `cdf_below` of their `cdf_below`; `mean` = mean of the members' means; `stddev² =
  noise_stddev² + epistemic_stddev²`, with `noise_stddev²` the mean member variance and
  `epistemic_stddev²` the variance of the member means (centred). `probs` is the mean of
  the members' probabilities and `mode` its `argmax`.
- **Quantiles, `crps`, `kl_divergence`** come from a view head given parameters built
  from the members': for categorical, Bernoulli and histogram members the member with the
  averaged probabilities as logits (`logsumexp_i log p_i − log k`; for the Bernoulli
  `logsumexp_i log σ(l_i) − logsumexp_i log σ(−l_i)`); for location-scale members the
  `IndependentMixture*` head of the family with `k` components and zero logits; for
  mixture members the same head with `k K` components and logits `log_softmax` of each
  member; for joint members `IndependentMixtureNormal` (`IndependentMixtureStudentT(df)`)
  with the members' marginal `loc` and `σ_i` (the head table above). Ordinal members: the smallest
  class whose cumulative averaged probability reaches `q`; nominal classes have no cdf or
  quantiles (`NotImplementedError`). `has_kl` for label and histogram members, `has_crps`
  for `IndependentNormal`, `IndependentMixtureNormal`, `IndependentHistogram` and
  `IndependentBernoulli` members. `expected_excess` and the tail means are the view's,
  `has_cvar` for every member but the label ones (SPEC §9.16).
- **Summaries**: the member's, plus `noise_stddev` and `epistemic_stddev` when the member
  has `mean` and `stddev`; defaults and default quantiles are the member's.
- **Noise → sample**: parts `member` `(*E')`, `U(0,1)`, with `E'` the event shape without
  the joint dim, choosing member `min(⌊u k⌋, k − 1)` per element (per vector), then the
  member's parts (`noise` for one tensor). The chosen member's params are taken with
  `gather`, then the member's `transform_noise`. No `rsample`. `to_torch` is a
  `MixtureSameFamily` with equal weights (the categorical with averaged probabilities for
  label members).

**Nested features** (design 0019; `layers/matryoshka/`), after Kusupati et al. (NeurIPS
2022, the MRL variant). The nested dim is dim −2 of the output (SPEC §6). Deterministic: no mode
changes the output.

| Layer | Map | Weights, start |
|---|---|---|
| `MatryoshkaLinear(in_features=, out_features=, nested_sizes=, bias=True)` | `[B..., in]` → `[B..., g, out]`, row `i` = `x[..., :m_i] W_i + b_i`; after `select_size_(m)`, `[B..., in]` or `[B..., m]` → `[B..., out]` | `weight` `[Σ m_i, out]`, the `W_i` stacked in order of size; `bias` `[g, out]`; each size uniform `±1/√m_i` |

- **`nested_sizes`** is required: strictly increasing positive ints that end at
  `in_features`, otherwise `ValueError` with an example. No default: the sizes are a choice
  about how the input will be cut after training.
- **Separate weights per size**, never tied (MRL-E): with tied weights the output of a long
  prefix is that of a short one plus the term of the added coordinates, so the same weights
  must give the wide distribution of the short prefix and the narrow one of the long one
  (design 0019, D4 and appendix A).
- **Training**: any loss on the output trains every size; the mean over the nested dim is
  the objective of the paper with equal weights, divided by `g`. Per-size weights go through
  the per-sample `weight` of the losses, `[B..., g]`. A VAE whose decoder starts with the
  layer adds the KL of the first `m_i` coordinates to row `i`, the `cumsum` of the
  per-element KL of a diagonal latent.
- **`select_size_(m)`**, in place, under `no_grad`, returns the layer: keeps `W_i` and `b_i`
  of size `m` (`weight` `[m, out]`, `bias` `[out]`), sets `selected_size`, and drops the
  nested dim. A size not in `nested_sizes`, or a second size, raises `ValueError`. Call it
  before `load_state_dict` of a state saved after it.
- **Cost**: one `MatMul` per size, `Σ m_i · out` multiply-adds (about twice one
  `nn.Linear` for sizes in powers of two), in the dtype of the input. Exported with
  `Slice`, `MatMul`, `Concat`, `Add`. Inside one forward pass a shorter prefix saves only
  this layer; the saving is in storing or sending the input cut to `m`.

## Special functions

The torch ops that `SPEC.md` §8 forbids on the serving path have ONNX-safe replacements in
`kleros._math`, the same code in eager and exported graphs (design 0001, D7):

| Function | Method | Error |
|---|---|---|
| `lgamma` | Lanczos (g = 7, n = 9) | 2.4e-6 (float32) and 1e-14 (float64) relative to `max(1, |lgamma|)`, so absolute near the zeros at 1 and 2 |
| `stirling_rem(a)`, `lgamma(a) − ((a − ½) log a − a + log √(2π))` | its asymptotic series from `a = 10`; below, in float32, five shifts `r(a) = r(a + 1) + atanh(t)/t − 1`, `t = 1/(2a + 1)` (a series of positive terms from `a = 1`), then the series at `a + 5` (design 0024); in float64, and inside the series of `gammainc` and `betainc` and the quantiles built on them, `lgamma` minus the Stirling terms (`_stirling_rem_lanczos`) | 1.4e-8 on `[1, 10)` and 7.5e-7 below 1 (float32; the `lgamma` form 4.2e-6 and 1.1e-6); 1e-12 (float64) |
| `digamma(x)` (design 0027) | the asymptotic series (6 terms) from `x = 10`; below, the recurrence `ψ(x) = ψ(x + 10) − Σⱼ 1/(x + j)` | 2e-15 (float64) and 8e-7 (float32) relative to `max(1, |ψ|)` |
| `stirling_rem_derivative_safe(a)`, `ψ(a) − log a + 1/(2a)` (design 0027) | the series from `a = 10`; below, in float32, the derivative of the five shifts of `stirling_rem` (terms of one sign from `a = 1`) and the series at `a + 5`; in float64, `digamma` | absolute 2e-8 from `a = 1` and 4e-7 relative to `max(1, |result|)` below (float32), 3e-14 (float64) |
| `ndtr`, `ndtri(p, 1 − p)` | `erf` above −1.5, rational `erfc` approximations below (Cephes in float64, Numerical Recipes in float32); `ndtri`: Acklam's approximation and two log-space Newton steps | `ndtr` relative 2e-15 (float64) and 6e-7 (float32) in the lower tail; `ndtri` absolute 3e-14 (float64), 2e-6 (float32) |
| `gammainc(a, x)` | centred prefactor and a 256-term series, summed in one block, plus the terms left out as a geometric series, for `a < 300`; Temme's uniform expansion above (3 terms in float32, 6 in float64, design 0021) | 3.1e-5 (float32, far in the upper tail, `a < 300`), 4e-6 (float32, `a ≥ 300`, just beyond `\|x/a − 1\| = 0.01`); 1e-10 (float64, `a < 300`), 2e-15 (float64, `a ≥ 300`) |
| `log_gammainc_pair(a, x)` | `log P` from the series of `gammainc` below `a + √a + 1`, `log Q` from Legendre's continued fraction above (16 steps in float32, 48 in float64), a small-`a` form of `Q`, `log1mexp` for the other log; from `a = 300`, Temme's uniform expansion, each log as the normal tail plus a `log1p` correction | either log 1e-11 (float64), 5e-5 (float32), for normal-float `x`; from `a = 300`, 5e-14 and 3e-5 relative to `max(1, |log|)` |
| `expm1(x)` | Taylor series for `abs(x) < 0.1` (to `x⁶` in float32, `x¹²` in float64), `exp(x) − 1` above | relative 3e-16 / 1e-15 (float64), 2e-7 / 6e-7 (float32), below / above the switch |
| `betainc(a, b, x, 1 − x)` | centred prefactor `xᵃyᵇ/B(a, b)`; for `min(a, b) ≥ 1` and `ab/(a + b)` up to 1000 (float32) or 3e4 (float64), TOMS 708's continued fraction `bfrac` from the side of the mean where `x` lies, `λ = a − (a + b)x` from `x` below ½ and `y` above, 64 or 256 steps as a pairwise product of 2×2 matrices (design 0039); for `min(a, b) < 1`, the series of 64 or 128 terms (swap at `x > ½`) plus the terms left out as a geometric series, except for `b < 1 ≤ a` with `a` from 3 (float32) or 8 (float64) at `x > ½`: TOMS 708's `bgrat`, its `Q(b, z)` from a series below `z = 2` and Legendre's continued fraction above (design 0040); above the switch, Paulson's approximation, its log ratio `log(bx/(ay))` formed near the mean as `log1p(−λ/(ay))` | 1.3e-5 (float32, `min(a, b) < 1e5`, `x` within 9 standard deviations of the mean: Paulson's approximation above the switch); 1.2e-5 (float32, any `x`); 2e-7 (float64, Paulson's approximation above the switch; the continued fraction and the series below 2e-12) |
| `weibull_moments(k)` | `lgamma`, and a zeta series for `k ≥ 4` | relative 7e-6 for `k ≥ 0.1`, 1.5e-5 down to `k = 0.05` (float32) |
| `student_t_ppf(q, df)` | pure Python, bisection on the float64 cdf: Lentz continued fraction in log space in the tails, `1 − 2F` from the series near the median, the mirror `−t(1 − q)` above ½ | relative 1e-13 for `ν` from 0.3 to 1e4 and 5e-12 up to 1e6, every level |
| `student_t_cdf_cheb(z, df, coeffs)` (design 0021) | `F(z) = w^{ν/2} h(u)` for `z ≤ 0`, `w = ν/(ν + z²)`, `u = −|z|/√(ν + z²)`, with `h` a Chebyshev series in `u` (Clenshaw); `student_t_cdf_chebyshev(df, dtype)` fits it once in Python (Lentz continued fraction at 96 nodes) with the fewest terms that meet the dtype, or returns `None` beyond 41 terms | absolute 1e-14 (float64, 17 to 41 terms, `ν` up to about 270); the series 1e-8 (float32, 8 to 40 terms, `ν` up to about 1900), evaluated in float32 4e-7 at `ν = 1000` from the rounding of `w^{ν/2}` |
| `student_t_log_tail_cheb(t, df, coeffs)` (design 0023) | `log P(T > t) = (ν/2) log w + log h(s)` with the series of `student_t_cdf_cheb`; `log w` and `s` from `r = √ν/t` beyond `t = √ν`, never forming `t²`; `h ≥ 0.009` on `[−1, 0]` for `ν ≤ 1900`, so the absolute tolerance of `h` is a relative one of the tail | `log P` to 5e-14 (float64, `ν` up to about 270) and 1.5e-6 (float32, `ν` up to about 1900) relative to `max(1, |log P|)`, at any `t ≥ 0` |
| `log_ndtr_safe(x)` (serving path) | the log of `ndtr`'s `erfc` factors below `x = -1.5`, so it never underflows; `log1p(-ndtr(-x))` above | relative 2e-15 (float64), 1.5e-6 (float32) |
| `ndtri_log(log p, log(1 − p))` | Acklam's tail formula from `log t` of the smaller tail and three Newton steps on `log_ndtr_safe`, with the Mills ratio taken directly | 1e-15 (float64), 2e-6 (float32) relative to `max(1, |z|)`, for `log p` down to `-6e8` |
| `log_bessel_iv_scaled(ν, κ)` (design 0005) | `log I_ν(κ) − ν log κ − κ`: power series (40 terms) for `√(ν² + κ²) < 15`, Debye's uniform expansion (8 terms, in `s = √(ν² + κ²)` and `ν/s`, regular at `ν = 0`) above | 1e-9 (float64), 3.5e-7 (float32) relative to `max(1, |value|)`, `ν <= 511.5`, `κ <= 1e6` |
| `bessel_ratio_moments(ν, κ)` | `log A` and `A' = Var(μᵀy)` for `A = I_{ν+1}/I_ν`: the term-by-term difference of two Debye expansions and its derivative, or the ratio of the series | relative 5e-7 (float64), 5e-5 (float32) for `1 − A` and `A'` |
| `log_ndtr(x)` (training path) | the asymptotic series below `x = -10` (float32) or `-40` (float64), so that float32 gradients stay correct (torch's are 0 at `x = -1e6`); `log1p(-ndtr(-x))` above `x = 5`, where torch's value loses its relative accuracy (8 % at `x = 15` in float64); `torch.special.log_ndtr` in between | relative 2e-6 (float32) for values, 1e-5 for gradients |
| `ein_exp(t)` (training path, design 0011) | `Ein(e^t)`, the entire exponential integral `∫₀^x (1 − e^{−u})/u du`: its power series (30 terms) up to `t = 1.375`, `t + γ + E₁(e^t)` from 20 steps of the continued fraction of `E₁` above, which never forms `log(e^t)` | relative 1e-15 (float64), 3e-7 (float32); 1e-6 for the derivative |
| `vonmises_crps(a, κ)` (training path, design 0026) | the circular CRPS of a von Mises distribution at arc distance `a = |wrap(y − loc)|`: below `κ = 50`, the Fourier series `π/4 − (4/π) Σ_{n odd} (ρ_n cos(na) − ρ_n²/2)/n²` in the Bessel ratios `ρ_n`, regrouped so that no term exceeds the result; above, an asymptotic series in `1/κ` (8 orders) | relative 4e-12 (float64), 9e-7 (float32), `κ` from 0.0001 to 10⁶, every `a` |
| `erf_small(x)` (training path) | the Maclaurin series of `erf` (13 terms) for `abs(x) <= ½`; `torch.erf` is accurate in absolute terms only, 1e-4 of `erf(0.003)` in float32 | relative 5e-16 (float64), 2e-7 (float32) |

Truncated series return 1 when their terms peak beyond the series length, which happens only
far above the mean. `tests/test_accuracy_claims.py` reads every number of the last column
and measures it against mpmath or scipy: the error must stay below the number and above a
tenth of it, so a change of the code that moves an error also changes this table.
