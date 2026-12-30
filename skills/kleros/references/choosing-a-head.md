# Choosing a head

Pick the family from what the target **is**, then check the column "Standardisation" to know
what `estimate_target_stats_` does. All heads live in `kleros.layers`. `E` is `event_shape`, the shape
of one target; `()` means a scalar per sample.

## By target

| Target | Start with | Alternatives |
|---|---|---|
| real, roughly symmetric | `IndependentNormal` | `IndependentLogistic` |
| real, with outliers or heavy tails | `IndependentStudentT` | `IndependentStudentTLearnedDf` (tail weight unknown), `IndependentLaplace`, `IndependentCauchy` |
| real, skewed | `IndependentJohnsonSU` | `IndependentSkewStudentT` (heavy tails + skew), `IndependentAsymmetricLaplace`, `IndependentGumbel` (maxima) |
| real, power tails of unknown weight and skew, possibly no mean (returns, impulsive noise, sums of shocks) | `IndependentStable` (learns `alpha`, `beta`) | `IndependentStudentTLearnedDf` (symmetric, finite variance; cheaper) |
| real, a shape that no family fits or that changes with the input | `IndependentSplineQuantile` (trains with `CRPSLoss`) | `IndependentRationalQuadraticSpline` (smooth density, trains with `NLLLoss`), `IndependentJohnsonSU` (one mode), `IndependentMixtureNormal` (smooth density) |
| real in a known range, noisy or moving targets, any shape | `IndependentHistogram` (`bounds=(low, high)` or `"auto"`; `spacing="quantile", tails="gpd"` for heavy tails or an unknown range) | `IndependentSplineQuantile` (no fixed range), `IndependentMixtureNormal` (smooth density) |
| real, several modes per element | `IndependentMixtureNormal` | `IndependentMixtureLaplace`, `IndependentMixtureLogistic`, `IndependentMixtureStudentT` |
| positive, multiplicative errors | `IndependentLogNormal` | `IndependentGamma`, `IndependentMixtureLogNormal` (regimes) |
| positive, lifetimes or waiting times | `IndependentWeibull` | `IndependentGamma`, `IndependentLogLogistic` (power upper tail; incomes, sizes), `IndependentDagum` (also a separate lower tail) |
| positive, extremely heavy right tail (first-passage times; no mean) | `IndependentLevy` | `IndependentLogNormal` (finite moments) |
| positive, right-censored survival times | `IndependentRightCensoredWeibull` | `IndependentRightCensoredLogNormal` (non-monotone hazard) |
| positive with exact zeros | `IndependentHurdleLogNormal` | `IndependentHurdleGamma`, `IndependentTweedie` (totals of a Poisson number of gamma amounts; claims, rain; no quantiles) |
| counts 0, 1, 2, ... | `IndependentNegativeBinomial` | `IndependentPoisson` (no overdispersion) |
| counts with excess zeros | `IndependentZeroInflatedNegativeBinomial` | `IndependentZeroInflatedPoisson` |
| signed integers ..., -1, 0, 1, ... | `IndependentDiscreteLaplace` | |
| binary 0 or 1 | `IndependentBernoulli` | |
| classes 0, ..., K - 1 | `IndependentCategorical` | |
| several class labels that go together (tags, diagnoses), or labels to fill in from those observed | `AnyOrderCategorical` (`event_shape` = E labels; trains in random orders) | `IndependentCategorical` (labels independent given the input; one pass, exact marginals) |
| ordered classes (ratings, grades) | `IndependentOrdinalLogistic` | |
| integers in a fixed range with a distance between them (ratings, scores, a quantised sensor, pixel values) | `IndependentMixtureDiscretizedLogistic` (`low`, `high`) | `IndependentOrdinalLogistic` (order only, no distance), `IndependentBetaBinomial` (successes out of trials) |
| successes out of a known number of trials | `IndependentBinomial` | `IndependentBetaBinomial` (overdispersed) |
| proportion in (0, 1) | `IndependentBeta` | `IndependentKumaraswamy` (shapes, not a mean; closed-form quantiles and sampling) |
| proportion in [0, 1] with exact 0s or 1s | `IndependentZeroOneInflatedBeta` | |
| shares that sum to 1 | `Dirichlet` | |
| symmetric positive-definite matrices | `Wishart` | `InverseWishart` (conjugate covariance prior) |
| bounded in `[low, high]`, smooth near the bounds | `IndependentTruncatedNormal` | |
| readings clipped at a bound (censored) | `IndependentCensoredNormal` | |
| angle or direction (radians) | `IndependentVonMises` | |
| unit vector (direction on the sphere, observed) | `VonMisesFisher` | |
| unit vector as a latent (hyperspherical VAE) | `PowerSpherical` | `VonMisesFisher` (no `rsample`) |
| real vector, correlated elements | `MultivariateNormalTriL` (E up to about 30) | `MultivariateNormalLowRank` (long vectors) |
| real vector, correlated elements, outlying vectors | `MultivariateStudentTTriL` | `MultivariateStudentTLowRank` (long vectors) |
| vector of correlated skewed or positive elements | `GaussianCopulaLowRank` | `StudentTCopulaLowRank` (tail dependence) |
| real vector, several distinct solutions | `MixtureMultivariateNormalDiag` | |
| real, with epistemic uncertainty served from one pass | `VariationalRegressionNormal` | `VariationalRegressionStudentT` (few samples) |
| real, with an out-of-distribution score | `SparseGPRegressionNormal` (with spectral layers in the backbone) | `VariationalRegressionNormal` (cheaper; misses inputs between clusters) |
| classes, with out-of-distribution scores | `VariationalDiscriminativeClassificationCategorical` | `VariationalGenerativeClassificationCategorical` (exact probs, fitted feature density) |
| classes, telling unfamiliar inputs from ambiguous ones | `SparseGPClassificationCategorical` (with spectral layers in the backbone) | `VariationalGenerativeClassificationCategorical` (no distance-aware variance) |
| the prediction of an ensemble (`TabMBackbone`, or models trained separately) | `EnsembleAverageDistribution` around the member's head (trains with `NLLLoss(head.member)`) | the member head alone (one distribution per member) |

How to decide between close candidates:

- **Normal vs Student-t**: if a few residuals are many standard deviations out, Student-t
  (`df=4` is a robust default) keeps them from inflating `scale` everywhere.
- **`NLLLoss` vs `CRPSLoss`** for a head whose catalog row says CRPS yes: keep `NLLLoss`
  when the family fits the data, it is slightly more accurate. Switch to `CRPSLoss(head)`
  when a few targets are far out and the family cannot be changed: with 5 % of distant
  targets it cuts the quantile error of a normal head by a factor of 15. See "The CRPS
  loss" in [training.md](training.md).
- **Poisson vs negative binomial**: if the variance of the counts exceeds their mean, use the
  negative binomial. Counts are almost always overdispersed.
- **A family vs `IndependentSplineQuantile`**: a family that fits is at least as accurate
  with 2 to 4 raw values per element. The spline quantile head assumes none: it predicts
  19 quantiles and joins them, with closed-form quantiles that cannot cross, at 21 raw
  values per element. Use it when residuals are skewed here and symmetric there, have
  several modes, or no candidate family calibrates. It trains with
  `kleros.losses.CRPSLoss(head)`, never `NLLLoss`; see "The CRPS loss" in
  [training.md](training.md). Its density is a step function: fine for comparing models,
  not for a smooth plot.
- **`IndependentRationalQuadraticSpline` vs `IndependentSplineQuantile`**: the same knots
  and tails, joined by smooth monotone pieces with a learned slope at every inner knot, at
  `2 * num_knots` raw values per element (38 by default). Its density is continuous, so it
  trains with `NLLLoss` (or `CRPSLoss`) and serves a usable `log_prob`, and every summary,
  quantile and tail risk is still closed form. From a zero start, maximum likelihood can
  leave the knots off their levels when the target has a gap between modes: a few epochs
  of `CRPSLoss` first place them. It needs more data than the spline quantile head, and
  its graph is larger (about four times the nodes).
- **`IndependentHistogram` vs a family or `IndependentSplineQuantile`**: the histogram
  head predicts the probabilities of `num_bins` bins over `bounds`, and trains as a
  classifier, with bounded gradients. Use it when the targets are noisy or move during
  training (targets computed from the model's own predictions), or the shape is unknown
  and the range is known. On clean data it does not beat a mixture or the spline
  quantile head. `bounds` is required: a pair in original units, or `"auto"` followed by
  `head.estimate_target_stats_(y_train)` (range plus 5 % on each side). With
  heavy-tailed targets that range is wide and most bins stay empty: build the head with
  `bounds="auto", spacing="quantile", tails="gpd"`. The inner edges are then quantiles of
  the training targets, and the outer two bins become generalised Pareto tails fitted by
  `estimate_target_stats_`, so every target has a finite density and nothing is clamped;
  only the tail mass depends on the input. Quantile edges cost a little on light tails and
  between modes, and raise on repeated target values (counts). Without tails, targets
  outside the bounds are clamped in training and get `log_prob = -inf`;
  `estimate_target_stats_(y_train, robust=True)` takes the 0.5 % and 99.5 % quantiles as
  bounds. The default target
  `"gaussian"` regularises but widens the intervals by about 0.75 bin widths;
  `target_smoothing="none"` trains the likelihood.
- **Hurdle vs zero-inflated**: hurdle heads are continuous (zeros come only from the gate);
  zero-inflated heads are counts (zeros come from the gate or the count family).
- **Independent vs joint**: when a prediction combines elements (a sum, a difference, a joint
  event), independent heads get its uncertainty wrong; use a joint head.
- **Per-element mixture vs `MixtureMultivariateNormalDiag`**: the per-element mixture has the right
  marginals but pairs the modes of different elements at random.
- **Normal on an angle**: wrong near the cut (179 and -179 degrees are close); use
  `IndependentVonMises`.
- **`VonMisesFisher` vs `PowerSpherical`**: for observed directions use `VonMisesFisher`:
  its density stays positive opposite the mean, while the power spherical density is 0
  there, so a few flipped targets dominate its loss. For latent directions use
  `PowerSpherical`: it has `rsample`.
- **Last-layer heads** (`Variational*`, `SparseGP*`): they replace `proj` and the head, take
  the features (`in_features=`), and train with `kleros.losses.ELBOLoss`. Use them when the
  uncertainty of the model itself must be served; see "Variational last layers" and "Sparse
  GP last layers" in [training.md](training.md).
- **`Variational*` vs `SparseGP*`**: the variational heads measure the distance from one
  ellipsoid around all the training features; the sparse GP heads, the distance to the
  nearest ones, so they also flag inputs between clusters, and serve `ood_score` in
  `[0, 1]`. Use the sparse GP heads, on a backbone of spectral layers, when inputs may fall
  outside the training data.
- **`kleros.layers.RandomFourierFeatures` under a `Variational*` head** (with
  `prior_scale=1.0`) is a third option: an approximate Gaussian process without inducing
  points, for any variational head, including the classifiers. Its spread grows between
  clusters, but it does not return to the prior far from the data and serves no
  `ood_score`; see "Random Fourier features" in [training.md](training.md).

Compare candidates by **test NLL** (`kleros.losses.NLLLoss(head)` on held-out data) only between
heads of the same kind of target: a density and a mass are not comparable. For
`IndependentSplineQuantile` use `head.nll(params, y).mean()`, or compare every candidate by
the calibration of its quantiles: the step density costs it some NLL against a family with
equally good quantiles.

## Catalog

Standardisation: **affine** = `(y - target_loc) / target_scale` per element (log-normal heads: of
`log y`); **scale-only** = `y / target_scale`, with `target_scale` the mean of `y` (the
harmonic mean for `IndependentLevy`, which has no mean, and the geometric mean for
`IndependentLogLogistic` and `IndependentDagum`, whose mean may not exist); **none** =
`estimate_target_stats_` raises `TypeError`, do not call it. Summaries are the names
`export_onnx(summaries=...)` accepts; the default is `("mean",)` unless stated. KL: whether
`head.kl_divergence(p, q)` has a closed form; a VAE latent needs it and `rsample`. CRPS:
whether `head.crps(params, y)` has a closed form, so that `kleros.losses.CRPSLoss(head)`
trains the head. The summary `entropy` is listed where `head.entropy(params)` has a closed
form. CVaR: whether `head.upper_cvar(params, level)`, `head.lower_cvar(params, level)` and
`head.expected_excess(params, threshold)` have closed forms; elsewhere they raise
`NotImplementedError`.

| Head | Required arguments | Distribution parameters | Standardisation | Summaries | `rsample` | KL | CRPS | CVaR |
|---|---|---|---|---|---|---|---|---|
| `IndependentNormal` | | `loc`, `scale` | affine | mean, stddev, entropy | yes | yes | yes | yes |
| `IndependentLaplace` | | `loc`, `scale` | affine | mean, stddev, entropy | yes | yes | yes | yes |
| `IndependentLogistic` | | `loc`, `scale` | affine | mean, stddev, entropy | yes | no | yes | yes |
| `IndependentGumbel` | | `loc`, `scale` | affine | mean, stddev, entropy | yes | yes | yes | yes |
| `IndependentStudentT` | `df` (fixed) | `loc`, `scale` | affine | mean (df > 1), stddev (df > 2), entropy | yes | no | yes (df > 1/2) | yes (df > 1) |
| `IndependentStudentTLearnedDf` | | `loc`, `scale`, `df` | affine | mean, stddev, entropy | yes | no | yes | yes |
| `IndependentSkewStudentT` | `df` (fixed) | `loc`, `scale`, `asymmetry` | affine | mean (df > 1), stddev (df > 2), entropy | no | no | yes (df > 1) | yes (df > 1) |
| `IndependentCauchy` | | `loc`, `scale` | affine | entropy only; quantiles | yes | yes | yes | no |
| `IndependentStable` | | `loc`, `scale`, `alpha`, `beta` | affine (median, half the IQR) | none; quantiles | yes | no | no | no |
| `IndependentAsymmetricLaplace` | | `loc`, `scale`, `asymmetry` | affine | mean, stddev, entropy | yes | no | yes | yes |
| `IndependentJohnsonSU` | | `loc`, `scale`, `skewness`, `tailweight` | affine | mean, stddev | yes | no | no | yes (in PyTorch, not served) |
| `IndependentSplineQuantile` | | `loc`, `gaps` (E, K - 1), `left_scale`, `right_scale` | affine | mean, stddev, entropy | yes | no | yes | yes |
| `IndependentRationalQuadraticSpline` | | `loc`, `gaps` (E, K - 1), `left_scale`, `right_scale`, `derivative_ratios` (E, K - 2) | affine | mean, stddev, entropy | yes | no | yes | yes |
| `IndependentLogNormal` | | `loc`, `scale` (of `log y`) | affine on `log y` | mean, stddev, entropy | yes | yes | yes | yes |
| `IndependentWeibull` | | `scale`, `concentration` | scale-only | mean, stddev, entropy | yes | yes | yes | yes |
| `IndependentLogLogistic` | | `scale`, `concentration` | scale-only (geometric mean) | mean (concentration > 1), stddev (concentration > 2), entropy; quantiles | yes | no | no | yes (inf where concentration <= 1, the lower one finite) |
| `IndependentDagum` | | `scale`, `concentration`, `shape` | scale-only (geometric mean) | mean (concentration > 1), stddev (concentration > 2), entropy; quantiles | yes | no | no | yes (inf where concentration <= 1; the lower one finite, NaN for shape > 20 without a mean) |
| `IndependentLevy` | | `scale` | scale-only (harmonic mean) | entropy only; quantiles | yes | yes | no | yes (lower only) |
| `IndependentRightCensoredWeibull` | | `scale`, `concentration`, `uncensored` | scale-only | mean, stddev, entropy | yes | yes | no | yes |
| `IndependentRightCensoredLogNormal` | | `loc`, `scale` (of `log y`), `uncensored` | affine on `log y` | mean, stddev, entropy | yes | yes | no | yes |
| `IndependentGamma` | | `concentration`, `scale` | scale-only | mean, stddev, entropy | yes | yes | yes | yes |
| `IndependentBeta` | | `proportion` (mean), `concentration` | none | mean, stddev, entropy | yes | yes | yes | yes |
| `IndependentKumaraswamy` | | `concentration1`, `concentration0` | none | mean, stddev, entropy | yes | no | no | yes |
| `IndependentZeroOneInflatedBeta` | | `gate_logits` (E, 3), `proportion`, `concentration` | none | mean, stddev | no | no | yes | yes |
| `IndependentDiscreteLaplace` | | `rate_pos`, `rate_neg` | none | mean, stddev, entropy | no | no | yes | yes |
| `IndependentHistogram` | `bounds` | `logits` (E, K) | none | mean, stddev (with tails: shape < 0.5), entropy | no | yes | yes | yes |
| `IndependentBernoulli` | | `logits` | none | mean, stddev, entropy | no | yes | yes | yes |
| `IndependentCategorical` | `num_categories` | `logits` (E, K) | none | probs (default), mode, entropy | no | yes | no | no |
| `IndependentOrdinalLogistic` | `num_categories` | `loc`, `cutpoints` (E, K - 1) | none | probs (default), mode, entropy | no | no | yes | no |
| `IndependentBinomial` | | `logits`, `total_count` | none | mean, stddev | no | no | yes | yes |
| `IndependentBetaBinomial` | | `proportion`, `concentration`, `total_count` | none | mean, stddev, entropy | no | no | yes | yes |
| `IndependentMixtureDiscretizedLogistic` | `num_components`, `low`, `high` | `logits`, `loc`, `scale` (E, K) | affine | mean, stddev, entropy | no | no | yes | yes |
| `IndependentPoisson` | | `rate` | scale-only | mean, stddev | no | yes | yes | yes |
| `IndependentNegativeBinomial` | | `rate` (mean), `concentration` | scale-only | mean, stddev | no | no | yes | yes |
| `IndependentTruncatedNormal` | `low` and/or `high` | `loc`, `scale` (parent normal) | affine | mean, stddev, entropy | yes | no | yes | yes |
| `IndependentCensoredNormal` | `low` and/or `high` | `loc`, `scale` (latent normal) | affine | mean, stddev | yes | no | yes | yes |
| `IndependentMixtureNormal` | `num_components` | `logits`, `loc`, `scale` (E, K) | affine | mean, stddev | no | no | yes | yes |
| `IndependentMixtureLaplace` | `num_components` | `logits`, `loc`, `scale` (E, K) | affine | mean, stddev | no | no | yes | yes |
| `IndependentMixtureLogistic` | `num_components` | `logits`, `loc`, `scale` (E, K) | affine | mean, stddev | no | no | no | yes |
| `IndependentMixtureStudentT` | `num_components`, `df` | `logits`, `loc`, `scale` (E, K) | affine | mean, stddev | no | no | no | yes (df > 1) |
| `IndependentMixtureLogNormal` | `num_components` | `logits`, `loc`, `scale` (E, K) | affine on `log y` | mean, stddev | no | no | yes | yes |
| `IndependentHurdleLogNormal` | | `gate_logits`, `loc`, `scale` | affine on `log y`, `y > 0` only | mean, stddev | no | no | yes | yes |
| `IndependentHurdleGamma` | | `gate_logits`, `concentration`, `scale` | scale-only, `y > 0` only | mean, stddev | no | no | yes | yes |
| `IndependentTweedie` | `power` in (1, 2) | `rate` (mean), `event_rate` | scale-only, zeros included | mean, stddev; no quantiles | no | no | no | no |
| `IndependentZeroInflatedPoisson` | | `gate_logits`, `rate` | scale-only | mean, stddev | no | no | yes | yes |
| `IndependentZeroInflatedNegativeBinomial` | | `gate_logits`, `rate`, `concentration` | scale-only | mean, stddev | no | no | yes | yes |
| `IndependentVonMises` | | `loc`, `concentration` | none | mean (direction), circular_stddev, entropy | no | yes | yes (circular) | no |
| `MultivariateNormalTriL` | `event_shape` = E >= 2 | `loc` (E), `scale_tril` (E, E) | affine | mean, stddev (both default), entropy | yes | yes | no | yes (marginal) |
| `MultivariateNormalLowRank` | `event_shape` = E >= 2, `rank` | `loc` (E), `cov_factor` (E, R), `scale_diag` (E) | affine | mean, stddev (both default), entropy | yes | yes | no | yes (marginal) |
| `MultivariateStudentTTriL` | `event_shape` = E >= 2, `df` (fixed) | `loc` (E), `scale_tril` (E, E) | affine | mean (df > 1), stddev (df > 2), entropy | yes | no | no | yes (marginal, df > 1) |
| `MultivariateStudentTLowRank` | `event_shape` = E >= 2, `df` (fixed), `rank` | `loc` (E), `cov_factor` (E, R), `scale_diag` (E) | affine | mean (df > 1), stddev (df > 2), entropy | yes | no | no | yes (marginal, df > 1) |
| `GaussianCopulaLowRank` | `marginal` (a head, E >= 2), `rank` | the marginal's (`concentration`, `scale` for a gamma), `cov_factor` (E, R), `scale_diag` (E) | scale-only (as the gamma marginal) | mean (default), stddev, entropy (joint), as the marginal | no | no | no | yes (as the marginal) |
| `StudentTCopulaLowRank` | `marginal` (a head, E >= 2), `df` (fixed), `rank` | the marginal's (`concentration`, `scale` for a gamma), `cov_factor` (E, R), `scale_diag` (E) | scale-only (as the gamma marginal) | mean (default), stddev, entropy (joint), as the marginal | no | no | no | yes (as the marginal) |
| `MixtureMultivariateNormalDiag` | `event_shape` = E >= 2, `num_components` | `logits` (K), `loc`, `scale` (E, K) | affine | mean, stddev | no | no | no | yes |
| `EnsembleAverageDistribution` | `member` (a head), `ensemble_size` | the member's, `[B, k, ...]` (`loc`, `scale` for a normal member) | none of its own: the member's | the member's, plus noise_stddev, epistemic_stddev (normal: mean, stddev) | no | no | yes (no `CRPSLoss`: train `head.member`) | yes (not for label members) |
| `Dirichlet` | `event_shape` = (..., E), E >= 2 | `concentration` (E) | none | mean, stddev, entropy | yes | yes | no | yes |
| `AnyOrderCategorical` | `event_shape` = E >= 2, `num_categories` | `context` (H, the width of its conditioner) | none | probs (default) | no | no | no | no |
| `VonMisesFisher` | `event_shape` = (..., E), E >= 2 | `loc` (E, unit vector), `concentration` (one per vector) | none | mean, stddev, entropy | no | yes | no | no |
| `PowerSpherical` | `event_shape` = (..., E), E >= 2 | `loc` (E, unit vector), `concentration` (one per vector) | none | mean, stddev, entropy | yes | no | no | no |
| `Wishart` | `event_shape` = (..., p, p), `df` (fixed) | `scale_tril` (p, p) | none | mean, stddev, entropy | yes | yes | no | no |
| `InverseWishart` | `event_shape` = (..., p, p), `df` (fixed) | `scale_tril` (p, p) | none | mean (df > p + 1), stddev (df > p + 3), entropy | yes | yes | no | no |
| `VariationalRegressionNormal` | `in_features` | `loc`, `noise_scale`, `epistemic_scale` | affine | mean, stddev, noise_stddev, epistemic_stddev, entropy | yes | no | no | yes |
| `VariationalRegressionStudentT` | `in_features`, `num_train` | `loc`, `noise_scale`, `epistemic_scale` | affine | mean, stddev, noise_stddev, epistemic_stddev, entropy | yes | no | no | yes (df > 1) |
| `VariationalDiscriminativeClassificationCategorical` | `in_features`, `num_categories` | `logits` (E, K), `epistemic_scale` (E) | none | probs (default), mode, epistemic_stddev, entropy | no | no | no | no |
| `VariationalGenerativeClassificationCategorical` | `in_features`, `num_categories` | `logits` (K), `bound_logits` (K), `feature_log_density` | none | probs (default), mode, entropy | no | no | no | no |
| `SparseGPClassificationCategorical` | `in_features`, `num_categories` | `logits` (K), `epistemic_scale`, `ood_score`, `feature_log_density`, `ood_rank` | none | probs (default), mode, entropy, ood_score | no | no | no | no |
| `SparseGPRegressionNormal` | `in_features` | `loc`, `noise_scale`, `epistemic_scale`, `ood_score`, `ood_rank` | affine | mean, stddev, noise_stddev, epistemic_stddev, entropy, ood_score | yes | no | no | yes |

Notes that change how a head is used:

- `IndependentSplineQuantile(num_knots=19)` has knots at the levels `i / (num_knots + 1)`
  (`head.levels`); `levels=(0.1, 0.5, 0.9)` sets them freely. `loc` is the quantile at
  `head.loc_level` (the median by default), `gaps` the positive distances between
  consecutive knots, `left_scale` and `right_scale` the scales of the exponential tails
  beyond the outer knots. The knots are `head.quantiles(params, head.levels)`.
  `head.crps(params, y)` is its score per element, in original units.
- `IndependentRationalQuadraticSpline` has the same `levels`, `loc_level`, `loc`, `gaps` and
  tails, plus `derivative_ratios`: the slope of the quantile function at each inner knot
  over the geometric mean of the slopes of its two pieces (1 = no bend). At zero raw
  output it equals `IndependentSplineQuantile`.
- `gate_logits` gives `P(y = 0) = sigmoid(gate_logits)`; `init_bias_(proj, gate_probs=...)` starts
  it at the share of zeros.
- `IndependentBeta` targets must lie strictly in (0, 1); `Dirichlet` targets must be positive and
  sum to 1 within `1e-6 * E`. Clip or renormalise before training.
- Count heads need non-negative whole numbers (int or float dtype); Bernoulli needs 0 or 1
  (pass `link="probit"`, `"cloglog"` or `"cauchit"` for links other than `"logit"`, and
  `CRPSLoss` trains it with the Brier score); Categorical needs class indices `0, ..., K - 1`.
- `AnyOrderCategorical(event_shape=E, num_categories=C, hidden_size=64)` owns a small network,
  so put it in the model (`nn.Sequential(proj, head)`) and give the optimiser its weights;
  `proj` maps to `head.input_size`, which is `hidden_size`. `NLLLoss` trains it in a random
  order of the labels per row while `head.training`, so call `model.eval()` before a
  validation loss, which is then the exact NLL. With `mask=` it trains on partly labelled
  rows. `head.conditional_probs(params, y, observed)` predicts the missing labels from the
  observed ones in one pass; `head.sample` draws whole label vectors that go together;
  `head.probs` is the conditional with nothing observed, not a marginal of the joint
  `log_prob` (they agree only as far as training made the conditionals agree).
- `GaussianCopulaLowRank(marginal=..., rank=...)` takes a marginal head instance:
  `IndependentNormal`, `IndependentLogNormal`, `IndependentLogistic`,
  `IndependentLaplace`, `IndependentGumbel`, `IndependentWeibull`, `IndependentCauchy`,
  `IndependentStudentT` or `IndependentGamma`, with `event_shape=E >= 2`. Call
  `estimate_target_stats_` on the copula head, not on the marginal.
- `total_count` of `IndependentBinomial` and `IndependentBetaBinomial` is a known
  distribution parameter: pass `head(raw, total_count=trials)` per row, or
  `total_count=` to the constructor; it is not predicted and `init_bias_` cannot set
  it. Targets must be whole numbers in `[0, total_count]`.
- `uncensored` of `IndependentRightCensoredWeibull` and `IndependentRightCensoredLogNormal`
  is a known distribution parameter: during training pass
  `head(raw, uncensored=uncensored)`, one 0/1 indicator per target (1 = time observed,
  0 = right-censored at `y`). Its constructor default `1.0` only serves predictions,
  which do not depend on it; the loss warns once if no target of a batch is censored.
- `StudentTCopulaLowRank(marginal=..., df=..., rank=...)` takes the same marginals as
  `GaussianCopulaLowRank`; a smaller `df` gives stronger joint extremes, a large `df`
  approaches the Gaussian copula.
- `IndependentMixtureDiscretizedLogistic(num_components=K, low=, high=)` takes the
  integers `low, ..., high` (Python ints); other values have `log_prob = -inf`. Its `loc`
  and `scale` are in the units of `y`, so call `estimate_target_stats_` as for any affine
  head; the cells stay one unit wide. Its cdf, quantiles and moments sum over all
  `high - low + 1` values: keep the range in the thousands, not millions.
- `IndependentDiscreteLaplace` has no location: its mode is always 0 and its standard
  deviation is at least `|mean|`. Subtract a known offset from targets centred far from 0.
- `Wishart` and `InverseWishart` take whole symmetric positive-definite matrices
  (`event_shape=(p, p)`, a mask covers a matrix whole) and are not standardised: start
  them with `init_bias_(proj, zero_weight=True, scale_tril=torch.linalg.cholesky(S))`,
  `S` = mean training matrix / `df` (Wishart) or × `(df - p - 1)` (InverseWishart).
- `IndependentZeroOneInflatedBeta` takes targets in the closed `[0, 1]`; its
  `gate_logits` has three entries per element, for `y = 0`, `0 < y < 1` and `y = 1`:
  `init_bias_(proj, gate_probs=[p0, p_mid, p1])`.
- `IndependentStudentTLearnedDf` owns its `df` (one per element, shared by all rows, in
  `(2, 1000)`, starting at 5); read it as `head.df`. Train it with `NLLLoss` (no CRPS). A
  learned `df` above about 30 means "close to normal", not a measured value.
- `IndependentStable` owns `alpha` in `(1/4, 2)` and `beta` in `(-1, 1)` (one of each per
  element, shared by all rows, starting at 1.5 and 0); read them as `head.alpha` and
  `head.beta`. Start them from data with `head.estimate_alpha_beta_(y_train)` (McCulloch's
  quantile ratios; at least 20 values per element), and set the standardisation with
  `estimate_target_stats_`, which takes the median and half the IQR. Its parameterisation
  is Nolan's S0, not the S1 default of `scipy.stats.levy_stable`. `log_prob` integrates
  numerically (about 30 µs per element in float32 on one CPU thread, 40 KB of memory per
  element in the backward pass): train with `NLLLoss`; no mean,
  stddev, entropy, CRPS or CVaR. Quantiles default to `p50` and `p90`; they use
  `head.alpha` and `head.beta`, not `params["alpha"]` and `params["beta"]`, so do not
  edit those to get the quantiles of other values.
- `IndependentOrdinalLogistic` owns its cutpoints (shared by all rows);
  `head.estimate_class_cutpoints_(y_train)` starts them at the class shares. It serves
  the median class as `p50`.
- `VariationalGenerativeClassificationCategorical` also serves `feature_log_density` after
  `head.estimate_feature_density_([(features, labels)])` on the training features; its
  `event_shape` is always `()`. `VariationalRegressionStudentT` needs the `num_train` (and
  `kl_weight`) of its `ELBOLoss`.
- `SparseGPRegressionNormal` needs `head.init_inducing_(backbone(x_train))` under
  `torch.no_grad()` before training; it warns on the first loss otherwise. `ood_score` has
  shape `[B]`, shared by every output.
- `SparseGPClassificationCategorical` needs `init_inducing_` too, and serves
  `feature_log_density` after `head.estimate_feature_density_([(features, labels)])` on the
  training features (eval mode). Read it with `entropy`: low density means unfamiliar, high
  density with high entropy means ambiguous. `expected_nll="jensen"` (default) favours the
  density score, `"delta"` the entropy; `event_shape` is always `()`.
- Both sparse GP heads serve `ood_rank` after `head.estimate_ood_reference_(backbone(x_val))`
  on held-out validation features (the classifier needs `estimate_feature_density_` first):
  the share of validation inputs more familiar than this one, in `[0, 1]`. Its thresholds
  (0.99, say) mean the same for every model, unlike `ood_score` and `feature_log_density`.
- `VonMisesFisher` and `PowerSpherical` take unit vectors (`|y|^2` within `1e-6 * E` of 1;
  divide by `y.norm(dim=-1, keepdim=True)`). They have no cdf and no quantiles (directions have
  no order), so `export_onnx` serves none by default. `mean` is `E[y]`, inside the ball; serve the mean
  direction with `include_params=True` (`params.loc`). A mask may drop whole vectors only. The
  KL against the uniform prior of a hyperspherical VAE is
  `head.kl_divergence_uniform(params)`, for both heads.
- `IndependentVonMises` works in radians; quantiles and samples lie in `(m - pi, m + pi]` around
  the mean direction `m`, so wrap them if you need `[-pi, pi)`.
- `bisection_steps` (default 30) sets the accuracy and the exported graph size of heads whose
  quantiles bisect (the mixtures). The count heads take no such argument: a signed root and
  two bisection steps give the quantiles of `IndependentPoisson`, `IndependentBinomial`,
  `IndependentNegativeBinomial` and their zero-inflated heads at any mean, concentration or
  number of trials. The gamma, hurdle
  gamma, beta, Dirichlet and power spherical heads take no such argument: their quantiles use
  a fixed number of Newton (gamma) or Halley (beta) steps that reaches the accuracy of the
  cdf.
