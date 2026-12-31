# Changelog

All notable changes to torch-kleros. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version may
break the API; every break is listed under **Changed** with how to migrate.

A change to a head's raw layout is always a breaking change, because it changes the meaning
of the weights of the layer that feeds the head (`SPEC.md` §15). It is listed here with the
affected heads.

## [Unreleased]

### Added

- `IndependentLogLogistic.lower_cvar` and `IndependentDagum.lower_cvar` where
  `concentration <= 1/2`: finite, where they were NaN (design 0045). The Dagum head keeps
  NaN for `shape > 20` without a mean, by decision.
- `expected_excess`, `upper_cvar` and `lower_cvar` of `IndependentNegativeBinomial`,
  `IndependentBinomial` and `IndependentZeroInflatedNegativeBinomial` (`has_cvar`), served by
  `export_onnx(upper_cvar=..., lower_cvar=...)` (design 0045).
- `expected_excess`, `upper_cvar` and `lower_cvar` of `IndependentJohnsonSU`, finite or `inf`
  of their sign however heavy the tails, in PyTorch only: `export_onnx` and `export_pt2`
  raise for its `upper_cvar=` and `lower_cvar=`, since no light enough graph is known
  (design 0045).
- `expected_excess`, `upper_cvar` and `lower_cvar` of `IndependentStudentTLearnedDf`; the tail
  means have their gradient in `df`, which the quantiles lack (design 0045).
- `entropy` of `GaussianCopulaLowRank` and `StudentTCopulaLowRank`, the joint entropy, also
  the summary `"entropy"` (design 0045).
- `IndependentStudentTLearnedDf.crps` (`has_crps`), with its gradient in `df`, so that
  `CRPSLoss` trains the head (design 0026, Q6).

### Changed

- `SPEC.md` §9.17 gives every head without a closed form of §9.15 or §9.16 its reason: no
  closed form, not defined, not implemented by a recorded decision (the entropy of
  `IndependentBinomial`, the lower tail of `IndependentDagum` for `shape > 20` without a
  mean), or no meaning. It no longer lists closed forms still to write.
- `SPEC.md` §9.5 no longer says that the CRPS of `IndependentJohnsonSU` and
  `IndependentDagum` has no closed form: it has one, as have those of
  `IndependentLogLogistic` and `IndependentKumaraswamy`, but each loses its accuracy over
  part of the head's range, so none is implemented, by decision (design 0026, Q7).

### Fixed

- `IndependentKumaraswamy.expected_excess` far below the bulk, where `concentration1` is
  large: it lost up to a sixth of its value (float32, `concentration1 = concentration0 =
  50` at `k = 0.01`; float64 6e-7 at `k = 1e-7`). Where `F(k)` is below the dtype's eps
  it is now `mean - k`, within the head's stated accuracy.
- The float32 regularised incomplete gamma function from a shape of 300 lost digits just
  beyond 1 % from the mean (absolute error up to 3.3e-6, now 2.5e-7; design 0021, D4,
  amended). It reaches the heads that call it with a shape from 300, such as the gamma and
  Poisson heads at large concentrations or counts; the float32 CRPS of `IndependentGamma`
  at a relative spread of 0.01 goes from 1.4e-5 to 6.8e-6 (design 0011, addendum).

## [0.24.3] - 2026-12-27

### Fixed

- The float32 gradient of `CRPSLoss` for `IndependentNegativeBinomial` and
  `IndependentZeroInflatedNegativeBinomial` at large counts, a regression of 0.24.1: the
  continued fraction of `_math.betainc` multiplies `x^2` by a coefficient that grows as
  the square of the count, and the gradient met that coefficient before `x`, so that it
  overflowed to `inf` or NaN (at a mean of 2.4e14 and a count of 1.2e14, for example). It
  is now finite and agrees with float64. The scores themselves were and are finite.

## [0.24.2] - 2026-12-27

### Changed

- `import kleros` no longer imports every layer, and with them torch: `kleros`,
  `kleros.layers` and their subpackages import the file of a name when the name is first
  read (`kleros.layers.IndependentNormal`, `from kleros.layers import IndependentNormal`),
  as PEP 562 allows since Python 3.7. A program pays for the layers it uses; names,
  import paths and results are unchanged.

## [0.24.1] - 2026-12-27

### Changed

- The quantiles of `IndependentBeta`, `Dirichlet`, `IndependentZeroOneInflatedBeta` and
  `PowerSpherical` take 5 Halley steps instead of 7 (design 0038): their start now uses
  the gamma limit of the beta distribution where one shape is below 1 and a power-law
  lower bound of the quantile at deep levels, where the start of `invbetai` lay units of
  `logit y` from the root. Accuracy is unchanged.
- The cost of the heads that call `_math.betainc`, after designs 0038 to 0042 and the
  fixes below, against 0.24.0 (float32, one thread; design 0042): at 1024 rows the
  quantiles of the beta and Dirichlet heads are 2.4 and 2.7 times faster in eager mode
  and 1.2 to 1.4 times faster served in onnxruntime, those of the binomial head twice as
  fast in eager mode, and those of the negative binomial head as fast as before served
  and 1.2 times faster in eager mode. At one row,
  where the size of the graph dominates, they are slower: the served beta and Dirichlet
  heads 1.4 to 1.5 times, the binomial and negative binomial heads about 1.1 times. The
  exported graphs of the beta, Dirichlet and zero-one-inflated beta heads have about
  1 860 more ONNX nodes (5 600 to 5 800), those of the binomial and negative binomial
  heads 350 and 500 more. The binomial and negative binomial heads build only the
  methods of `betainc` that their shapes select, and `bgrat` is built without Python
  loops (design 0042).

### Fixed

- The accuracy of `_math.betainc` (designs 0039 and 0042): in float32, for
  `min(a, b) < 1e5`, Paulson's approximation rounded the logs of its ratio where one
  shape is far larger than the other and lost up to 1.6e-4 against the documented 1e-4;
  the error is now 1.3e-5 within 9 standard deviations of the mean and 1.2e-5 for any
  `x`, and 2e-7 instead of 6e-6 in float64. Below its switch to Paulson's approximation,
  `betainc` takes TOMS 708's continued fraction where both shapes are at least 1, from
  the side of the mean where `x` lies, and the series of 64 terms in float32 and 128 in
  float64 (512 before) where one is below 1; the switch moves from 1000 to 3e4 in
  float64. A result below 1/2 keeps its relative accuracy (2e-13 in float64 and 1.3e-5
  in float32 where a shape is below 1). The cdf and quantiles of the beta, Dirichlet,
  zero-one-inflated beta, power spherical, binomial and negative binomial heads gain
  from it.
- Samples and quantiles of skewed beta distributions in float32 (designs 0039 and
  0040): where a quantile lies beyond 1/2 at a level below about 1e-6, the cdf was
  `1 − I` and rounded to 0, so the solver bisected blindly and returned values far from
  the root. 10 in 2 million samples of `Beta(1173, 65)` and 1 to 11 of `Beta(1000, 0.5)`,
  `Beta(1e4, 0.9)`, `Beta(50, 0.2)` and `Beta(10, 0.001)` fell more than 3 standard
  deviations off; now none. `betainc` now keeps such a tail relative: by the continued
  fraction where both shapes are at least 1, and by TOMS 708's asymptotic expansion
  `bgrat` for `b < 1 ≤ a` beyond `x = 1/2`, `a` from 3 in float32 and from 8 in
  float64. Below those `a` the tail is still `1 − I`, accurate to 2.1e-14 absolute in
  float64.
- `IndependentSkewStudentT.log_prob` far from `loc` (design 0041): with an asymmetry far
  from 1, `u = z γ` passed 1.8e19 and its square overflowed float32, so the loss was
  `inf` where the negative log likelihood is a few hundred (58 of 1024 rows at raw
  outputs of scale 30 in the evaluation). It is now formed from `log |u|` there; the head
  is rated "stable".

## [0.24.0] - 2026-12-25

### Added

- `kleros.layers.IndependentRationalQuadraticSpline` (design 0035): the knots, levels and
  exponential tails of `IndependentSplineQuantile`, joined by monotone rational-quadratic
  pieces with a learned slope at every inner knot (`derivative_ratios`), so that the
  density is continuous and the head trains with `NLLLoss` as well as `CRPSLoss`.
  Quantiles, the cdf, `log_prob`, `mean`, `stddev`, `entropy`, `expected_excess`,
  `upper_cvar`, `lower_cvar` and `crps` are closed form, and `rsample` is available. At
  zero raw output it equals `IndependentSplineQuantile`. `2 * num_knots` raw values per
  element.
- `kleros.layers.IndependentMixtureDiscretizedLogistic(num_components=, low=, high=)`
  (design 0036): whole numbers in a fixed range, each taking the mass of its unit cell
  under a mixture of logistic components, the end values the tails beyond the range
  (Salimans et al., 2017). Exact integer quantiles without bisection; `mean`, `stddev`,
  `entropy`, `expected_excess`, `upper_cvar`, `lower_cvar` and `crps` (the ranked
  probability score) are finite sums over the range. `3 * num_components` raw values per
  element. Gallery example `plot_bounded_integers.py`.
- `kleros.layers.AnyOrderCategorical(event_shape=E, num_categories=, hidden_size=64)`
  (design 0037): a joint distribution of `E` class labels that owns a small conditioner,
  which predicts every label from the network output and any observed labels. `log_prob`
  is the exact chain in the order of the labels; `NLLLoss` trains it in a random order per
  row in training mode (any-order autoregressive training, the objective of masked
  discrete diffusion), and with a `mask` on the observed labels only. New methods
  `conditional_probs(params, y, observed)` and `probs`; `sample` and `transform_noise`
  draw whole label vectors, and the head exports to ONNX and `.pt2`. Gallery examples
  `plot_joint_labels.py` (simulated tags) and `plot_gene_functions.py` (the yeast data).

## [0.23.0] - 2026-12-22

### Added

- `IndependentHistogram(spacing="quantile", tails="gpd")` (design 0032). `spacing="quantile"`
  puts the inner edges at quantiles of the training targets, so the bins are narrow where
  the targets are dense; it needs `bounds="auto"`. `tails="gpd"` turns the outer two bins
  into generalised Pareto tails beyond the inner edges, whose shape (in `[0, 0.75]`) and
  scale `estimate_target_stats_` fits to the training targets there by the estimator of
  Zhang and Stephens, so the support is the real line and training clamps nothing. Only the
  tail mass depends on the input, so the loss stays a cross-entropy. `log_prob`, the cdf,
  quantiles, mean, standard deviation (`inf` for a shape of 1/2 or more), CRPS, entropy and
  tail risk stay closed form and export to ONNX and `.pt2`. With fixed bounds the tails are
  exponential, with half their mass within one outer bin. The defaults keep the head as it
  was.
- `IndependentBetaBinomial.entropy`, `expected_excess`, `upper_cvar` and `lower_cvar`,
  summed over the table of its cdf (`has_entropy`, `has_cvar`; SPEC §9.15, §9.16).
- `EnsembleAverageDistribution.expected_excess`, `upper_cvar` and `lower_cvar`, from the
  same view as its quantiles, for every member but the label ones (`has_cvar`), and served
  by `export_onnx(upper_cvar=..., lower_cvar=...)`.
- `IndependentLogLogistic.lower_cvar` and `IndependentDagum.lower_cvar` where the mean does
  not exist: finite for `1/2 < concentration <= 1` (and `shape <= 20` for the Dagum head),
  where they were NaN (design 0033).
- An example of `IndependentHistogram(spacing="quantile", tails="gpd")` on noise with
  infinite variance, against equal bins and the spline quantile head.
- `head.fit_calibration_(raw, y, mask=None, *, method=None, ...)` recalibrates a trained
  head on held-out rows by their NLL (design 0034), and `head.calibration_methods` lists
  its maps, the default first. `"sigma"` multiplies every scale-role distribution
  parameter by a factor per element (per vector of a joint head), on every head with a
  location and a scale role, in the new buffer `calibration_scale`. `"platt"`
  (`IndependentBernoulli`) and `"vector"` (`IndependentCategorical`) map the logits to
  `a ℓ + b` per element (and per class), in the new buffers `logit_scale` and
  `logit_bias`. A `state_dict` saved without these buffers still loads, as the identity.
  The fit runs in float64 on the CPU whatever the device of the head, so it also works for
  a head on MPS, where `fit_temperature_` failed for want of float64.
- An example of σ-scaling on an overfitted regression network, against early stopping;
  the binary calibration example also compares Platt scaling with the temperature.

### Changed

- **Breaking:** `fit_temperature_` of `IndependentBernoulli` and `IndependentCategorical`
  is removed; call `head.fit_calibration_(raw, y)`, whose default for these heads is the
  same temperature scaling. Its error messages now name
  `fit_calibration_(method='temperature')`.
- `IndependentHistogram` keeps its bins in the buffer `edges`, of shape
  `(*event_shape, num_bins + 1)`, instead of `low` and `high`, which are now read-only
  properties (its outer edges). A `state_dict` saved with `low` and `high` still loads: it
  becomes equal bins between them. The raw layout is unchanged.

## [0.22.0] - 2026-12-21

### Added

- `IndependentTweedie(power=p)`, the Tweedie (compound Poisson-gamma) distribution for
  `1 < p < 2` (design 0031): a Poisson number of gamma amounts, exactly 0 with
  probability `exp(-event_rate)`, for totals such as claims or rainfall. `rate` is the
  mean and `event_rate` the expected number of events, which keeps the standardisation
  scale-only. The log density and the cdf are series (Dunn and Smyth), accurate to about
  1e-12 in float64 and 1e-4 in float32. The head has no quantiles, so `quantile`,
  `base_noise` and `transform_noise` raise `NotImplementedError` and `sample` draws
  directly; it serves `mean`, `stddev` and its distribution parameters (`SPEC.md` §9.1).
- `IndependentKumaraswamy`, the Kumaraswamy distribution on `(0, 1)` (design 0031), with
  `concentration1` and `concentration0` as `torch.distributions.Kumaraswamy`: the shapes
  of the beta distribution with a closed-form cdf and quantile function, so quantiles,
  sampling and `rsample` need no root finding. The mean, standard deviation, entropy and
  tail risk are closed form; its CRPS has a closed form that is not written yet. Raw
  outputs of 0 give the uniform distribution.
- `IndependentDagum`, the Dagum (Burr III) distribution on `y > 0` (design 0031): the
  log-logistic cdf to the power `shape`, so that the lower tail has its own shape while
  the upper tail keeps the power decay of `concentration`; the model of incomes and
  wealth. The cdf, quantiles, sampling (`rsample` too), entropy and tail risk are closed
  form; the tail integrals are incomplete beta functions below `shape = 10` (and far in
  the lower tail) and an expansion in incomplete gamma functions from there. Moments,
  defaults and the geometric-mean statistic are those of `IndependentLogLogistic`, and
  so are the tails where `concentration <= 1`: `expected_excess` and `upper_cvar` are
  `inf` and `lower_cvar` is NaN (not written yet, `SPEC.md` §9.17).
- `IndependentLogLogistic`, the log-logistic distribution on `y > 0` (design 0031): `log y`
  is logistic, `scale` is the median and `concentration` the tail index of an upper tail
  that decays as a power. The third standard family of accelerated failure-time models,
  next to the Weibull and log-normal heads. Its scale-only statistic is the geometric
  mean of `y`, which exists where the mean does not. The cdf, quantiles, sampling (`rsample` too),
  the entropy and the tail risk are closed form; the mean exists where
  `concentration > 1` and the standard deviation where `concentration > 2`, and both are
  `inf` elsewhere, row by row, so the head serves `p50` and `p90` by default. Where the
  mean does not exist, `expected_excess` and `upper_cvar` are `inf` and `lower_cvar` is
  NaN (not written yet, `SPEC.md` §9.17).
- Tail risk in closed form for `IndependentWeibull` and `IndependentGamma` (`has_cvar`,
  design 0027): `expected_excess`, `upper_cvar` and `lower_cvar`, also served through
  `export_onnx(upper_cvar=..., lower_cvar=...)`. The Weibull excess and tail means are
  each one positive term of the incomplete gamma function; the gamma excess switches to
  Legendre's continued fraction far above the mean, where its two terms would cancel, and
  its tail means refine the quantile by two Newton steps on the log of the tail mass
  first, since the quantile alone can miss a tail of mass 1e-6 in float32. Both
  serve tails with relative accuracy from levels 1e-6 to `1 - 1e-6` (Notes of each
  head). Next to a served quantile, the upper tail of a gamma head adds 5 400 ONNX
  nodes and both tails 11 800 (design 0027).
- `entropy` in closed form for `IndependentBeta`, `Dirichlet`, `MultivariateNormalTriL` and
  `MultivariateNormalLowRank` (`has_entropy`, design 0027), also served as the summary
  `"entropy"`. The beta and Dirichlet entropies cancel their large terms with Stirling's
  formula and stay accurate in float32 at any concentration, where
  `torch.distributions.Beta` is off by a nat from a concentration of a few million; the
  low-rank entropy takes its log-determinant from Gram–Schmidt on the stacked factor and
  stays accurate in float32 when `scale_diag` is small next to `cov_factor`.
- `expected_excess`, `upper_cvar` and `lower_cvar` of each element's marginal for
  `MultivariateNormalTriL`, `MultivariateNormalLowRank`, `MultivariateStudentTTriL` and
  `MultivariateStudentTLowRank`, and of the predictive distribution for
  `VariationalRegressionNormal`, `VariationalRegressionStudentT` and
  `SparseGPRegressionNormal`. The multivariate Student's t heads, the three regression
  last layers and `IndependentStudentTLearnedDf` gain `entropy` too, also served as the
  summary `"entropy"`.
- `expected_excess`, `upper_cvar` and `lower_cvar` for `IndependentTruncatedNormal`,
  `IndependentCensoredNormal` and `IndependentSkewStudentT` (`df > 1`), and `entropy` for
  `IndependentTruncatedNormal` and `IndependentSkewStudentT`. They keep their relative
  accuracy in float32 for intervals far in a tail and for asymmetries far from 1.
- `expected_excess`, `upper_cvar` and `lower_cvar` for `IndependentBeta`, `Dirichlet`
  (each element's beta marginal) and `IndependentZeroOneInflatedBeta`.
- `expected_excess`, `upper_cvar` and `lower_cvar` for `IndependentPoisson`,
  `IndependentDiscreteLaplace`, `IndependentHistogram` and `IndependentSplineQuantile`, and
  `entropy` for `IndependentDiscreteLaplace`, `IndependentHistogram`,
  `IndependentSplineQuantile` and `IndependentOrdinalLogistic`.
- `expected_excess`, `upper_cvar` and `lower_cvar` for the mixtures
  (`IndependentMixtureNormal`, `IndependentMixtureLaplace`, `IndependentMixtureLogistic`,
  `IndependentMixtureStudentT` with `df > 1`, `IndependentMixtureLogNormal`,
  `MixtureMultivariateNormalDiag`), `IndependentHurdleGamma`, `IndependentHurdleLogNormal`,
  `IndependentZeroInflatedPoisson` and the right-censored heads, which also gain the
  `entropy` of their latent time; `GaussianCopulaLowRank` and `StudentTCopulaLowRank` serve
  the tails of their marginal head.
- `entropy` for `IndependentVonMises`, `VonMisesFisher`, `PowerSpherical`, `Wishart`,
  `InverseWishart`, `VariationalDiscriminativeClassificationCategorical` and
  `VariationalGenerativeClassificationCategorical` (of the predictive class probabilities),
  also served as the summary `"entropy"`.

### Fixed

- The gradient of `scale` in `IndependentWeibull`, `IndependentRightCensoredWeibull`,
  `IndependentLogLogistic` and `IndependentDagum` is finite where `y / scale` leaves the
  float range or is so small that its reciprocal does: it was NaN or infinite although
  the log density and its gradient were finite.
- Gradients through `_math.betainc` and `_math.gammainc` are finite where an argument or
  a quantile lies below the smallest normal float. The quantiles of `IndependentBeta`
  (in float32 and float64) and of `IndependentGamma` (float32, concentration up to
  0.05) had nan gradients there, and so had the tail risk built on them; the beta
  lower tail mean also at a concentrated beta such as `proportion=0.9`,
  `concentration=1000`. Values are unchanged; the gamma tail means no longer fall a
  float32 rounding below 0. Without gradients nothing is added to the computation;
  with them the CRPS and tails of these heads take slightly longer (design 0027).
- The quantiles of `IndependentPoisson`, `IndependentZeroInflatedPoisson` and
  `IndependentBinomial` carry no gradient, as `SPEC.md` §9.2 says of integer quantiles.
  Their gradient was nan where the signed root of design 0024 meets 0 (for example a
  rate of 1 at level 0.5), and so was that of `lower_cvar` built on them.
- `expected_excess`, `upper_cvar` and `lower_cvar` of the heads whose outcomes have no
  tail now say why they raise: ordered classes have no distance
  (`IndependentOrdinalLogistic`), class labels no order (`IndependentCategorical`, the
  classification last-layer heads), and neither have angles, directions or matrices
  (`IndependentVonMises`, `VonMisesFisher`, `PowerSpherical`, `Wishart`,
  `InverseWishart`); `EnsembleAverageDistribution` gives its member's reason. The old
  message suggested estimating them from samples, which averages labels or
  directions too. Each points to the summaries that describe the head instead.
- The constraint `"unit_interval"` (`IndependentBeta`, `IndependentZeroOneInflatedBeta`,
  `IndependentBetaBinomial`) is exact in exported ONNX graphs. The optimizer of
  `torch.onnx.export` removes a product with a constant within 1e-5 of 1, which turned
  `min_positive + (1 - 2 min_positive) sigmoid(x)` into `sigmoid(x) + min_positive`: the
  served proportion was off by up to `2 * min_positive`, a relative 3e-4 of `1 - v` at
  `v = 0.992`, and every output built on `1 - v` with it.

## [0.21.0] - 2026-12-18

### Added

- `AOLLinear`, `AOLConv1d` and `AOLConv2d`, the almost-orthogonal layers of Prach and
  Lampert (2022) (design 0030): drop-in replacements for `nn.Linear`, `nn.Conv1d` and
  `nn.Conv2d` that rescale each input column of their weight so that their Lipschitz
  constant is at most `coeff` (default 1). Unlike the spectral layers the bound is a
  closed form: it holds for every weight, at every step, and for a convolution on inputs
  of every size, so the convolutions take no `input_size`. It is exact up to rounding:
  in float16 or bfloat16, and under `torch.autocast` to either even with float32
  weights, the rounded weight can exceed `coeff` slightly. They keep no buffers, start
  from an orthogonal draw, and export to ONNX and `.pt2`, where onnxruntime folds the
  rescaling into the weights. `weight_init` sets the start of a layer with fewer outputs
  than inputs: `"orthogonal"` (default) draws orthonormal rows, which the rescaling
  shrinks, so the layer starts below `coeff`; `"repeated"` (the start of the authors'
  code) and `"balanced"` start at `coeff` up to `ε = 1e-6`, which helped a classifier
  made of a stack of narrowing layers.
- A gallery example, `plot_certified_robustness.py`: the certified radius
  `margin / (√2 L)` of a network of `AOLLinear` layers on the two moons, close to the
  accuracy left by a gradient attack, against a network of `nn.Linear` layers whose
  product of spectral norms certifies nothing; how the `coeff` of the last layer trades
  accuracy and confident probabilities against the certificates; and an `AOLConv1d`
  network trained on one length that certifies sequences of every length.
- A gallery example, `plot_identifiable_vae.py`: the identifiable VAE (iVAE) of
  Khemakhem et al. (2020), whose prior depends on an observed auxiliary variable, next to
  a plain VAE on toy data in the setting of the paper, a ball in small images and two
  voices recorded by two saturating microphones. The posterior is a
  `MultivariateNormalTriL` head and the conditional prior an `IndependentNormal` head on
  an embedding of the auxiliary variable; the score is the mean correlation coefficient
  of the paper.

### Fixed

- `Wishart.safe_value` is `t·I`, `t = tiny / eps` of the dtype (about `1e-31` in float32),
  instead of `I`. The `log_prob` of `I` overflowed to `−inf` when `scale_tril` was
  ill-conditioned (a diagonal at the `min_positive` floor under large off-diagonal
  entries), which broke the contract that the safe value has a finite `log_prob`. The
  loss of a masked matrix was not affected. `InverseWishart` keeps `I`.
- The docstring of `SpectralLinear` said that within a residual block with `coeff < 1`
  the layer cannot shrink distances by more than `1 − coeff`. The lower bound belongs to
  the block `x + f(x)` whose branch `f` is built from such layers and 1-Lipschitz
  activations: it keeps at least a fraction `1 − coeff` of every distance, while the
  layer alone can shrink distances further.
- The sparse GP regression example and its user guide page said that the GP head has the
  lower test NLL; the variational head has it. The user guide and several gallery
  examples quoted results that no longer matched the output of the examples (the
  Bayesian and variational last layers, the numerical embeddings, the ordered classes,
  the spectral features). Gallery prose now quotes only what its example prints, and the
  user guide describes gallery results in words.

## [0.20.0] - 2026-12-17

### Added

- `IndependentLevy`, the Lévy distribution on `y > 0` with one distribution parameter,
  `scale`: the first-passage time of a Brownian motion, and the stable distribution with
  `α = ½`, whose mean does not exist. Quantiles, sampling (`rsample` too), the KL
  divergence, the entropy and `lower_cvar` are in closed form; `mean`, `stddev`,
  `expected_excess` and `upper_cvar` raise `ValueError`, and the CRPS is infinite.
  `estimate_target_stats_` sets its `target_scale` to the harmonic mean of `y`, the
  maximum-likelihood scale (`SPEC.md` §7.2).
- `IndependentStable`, the α-stable distribution in Nolan's S0 parameterisation, for real
  targets with power tails that may be skewed and need no mean or variance. The network
  predicts `loc` and `scale`; the tail index `alpha` in `(1/4, 2)` and the skewness `beta`
  in `(-1, 1)` are weights of the head, learned with it (design 0028).
  `estimate_alpha_beta_(y)` starts them at McCulloch's quantile estimates, and
  `estimate_target_stats_` takes the median and half the interquartile range. `log_prob`
  and `cdf` integrate numerically, in float64 to 3e-11 (log density, absolute) and 4e-11
  (smaller tail of the cdf, relative) against mpmath; quantiles come from a float64
  bisection, frozen by the exporters; `rsample` has gradients in all four distribution
  parameters. No mean, standard deviation, entropy, CRPS or tail risk.
- Temperature scaling (Guo et al., 2017) for `IndependentBernoulli` and
  `IndependentCategorical` (design 0029): `temperature=1.0` divides `logits` (after the
  link of the Bernoulli head), and `head.fit_temperature_(raw, y, mask=None)` fits it on
  held-out rows, to the minimum of their NLL, without retraining the network. The
  temperature is a buffer: the `state_dict` saves it, the exported graphs divide by it and
  their metadata records it. It never changes the most probable class; it has no intercept,
  so it cannot recalibrate rare events (the gallery example `plot_binary_calibration` shows
  both cases).
- `DistributionHead.entropy(p)`, the entropy in nats (differential, in original units, for
  continuous heads), in closed form for 14 heads: the normal, Laplace, logistic, Gumbel,
  Cauchy, Student's t, asymmetric Laplace, log-normal, Weibull, gamma, Lévy, Bernoulli and
  categorical heads and `SparseGPClassificationCategorical`. Each also serves it as the
  summary `"entropy"`. The flag `has_entropy` says which heads have it; the others raise
  `NotImplementedError` with the estimate from samples (design 0027).
- Tail risk in closed form for 9 heads (normal, Laplace, logistic, Gumbel, Student's t with
  `df > 1`, asymmetric Laplace, log-normal, Bernoulli, and Lévy, whose lower tail only is
  finite), flag `has_cvar`:
  `upper_cvar(p, level)` and `lower_cvar(p, level)`, the conditional value at risk (expected
  shortfall) of the tail beyond or below `quantile(p, level)`, and
  `expected_excess(p, threshold)`, `E[(Y - k)+]`. `export_onnx` and `export_pt2` serve the
  first two at the levels passed as `upper_cvar=` and `lower_cvar=` (none by default):
  `upper_cvar=(0.95,)` gives the output `"upper_cvar95"`; on a tail that is infinite
  (`IndependentStudentT` with `df <= 1`, the upper tail of `IndependentLevy`) they raise
  the head's `ValueError` before tracing (`SPEC.md` §8.7). `SPEC.md` §9.17 lists the heads
  whose closed form is still to be written.
- The classifier comparison example (`plot_classifier_comparison.py`) recalibrates the
  plain MLP with `fit_temperature_`, once trained with early stopping and once without it,
  and prints its test NLL and calibration error before and after.
- A gallery example on real data, `plot_doctor_visits.py`: the doctor visits of 4,406
  people aged 66 or more (NMES 1988) with `IndependentZeroInflatedPoisson` next to the
  Poisson, negative binomial and zero-inflated negative binomial heads. With a linear
  projection, the heads reproduce the published log-likelihoods, expected zeros and
  coefficients of these regressions (Zeileis, Kleiber and Jackman, 2008).
- A gallery example on real data, `plot_stack_loss.py`: Brownlee's stack loss regression
  with `IndependentStudentT` and `IndependentSkewStudentT`, whose fixed `df` is chosen
  from the profile log-likelihood. It also shows the boundary mode of the skew-t
  likelihood, where the asymmetry goes to 0 or infinity, and how to drop it.

### Changed

- `IndependentBernoulli` and `IndependentCategorical` keep the buffer `temperature` in their
  `state_dict`, so a `state_dict` saved with 0.19 lacks it and `load_state_dict` raises
  `Missing key(s) in state_dict: "<prefix>temperature"`. Add the key before loading,
  `state["<prefix>temperature"] = torch.tensor(1.0)`, the temperature of 0.19.
- The CRPS of `IndependentStudentT` and the cdf of `IndependentSkewStudentT` above `loc`
  take the tail of the Student's t distribution from its Chebyshev form, as its log tail
  already did (design 0023): the CRPS is 15 times faster (0.65 ms for 4000 elements with
  the gradient), the skew cdf 23 times (0.41 ms), with the same accuracy and finite
  gradients beyond `|z| = 1e20` in float32.
- The `TypeError` of `estimate_target_stats_(robust=True)` on a scale-only head says
  "which keeps the standardised scale at 1" instead of "mean", and names the statistic of
  the head.
- `supported_summaries()` of the heads above ends in `"entropy"`; `IndependentCauchy`
  supports `("entropy",)` instead of nothing. Mixtures, copulas and
  `EnsembleAverageDistribution` do not take the entropy of their components, marginal or
  member.

## [0.19.0] - 2026-12-16

### Added

- `kleros.metrics`, a new namespace that evaluates predictive distributions on held-out
  targets (design 0025): `pit` (the probability integral transform, randomised at atoms so
  that it is uniform for a correct model of counts and labels too), `coverage`,
  `interval_score`, `quantile_score`, `energy_score` (unbiased estimator from samples),
  `variogram_score`, and `reliability`, which returns the reliability diagram and the
  expected calibration error of a classifier together with `ece_reference`, the error a
  perfectly calibrated classifier shows on the same predictions.
- `DistributionHead.cdf_below(p, y)`, `P(Y < y)`, on every head with a cdf, and on bound
  distributions. It differs from `cdf` at the atoms of count, label and ordinal heads, the
  bounds of `IndependentCensoredNormal`, the zero of the hurdle and zero-inflated heads and 0
  and 1 of `IndependentZeroOneInflatedBeta`. A custom head with atoms implements the hook
  `_cdf_below`.
- Four gallery examples on real data, each downloaded once, cached in `~/.cache/kleros`
  and checked against its SHA-256: overdispersed hourly counts checked with the PIT
  (`plot_overdispersed_counts.py`), wind directions across the cut at pi
  (`plot_angles.py`), ordered quality grades from few labels (`plot_ordered_classes.py`)
  and right-censored times against the Kaplan-Meier estimate (`plot_survival_times.py`).
- `crps` in closed form, and so `kleros.losses.CRPSLoss`, for eighteen more heads (design
  0026): the ranked probability score of `IndependentOrdinalLogistic`,
  `IndependentDiscreteLaplace`, `IndependentPoisson`, `IndependentNegativeBinomial`,
  `IndependentBinomial` and `IndependentBetaBinomial`; the scores of
  `IndependentTruncatedNormal`, `IndependentWeibull`, `IndependentBeta`,
  `IndependentZeroOneInflatedBeta`, `IndependentSkewStudentT` (`df > 1`; `ValueError`
  below), `IndependentMixtureLaplace` and `IndependentMixtureLogNormal`; the hurdle and
  zero-inflated heads, through their point mass at zero; and the circular score of
  `IndependentVonMises`, with the arc distance. Each is centred for float32; each head's
  Notes give its accuracy and cost.

### Fixed

- The gradient of `r − 1 − log r` (`_math.phi_ratio`, inside the log densities of the
  Poisson, gamma, beta, beta-binomial, Dirichlet and power spherical heads, the incomplete
  gamma and beta functions, and the KL divergences of several heads and of the Bayesian
  and last-layer modules) had the wrong sign in the numerator at `r = 1/2` exactly, a
  single point.

### Removed

- The synthetic gallery examples `plot_count_regression.py`, `plot_wind_direction.py`
  (replaced by the real-data examples above), `plot_mixture_normal.py` (covered by
  `plot_spline_quantile.py`) and `plot_multiclass.py` (the categorical head is compared
  in `plot_ordered_classes.py`).

## [0.18.1] - 2026-12-15

### Fixed

- `IndependentBernoulli(link="cauchit")` and `link="cloglog"` give the exact gradient where
  their formulas switch, at raw output ±1 and 0. Before, the gradient there was 0 for
  `"cauchit"` and wrong for `"cloglog"`, so a `"cauchit"` head started with
  `init_bias_(proj, zero_weight=True, probs=0.25)` (or `0.75`) did not train at all.
- The `init_bias_` error for a value a link cannot reach states the values received, and
  asks for logits closer to 0 when `logits=` was passed (it asked for probabilities).
- The `crps` error of a head without a closed form says that the estimate from samples it
  gives needs a finite mean: it diverges for `IndependentSkewStudentT`,
  `IndependentMixtureStudentT` and other heads with `df <= 1`.
- The float32 cdf of `IndependentStudentT`, `IndependentStudentTLearnedDf` and the heads
  built on it (`IndependentMixtureStudentT`, the multivariate t marginals,
  `VariationalRegressionStudentT`) keeps the lower tail: it gave 3.8e-6 instead of 2e-31 at
  `z = -12` for `df = 1000`, an absolute error up to 4.6e-5; now at most 7e-7.
- The quantiles of `IndependentStudentT` (`student_t_ppf`) keep a relative error of 1e-12 in
  both tails; far in a tail the relative error reached 4.
- The incomplete gamma and beta series add the terms they left out as a geometric tail
  instead of returning 1 where the series ran out: `gammainc` is accurate to 1e-10 in
  float64 for `a < 300`, and `betainc` to 6e-6 near its switch to Paulson's approximation.
- `mean` of `IndependentMixtureStudentT` and `EnsembleAverageDistribution` is served when
  the components have a mean but no standard deviation (`1 < df <= 2`).
- With a mask, `GaussianCopulaLowRank` and `StudentTCopulaLowRank` gave a finite log
  density to an observed target outside the marginal's support; it is now `-inf`, as
  without a mask. Masked elements are still ignored.
- The Weibull normal score of the copulas stays finite where `(y/scale)^k` underflows
  float32 (it was NaN).
- `IndependentJohnsonSU` forms `mean` and `stddev` without overflowing a factor; they
  overflow only where the moment itself leaves the float range.
- `kleros.serving` labels the inputs after the model's own as noise in the metadata (a
  model input named `noise_level` got the noise dims), and raises `ValueError` when a model
  input is named like a noise input.
- `ELBOLoss` names itself in the errors of its likelihood term (they said `NLLLoss`) and
  rejects `kl_weight=True`.
- The `lower_cholesky` constraint rejects infinite and NaN values in `init_bias_`.
- `init_inducing_` of the sparse GP heads asks for at least 2 feature rows instead of
  reporting that one row is "all equal".
- Documentation: accuracy bounds of the special functions re-measured; the bound of the
  spectral layers is approximate; the local reparameterisation of convolutions is not an
  unbiased estimate of the ELBO; the negative binomial quantile bound holds at integer
  counts; Wishart samples get a small ridge on the diagonal; the CRPS of Laplace and
  log-normal mixtures has a closed form that is not implemented yet.

## [0.18.0] - 2026-12-14

### Added

- `IndependentBernoulli` accepts `link={"logit", "probit", "cloglog", "cauchit"}`
  (default `"logit"`), mapping unconstrained raw outputs to `logits` with ONNX-safe
  formulas and inverting through `init_bias_` (`probs=` and `logits=`). The distribution
  parameter stays `logits`, so every summary, loss and export works unchanged.
- Closed-form CRPS (`has_crps = True`) for `IndependentBernoulli` — the Brier score
  `(y − p)²` on `{0, 1}`, linear on `(0, 1)` and extended by distance outside `[0, 1]` —
  and for `EnsembleAverageDistribution` with an `IndependentBernoulli` member.
- Classifier comparison gallery example (`examples/plot_classifier_comparison.py`),
  installation section and updated documentation logo.

### Changed

- Removed the standalone TabM gallery example (covered in the classifier comparison
  example and the user guide).

### Fixed

- `examples/plot_spline_quantile.py` trains the parametric family heads with `NLLLoss` as
  described, rather than switching heads with `has_crps` to `CRPSLoss`.

## [0.17.0] - 2026-12-13

### Changed

- `IndependentPoisson` and `IndependentZeroInflatedPoisson` quantiles and
  `transform_noise` no longer bisect between Cantelli brackets (design 0024). Newton finds
  the root `x` of `G(x) = Φ⁻¹(q)` for the signed root `G` of twice the divergence; a proven
  bound (Harremoës, 2016) puts the quantile at `⌈x⌉ − 1` or `⌈x⌉`, and two steps of
  integer bisection pick it. Exported graphs shrink from 10 496 to 1 156 nodes, onnxruntime
  serves 1024 rows in 5.2 ms instead of 71 ms, eager in 2.7 ms instead of 27 ms. The
  served quantiles are unchanged; at the extreme levels of `transform_noise`, which the
  cdf cannot resolve, the result stays within two counts of the quantile, where the
  bisection drifted up to 29 000 counts. **Breaking**: the `bisection_steps` and
  `max_stddev` arguments of both heads are removed; drop them from the constructor call.
- `IndependentBinomial` quantiles and `transform_noise` come from the signed root of the
  binomial divergence too, with the bound of Zubkov and Serov (2013): six Newton steps,
  solved below the mean and mirrored above it, then two integer bisection steps (design
  0024). The graph no longer depends on the number of trials: 2 315 nodes and 9.6 ms in
  onnxruntime for 20 trials instead of 3 092 and 22.6 ms, and a per-row `total_count`
  beyond the constructor's no longer needs more steps or warns. Served quantiles are
  unchanged; at the extreme noise levels of 1000 trials the result stays within three
  counts of the quantile instead of up to 244. **Breaking**: the `bisection_steps`
  argument is removed; drop it from the constructor call.
- `IndependentNegativeBinomial` and `IndependentZeroInflatedNegativeBinomial` quantiles
  and `transform_noise` start from the quantile of the gamma distribution with the same
  shape and mean, and carry it over with the signed roots of both families, which a proven
  bound (Harremoës, 2016, Theorem 7.1) puts within one count of the quantile; two integer
  bisection steps pick it (design 0024). Exported graphs shrink from 17 751 to 4 008 nodes,
  onnxruntime serves 1024 rows in 22 ms instead of 168 ms, eager in 9.5 ms instead of
  54 ms, AOTInductor in 7 ms instead of 114 ms after 43 s of compilation instead of 327 s.
  Quantiles stay within the accuracy of the cdf at any mean and concentration, with no
  steps to choose. **Breaking**: the `bisection_steps` and `max_stddev` arguments of both
  heads, and their warning when a standard deviation exceeds `max_stddev`, are removed;
  drop the arguments from the constructor call.

### Fixed

- `IndependentGamma` and `IndependentHurdleGamma` quantiles above the median of a
  `concentration` below 1 start from the root of the right-tail asymptote of the
  incomplete gamma function, which Wilson-Hilferty falls short of: six Newton steps did
  not converge there (design 0024). At `concentration = 0.0126` and `q = 0.9999` the
  float64 quantile was 2e-5 off in relative terms (1e-4 in its tail); it is now within
  5e-10. The exported graph grows from 2 006 to 2 120 nodes.
- `IndependentGamma` and `IndependentHurdleGamma` quantiles far in the right tail, beyond
  about `1 - 1e-6` for any `concentration`, start from three terms of the same expansion,
  where Wilson-Hilferty missed the root by units of `y` and six Newton steps overshot or
  crawled (design 0024). At `concentration = 1` and `q = 1 - 3e-10` the quantile was 9.9
  instead of 22; over concentrations 1e-3 to 100 and levels up to `1 - 1e-10` the
  relative error of the tail falls from 6e6 to 5e-3. These levels come from
  `transform_noise`; the served levels are unchanged, and the graph grows by 40 nodes.
- The float32 Stirling remainder below 10, behind the centred `log_prob` of the gamma,
  beta, Dirichlet, power spherical and count heads, comes from five upward shifts of a
  series of positive terms instead of the Lanczos sum, whose terms cancel (design 0024):
  its error falls from 4.2e-6 to 1.4e-8. The float32 `log_prob` error falls from 16 to 4
  ulps for `IndependentNegativeBinomial`, 19 to 5 for `IndependentBinomial` and 10 to 4
  for `IndependentPoisson`. Quantiles and cdfs, whose incomplete gamma and beta series are
  no more accurate than the old remainder, keep it, and their graphs are unchanged.

## [0.16.0] - 2026-12-13

### Added

- The README opens with the logo, badges and links to its sections, and shows ten figures
  of the gallery, each linking to its script; the documentation shows the logo in its
  navigation bar, as its favicon and on its home page.

### Changed

- `IndependentVonMises` quantiles and `transform_noise` no longer bisect (design 0023):
  closed form above a concentration of 50, six safeguarded Newton steps on Hill's series
  below. Exported graphs shrink from 9 868 to about 750 nodes and serve about 12 times
  faster in onnxruntime; the float64 level error falls from 8e-9 (3.6e-6 above 50) to
  5e-16. **Breaking**: the `bisection_steps` argument is removed; drop it from the
  constructor call.
- The Student's t tail behind `IndependentSkewStudentT`, `StudentTCopulaLowRank` and the
  scores of `IndependentStudentT` comes from the Chebyshev series of design 0021 where it
  is fitted for `df` and the dtype (float32 up to `df = 1000`, float64 up to about 200),
  and its inverse takes four Newton steps instead of eight (design 0023). The skew
  Student's t graph shrinks from 5 594 to about 1 040 nodes and serves about 13 times
  faster in onnxruntime; a training step of the Student's t copula is about 3 times
  faster. The float64 quantile error falls up to a thousandfold (1.1e-8 to 6e-12 at
  `df = 10`), and float32 up to tenfold.
- `IndependentBetaBinomial(max_total_count=None)` is the new default: the table behind the
  cdf and quantiles stops at the largest `total_count` of the constructor (1000 without
  one) instead of 1000, with the same values (design 0023). For `total_count=20` the
  served quantiles are about 9 times faster in onnxruntime and 16 times faster eager. A
  per-row `total_count` above the derived bound, whose cdf and quantiles are NaN, warns in
  the losses and on export, naming the `max_total_count` to pass.

### Fixed

- For `df < 10`, the inverse of the Student's t tail returned about the largest float for
  every log tail below that of the smallest float (`-708` in float64, `-87` in float32):
  for `df = 5` and a log tail of `-800`, 2e307 instead of 4.8e69. The Student's t copula
  reaches such tails with outlying targets, whose `log_prob` was wrong (design 0023).

## [0.15.0] - 2026-12-12

### Added

- Gallery: a variational information bottleneck (Alemi et al., 2017) built from
  `IndependentNormal`, `IndependentCategorical` and a learned
  `MixtureMultivariateNormalDiag` marginal, compared with the Bayesian last-layer heads on
  calibration and on unseen inputs. The rate scores unseen inputs only against the learned
  marginal, best through a closed-form bound that an exported graph can serve.
- Gallery: the accuracy of the special functions and of `log_prob`, `cdf` and the
  quantiles of every head that SciPy also has, in float32 and float64, against SciPy
  (design 0021). SciPy joins the `[docs]` extra for it.

- `max_stddev=` on `IndependentPoisson`, `IndependentNegativeBinomial`,
  `IndependentZeroInflatedPoisson` and `IndependentZeroInflatedNegativeBinomial`: the
  largest standard deviation of the counts served, from which every call derives just
  enough bisection steps for its levels (7 instead of 30 for the levels 0.05 to 0.95 at
  `max_stddev=10`). At `max_stddev=100` the exported graphs shrink 2.1 to 3.3 times and
  serve 2 to 3.7 times faster in onnxruntime. Larger counts warn in the losses and on
  export. Their `bisection_steps` default becomes `None`, which keeps 30 steps (design
  0021).

### Changed

- `IndependentBinomial(bisection_steps=None)` is the new default: the quantiles bisect
  in `⌈log₂(n + 1)⌉` steps for the largest `total_count` `n` of the constructor (5 for
  20 trials instead of 30), or 30 when the head has none. Exported graphs of the binomial
  head shrink from 18 267 to 3 092 nodes and run 7 times faster. Params with a larger
  `total_count` warn in `ELBOLoss`/`NLLLoss` and on export, and name the
  `bisection_steps` to pass (design 0021).
- `IndependentMixtureStudentT` bisects its quantiles on a Chebyshev series of the
  Student's t cdf fitted once for `df` (design 0021): 2 251 instead of 18 571 ONNX
  nodes, 23 times faster in onnxruntime, with an absolute error of the cdf below 1e-14
  in float64 (`df ≤ 100`) and 1e-8 in float32. `cdf` keeps the incomplete beta function.
- The incomplete gamma function uses Temme's uniform expansion from a shape of 300, in
  place of Wilson–Hilferty (design 0021): the float64 error of `gammainc` there falls
  from 4e-6 to 2e-15, and `log P` and `log Q` keep their relative accuracy in their
  tails (1e-12 in float64, was 0.6). This affects the gamma, Poisson, zero-inflated
  Poisson and hurdle gamma heads at large shapes or rates. Their graphs grow by about
  30 % and serve about 10 % slower.
- In float64, the quantiles of the mixture heads add two safeguarded Newton steps after
  the bisection: the level error falls from up to 3e-5 (components far apart) to about
  1e-12. float32 graphs are unchanged (design 0021).

### Fixed

- `IndependentTruncatedNormal` quantiles next to a bound 20 or more standard
  deviations from `loc` kept only one float32 ulp of `loc`: they are now solved for
  their offset from the bound (Newton on the Mills-ratio series), to 1e-9 relative in
  float64.
- `IndependentJohnsonSU`, `IndependentWeibull` and `IndependentRightCensoredWeibull`
  quantiles and samples overflowed before the multiplication by `scale` where the
  result was finite: beyond the range where the exponential alone is finite, they are
  computed as one exponential in log space.

## [0.14.0] - 2026-12-12

### Added

- `kleros.layers.MatryoshkaLinear` (design 0019): a linear layer with one output for each
  nested prefix of its input, `[B..., in_features]` to `[B..., g, out_features]`, after
  Matryoshka representation learning (Kusupati et al., 2022), with separate weights per
  size. One loss trains every prefix, so a latent code or a vector of features can be cut
  to any of the `nested_sizes` after training, each size with its own predictive
  distribution. `select_size_(m)` keeps one size for serving. `init_bias_` accepts it.
  Gallery: a VAE of MNIST whose code can be stored at 2, 4, 8 or 16 numbers.
- `fit_posterior_` on `VariationalRegressionStudentT`,
  `VariationalDiscriminativeClassificationCategorical` and
  `SparseGPClassificationCategorical` (design 0020), as on the two Gaussian regression heads:
  the optimum of the bound for fixed features, after training or in place of training the
  posterior. The Student-t head alternates its weights with the noise (variational EM,
  `fit_noise=True`); the classification heads set their covariance in closed form and their
  means by majorize-minimize steps with Böhning's bound, accelerated by SQUAREM, which never
  raise the bound (`max_iter=1000`, `tol=1e-9`; a warning when not converged).
  `SparseGPClassificationCategorical` needs `expected_nll="jensen"`. `batches` is read once.

### Changed

- The layer catalog moved from `SPEC.md` §13 to `CATALOG.md`, which is part of the
  specification, and every rule of `SPEC.md` has an ID such as `§8.6`.

### Fixed

- The OOD gallery example counted ties against the plain softmax: its maximum probability is
  exactly 1 on most of the data and on every outlier, an AUROC of 0.51, not 0.11. The
  figure now colours each score by its rank against the test set, where the generative
  feature density was hidden by a linear scale on a log density.

## [0.13.0] - 2026-12-12

### Added

- `kleros.layers.EnsembleAverageDistribution` (design 0018): the average distribution of
  the `k` members of an ensemble, `p(y | x) = (1/k) Σ_i p_i(y | x)`, as a head that wraps
  the head of one member after a `LinearEnsemble`. It serves the prediction of the
  ensemble, not one output per member: `log_prob`, `nll`, `cdf`, `mean`, `stddev`,
  quantiles and samples, and the split of the variance into `noise_stddev` (the noise the
  members predict) and `epistemic_stddev` (their disagreement). Categorical, ordinal,
  Bernoulli, histogram, location-scale, mixture and multivariate normal and Student's t
  members are supported. It is never trained: every loss refuses it, and the members
  train with `NLLLoss(head.member)` and the target `head.member_target(y)`.
  `select_members_` also sets its `ensemble_size`.
- `IndependentHistogram.estimate_target_stats_(y, robust=True)` sets `bounds="auto"` at the
  0.5 % and 99.5 % quantiles of the targets instead of their range widened by 5 %. With
  heavy-tailed targets the range spreads most bins over values that are almost never
  seen; on such targets computed from the model's own predictions the quantile bounds
  learned 30 to 50 % more accurately in the first 1000 steps (design 0017, follow-up).
  `robust=True` raised `TypeError` before.

## [0.12.0] - 2026-12-11

### Added

- `kleros.layers.IndependentHistogram` (design 0017): a head that assumes no family. It
  predicts the probabilities of `num_bins` equal bins over a fixed range, `bounds=(low,
  high)` or `bounds="auto"` from `estimate_target_stats_`, and trains as a classifier: the
  cross-entropy of a target smoothed over neighbouring bins (`target_smoothing="gaussian"`,
  the default, `"two_hot"` or `"none"`, the likelihood). Its gradients are bounded, which
  keeps training stable when targets are noisy or move during training. Quantiles, CRPS
  and KL divergence are closed form; `log_prob` is the exact density of the histogram.

## [0.11.0] - 2026-12-10

### Added

- `fit_posterior_(batches, *, num_train=None, kl_weight=1.0, fit_noise=False)` on
  `VariationalRegressionNormal` and `SparseGPRegressionNormal` (design 0016): sets the
  posterior to the optimum of the `ELBOLoss` bound for the given features, in closed form,
  from float64 statistics. Optional after training (a lower test NLL in 39 of 40 runs), and
  the way to fit the head on fixed features such as random Fourier features, where Adam had
  not reached it after 16 000 steps. `fit_noise=True` also sets the noise level (EM). It
  writes the existing posterior parameters only: the `state_dict` and the exported graph
  keep their layout.

### Removed

- The `[stats]` extra. No code of the library imports scipy any more (Student's t
  quantiles come from `kleros._math`), so `[export]` no longer installs scipy either.
  Installs that name `torch-kleros[stats]` get a warning from pip and nothing else; drop
  the extra.

## [0.10.0] - 2026-12-10

### Added

- `kleros.layers.IndependentSkewStudentT`: the two-piece Student's t of Fernández and Steel
  (1998), with fixed `df` and a learned `asymmetry`; `asymmetry = 1` is
  `IndependentStudentT`. Its quantiles take safeguarded Newton steps on the tail of the
  half-t, with implicit gradients.
- `kleros.layers.Wishart` and `kleros.layers.InverseWishart`: joint heads over symmetric
  positive-definite `(p, p)` matrices with fixed `df`, which predict the Cholesky factor of
  the scale matrix. `log_prob` uses triangular solves only, samples use the Bartlett
  decomposition and are reparameterised, and the KL divergence is closed form.
- `kleros.layers.IndependentRightCensoredWeibull` and
  `kleros.layers.IndependentRightCensoredLogNormal`: the right-censored likelihood for
  positive times, with a known `uncensored` indicator per target, passed as
  `head(raw, uncensored=...)`. Predictions are those of the uncensored time, so serving
  needs no indicator; the loss warns once when no target of a batch is censored.
- `kleros.layers.IndependentDiscreteLaplace`: signed integers as the difference of two
  geometric counts (Kozubowski and Inusah, 2006), with a closed-form mass function, cdf,
  integer quantiles and sampling.
- `kleros.layers.IndependentZeroOneInflatedBeta`: proportions on the closed `[0, 1]`, with
  point masses at 0 and 1 and a mean-precision beta inside (Ospina and Ferrari, 2010).
- `kleros.layers.StudentTCopulaLowRank`: the low-rank copula of `GaussianCopulaLowRank` with
  a Student's t of fixed `df` in place of the normal, so that extremes occur together across
  elements (Demarta and McNeil, 2005).
- `kleros.layers.IndependentStudentTLearnedDf`: a Student's t whose degrees of freedom are
  learned, one per element of the target and shared by every row, in `(2, 1000)`, so that
  `mean` and `stddev` always exist. Its cdf is served; the exporters freeze `df`, so that
  quantiles are constants of the graph. No CRPS.
- `kernel={"rbf", "matern32", "matern52"}` on `SparseGPRegressionNormal`,
  `SparseGPClassificationCategorical` and `RandomFourierFeatures`: the Matérn kernels for
  functions that are once or twice differentiable. The default stays `"rbf"`. The kernel is
  not saved in the `state_dict`; build the head or layer with the same `kernel` before
  loading one.

### Changed

- `IndependentZeroInflatedPoisson` and `IndependentZeroInflatedNegativeBinomial` compute a
  quantile as 0 below the gate and otherwise as the base head's quantile at
  `(q − π) / (1 − π)`: one integer bisection instead of two, the same values, and half the
  size of the exported graph.
- `kleros.layers.RandomFourierFeatures` draws its frequencies orthogonal within each block
  of `in_features` rows (Yu et al., 2016): the kernel estimate keeps its expectation and
  its error falls, by a factor of 5 in mean square for the RBF kernel with 8 input dims.
  The same seed therefore draws other frequencies than in 0.9.0; a saved `state_dict`
  keeps its own.

### Fixed

- The Student's t tail lost its relative accuracy for a large `df` (from about 30 in float32
  and 100 in float64): the incomplete beta series cancels inside `|t| < sqrt(df)`. The
  normal scores and samples of `GaussianCopulaLowRank` with an `IndependentStudentT`
  marginal were then wrong in the tails. From `df = 10` on, that part of the tail now comes
  from Hill's transform (ACM 395), accurate to about 1e-8 in float64.
- Samples of `GaussianCopulaLowRank` stay inside the support of the marginal: a draw that
  float32 rounds to 0 for a positive marginal now rounds to the smallest positive value, as
  the marginal head does.

## [0.9.0] - 2026-12-08

### Added

- `DistributionHead.crps` in closed form for eleven more heads (design 0011):
  `IndependentNormal`, `IndependentLaplace`, `IndependentLogistic`, `IndependentCauchy`,
  `IndependentGumbel`, `IndependentStudentT` (for `df > 1/2`),
  `IndependentAsymmetricLaplace`, `IndependentLogNormal`, `IndependentCensoredNormal`,
  `IndependentGamma` and `IndependentMixtureNormal`. `has_crps` is `True` for them, and
  `kleros.losses.CRPSLoss` trains them as an alternative to `NLLLoss`. The formulas are
  centred forms of the published ones: they keep their relative accuracy in float32 when
  the distribution is narrow or far from 0.
- `CRPSLoss` divides the score of `IndependentLogNormal` by
  `exp(target_loc) * target_scale`, the unit of its target, because that head's statistics
  describe `log y`.
- `kleros.layers.RandomFourierFeatures` (design 0012): the random Fourier features of
  Rahimi and Recht (2007) for the Gaussian kernel, a cosine and a sine of fixed random
  projections. A `Variational*` last-layer head on top, built with `prior_scale=1.0`, is
  an approximate Gaussian process on the features. The frequencies are buffers and are
  never trained; the lengthscale is trained, and `estimate_lengthscale_(features)` sets
  its start and the centre of the features, both saved in the `state_dict`. Its `forward`
  raises until a lengthscale is passed, estimated or loaded.

### Changed

- `kleros.losses.CRPSLoss(head)` and `head.crps` no longer raise `NotImplementedError`
  for the eleven heads above. `IndependentStudentT` with `df <= 1/2`, whose score is
  infinite, raises `ValueError` from `crps`.

### Fixed

- The gradient of the formulas built on the Stirling remainder (the log densities and KL
  divergences of the gamma, beta, Dirichlet, Poisson and power spherical heads) missed
  that remainder's part, 8e-4, at an argument of exactly 10: `clamp` passes no gradient
  at its bound. Values are unchanged.

## [0.8.1] - 2026-12-07

The first release on PyPI: `pip install torch-kleros`. The library is the same as in 0.8.0.

### Changed

- The source distribution holds only the library, `README.md`, `LICENSE` and
  `CHANGELOG.md`. The tests, the documentation and the examples stay in the repository.

## [0.8.0] - 2026-12-07

### Added

- `kleros.layers.IndependentSplineQuantile`, a head that assumes no family: it predicts the
  quantiles at fixed levels (19 by default, at 0.05, 0.10, ..., 0.95), joins them with
  straight lines and adds an exponential tail on each side (design 0010). Quantiles, cdf,
  mean, standard deviation and samples are closed form, and quantiles cannot cross.
- `kleros.losses.CRPSLoss`, the continuous ranked probability score with the masks,
  weights, reductions and checks of `NLLLoss`, in standardised units. It trains
  `IndependentSplineQuantile`, which `NLLLoss` and `ELBOLoss` refuse with a `TypeError`
  that names it: maximum likelihood does not fit a step density.
- `DistributionHead.crps(params, y)` and the flag `has_crps`: the score per element, in
  original units, for the heads with a closed form (`IndependentSplineQuantile`). Other
  heads raise `NotImplementedError` with the estimate from samples.

## [0.7.0] - 2026-12-06

### Changed

- **Breaking**: `IndependentGamma`, `IndependentHurdleGamma`, `IndependentBeta`, `Dirichlet`
  and `PowerSpherical` no longer take `bisection_steps`. Their quantiles and
  `transform_noise` solve the cdf with a fixed number of safeguarded steps (6 Newton steps
  for the gamma family, 7 Halley steps for the beta family), which reaches the accuracy of
  the cdf (design 0009). Remove the argument; the results are as accurate as with 30
  bisection steps in float32 and more accurate in float64 (the beta quantiles to 1e-10
  instead of 1e-5), and 1.4 to 5 times faster than 0.6.0. A beta quantile below every
  float is now the least subnormal rather than 0, whose log density is `-inf`. Mixtures,
  count heads and `IndependentVonMises` keep `bisection_steps`.
- The 512-term series of the incomplete beta function is summed in blocks of 128 terms:
  the beta-family heads and the count heads that use it need a fraction of the memory,
  and their exported graphs are smaller (design 0009).
- The notices of the code based on `rtdl_num_embeddings` and `tabm` are in `LICENSE`,
  after the licence of torch-kleros, instead of in separate files next to the code.

### Fixed

- In float64, the log tail probabilities of the gamma marginal of `GaussianCopulaLowRank`
  (its normal scores) were off by up to 3.5e-6 just above `concentration + sqrt(concentration)
  + 1`, and `expm1` on the serving path by 2e-10 relative, which reached the float64 cdf of
  `IndependentWeibull`, the standard deviations of `IndependentLogNormal` and
  `IndependentJohnsonSU`, and the truncated and ordinal heads. Both are now accurate to
  1e-11 or better; float32 results are unchanged.

## [0.6.0] - 2026-12-05

### Fixed

- `export_onnx` wrote an invalid model when a value of the backbone had the name of an
  output: a `torch.mean` in the backbone made a second value named `mean`.

### Added

- `TabMBackbone`, `LinearEnsemble` and `select_members_`: the TabM backbone for tabular
  data, an ensemble of MLPs that share most of their weights, with the output layer of
  each member and the pruning of members after training (design 0008), ported from `tabm`
  0.0.3 (Apache 2.0) with the same parameter names and initialisation. Two variants
  (`sharing="batch"`, `"mini"`), four activations, and one batch per member with
  `per_member_batches=True`. `init_bias_` accepts a `LinearEnsemble`.
- The Apache License 2.0 (`LICENSE`), declared in the package metadata.
- `LinearEmbeddings`, `LinearReLUEmbeddings`, `PeriodicEmbeddings`,
  `PiecewiseLinearEncoding` and `PiecewiseLinearEmbeddings`: embeddings of numerical
  features for tabular backbones (design 0007), ported from `rtdl_num_embeddings` 0.0.12
  (Apache 2.0) with the same parameter names. `estimate_bins_` sets quantile bins from the
  training features and keeps them in the `state_dict`; the piecewise-linear offsets are
  centred, and the periodic phases computed in at least float32. All export to ONNX and
  `.pt2`.
- `ood_rank` and `estimate_ood_reference_` for both sparse GP heads: the raw OOD score
  (`ood_score` for regression, `-feature_log_density` for classification) ranked among
  1001 quantiles of it on held-out validation data, in `[0, 1]`, so that thresholds mean
  the same for every model. ONNX-safe: comparisons and a mean.
- `SparseGPClassificationCategorical`, the sparse variational Gaussian-process last layer
  for classification (design 0006): mean-field class probabilities, the predictive
  `entropy`, `ood_score`, and `feature_log_density` once `estimate_feature_density_` has
  fitted one Gaussian per class to the training features. `expected_nll="jensen"` (a
  bound, the better density score) or `"delta"` (the better entropy) chooses the training
  objective.
- `SparseGPRegressionNormal`, a sparse variational Gaussian-process last layer for
  regression (design 0006, as in DUE): its epistemic uncertainty grows with the distance
  from the nearest training features, and it serves `ood_score` in `[0, 1]` from one
  deterministic pass. `init_inducing_` starts the inducing points at training features.
  The exporters turn its Cholesky factor into a constant, since ONNX has none.
- `SpectralLinear`, `SpectralConv1d`, `SpectralConv2d`, `SpectralBatchNorm1d` and
  `SpectralBatchNorm2d`: drop-in replacements for the plain layers that bound their
  Lipschitz constant by `coeff` with soft spectral normalisation, so that a backbone keeps
  distances between inputs in its features (design 0006). Convolutions bound the operator
  norm on a fixed `input_size`.

## [0.5.0] - 2026-12-01

### Added

- `VonMisesFisher` and `PowerSpherical`, joint heads for unit vectors (directions on the
  sphere) of any dimension, with exact sampling from noise in exported graphs, a closed-form
  KL divergence between two von Mises-Fisher distributions, and `kl_divergence_uniform`
  for the uniform prior of hyperspherical variational autoencoders.
- The constraint `unit_vector`.

## [0.4.0] - 2026-12-01

### Added

- `MultivariateStudentTTriL` and `MultivariateStudentTLowRank`, multivariate Student's t
  heads with a fixed `df` for correlated vectors with outliers, with exact masked
  marginals and Student's t marginals per element.
- `GaussianCopulaLowRank`, a low-rank Gaussian copula over any of nine continuous
  marginal heads, with normal scores that stay accurate out to 30 standard deviations
  in float32.

## [0.3.0] - 2026-11-30

### Added

- `IndependentOrdinalLogistic`, the proportional-odds head for ordered classes, with
  cutpoints owned by the head and `estimate_class_cutpoints_`.
- `IndependentBinomial` and `IndependentBetaBinomial`, for successes out of a known
  number of trials, with log masses that stay accurate in float32 up to ten million
  trials.
- Known distribution parameters, `ParamSpec(source="known")`, passed to `forward` by
  name or given to the constructor (`total_count`), and head-owned ones,
  `ParamSpec(source="head")`.

## [0.2.0] - 2026-11-30

### Added

- **Last-layer heads** (design 0002), heads that own the network's last linear layer and a
  Gaussian posterior over its weights, train with a deterministic bound through
  `ELBOLoss`, and integrate over the posterior in closed form, so exported graphs serve the
  epistemic uncertainty without sampling:
  - `VariationalRegressionNormal`, with the summaries `noise_stddev` and `epistemic_stddev`;
  - `VariationalRegressionStudentT`, which also integrates over the noise level;
  - `VariationalDiscriminativeClassificationCategorical`, with mean-field probabilities and
    exact served draws;
  - `VariationalGenerativeClassificationCategorical`, with exact probabilities and
    `estimate_feature_density_`, which enables the summary `feature_log_density`.
- One-time warnings of the loss for last-layer heads (prior scale, class imbalance) and of
  the exporters (mean-field accuracy, few features), listed in `SPEC.md` §8.

### Changed

- `NLLLoss` raises `TypeError` for a head that is a Bayesian module; train it with
  `ELBOLoss`. `mc_predict` raises `ValueError` when every Bayesian module of the model is a
  last-layer head. Nothing changes for existing heads and Bayesian modules.

## [0.1.0] - 2026-11-30

First release.

### Added

- **Distribution heads** (32), each mapping raw network outputs to the distribution
  parameters of one family, with `log_prob`, `nll`, `cdf`, `mean`, `stddev`, quantiles,
  `sample`, `rsample` where the family allows it, and `to_torch`:
  - real values: `IndependentNormal`, `IndependentStudentT`, `IndependentLaplace`,
    `IndependentLogistic`, `IndependentCauchy`, `IndependentGumbel`,
    `IndependentAsymmetricLaplace`, `IndependentJohnsonSU`;
  - positive values: `IndependentLogNormal`, `IndependentGamma`, `IndependentWeibull`;
  - bounded or censored: `IndependentTruncatedNormal`, `IndependentCensoredNormal`,
    `IndependentBeta`;
  - zeros and positive values: `IndependentHurdleGamma`, `IndependentHurdleLogNormal`;
  - counts: `IndependentPoisson`, `IndependentNegativeBinomial`,
    `IndependentZeroInflatedPoisson`, `IndependentZeroInflatedNegativeBinomial`;
  - labels: `IndependentBernoulli`, `IndependentCategorical`;
  - angles: `IndependentVonMises`; compositions: `Dirichlet`;
  - correlated vectors: `MultivariateNormalTriL`, `MultivariateNormalLowRank`,
    `MixtureMultivariateNormalDiag`;
  - mixtures: `IndependentMixtureNormal`, `IndependentMixtureLaplace`,
    `IndependentMixtureLogistic`, `IndependentMixtureLogNormal`, `IndependentMixtureStudentT`.
- `DistributionHead`, `ParamSpec` and the constraint registry `kleros.constraints`, for
  declaring new heads.
- Standardisation inside the head: `estimate_target_stats_(y, mask=None, robust=False)`,
  constructor statistics, and per-row statistics `head(raw, target_loc=, target_scale=)`
  for exposures, series histories and group statistics.
- `DistributionHead.kl_divergence` in closed form for 15 families, centred so that it stays
  accurate for close distributions and large concentrations.
- `init_bias_`, which sets the starting distribution parameters in original units.
- `kleros.losses.NLLLoss` with masks (NaN targets allowed where masked), per-sample or
  per-element weights, an eager support check, and a one-time warning when targets are far
  from standardised units.
- Serving: `kleros.serving.export_onnx`, `export_pt2` (optionally compiled by
  AOTInductor), `load_pt2`, `ServedProgram` and `find_head`, with named summaries,
  quantiles at exact levels, optional noise inputs and metadata.
- ONNX-safe special functions in the exported graphs: `lgamma`, `ndtr`, `ndtri`,
  `log_ndtr_safe`, `ndtri_log`, `gammainc`, `betainc`, von Mises cdf.
- Quantile gradients by implicit differentiation for the heads whose quantiles bisect.
- An evaluation of every head on numerical stability, convergence and serving cost
  (`benchmarks/evaluate_heads.py`, user guide page "Evaluation of the heads").
- Bayesian modules: `BayesianModule`, `BayesianLinear`, `BayesianConv1d`, `BayesianConv2d`
  and `BayesianEmbedding` (mean-field Gaussian posterior,
  local reparameterisation trick, centred closed-form KL), `kleros.losses.ELBOLoss`, and
  `kleros.infer` with `mc_sample`, `mc_predict` and `kl_divergence`. Exports use the
  posterior mean.
- An Agent Skill for coding agents (`skills/kleros`), tested against the library.

### Changed

- **Breaking**: `DistributionHead.fit_target_stats_` is now `estimate_target_stats_`.
  Replace `head.fit_target_stats_(y)` with `head.estimate_target_stats_(y)`; no alias is
  kept.

### Fixed

Numerical fixes made before the first release, for users of development versions:

- Samples always lie in the support in float32 (beta draws rounded to 0 or 1; gamma,
  Weibull, log-normal and Dirichlet draws to 0 or infinity).
- The truncated normal keeps its quantiles, cdf and moments exact when the interval keeps a
  vanishing share of the parent normal.
- Finite log densities for subnormal gamma targets, Johnson SU targets near the float32
  maximum and tiny Weibull targets; finite Dirichlet gradients for tiny shares; correct
  float32 gradients of the truncated and censored heads.
- `log_ndtr` keeps its relative accuracy in the upper tail.
- The exported `gammainc` stays accurate for large shapes.
