# Techniques implemented in torch-kleros

The methods from papers and books that the library implements: what each one solves, where
it comes from, where it lives in the code, and the design record that measured it. A row is
here because code implements the method, not because a text cites the paper; work that a
design only compared against is listed at the end.

`SPEC.md` holds the rules every layer follows and `docs/design/` the measurements behind
each choice. This file is the index from a published method to both.

**Keeping it current.** A change that implements a method from a paper or a book adds its
row in the same commit, with the reference in the docstring of the public name
(`AGENTS.md`, "Documentation"). A row names a public path, or a function of `kleros._math` for
numerical methods. A method that is removed loses its row.

## Distributions of the target

| Technique | Problem it solves | Source | In kleros | Design |
|---|---|---|---|---|
| Mixture density network | A conditional distribution with several modes, which no single location and scale describes | Bishop (1994) | `kleros.layers.IndependentMixtureNormal` and the other `IndependentMixture*` heads, `MixtureMultivariateNormalDiag` | 0001 |
| Mean–precision beta regression | A target in (0, 1) whose mean and spread are predicted separately | Ferrari and Cribari-Neto (2004) | `kleros.layers.IndependentBeta` (`proportion`, `concentration`) | 0001, Q1 |
| Zero-one-inflated beta regression | Proportions on closed `[0, 1]` with point masses at 0 and 1 | Ospina and Ferrari (2010) | `kleros.layers.IndependentZeroOneInflatedBeta` | — |
| Two-piece skew-Student's t distribution | Heavy tails combined with learned asymmetry | Fernández and Steel (1998) | `kleros.layers.IndependentSkewStudentT` | — |
| Student's t with estimated degrees of freedom | Tails whose weight is not known in advance: the degrees of freedom are fitted by maximum likelihood with the location and scale | Lange, Little and Taylor (1989) | `kleros.layers.IndependentStudentTLearnedDf` | 0013 |
| α-stable distribution in the S0 parameterisation | Power tails, possibly skewed, as heavy as the data demand, the variance or the mean need not exist: the limits of sums of independent shocks, with a learned tail index and skewness, in a parameterisation where `loc` and `scale` stay a location and a scale through `α = 1` | Nolan (2020) | `kleros.layers.IndependentStable` | 0028 |
| McCulloch's quantile estimator | A start for the tail index and skewness from ratios of five sample quantiles, which the location and scale do not change | McCulloch (1986) | `kleros.layers.IndependentStable.estimate_alpha_beta_` | 0028 |
| Dagum distribution | Incomes and sizes whose two tails differ: the log-logistic cdf to a power, a power upper tail and a separate lower one | Dagum (1977); Kleiber (2008) | `kleros.layers.IndependentDagum` | 0031 |
| Kumaraswamy distribution | Targets in (0, 1) with the shapes of the beta distribution, but a closed-form cdf and quantile function, so that quantiles and samples need no root finding | Kumaraswamy (1980); Jones (2009) | `kleros.layers.IndependentKumaraswamy` | 0031 |
| Series evaluation of the Tweedie density | Totals with exact zeros and a continuous positive part (claims, rainfall), a compound Poisson–gamma distribution whose density is an infinite series: the log-sum of the terms around their largest, written with centred Poisson and gamma terms, with a stride where they spread | Dunn and Smyth (2005) | `kleros.layers.IndependentTweedie` | 0031 |
| Any-order autoregressive training (masked discrete diffusion) | Several class labels that go together, and the missing ones predicted from any observed ones: one conditioner trained on the chain of the labels in a random order per row, so that every subset is observed at some step; the exact likelihood is the chain in a fixed order | Uria, Murray and Larochelle (2014); Hoogeboom et al. (2022); Ou et al. (2025) | `kleros.layers.AnyOrderCategorical` | 0037 |
| Discretized logistic mixture | Whole numbers in a fixed range with a distance between them (scores, ratings, pixel intensities): each value takes the logistic mass of its unit cell, the end values the tails, several components give several modes | Salimans et al. (2017) | `kleros.layers.IndependentMixtureDiscretizedLogistic` | 0036 |
| Asymmetric discrete Laplace distribution | Signed integer targets as the difference of two geometric variables | Kozubowski and Inusah (2006) | `kleros.layers.IndependentDiscreteLaplace` | — |
| Right-censored likelihood | Times known only to exceed the value reached when observation stopped: their survival probability replaces the density | Kalbfleisch and Prentice (2002) | `kleros.layers.IndependentRightCensoredWeibull`, `IndependentRightCensoredLogNormal` (`uncensored`) | — |
| Wishart and inverse-Wishart distributions | A random symmetric positive-definite matrix, such as a covariance, predicted whole | Wishart (1928) | `kleros.layers.Wishart`, `kleros.layers.InverseWishart` | — |
| Cumulative-link (proportional odds) model | Ordered categories: one latent location per row and increasing cutpoints shared by all rows | McCullagh (1980) | `kleros.layers.IndependentOrdinalLogistic` | 0003 |
| Low-rank Gaussian copula | Dependence between many targets whose marginals are not normal, with a covariance of `O(E · rank)` parameters | Salinas et al. (2019) | `kleros.layers.GaussianCopulaLowRank` | 0004 |
| Low-rank Student's t copula | Dependence between targets with non-normal marginals whose extremes occur together (tail dependence) | Demarta and McNeil (2005) | `kleros.layers.StudentTCopulaLowRank` | — |
| Power spherical distribution | Directions on the unit sphere with a reparameterised sample and no Bessel function | De Cao and Aziz (2020) | `kleros.layers.PowerSpherical` | 0005 |
| Rejection sampler of the von Mises–Fisher distribution | Draws on the sphere in any dimension from a one-dimensional proposal | Wood (1994) | `kleros.layers.VonMisesFisher.transform_noise`, `sample` | 0005 |
| Algorithm 518 for the von Mises cdf | The cdf of an angle, from a series for small concentrations and a normal approximation for large ones | Hill (1977) | `kleros.layers.IndependentVonMises.cdf` and its quantiles (`_math.vonmises_quantile`) | 0001, 0023 |
| Spline quantile function, with fixed levels and exponential tails | A conditional distribution outside every family: the quantile function itself is predicted, piecewise linear, with closed-form quantiles that cannot cross | Gasthaus et al. (2019); the incremental form of Park et al. (2022) | `kleros.layers.IndependentSplineQuantile` | 0010 |
| Monotone rational-quadratic spline, the transform of neural spline flows, from a uniform base | A quantile function outside every family with a continuous density, so that it trains by maximum likelihood, and closed forms for its density, moments, entropy, tail risk and CRPS | Gregory and Delbourgo (1982); Durkan et al. (2019) | `kleros.layers.IndependentRationalQuadraticSpline` | 0035 |
| Histogram loss: regression trained as classification over fixed bins | A conditional distribution of any shape in a known range, trained with bounded gradients: the cross-entropy of a target spread over neighbouring bins (two-hot, or the mass of a normal, "HL-Gauss") instead of the squared error or the likelihood, stable when targets are noisy or move during training | Imani and White (2018); Farebrother et al. (2024) | `kleros.layers.IndependentHistogram` (`target_smoothing`) | 0017 |
| Histogram with quantile edges and unbounded tails (a bar distribution) | Uniform bins over the range of heavy-tailed targets spend most bins on values almost never seen, and a bounded support gives a test target beyond it no density: edges at quantiles of the training targets put the bins where the targets are, and the outer two bins open into generalised Pareto tails whose shape is fitted once, so the loss stays a cross-entropy | Hollmann et al. (2025), the outer bins as tails; Pickands (1975), the generalised Pareto tail | `kleros.layers.IndependentHistogram` (`spacing`, `tails`) | 0032 |
| Continuous ranked probability score as a training loss | A proper score of the whole cdf, in closed form, whose gradient in the target is bounded: it trains a distribution whose density maximum likelihood cannot fit, and keeps a fit of any family from widening when a few targets are far out | Gneiting and Raftery (2007) | `kleros.losses.CRPSLoss`, `kleros.layers.DistributionHead.crps` | 0010, 0011 |
| Closed-form CRPS of location and scale families | The score of the normal, Laplace, logistic, Student's t, Gumbel and two-piece exponential distributions without sampling; continued to the Student's t below one degree of freedom, where the mean does not exist | Gneiting and Raftery (2007), normal; Jordan et al. (2019), the others | `crps` of `kleros.layers.IndependentNormal`, `IndependentLaplace`, `IndependentLogistic`, `IndependentStudentT`, `IndependentStudentTLearnedDf`, `IndependentCauchy`, `IndependentGumbel`, `IndependentAsymmetricLaplace`, `IndependentCensoredNormal` | 0011, D1, D4; 0026, Q6 |
| Closed-form CRPS of the log-normal distribution | The score of a positive target with a multiplicative spread; in a centred form that keeps its digits when the spread is small | Baran and Lerch (2015) | `kleros.layers.IndependentLogNormal.crps` | 0011, D3 |
| Closed-form CRPS of the gamma distribution | The score of a positive target from one incomplete gamma function; in a centred form for large concentrations | Scheuerer and Möller (2015) | `kleros.layers.IndependentGamma.crps` | 0011, D3 |
| Closed-form CRPS of a mixture of normals | The score of a distribution with several modes as a double sum over its components | Grimit et al. (2006) | `kleros.layers.IndependentMixtureNormal.crps` | 0011 |
| Closed-form CRPS of a binary outcome | The score of a probability forecast of a binary event without sampling: the CRPS of a Bernoulli distribution is the Brier score | Brier (1950); Gneiting and Raftery (2007) | `kleros.layers.IndependentBernoulli.crps` | — |
| Ranked probability score of ordered categories | A proper score of an ordinal forecast that credits probability placed near the observed class: the squared differences of the cumulative probabilities, the CRPS of a distribution on the labels | Epstein (1969) | `kleros.layers.IndependentOrdinalLogistic.crps`, trained by `kleros.losses.CRPSLoss` | 0026 |
| Ranked probability score of counts | The CRPS of a distribution on the integers, a sum over the support, for count targets without sampling | Czado, Gneiting and Held (2009) | `crps` of `kleros.layers.IndependentPoisson`, `IndependentNegativeBinomial`, `IndependentBinomial`, `IndependentBetaBinomial`, `IndependentDiscreteLaplace` | 0026 |
| Closed-form CRPS of the truncated normal, Weibull, beta and two-piece Student's t distributions | Their scores without sampling, rewritten in centred forms because the published ones subtract terms of the size of the mean (the truncated normal's divides by the mass of the interval) | Jordan, Krüger and Lerch (2019) | `crps` of `kleros.layers.IndependentTruncatedNormal`, `IndependentWeibull`, `IndependentBeta`, `IndependentZeroOneInflatedBeta`, `IndependentSkewStudentT` | 0026 |
| Closed-form CRPS of mixtures by pairs of components | The score of a mixture as a sum over pairs of components of non-negative terms, so that coinciding or distant components do not cancel | Grimit et al. (2006) | `crps` of `kleros.layers.IndependentMixtureLaplace`, `IndependentMixtureLogNormal` | 0026 |
| CRPS for circular variables | A proper score of a distribution of angles, with the arc distance in place of the absolute difference, whose gradient in the target is bounded | Grimit et al. (2006) | `kleros.layers.IndependentVonMises.crps`, `_math.vonmises_crps` | 0026 |
| Probit, complementary log-log and cauchit links | A probability of a binary event whose tails differ from the logistic: lighter (probit), asymmetric (complementary log-log) or heavy (cauchit) | McCullagh and Nelder (1989); Koenker and Yoon (2009), cauchit | `kleros.layers.IndependentBernoulli` (`link`) | — |
| Mean scaling of positive targets | One scale statistic for positive and count targets that is defined with zeros and constant data | Salinas et al. (2020) | scale-only standardisation, `estimate_target_stats_` (`SPEC.md` §7) | 0001, Q2 |

## Uncertainty about the weights

| Technique | Problem it solves | Source | In kleros | Design |
|---|---|---|---|---|
| Local reparameterisation trick | Lower-variance gradients for a Gaussian posterior over weights: sample the pre-activation, not the weight | Kingma, Salimans and Welling (2015) | `kleros.layers.BayesianLinear`, `BayesianConv1d`, `BayesianConv2d` (`SPEC.md` §12) | — |
| Variational Bayesian last layers | Epistemic uncertainty from one deterministic pass: a Gaussian posterior over the last layer only, integrated in closed form | Harrison, Willes and Snoek (2024) | `kleros.layers.VariationalRegressionNormal`, `VariationalRegressionStudentT`, `VariationalDiscriminativeClassificationCategorical`, `VariationalGenerativeClassificationCategorical` | 0002 |
| Mean-field approximation of the Gaussian-softmax integral | Class probabilities under Gaussian logits without sampling | Lu, Ie and Sha (2020); for two classes the probit approximation of MacKay (1992) | `probs` and `log_prob` of the discriminative and sparse GP classification heads | 0002, 0006 |
| Feature density by Gaussian discriminant analysis | Telling unfamiliar inputs from ambiguous ones: a class-conditional Gaussian density of the features, fitted after training | Mukhoti et al. (2023) | `feature_log_density` of `VariationalGenerativeClassificationCategorical` and `SparseGPClassificationCategorical` | 0002, 0006 |
| Sparse variational Gaussian process, whitened | A Gaussian process over the features at a cost set by the number of inducing points, trained on minibatches | Hensman, Fusi and Lawrence (2013); Hensman, Matthews and Ghahramani (2015) | `kleros.layers.SparseGPRegressionNormal`, `SparseGPClassificationCategorical` | 0006 |
| Closed-form posterior of the Gaussian last layers | The optimum of the variational bound for fixed features in one pass, where gradient descent converges slowly: the posterior of Bayesian linear regression, and the optimal `q(u)` of the sparse GP; one natural-gradient step of size 1 | Rasmussen and Williams (2006), §2.1.1; Hensman, Fusi and Lawrence (2013); Salimbeni, Eleftheriadis and Hensman (2018) | `VariationalRegressionNormal.fit_posterior_`, `SparseGPRegressionNormal.fit_posterior_` | 0016 |
| Variational EM for the noise of a Bayesian linear layer | The noise level and the weights at their joint optimum for fixed features, where the Gamma posterior of the noise precision has a closed-form update | Bishop (2006), §10.1 | `VariationalRegressionStudentT.fit_posterior_` with `fit_noise=True` | 0020 |
| Majorize-minimize with Böhning's bound | The optimum of a multinomial logistic bound with a fixed-curvature quadratic per step, factored once; the bound never rises | Böhning (1992); Krishnapuram et al. (2005); Hunter and Lange (2004) | `VariationalDiscriminativeClassificationCategorical.fit_posterior_`, `SparseGPClassificationCategorical.fit_posterior_` | 0020 |
| SQUAREM extrapolation | Fewer steps of a monotone fixed-point iteration (EM or MM), kept only when it lowers the objective | Varadhan and Roland (2008) | the same two `fit_posterior_` | 0020 |
| Deep kernel learning with a bi-Lipschitz feature extractor (DUE) | Uncertainty that grows with the distance from the training data, from one pass | van Amersfoort et al. (2021) | the sparse GP heads on a backbone of spectral layers; `ood_score` | 0006 |
| BatchEnsemble | An ensemble that shares one weight matrix and keeps a rank-one scaling per member | Wen, Tran and Ba (2020) | the layers of `kleros.layers.TabMBackbone` (`sharing="batch"`) | 0008 |
| TabM | An ensemble of MLPs for tabular data trained in one forward pass, whose members disagree where the data was sparse | Gorishniy, Kotelnikov and Babenko (2025) | `kleros.layers.TabMBackbone`, `LinearEnsemble`, `select_members_` | 0008 |
| Deep ensembles | A prediction from members trained separately, each on its own loss: the average of their distributions, whose spread adds what the members disagree on to the noise they predict | Lakshminarayanan, Pritzel and Blundell (2017) | `kleros.layers.EnsembleAverageDistribution`: `log_prob`, quantiles, `noise_stddev`, `epistemic_stddev` | 0018 |

## Layers of the backbone

| Technique | Problem it solves | Source | In kleros | Design |
|---|---|---|---|---|
| Spectral normalisation by power iteration | A bound on how far a layer stretches distances, at the cost of one matrix–vector product per step | Miyato et al. (2018) | `kleros.layers.SpectralLinear`, `SpectralConv1d`, `SpectralConv2d` | 0006 |
| Soft Lipschitz bound, operator norm of a convolution, bounded batch normalisation | The same bound applied only when exceeded, on the convolution as an operator on its whole input, and on the scale of batch normalisation | Gouk et al. (2021); van Amersfoort et al. (2021) | `max(1, σ / coeff)` in every spectral layer, `SpectralBatchNorm1d`, `SpectralBatchNorm2d` | 0006 |
| Almost-orthogonal Lipschitz layers | A bound on how far a layer stretches distances that is a theorem, not an estimate: each input column of the weight `P` is scaled by `(Σ_j \|PᵀP\|_ij)^(−1/2)`, which bounds the norm by 1 for every `P` and is tight when the columns are orthogonal, since it then makes them orthonormal; for a convolution, the same scale from the kernel of `AᵀA` bounds it on inputs of every size. A layer with fewer outputs than inputs can start with each input on one direction of an orthogonal matrix (`weight_init="repeated"`, from the authors' code), so that the bound is tight from the first step | Prach and Lampert (2022) | `kleros.layers.AOLLinear`, `AOLConv1d`, `AOLConv2d` | 0030 |
| Periodic embeddings of numerical features | An MLP that fits targets varying quickly with one feature: learned frequencies, then a linear layer per feature | Gorishniy, Rubachev and Babenko (2022); Fourier features, Tancik et al. (2020); the shared "lite" layer of Gorishniy et al. (2024) | `kleros.layers.PeriodicEmbeddings` | 0007 |
| Piecewise-linear encoding and embeddings | The same, from bins at the quantiles of each feature and a learned vector per bin | Gorishniy, Rubachev and Babenko (2022); version "B" of Gorishniy, Kotelnikov and Babenko (2025) | `kleros.layers.PiecewiseLinearEncoding`, `PiecewiseLinearEmbeddings`, `estimate_bins_` | 0007 |
| Linear embeddings of numerical features | One vector per feature for attention backbones and as the base of the others | Gorishniy, Rubachev and Babenko (2022) | `kleros.layers.LinearEmbeddings`, `LinearReLUEmbeddings` | 0007 |
| Random Fourier features | A kernel machine, or a Gaussian process under a Bayesian linear layer, at a cost linear in the number of rows: a fixed random map whose inner products estimate the kernel | Rahimi and Recht (2007); the cosine and sine form and its variance, Sutherland and Schneider (2015) | `kleros.layers.RandomFourierFeatures`, `estimate_lengthscale_` | 0012 |
| Orthogonal random features | A lower variance of the kernel estimate of random Fourier features at no cost at inference: the frequencies of each block have orthogonal directions and independent lengths | Yu et al. (2016) | `RandomFourierFeatures.reset_parameters` | 0014, D4 |
| Matérn kernels with `ν = 3/2` and `5/2` | Functions that are only once or twice differentiable, such as targets with kinks, under a Gaussian process; a better conditioned `K_ZZ`; their spectral densities, Student's t distributions, for random features | Rasmussen and Williams (2006), §4.2.1 | `kernel=` of `SparseGPRegressionNormal`, `SparseGPClassificationCategorical`, `RandomFourierFeatures` | 0014 |
| Matryoshka representation learning | A vector of features or a latent code that can be cut to fewer numbers after training: a layer of its own reads each nested prefix, and the loss trains every prefix at once, so the first coordinates carry the most | Kusupati et al. (2022), the variant with separate weights per size | `kleros.layers.MatryoshkaLinear`, `select_size_` | 0019 |

## Numerical methods

The special functions that ONNX lacks, with one implementation for eager code and exported
graphs (`SPEC.md` §8). Bounds are measured in `tests/test_math.py`.

| Technique | Problem it solves | Source | In kleros | Design |
|---|---|---|---|---|
| Wilson–Hilferty approximation | The start of the gamma quantile | Wilson and Hilferty (1931) | `_math.wilson_hilferty`; `IndependentGamma` quantiles | 0001, D7; 0009, D2 |
| Zhang–Stephens estimator of the generalised Pareto distribution | The shape and scale of a tail from a few dozen exceedances, in torch, without iterations or a starting point: the profile likelihood averaged over a fixed grid of `θ = −ξ/σ`, weighted by itself; an error in `ξ` below that of maximum likelihood | Zhang and Stephens (2009) | `IndependentHistogram.estimate_target_stats_` with `tails="gpd"` | 0032, D5 |
| Upward recurrence of the Stirling remainder | `lgamma` minus Stirling's formula below 10 in float32, where the terms of the Lanczos sum cancel: `r(a) = r(a + 1) + (a + ½) log1p(1/a) − 1`, the last term a series of positive terms `Σ t^{2n}/(2n + 1)` in `t = 1/(2a + 1)`, five times, then the asymptotic series | Olver et al. (2010), §5.11 | `_math.stirling_rem`; the `log_prob` of the gamma, beta, Dirichlet, count and power spherical heads | 0024, Q4 |
| Signed-root bounds of count distributions | Integer quantiles in a fixed, small graph: with `G(x) = sgn(x − mean)√(2D(x))` the signed root of twice the divergence, `F(k − 1) ≤ Φ(G(k)) ≤ F(k)`, so the root of `G(x) = Φ⁻¹(q)` is within one count of the quantile and two bisection steps pick it; for the negative binomial, the root of `G(m) = G_Γ(x_q)` from the quantile `x_q` of the gamma mixing distribution | Harremoës (2016), Corollary 3 (Poisson) and Theorem 7.1 (negative binomial); Zubkov and Serov (2013) (binomial) | `_math.poisson_signed_root`, `_math.binomial_signed_root`, `_math.negative_binomial_signed_root`, `_math.count_quantile_pick`; `IndependentPoisson`, `IndependentZeroInflatedPoisson`, `IndependentBinomial`, `IndependentNegativeBinomial`, `IndependentZeroInflatedNegativeBinomial` | 0024, D1 to D3 |
| Large-`x` expansion of the upper incomplete gamma function | A start for the gamma quantile far in the right tail, where Wilson–Hilferty misses the root by units of `x` and Newton on the cdf climbs one unit per step or overshoots: above the median of a shape below 1, and beyond about `1 − 1e-6` for any shape. The root of `x^{k−1}e^{−x}(1 + (k − 1)/x + (k − 1)(k − 2)/x²)/Γ(k) = 1 − q`, by fixed-point steps; the negative binomial quantiles start from these gamma quantiles | Olver et al. (2010), §8.11(i) | `gamma_quantile_start` in `layers/heads/gamma.py`; `IndependentGamma`, `IndependentHurdleGamma`, `IndependentNegativeBinomial`, `IndependentZeroInflatedNegativeBinomial`; the beta start where `a ≥ 1 > b` | 0024, Q3, D3; 0038 |
| Temme's uniform asymptotic expansion of the incomplete gamma function | `P(a, x)` and `Q(a, x)` for large shapes, uniformly in `x`, with relative accuracy in both tails: a normal tail plus a correction series in `η`, where the series of the shape grows too long | Temme (1979); Olver et al. (2010), §8.12 | `_math._TemmeAt`, used by `_math.gammainc` and `_math.log_gammainc_pair` from `a = 300`; gamma and Poisson heads | 0021 |
| Chebyshev series of the Student's t cdf | A cdf evaluated at every step of a bisection, cheaper than the incomplete beta function: the smooth factor of the cdf in a bounded variable, fitted once per `df` | Press et al. (2007), §5.8 (Chebyshev approximation) and §5.4 (Clenshaw's recurrence) | `_math.student_t_cdf_chebyshev`, `_math.student_t_cdf_cheb`, `_math.student_t_log_tail_cheb`; `IndependentMixtureStudentT` quantiles, the Student's t tail of `IndependentSkewStudentT`, `StudentTCopulaLowRank` and the `IndependentStudentT` scores | 0021, 0023 |
| Asymptotic series of the Mills ratio | The quantile of a normal truncated far into its tail, solved for its offset from the bound so that it keeps its digits | Abramowitz and Stegun (1964), 7.1.23 | `IndependentTruncatedNormal` quantiles more than 20 standard deviations from `loc` | 0021 |
| Continued fraction of the incomplete beta function (TOMS 708, `bfrac`) | The incomplete beta function for shapes of at least 1, from the side of the mean where `x` lies, so that a tail keeps its relative accuracy where `1 − I` would round to 0 | DiDonato and Morris (1992), ACM TOMS 708 | `_math.betainc` for `min(a, b) ≥ 1` up to the switch to Paulson's approximation; its convergents as a pairwise product of 2×2 matrices | 0039 |
| Asymptotic expansion of the incomplete beta function for a large and a small shape (TOMS 708, `bgrat`) | `I_x(a, b)` for `b < 1 ≤ a` beyond `x = ½` with its relative accuracy, where the series gives `1 − I`: an expansion in the limit where `(a + (b − 1)/2)(−log x)` follows `Gamma(b)`, in terms of `Q(b, z)` | DiDonato and Morris (1992), ACM TOMS 708 | `_math.betainc` (`_bgrat_log`, `_log_gammaincc_below_one`) | 0040 |
| Paulson's approximation | The incomplete beta function for large shapes | Paulson (1942) | `_math.betainc` when `ab / (a + b)` exceeds 1000 in float32, 3e4 in float64 | 0001, Q7; 0039 |
| Hill's normal transform of the Student's t (Algorithm 395) | The tail of a Student's t with a large `df` with relative accuracy, where the incomplete beta series cancels | Hill (1970) | `standard_log_tail` in `layers/heads/student_t.py`, for `df >= 10` and `t² < df` | — |
| Asymptotic series of the gamma ratio | The normalising constant of a Student's t and its gradient in `df` for large `df`, where the difference of two log-gamma values cancels in float32 | Olver et al. (2010), §5.11 | `log_norm` in `layers/heads/student_t_learned_df.py`, from `df = 20` | 0013, D5 |
| Bartlett decomposition | Wishart draws from independent chi-square and normal variables, reparameterised through the Cholesky factor of the scale | Smith and Hocking (1972) | `base_noise` and `transform_noise` of `Wishart` and `InverseWishart` | — |
| Start of the inverse incomplete beta function | A first guess of a beta quantile that a few Halley steps refine. Where `a ≥ 1 > b`, also the limit in which `(a + (b − 1)/2)(−log y)` follows `Gamma(b)`, its quantile from the gamma start; for `a, b ≥ 1`, the root of `y^a / (a B(a, b)) = q`, a lower bound of the quantile at deep levels | Press et al. (2007), §6.4 (`invbetai`); Abramowitz and Stegun (1964), 26.5.22; the limit and the bound are derived in design 0038 | `beta_quantile_start` in `layers/heads/beta.py`; `IndependentBeta`, `Dirichlet`, `IndependentZeroOneInflatedBeta`, `PowerSpherical` quantiles | 0009, D2; 0038 |
| Complementary error function for single precision | A normal cdf accurate in the lower tail in float32 | Press et al. (2007), §6.2 (`erfcc`) | `_math.ndtr`, `_math.log_ndtr_safe` in float32 | 0001, D7 |
| Uniform asymptotic expansion of Bessel functions | `log I_ν(κ)` for large orders and arguments without overflow | Olver (1954) | `_math.log_bessel_iv_scaled`, `_math.bessel_ratio_moments`; `VonMisesFisher` | 0005 |
| Safeguarded Newton and Halley iterations with an implicit gradient | Quantiles of a cdf that has no closed-form inverse, in a fixed number of steps that an exported graph can unroll | measured in the design; the implicit-function gradient is `SPEC.md` §9 | `_math.newton_root`, `_math.halley_root`, `_math.bisect` (with a Newton polish of the mixture quantiles in float64), `_math.implicit_gradient` | 0009; 0021 |
| Nolan's integral representation of stable densities | The density and both tails of the cdf of an α-stable distribution without a closed form, from one integral over an angle with an integrand of one sign; rewritten without `1/(α − 1)`, split where its exponent crosses fixed levels, and replaced near the Cauchy distribution by a second-order expansion of the characteristic function | Nolan (1997) | `log_prob` and `cdf` of `kleros.layers.IndependentStable` (`layers/heads/_stable.py`) | 0028 |
| Chambers–Mallows–Stuck method | Stable draws from one uniform angle and one exponential variable, a smooth function of `α` and `β` so that `rsample` has their gradient; written without the cancellation of S0 near `α = 1` | Chambers, Mallows and Stuck (1976); Weron (1996) | `sample`, `rsample` and `base_noise` of `kleros.layers.IndependentStable` | 0028 |
| Parseval's identity for the ranked probability score | The score of a count distribution with a wide support in a fixed number of operations: `(1/π)∫₀^π |φ(θ) − e^{imθ}|²/(4 sin²(θ/2)) dθ` from the characteristic function `φ`, by a midpoint rule after a change of variable that follows the width of the distribution | derived in the design | `_math.parseval_rps`; `crps` of `IndependentPoisson`, `IndependentBinomial`, `IndependentNegativeBinomial` from a concentration of 10 | 0026 |

## Evaluation of predictions

| Technique | Problem it solves | Source | In kleros | Design |
|---|---|---|---|---|
| Probability integral transform, randomised at atoms | Whether a whole predictive distribution is calibrated: `F(y)` is uniform for the true model, and drawing it in `[P(Y < y), F(y)]` keeps that true for counts, labels and censored or inflated targets | Dawid (1984); Czado, Gneiting and Held (2009) | `kleros.metrics.pit`, `kleros.layers.DistributionHead.cdf_below` | 0025 |
| Interval score | A proper score of a central interval that charges its width and, in proportion to the distance, every target it misses | Gneiting and Raftery (2007) | `kleros.metrics.interval_score`, with `kleros.metrics.coverage` | 0025 |
| Quantile (pinball) score | A proper score of each predicted quantile, whose integral over the levels is half the CRPS | Gneiting and Raftery (2007) | `kleros.metrics.quantile_score` | 0025 |
| Energy score, unbiased estimator | A proper score of the joint distribution of a target vector, estimated from samples with pair sums divided by `m(m − 1)` | Gneiting et al. (2008) | `kleros.metrics.energy_score` | 0025 |
| Variogram score | A proper score of the differences between the elements of a target vector, proposed because the energy score discriminates poorly between correlations | Scheuerer and Hamill (2015) | `kleros.metrics.variogram_score` | 0025 |
| Reliability diagram and expected calibration error | Whether a classifier's probabilities match the frequencies observed, by bins of predicted probability | Guo et al. (2017) | `kleros.metrics.reliability` | 0025 |
| Temperature scaling | Recalibrate an overconfident classifier without retraining it: divide its logits by one scalar `T` fitted to the NLL of held-out rows, which keeps the most probable class | Guo et al. (2017) | `fit_calibration_` (`method="temperature"`) and `temperature=` of `kleros.layers.IndependentBernoulli` and `kleros.layers.IndependentCategorical` | 0029, 0034 |
| Platt scaling | Recalibrate a binary classifier with a scale and an intercept of its logits, which also moves the base rate of rare events, as a logistic regression on held-out rows | Platt (1999) | `fit_calibration_(method="platt")` of `kleros.layers.IndependentBernoulli` | 0034 |
| Vector scaling | Recalibrate a multiclass classifier with a scale and a bias per class of its logits, fitted on held-out rows | Guo et al. (2017) | `fit_calibration_(method="vector")` of `kleros.layers.IndependentCategorical` | 0034 |
| σ-scaling | Recalibrate an overconfident regression head without retraining it: multiply its predicted scales by one factor per target, fitted to the NLL of held-out rows | Laves et al. (2020) | `kleros.layers.DistributionHead.fit_calibration_` (`method="sigma"`) of every head with a location and a scale role | 0034 |
| Consistency resampling | The binned calibration error a perfectly calibrated classifier would show on the same predictions, from labels drawn from the predicted probabilities | Bröcker and Smith (2007) | `ece_reference` of `kleros.metrics.reliability` | 0025 |
| Conditional value at risk by the formula of Rockafellar and Uryasev | The mean of a tail beyond a quantile (expected shortfall), for counts and labels as for densities: `Q(α) + E[(Y − Q(α))⁺]/(1 − α)` from the closed-form expected excess, with the constants of a location-scale family computed once in Python. The formula is a minimum over the threshold, so its derivative in the quantile vanishes: the tail means of a learned `df` take their gradient at a fixed quantile | Rockafellar and Uryasev (2002) | `kleros.layers.DistributionHead.upper_cvar`, `lower_cvar`, `expected_excess`; `upper_cvar=` and `lower_cvar=` of `kleros.serving.export_onnx`; the gradient in `df` of `IndependentStudentTLearnedDf.upper_cvar` | 0027, 0045 |

## Implemented, no source recorded

The code implements these, but neither a docstring nor a design cites where they come
from. Add the reference when the file is next changed, then move the row up.

| Technique | In kleros |
|---|---|
| Mean-field Gaussian posterior over weights with a `softplus` scale, trained with the ELBO | `kleros.layers.BayesianLinear`, `BayesianConv*`, `BayesianEmbedding`, `kleros.losses.ELBOLoss` |
| Hurdle and zero-inflated models, and the CRPS of a distribution with a point mass at zero (design 0026) | `IndependentHurdleGamma`, `IndependentHurdleLogNormal`, `IndependentZeroInflatedPoisson`, `IndependentZeroInflatedNegativeBinomial` |
| Johnson's S_U distribution | `IndependentJohnsonSU` |
| Expected excess of the negative binomial and binomial distributions as a beta excess, through the gamma-Poisson and beta-binomial duals (design 0045) | `expected_excess` of `IndependentNegativeBinomial`, `IndependentBinomial`, `IndependentZeroInflatedNegativeBinomial` |
| Joint entropy of a copula model as the marginal entropies plus the entropy of the copula (design 0045) | `entropy` of `GaussianCopulaLowRank`, `StudentTCopulaLowRank` |
| Censored and truncated normal regression | `IndependentCensoredNormal`, `IndependentTruncatedNormal` |
| Implicit reparameterisation of gamma, beta and Dirichlet samples | `rsample` of `IndependentGamma`, `IndependentBeta`, `Dirichlet` (design 0001, Q4) |
| Lanczos approximation of `lgamma` (g = 7, n = 9) | `_math.lgamma` |
| Rational approximations of `erfc` from Cephes | `_math.ndtr` in float64 |
| Acklam's approximation of the normal quantile | `_math.ndtri`, `_math.ndtri_log` |

## Compared against, not implemented

Cited by a design or the user guide for a comparison or a limit; no code implements them.

- Spectral-normalised neural Gaussian process (Liu et al., 2020): the alternative to DUE
  considered in design 0006. Its random features are `kleros.layers.RandomFourierFeatures`
  (design 0012); its Laplace approximation of the last layer is not implemented, a
  variational last layer takes its place.
- Sparse spectrum Gaussian process (Lázaro-Gredilla et al., 2010), which learns the
  frequencies, and its variational form with a posterior over them (Gal and Turner, 2015):
  not adopted, the frequencies stay fixed (design 0012, D4).
- Double descent of least squares on random features (Belkin et al., 2019) and variance
  starvation of their posterior (Wang et al., 2018): the two limits measured in design
  0012.
- Non-conjugate variational message passing (Knowles and Minka, 2011): the bound of the
  reference implementation of variational last layers; kleros uses a Jensen bound (design
  0002).
- Regression quantiles (Koenker and Bassett, 1978) and Bayesian quantile regression (Yu
  and Moyeed, 2001): a fixed-level asymmetric Laplace head, not adopted (design 0001, Q5).
- Generalised Pareto (Pickands, 1975) and blended generalised extreme value
  (Castro-Camilo, Huser and Rue, 2022) heads: prototypes kept, deferred (design 0003). The
  tails of the histogram head are generalised Pareto (design 0032).
- "In-between" uncertainty (Foong et al., 2019): why a mean-field posterior understates
  the uncertainty between clusters of data (user guide, Bayesian layers).

## References

- Abramowitz, M. and Stegun, I. A. (1964). *Handbook of Mathematical Functions*. National
  Bureau of Standards.
- Baran, S. and Lerch, S. (2015). Log-normal distribution based ensemble model output
  statistics models for probabilistic wind-speed forecasting. *Quarterly Journal of the
  Royal Meteorological Society* 141(691), 2289–2299. doi:10.1002/qj.2521
- Belkin, M., Hsu, D., Ma, S. and Mandal, S. (2019). Reconciling modern machine-learning
  practice and the classical bias–variance trade-off. *Proceedings of the National Academy
  of Sciences* 116(32), 15849–15854. doi:10.1073/pnas.1903070116
- Bishop, C. M. (1994). Mixture density networks. Technical report NCRG/94/004, Aston
  University.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
- Böhning, D. (1992). Multinomial logistic regression algorithm. *Annals of the Institute of
  Statistical Mathematics* 44(1), 197–200. doi:10.1007/BF00048682
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability.
  *Monthly Weather Review* 78(1), 1–3.
- Bröcker, J. and Smith, L. A. (2007). Increasing the reliability of reliability diagrams.
  *Weather and Forecasting* 22(3), 651–661. doi:10.1175/WAF993.1
- Castro-Camilo, D., Huser, R. and Rue, H. (2022). Practical strategies for generalized
  extreme value-based regression models for extremes. *Environmetrics* 33(6).
- Chambers, J. M., Mallows, C. L. and Stuck, B. W. (1976). A method for simulating stable
  random variables. *Journal of the American Statistical Association* 71(354), 340–344.
  doi:10.1080/01621459.1976.10480344
- Czado, C., Gneiting, T. and Held, L. (2009). Predictive model assessment for count data.
  *Biometrics* 65(4), 1254–1261. doi:10.1111/j.1541-0420.2009.01191.x
- Dawid, A. P. (1984). Present position and potential developments: some personal views.
  Statistical theory: the prequential approach. *Journal of the Royal Statistical Society
  A* 147(2), 278–292. doi:10.2307/2981683
- Epstein, E. S. (1969). A scoring system for probability forecasts of ranked categories.
  *Journal of Applied Meteorology* 8(6), 985–987.
- Dagum, C. (1977). A new model of personal income distribution: specification and
  estimation. *Economie Appliquée* 30(3), 413–437.
- De Cao, N. and Aziz, W. (2020). The power spherical distribution. arXiv:2006.04437
- Demarta, S. and McNeil, A. J. (2005). The t copula and related copulas. *International
  Statistical Review* 73(1), 111–129. doi:10.1111/j.1751-5823.2005.tb00254.x
- Dunn, P. K. and Smyth, G. K. (2005). Series evaluation of Tweedie exponential dispersion
  model densities. *Statistics and Computing* 15(4), 267–280.
  doi:10.1007/s11222-005-4070-y
- Farebrother, J. et al. (2024). Stop regressing: training value functions via
  classification for scalable deep RL. *ICML*. arXiv:2403.03950
- Fernández, C. and Steel, M. F. J. (1998). On Bayesian modeling of fat tails and
  skewness. *Journal of the American Statistical Association* 93(441), 359–371.
  doi:10.1080/01621459.1998.10474117
- Ferrari, S. and Cribari-Neto, F. (2004). Beta regression for modelling rates and
  proportions. *Journal of Applied Statistics* 31(7), 799–815.
  doi:10.1080/0266476042000214501
- Foong, A. Y. K., Li, Y., Hernández-Lobato, J. M. and Turner, R. E. (2019). "In-between"
  uncertainty in Bayesian neural networks. arXiv:1906.11537
- Gal, Y. and Turner, R. (2015). Improving the Gaussian process sparse spectrum
  approximation by representing uncertainty in frequency inputs. *ICML*. arXiv:1503.02424
- Gasthaus, J., Benidis, K., Wang, Y., Rangapuram, S. S., Salinas, D., Flunkert, V. and
  Januschowski, T. (2019). Probabilistic forecasting with spline quantile function RNNs.
  *AISTATS*, PMLR 89, 1901–1910.
- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and
  estimation. *Journal of the American Statistical Association* 102(477), 359–378.
  doi:10.1198/016214506000001437
- Gneiting, T., Stanberry, L. I., Grimit, E. P., Held, L. and Johnson, N. A. (2008).
  Assessing probabilistic forecasts of multivariate quantities, with an application to
  ensemble predictions of surface winds. *TEST* 17(2), 211–235.
  doi:10.1007/s11749-008-0114-x
- Gorishniy, Y., Kotelnikov, A. and Babenko, A. (2025). TabM: Advancing tabular deep
  learning with parameter-efficient ensembling. *ICLR*. arXiv:2410.24210
- Gorishniy, Y., Rubachev, I. and Babenko, A. (2022). On embeddings for numerical features
  in tabular deep learning. *NeurIPS*. arXiv:2203.05556
- Gorishniy, Y., Rubachev, I., Kartashev, N., Shlenskii, D., Kotelnikov, A. and Babenko, A.
  (2024). TabR: Tabular deep learning meets nearest neighbors. *ICLR*. arXiv:2307.14338
- Gouk, H., Frank, E., Pfahringer, B. and Cree, M. J. (2021). Regularisation of neural
  networks by enforcing Lipschitz continuity. *Machine Learning* 110, 393–416.
  arXiv:1804.04368
- Grimit, E. P., Gneiting, T., Berrocal, V. J. and Johnson, N. A. (2006). The continuous
  ranked probability score for circular variables and its application to mesoscale
  forecast ensemble verification. *Quarterly Journal of the Royal Meteorological Society*
  132(621C), 2925–2942. doi:10.1256/qj.05.235
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern
  neural networks. *Proceedings of the 34th International Conference on Machine Learning*,
  1321–1330. arXiv:1706.04599
- Harremoës, P. (2016). Bounds on tail probabilities for negative binomial distributions.
  *Kybernetika* 52(6), 943–966. arXiv:1601.05179
- Harrison, J., Willes, J. and Snoek, J. (2024). Variational Bayesian last layers. *ICLR*.
  arXiv:2404.11599
- Hensman, J., Fusi, N. and Lawrence, N. D. (2013). Gaussian processes for big data. *UAI*.
  arXiv:1309.6835
- Hensman, J., Matthews, A. and Ghahramani, Z. (2015). Scalable variational Gaussian process
  classification. *AISTATS*. arXiv:1411.2005
- Hill, G. W. (1970). Algorithm 395: Student's t-distribution. *Communications of the
  ACM* 13(10), 617–619. doi:10.1145/355598.362775
- Hill, G. W. (1977). Algorithm 518: Incomplete Bessel function I0. The von Mises
  distribution. *ACM Transactions on Mathematical Software* 3(3), 279–284.
  doi:10.1145/355744.355753
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B.,
  Schirrmeister, R. T. and Hutter, F. (2025). Accurate predictions on small data with a
  tabular foundation model. *Nature* 637, 319–326. doi:10.1038/s41586-024-08328-6
- Hoogeboom, E., Gritsenko, A. A., Bastings, J., Poole, B., van den Berg, R. and Salimans, T.
  (2022). Autoregressive diffusion models. *ICLR*. arXiv:2110.02037
- Hunter, D. R. and Lange, K. (2004). A tutorial on MM algorithms. *The American
  Statistician* 58(1), 30–37. doi:10.1198/0003130042836
- Jones, M. C. (2009). Kumaraswamy's distribution: a beta-type distribution with some
  tractability advantages. *Statistical Methodology* 6(1), 70–81.
  doi:10.1016/j.stamet.2008.04.001
- Jordan, A., Krüger, F. and Lerch, S. (2019). Evaluating probabilistic forecasts with
  scoringRules. *Journal of Statistical Software* 90(12). doi:10.18637/jss.v090.i12
- Imani, E. and White, M. (2018). Improving regression performance with distributional
  losses. *ICML*. arXiv:1806.04613
- Kalbfleisch, J. D. and Prentice, R. L. (2002). *The Statistical Analysis of Failure
  Time Data*, 2nd edition. Wiley. doi:10.1002/9781118032985
- Kingma, D. P., Salimans, T. and Welling, M. (2015). Variational dropout and the local
  reparameterization trick. *NeurIPS*. arXiv:1506.02557
- Kleiber, C. (2008). A guide to the Dagum distributions. In *Modeling Income Distributions
  and Lorenz Curves*, 97–117. Springer. doi:10.1007/978-0-387-72796-7_6
- Knowles, D. A. and Minka, T. (2011). Non-conjugate variational message passing for
  multinomial and binary regression. *Advances in Neural Information Processing Systems* 24.
- Koenker, R. and Bassett, G. (1978). Regression quantiles. *Econometrica* 46(1), 33–50.
  doi:10.2307/1913643
- Koenker, R. and Yoon, J. (2009). Parametric links for binary choice models: a
  Fisherian–Bayesian colloquy. *Journal of Econometrics* 152(2), 120–130.
- Kozubowski, T. J. and Inusah, S. (2006). A skew Laplace distribution on integers.
  *Annals of the Institute of Statistical Mathematics* 58(3), 555–571.
  doi:10.1007/s10463-005-0029-1
- Krishnapuram, B., Carin, L., Figueiredo, M. A. T. and Hartemink, A. J. (2005). Sparse
  multinomial logistic regression: fast algorithms and generalization bounds. *IEEE
  Transactions on Pattern Analysis and Machine Intelligence* 27(6), 957–968.
  doi:10.1109/TPAMI.2005.127
- Kumaraswamy, P. (1980). A generalized probability density function for double-bounded
  random processes. *Journal of Hydrology* 46(1–2), 79–88.
  doi:10.1016/0022-1694(80)90036-0
- Kusupati, A., Bhatt, G., Rege, A., Wallingford, M., Sinha, A., Ramanujan, V.,
  Howard-Snyder, W., Chen, K., Kakade, S., Jain, P. and Farhadi, A. (2022). Matryoshka
  representation learning. *NeurIPS*. arXiv:2205.13147
- Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017). Simple and scalable predictive
  uncertainty estimation using deep ensembles. *NeurIPS*. arXiv:1612.01474
- Lange, K. L., Little, R. J. A. and Taylor, J. M. G. (1989). Robust statistical modeling
  using the t distribution. *Journal of the American Statistical Association* 84(408),
  881–896. doi:10.1080/01621459.1989.10478852
- Laves, M.-H., Ihler, S., Fast, J. F., Kahrs, L. A. and Ortmaier, T. (2020). Well-calibrated
  regression uncertainty in medical imaging with deep learning. *Proceedings of the Third
  Conference on Medical Imaging with Deep Learning*, PMLR 121, 393–412.
- Lázaro-Gredilla, M., Quiñonero-Candela, J., Rasmussen, C. E. and Figueiras-Vidal, A. R.
  (2010). Sparse spectrum Gaussian process regression. *Journal of Machine Learning
  Research* 11, 1865–1881.
- Liu, J. Z., Lin, Z., Padhy, S., Tran, D., Bedrax-Weiss, T. and Lakshminarayanan, B.
  (2020). Simple and principled uncertainty estimation with deterministic deep learning via
  distance awareness. *NeurIPS*. arXiv:2006.10108
- Lu, Z., Ie, E. and Sha, F. (2020). Mean-field approximation to Gaussian-softmax integral
  with application to uncertainty estimation. arXiv:2006.07584
- MacKay, D. J. C. (1992). The evidence framework applied to classification networks.
  *Neural Computation* 4(5), 720–736. doi:10.1162/neco.1992.4.5.720
- McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal
  Statistical Society, Series B* 42(2), 109–142.
- McCullagh, P. and Nelder, J. A. (1989). *Generalized Linear Models*, 2nd edition.
  Chapman and Hall.
- McCulloch, J. H. (1986). Simple consistent estimators of stable distribution parameters.
  *Communications in Statistics - Simulation and Computation* 15(4), 1109–1136.
  doi:10.1080/03610918608812563
- Miyato, T., Kataoka, T., Koyama, M. and Yoshida, Y. (2018). Spectral normalization for
  generative adversarial networks. *ICLR*. arXiv:1802.05957
- Mukhoti, J., Kirsch, A., van Amersfoort, J., Torr, P. H. S. and Gal, Y. (2023). Deep
  deterministic uncertainty: a new simple baseline. *CVPR*. arXiv:2102.11582
- Nolan, J. P. (1997). Numerical calculation of stable densities and distribution
  functions. *Communications in Statistics. Stochastic Models* 13(4), 759–774.
  doi:10.1080/15326349708807450
- Nolan, J. P. (2020). *Univariate Stable Distributions: Models for Heavy Tailed Data*.
  Springer. doi:10.1007/978-3-030-52915-4
- Olver, F. W. J. (1954). The asymptotic expansion of Bessel functions of large order.
  *Philosophical Transactions of the Royal Society A* 247(930), 328–368.
  doi:10.1098/rsta.1954.0021
- Olver, F. W. J., Lozier, D. W., Boisvert, R. F. and Clark, C. W. (eds.) (2010). *NIST
  Handbook of Mathematical Functions*. Cambridge University Press.
- Ospina, R. and Ferrari, S. L. P. (2010). Inflated beta distributions. *Statistical
  Papers* 51(1), 111–126. doi:10.1007/s00362-008-0125-4
- Ou, J., Nie, S., Xue, K., Zhu, F., Sun, J., Li, Z. and Li, C. (2025). Your absorbing discrete
  diffusion secretly models the conditional distributions of clean data. *ICLR*.
  arXiv:2406.03736
- Park, Y., Maddix, D., Aubet, F.-X., Kan, K., Gasthaus, J. and Wang, Y. (2022). Learning
  quantile functions without quantile crossing for distribution-free time series
  forecasting. *AISTATS*. arXiv:2111.06581
- Paulson, E. (1942). An approximate normalization of the analysis of variance distribution.
  *Annals of Mathematical Statistics* 13(2), 233–235. doi:10.1214/aoms/1177731608
- Pickands, J. (1975). Statistical inference using extreme order statistics. *The Annals of
  Statistics* 3(1), 119–131.
- Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to
  regularized likelihood methods. In *Advances in Large Margin Classifiers*, 61–74. MIT Press.
- Prach, B. and Lampert, C. H. (2022). Almost-orthogonal layers for efficient
  general-purpose Lipschitz networks. *ECCV*. arXiv:2208.03160
- Press, W. H., Teukolsky, S. A., Vetterling, W. T. and Flannery, B. P. (2007). *Numerical
  Recipes: The Art of Scientific Computing*, 3rd ed. Cambridge University Press.
- Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines.
  *Advances in Neural Information Processing Systems* 20.
- Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine
  Learning*. MIT Press. doi:10.7551/mitpress/3206.001.0001
- Rockafellar, R. T. and Uryasev, S. (2002). Conditional value-at-risk for general loss
  distributions. *Journal of Banking & Finance* 26(7), 1443–1471.
  doi:10.1016/S0378-4266(02)00271-6
- Salimbeni, H., Eleftheriadis, S. and Hensman, J. (2018). Natural gradients in practice:
  non-conjugate variational inference in Gaussian process models. *AISTATS*.
  arXiv:1803.09151
- Salimans, T., Karpathy, A., Chen, X. and Kingma, D. P. (2017). PixelCNN++: improving the
  PixelCNN with discretized logistic mixture likelihood and other modifications. *ICLR*.
  arXiv:1701.05517
- Salinas, D., Bohlke-Schneider, M., Callot, L., Medico, R. and Gasthaus, J. (2019).
  High-dimensional multivariate forecasting with low-rank Gaussian copula processes.
  *NeurIPS*. arXiv:1910.03002
- Salinas, D., Flunkert, V., Gasthaus, J. and Januschowski, T. (2020). DeepAR: probabilistic
  forecasting with autoregressive recurrent networks. *International Journal of
  Forecasting* 36(3), 1181–1191. doi:10.1016/j.ijforecast.2019.07.001
- Scheuerer, M. and Hamill, T. M. (2015). Variogram-based proper scoring rules for
  probabilistic forecasts of multivariate quantities. *Monthly Weather Review* 143(4),
  1321–1334. doi:10.1175/MWR-D-14-00269.1
- Scheuerer, M. and Möller, D. (2015). Probabilistic wind speed forecasting on a grid based
  on ensemble model output statistics. *The Annals of Applied Statistics* 9(3), 1328–1349.
  doi:10.1214/15-AOAS843
- Smith, W. B. and Hocking, R. R. (1972). Algorithm AS 53: Wishart variate generator.
  *Journal of the Royal Statistical Society, Series C* 21(3), 341–345. doi:10.2307/2346290
- Sutherland, D. J. and Schneider, J. (2015). On the error of random Fourier features.
  *UAI*. arXiv:1506.02785
- Tancik, M. et al. (2020). Fourier features let networks learn high frequency functions in
  low dimensional domains. *NeurIPS*. arXiv:2006.10739
- Temme, N. M. (1979). The asymptotic expansion of the incomplete gamma functions. *SIAM
  Journal on Mathematical Analysis* 10(4), 757–766.
- van Amersfoort, J., Smith, L., Jesson, A., Key, O. and Gal, Y. (2021). On feature collapse
  and deep kernel learning for single forward pass uncertainty. arXiv:2102.11409
- Uria, B., Murray, I. and Larochelle, H. (2014). A deep and tractable density estimator.
  *ICML*. arXiv:1310.1757
- Varadhan, R. and Roland, C. (2008). Simple and globally convergent methods for
  accelerating the convergence of any EM algorithm. *Scandinavian Journal of Statistics*
  35(2), 335–353. doi:10.1111/j.1467-9469.2007.00585.x
- Wang, Z., Gehring, C., Kohli, P. and Jegelka, S. (2018). Batched large-scale Bayesian
  optimization in high-dimensional spaces. *AISTATS*. arXiv:1706.01445
- Wen, Y., Tran, D. and Ba, J. (2020). BatchEnsemble: an alternative approach to efficient
  ensemble and lifelong learning. *ICLR*. arXiv:2002.06715
- Weron, R. (1996). On the Chambers-Mallows-Stuck method for simulating skewed stable
  random variables. *Statistics & Probability Letters* 28(2), 165–171.
  doi:10.1016/0167-7152(95)00113-1
- Wilson, E. B. and Hilferty, M. M. (1931). The distribution of chi-square. *Proceedings of
  the National Academy of Sciences* 17(12), 684–688. doi:10.1073/pnas.17.12.684
- Wishart, J. (1928). The generalised product moment distribution in samples from a
  normal multivariate population. *Biometrika* 20A(1–2), 32–52.
  doi:10.1093/biomet/20A.1-2.32
- Wood, A. T. A. (1994). Simulation of the von Mises Fisher distribution. *Communications in
  Statistics - Simulation and Computation* 23(1), 157–164. doi:10.1080/03610919408813161
- Yu, F. X., Suresh, A. T., Choromanski, K., Holtmann-Rice, D. and Kumar, S. (2016).
  Orthogonal random features. *Advances in Neural Information Processing Systems* 29.
  arXiv:1610.09072
- Yu, K. and Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability
  Letters* 54(4), 437–447. doi:10.1016/S0167-7152(01)00124-9
- Zhang, J. and Stephens, M. A. (2009). A new and efficient estimation method for the
  generalized Pareto distribution. *Technometrics* 51(3), 316–325.
  doi:10.1198/tech.2009.08017
- Zubkov, A. M. and Serov, A. A. (2013). A complete proof of universal inequalities for the
  distribution function of the binomial law. *Theory of Probability and Its Applications*
  57(3). arXiv:1207.3838
