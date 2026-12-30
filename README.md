<p align="center">
  <img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/torch_kleros_motto.png" alt="torch-kleros, probabilistic deep learning. kleros (κλῆρος) is the lot drawn in the Odyssey. Fate is spoken once. Moira is shared out." width="260">
</p>

<p align="center">
  <a href="https://pypi.org/project/torch-kleros/"><img src="https://img.shields.io/pypi/v/torch-kleros" alt="PyPI"></a>
  <a href="https://pypi.org/project/torch-kleros/"><img src="https://img.shields.io/pypi/pyversions/torch-kleros" alt="Python"></a>
  <a href="https://github.com/quangtiencs/torch-kleros/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#uncertainty--aleatoric--epistemic">Quick start</a> ·
  <a href="#components">Components</a> ·
  <a href="#numerical-design">Numerical design</a> ·
  <a href="#documentation">Documentation</a>
</p>

**torch-kleros** is a PyTorch library of probabilistic layers for predictive uncertainty. **Distribution heads** parameterise the conditional distribution `p(y | x)` to capture aleatoric uncertainty, while **Bayesian layers**, **variational last layers**, and **ensembles** maintain posteriors over weights to capture epistemic uncertainty. **Distance-preserving backbones** prevent feature collapse so that uncertainty grows reliably away from the training manifold. Layers are numerically stable across training and inference, and models export to ONNX and PyTorch PT2 archive as deterministic computation graphs.

The library provides:

- **67 distribution heads** spanning continuous, bounded/survival, count, signed-integer and bounded-integer, categorical/ordinal and joint label, directional, compositional, symmetric positive-definite matrix, and correlated multivariate or multimodal targets—among them three non-parametric heads and an ensemble-averaging head.
- **Numerical stability:** centred, overflow-safe parameterisations accurate in both `float32` and `float64`.
- **Deterministic serving:** verified export to ONNX and `.pt2` for every head, with optional AOTInductor compilation.
- **Bayesian & variational last layers:** weight posteriors at any depth, and closed-form posterior marginalisation at the last layer—returning aleatoric and epistemic uncertainty (plus an OOD score for GP last layers) in a single forward pass.
- **Lipschitz layers:** drop-in linear, convolutional, and batch-normalisation layers with bounded Lipschitz constants for distance-preserving representations—soft spectral normalisation by power iteration, and almost-orthogonal layers whose bound is a closed form.
- **Random Fourier features:** orthogonal-frequency approximations to RBF and Matérn kernels with a learned lengthscale, turning a variational last layer into an approximate Gaussian process.
- **Tabular embeddings:** periodic and piecewise-linear encodings for continuous numerical features.
- **Tabular ensembles:** parameter-efficient ensemble backbones pairing per-member distribution heads with a mixture-averaged serving head.
- **Nested-prefix linear layers:** Matryoshka projections supporting post-training truncation of feature vectors and latent codes.
- **Evaluation and recalibration:** calibration diagnostics and proper scores for any head on held-out data: randomised PIT, interval coverage and score, quantile, energy and variogram scores, and reliability diagrams with a reference for the calibration error; `fit_calibration_` recalibrates a trained head on held-out rows without retraining: temperature, Platt and vector scaling for the Bernoulli and categorical heads, σ-scaling for every head with a location and a scale.

## Installation

From [PyPI](https://pypi.org/project/torch-kleros/) (Python 3.11 or later,
`torch >= 2.14`), with pip:

```bash
pip install torch-kleros              # the library
pip install "torch-kleros[export]"    # onnx, onnxscript and onnxruntime, for ONNX export
```

or with [uv](https://docs.astral.sh/uv/), as a dependency of a project or into the
current environment:

```bash
uv add torch-kleros                   # adds it to pyproject.toml and installs it
uv add "torch-kleros[export]"         # with the ONNX extra
uv pip install torch-kleros           # into the active environment, as pip does
```

Before 1.0 a minor version may break the API; `CHANGELOG.md` lists every break and how to
migrate. To work on the library, install it from a clone:

```bash
pip install -e ".[dev]"       # every extra, plus the test, lint and docs tools
uv pip install -e ".[dev]"    # the same with uv
```

## Gallery

Each figure comes from a complete task in
[`examples/`](https://github.com/quangtiencs/torch-kleros/tree/main/examples) that
compares a kleros layer with its alternatives; click a figure to read its script. Every
script runs as is: `python examples/plot_<topic>.py`.

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_variational_last_layer.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/variational_last_layer.png" alt="Epistemic uncertainty without sampling: a variational last layer"></a><br>
<sub>Epistemic uncertainty without sampling: a variational last layer</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_sparse_gp_classification.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/sparse_gp_classification.png" alt="Unfamiliar or ambiguous? A sparse GP classifier"></a><br>
<sub>Unfamiliar or ambiguous? A sparse GP classifier</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_spectral_features.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/spectral_features.png" alt="Distance-aware features with spectral layers"></a><br>
<sub>Distance-aware features with spectral layers</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_heavy_tails.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/heavy_tails.png" alt="Outliers: normal, Student's t and Laplace heads"></a><br>
<sub>Outliers: normal, Student's t and Laplace heads</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_survival_times.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/survival_times.png" alt="Right-censored times: the censored likelihood against two naive fits"></a><br>
<sub>Right-censored times: the censored likelihood against two naive fits</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_spline_quantile.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/spline_quantile.png" alt="A shape outside every family: the spline quantile head"></a><br>
<sub>A shape outside every family: the spline quantile head</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_censored_targets.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/censored_targets.png" alt="Clipped readings: normal, truncated and censored heads"></a><br>
<sub>Clipped readings: normal, truncated and censored heads</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_angles.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/angles.png" alt="Angles across the cut: normal against von Mises"></a><br>
<sub>Angles across the cut: normal against von Mises</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_compositions.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/compositions.png" alt="Compositions: Dirichlet against independent beta heads"></a><br>
<sub>Compositions: Dirichlet against independent beta heads</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/torch-kleros/blob/main/examples/plot_numerical_embeddings.py"><img src="https://raw.githubusercontent.com/quangtiencs/torch-kleros/main/docs/_static/readme/numerical_embeddings.png" alt="Numerical embeddings for tabular regression"></a><br>
<sub>Numerical embeddings for tabular regression</sub>
</td>
</tr>
</table>

## Uncertainty = aleatoric + epistemic

A prediction is uncertain for two reasons. **Aleatoric** uncertainty is the noise of `y`
given `x`: it is a property of the data and does not shrink with more of it.
**Epistemic** uncertainty is the uncertainty about the weights `θ` learned from finite
data: it shrinks with more data and grows away from it. The predictive distribution
integrates the first over the second:

```
p(y | x, D) = ∫ p(y | x, θ) q(θ | D) dθ

Var[y | x, D] = E_q[ Var(y | x, θ) ]  +  Var_q( E[y | x, θ] )
                └── aleatoric ──┘        └── epistemic ──┘
```

kleros models each term with its own component:

| Term | Model | kleros |
|---|---|---|
| aleatoric | `p(y \| x, θ)`, a distribution family | 67 distribution heads: `log_prob`, `stddev`, `quantiles`, `sample` |
| epistemic, sampled | `q(θ)` over every layer, mean-field Gaussian | `BayesianLinear`, `BayesianConv1d`, `BayesianConv2d`, `BayesianEmbedding`; `kleros.infer.mc_predict` |
| epistemic, closed form | `q(θ)` over the last layer, integrated exactly | `Variational*` last-layer heads: one pass, `noise_stddev` and `epistemic_stddev` exported |
| epistemic, distance-aware | a sparse Gaussian process over the features | `SparseGP*` last-layer heads: one pass, `ood_score` and `ood_rank` exported |
| epistemic, ensemble | `k` members, each trained on its own loss | `TabMBackbone` and `EnsembleAverageDistribution`: one pass, `noise_stddev` and `epistemic_stddev` exported |

A last-layer head returns both terms from one deterministic forward pass:

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x = torch.rand(2000, 1) * 4 - 2                     # training inputs in [-2, 2]
y = torch.sin(3 * x) + 0.2 * torch.randn_like(x)    # noise of y given x: sd 0.2

head = kleros.layers.VariationalRegressionNormal(in_features=64, event_shape=1)
head.estimate_target_stats_(y)
model = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), head)

loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(500):
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()

params = model(torch.tensor([[0.0], [2.0], [4.0]]))  # inside, at the edge, outside the data
aleatoric = head.noise_stddev(params)                # 0.19, 0.19, 0.19
epistemic = head.epistemic_stddev(params)            # 0.01, 0.02, 0.48
total = head.stddev(params)                          # sqrt(aleatoric**2 + epistemic**2)
kleros.serving.export_onnx(
    model, x[:8], "model.onnx", summaries=("mean", "noise_stddev", "epistemic_stddev")
)
```

The aleatoric term recovers the true noise everywhere. The epistemic term is small
inside the training range and dominates at `x = 4`, where the data say nothing. A plain
head (`kleros.layers.IndependentNormal` fed by `nn.Linear`) gives the aleatoric term
alone. That is maximum likelihood, and enough when the model is well determined.

## Components

**Distribution heads (67).** Each head declares its distribution parameters and maps
unconstrained raw outputs to valid values, in the units of `y`:

| Target | Heads |
|---|---|
| Real values | `IndependentNormal`, `IndependentStudentT`, `IndependentStudentTLearnedDf`, `IndependentSkewStudentT`, `IndependentLaplace`, `IndependentLogistic`, `IndependentCauchy`, `IndependentGumbel`, `IndependentAsymmetricLaplace`, `IndependentJohnsonSU`, `IndependentStable` |
| Positive values | `IndependentLogNormal`, `IndependentGamma`, `IndependentWeibull`, `IndependentLogLogistic`, `IndependentDagum`, `IndependentLevy` |
| Survival times (right-censored) | `IndependentRightCensoredWeibull`, `IndependentRightCensoredLogNormal` |
| Bounded or censored | `IndependentTruncatedNormal`, `IndependentCensoredNormal`, `IndependentBeta`, `IndependentKumaraswamy`, `IndependentZeroOneInflatedBeta` |
| Zeros and positive values | `IndependentHurdleGamma`, `IndependentHurdleLogNormal`, `IndependentTweedie` |
| Counts and integers | `IndependentPoisson`, `IndependentNegativeBinomial`, `IndependentZeroInflatedPoisson`, `IndependentZeroInflatedNegativeBinomial`, `IndependentBinomial`, `IndependentBetaBinomial`, `IndependentDiscreteLaplace`, `IndependentMixtureDiscretizedLogistic` (a fixed range) |
| Labels | `IndependentBernoulli`, `IndependentCategorical`, `IndependentOrdinalLogistic`, `AnyOrderCategorical` (labels that go together, any of them observed) |
| Angles and directions | `IndependentVonMises`, `VonMisesFisher`, `PowerSpherical` |
| Compositions | `Dirichlet` |
| Positive-definite matrices | `Wishart`, `InverseWishart` |
| Correlated vectors | `MultivariateNormalTriL`, `MultivariateNormalLowRank`, `MultivariateStudentTTriL`, `MultivariateStudentTLowRank`, `GaussianCopulaLowRank`, `StudentTCopulaLowRank`, `MixtureMultivariateNormalDiag` |
| Multimodal | `IndependentMixtureNormal`, `IndependentMixtureLaplace`, `IndependentMixtureLogistic`, `IndependentMixtureLogNormal`, `IndependentMixtureStudentT` |
| No assumed family | `IndependentSplineQuantile`, `IndependentRationalQuadraticSpline`, `IndependentHistogram` |
| Average of an ensemble | `EnsembleAverageDistribution` |
| Aleatoric and epistemic | `VariationalRegressionNormal`, `VariationalRegressionStudentT`, `VariationalDiscriminativeClassificationCategorical`, `VariationalGenerativeClassificationCategorical`, `SparseGPRegressionNormal`, `SparseGPClassificationCategorical` |

**Methods**, where the family defines them:
- `log_prob`, `nll`, `cdf`, `mean`, `stddev`, and `cdf_below`, `P(Y < y)`, which differs from
  `cdf` at the atoms of counts, labels and censored or inflated targets;
- `quantile(s)`: closed form, or root finding with an implicit gradient;
- `sample`, and `rsample` for reparameterisable families;
- `kl_divergence` in closed form for 22 families, and `kl_divergence_uniform` against the
  uniform prior on the sphere, for variational autoencoders;
- `crps`, the continuous ranked probability score, in closed form for 35 heads: every
  `Independent*` head of a real, positive, bounded, count, integer or ordinal target except the
  Johnson S_U, log-logistic, Dagum and Kumaraswamy heads (closed forms that lose their
  accuracy, not implemented by decision), the Lévy head (an
  infinite score), the α-stable and Tweedie heads, the mixtures of logistic and Student's t components and the right-censored
  heads; the ranked probability score for counts, integers in a range and ordered classes,
  and the circular score for the von Mises head;
- `entropy` in closed form for 47 heads, also served as the summary `"entropy"`, the two
  copulas' joint entropy included; and for risk, `upper_cvar` and `lower_cvar`, the
  conditional value at risk of each tail, with `expected_excess`, `E[(Y − k)⁺]`,
  in closed form for 50 heads: the normal, Laplace, logistic, Gumbel, Student's t (fixed
  or learned `df`), skew Student's t, asymmetric Laplace, Johnson SU, log-normal,
  truncated and censored normal, Weibull, gamma, beta, Kumaraswamy, zero-one-inflated
  beta, spline quantile, rational-quadratic spline and histogram heads; the log-logistic
  and Dagum heads, whose excess and upper tail are `inf` where the mean does not exist,
  and whose lower tail stays finite there; the Bernoulli, Poisson, binomial, negative
  binomial, discrete Laplace, beta-binomial and discretized logistic heads; the other
  mixtures, whose quantile is bisected; the hurdle heads and both zero-inflated count
  heads; the latent times of the right-censored heads; the marginals of the Dirichlet,
  multivariate normal and Student's t heads and the predictive distributions of the
  regression last layers; and the Lévy head, whose mean does not exist, so that only its
  lower tail is finite. The two copulas take the tails of their marginal head, and the
  average of an ensemble those of its members. The other heads raise
  `NotImplementedError`, and `SPEC.md` §9.17 gives the reason for each;
- `to_torch`, to a `torch.distributions` object.

**Epistemic uncertainty.**
- *Sampled.* Bayesian modules keep a posterior over their weights and sample them with
  the local reparameterisation trick. `kleros.losses.ELBOLoss` trains them, and
  `kleros.infer.mc_sample` and `mc_predict` draw weights at prediction time. Exports use
  the posterior mean.
- *Closed form* (design 0002). Last-layer heads own the final linear layer and a Gaussian
  posterior over it, and integrate over it analytically. Training needs no weight samples,
  and the exported graph serves the epistemic term. The regression heads report
  `stddev² = noise_stddev² + epistemic_stddev²`. For fixed features, `fit_posterior_` sets
  the posterior to the optimum of the bound, after training or in place of training it on
  fixed features such as random Fourier features: in closed form for the regression heads
  (design 0016), and by majorize-minimize steps for the discriminative classifier (design
  0020); the sparse GP heads have it too. The discriminative classifier serves
  probabilities and an epistemic score of the logits. The generative classifier serves
  exact probabilities and a fitted feature density, for out-of-distribution detection.
- *Distance-aware* (design 0006). `kleros.layers.SparseGPRegressionNormal` and
  `SparseGPClassificationCategorical` replace the last layer by a sparse variational
  Gaussian process on the features, as in DUE, with an RBF or a Matérn kernel. Their
  uncertainty grows with the distance from the nearest training features, also between
  clusters, and they serve `ood_score` in `[0, 1]`, 0 on the data and 1 far from it. The
  classifier also serves the entropy of its prediction and, fitted after training, the
  density of its features, so that unfamiliar inputs can be told from ambiguous ones.
  `ood_rank` ranks either head's raw score among held-out validation inputs, so that a
  threshold such as 0.99 means the same for every model. The exporters turn the Cholesky
  factor into a constant, since ONNX has none.
- *Ensembles* (designs 0008, 0018). The members of an ensemble train each on its own
  loss and disagree where the training data was sparse. `EnsembleAverageDistribution`
  wraps the head of one member and serves their average distribution, as in deep
  ensembles: its `log_prob`, quantiles and samples, and `stddev² = noise_stddev² +
  epistemic_stddev²`, the noise the members predict and their disagreement.

**Spectral and almost-orthogonal layers.** Both replace the plain layers and keep their
Lipschitz constant at most `coeff`. In residual blocks with `coeff < 1` they keep
different inputs apart in the features, which a distance-aware head needs to recognise
unfamiliar inputs. `kleros.layers.SpectralLinear`, `SpectralConv1d`, `SpectralConv2d`,
`SpectralBatchNorm1d` and `SpectralBatchNorm2d` divide their weight by
`max(1, σ / coeff)`, with `σ` their Lipschitz constant estimated by power iteration in
training, so weights already below the bound stay as they are; in `eval` mode they are
deterministic. `kleros.layers.AOLLinear`, `AOLConv1d` and `AOLConv2d` (design 0030, after
Prach and Lampert 2022) instead rescale each input column of their weight by a closed
form. Their bound is a theorem for every weight and, for a convolution, every input size,
with no estimate and no state; the weights start from an orthogonal draw, and in the
paper's experiments training left them close to orthogonal. Both kinds export like the
plain layers.

**Random features** (design 0012). `kleros.layers.RandomFourierFeatures` maps the
features of a backbone, or standardised inputs, to the cosines and sines of fixed random
projections, after Rahimi and Recht (2007), drawn orthogonal in blocks to lower the error
(Yu et al. 2016). The inner product of two outputs estimates the RBF or a Matérn kernel of
the two inputs, so a `Variational*` head on top, built with
`prior_scale=1.0`, is an approximate Gaussian process at a cost linear in the number of
rows. The frequencies are drawn once and never trained, which is what keeps the model an
estimate of the kernel; the lengthscale is trained, and `estimate_lengthscale_` sets its
start from the training features and keeps it in the `state_dict`. Its uncertainty has as
many directions as the layer has outputs: with far more rows than outputs it shrinks
everywhere, also far from the data, where the sparse Gaussian-process heads return to
their prior.

**Numerical embeddings** (design 0007). `kleros.layers.PeriodicEmbeddings`,
`PiecewiseLinearEmbeddings`, `PiecewiseLinearEncoding`, `LinearReLUEmbeddings` and
`LinearEmbeddings` map each numerical feature of a table to its own vector before an MLP
or attention backbone mixes them, after Gorishniy et al. (2022): periodic functions with
learned frequencies, or quantile bins with a learned vector per bin. `estimate_bins_` sets
the bins from the training features and keeps them in the `state_dict`. Their graphs
export to ONNX and `.pt2`.

**Ensemble backbone** (design 0008). `kleros.layers.TabMBackbone` holds an ensemble of
MLPs whose members share most of their weights, after TabM (Gorishniy et al., 2025);
`LinearEnsemble` is the output layer of each member, so that a head returns one
distribution per member. The members train in one forward pass, each on its own loss
(the mean of the member losses, never the loss of their average), and their disagreement
is an epistemic uncertainty. `EnsembleAverageDistribution` ends the model with the
average of the members' distributions; it is never trained, and the losses take its
member head. `select_members_` keeps a subset of the members after training for faster
serving. The model exports to ONNX and `.pt2`, with the average distribution, or one
output per member when the member head ends it.

**Nested features** (design 0019). `kleros.layers.MatryoshkaLinear` reads the first
`m_1 < … < m_g` coordinates of its input with weights of its own for each size, after
Matryoshka representation learning (Kusupati et al., 2022). The layers and the head after
it treat the sizes as one more batch dim, so one loss trains every prefix, and the network
before it learns to put what matters most first. A VAE whose decoder starts with it has a
code that can be stored at any of the sizes, each with its own distribution over the data;
`select_size_` keeps one size for serving. It saves storage and transfer of the vector,
not computation inside one forward pass.

**Training.** `kleros.losses.NLLLoss` takes masks, which may cover NaN targets, and
per-sample or per-element weights. It checks the support and the target scale eagerly.
`kleros.losses.CRPSLoss` does the same with the continuous ranked probability score, for
the heads with a closed-form score. It is the only loss of
`kleros.layers.IndependentSplineQuantile`, which predicts the quantile function itself,
piecewise linear with exponential tails, and whose step density cannot be fitted by
maximum likelihood (design 0010). `kleros.layers.IndependentRationalQuadraticSpline`
joins the same knots with rational-quadratic pieces, so that its density is continuous
and it trains with either loss (design 0035). For the other heads the score is an
alternative to the likelihood whose gradient in the target is bounded, so a few distant
targets widen the
fit much less (designs 0011 and 0026). `estimate_target_stats_` standardises targets inside the
head. Per-row statistics carry a known exposure, a series' history or a group's scale.
`init_bias_` sets the starting distribution in original units.

**Serving.** `kleros.serving.export_onnx` writes ONNX. `kleros.serving.export_pt2` writes
a `torch.export` program, optionally compiled by AOTInductor. Both compute named
summaries, quantiles and the conditional values at risk of either tail, and record their
exact levels in their metadata.
Randomness enters only as an explicit noise input. `load_pt2` returns a `ServedProgram`
with named inputs and outputs.

**Evaluation** (design 0025). A low loss does not say how a predictive distribution is
wrong. `kleros.metrics` checks calibration and sharpness on held-out targets, for every
head: `pit` gives the probability integral transform, uniform for a calibrated model and
randomised at atoms so that this holds for counts and labels too; `coverage`,
`interval_score` and `quantile_score` check intervals and quantiles; `energy_score` and
`variogram_score` score the joint distribution of a target vector from samples;
`reliability` returns the reliability diagram of a classifier and its expected calibration
error, next to `ece_reference`, the error a perfectly calibrated classifier would show on
the same predictions. Every function returns values per element or per row, in the units
of `y`. When a model turns out overconfident, `head.fit_calibration_` recalibrates it on
held-out rows without retraining, by minimising their NLL (designs 0029 and 0034): a
classifier's logits divided by one temperature (Guo et al., 2017), or mapped to
`a ℓ + b` by Platt scaling, which also moves the base rate of rare events, or by vector
scaling per class; a regression head's scales multiplied by one factor per target,
σ-scaling (Laves et al., 2020), on every head with a location and a scale. The map is a
buffer of the head, so it is saved and exported with the model.

## Numerical design

1. **Stability first, then speed, then ease of serving.** When they conflict, the earlier
   one wins.
2. **Centred formulas.** Log densities, variances and divergences are sums of
   non-negative terms, never differences of large numbers. Example: the float32 KL
   divergence between two gamma distributions with concentration 1e7 stays within 1e-5;
   the direct `lgamma` difference is off by about 10.
3. **Special functions with error bounds**, ONNX-safe and shared by eager and exported
   code:
   - `lgamma`;
   - the normal cdf and its inverse in log space;
   - incomplete gamma and beta functions;
   - `log I_ν` of any order: relative error 3e-7 in float32 up to `κ = 1e6`.
4. **Original units, plain data, exact shapes.** Heads take and return the units of `y`,
   return a plain `dict` of tensors, and never broadcast implicitly. Masks are boolean,
   with `True` meaning observed.
5. **One code path.** Serving methods use ONNX-compatible operations only, so the eager
   model and the exported graph run the same formulas.
6. **Errors state the fix.** Each says what was expected, what was received, and how to
   correct it.

The rules are in
[`SPEC.md`](https://github.com/quangtiencs/torch-kleros/blob/main/SPEC.md); the
measurements behind them are in the design records under `docs/design/`. How to work on
the repository is in
[`AGENTS.md`](https://github.com/quangtiencs/torch-kleros/blob/main/AGENTS.md).

## Validation

- **References.** Values, gradients and quantiles are compared in float64 with
  `torch.distributions`, SciPy or mpmath. One contract suite applies every rule of the
  specification to every head (about 6400 tests, including ONNX, `.pt2` and AOTInductor
  round-trips).
- **Evaluation.** `benchmarks/evaluate_heads.py` measures every head on the same synthetic
  task:
  - finite losses and gradients at raw outputs of scale 10 and 30;
  - float32 accuracy against float64;
  - the steps needed to converge;
  - latency in each serving format.

  The table is part of the documentation. Of the 65 heads:
  - 46 keep finite losses and gradients at scale 30;
  - 51 converge within 500 steps.

  Log densities are in closed form for every head but two: the α-stable head integrates
  Nolan's formula numerically, accurate to 3·10⁻¹¹ in float64 against mpmath, and the
  Tweedie head sums 128 terms of its series over the number of events, accurate to
  10⁻¹² in float64 against mpmath. Quantiles are
  in closed form for 33 heads, and the two copulas take those of their marginal head. The
  α-stable head bisects its numerical cdf in float64, in Python, for its current `alpha`
  and `beta`, and the exporters freeze the result. 19 heads find the root of
  their cdf, with an implicit gradient: safeguarded Newton for the gamma family and the
  skew Student's t and the von Mises head, Halley for the beta family, bisection for
  mixtures and the average of an ensemble; the Poisson, binomial and negative binomial heads
  solve for a signed root of the divergence, which proven bounds put within one count of the
  quantile, and pick it in two bisection steps. The beta-binomial head sums its mass function. Labels, directions and
  matrices have no quantiles, nor has the Tweedie head, whose cdf is a series that a root
  finder would repeat at every step.
- **Agent Skill.** `skills/kleros` documents the public API for coding agents. Its code
  blocks, catalog and error table are tested against the library.

## Non-goals

- A general probabilistic programming language, or inference by MCMC. kleros provides
  layers and losses for networks trained by gradient descent.
- A re-implementation of `torch.distributions`. It is the reference in the tests, and
  `head.to_torch(params)` converts to it.
- Support for frameworks other than PyTorch, or for `torch` versions before 2.14.

## Documentation

```bash
sphinx-build -b html docs docs/_build/html
```

The documentation has three parts:
- **API reference:** one page per namespace.
- **User guide:**
  - choosing a head;
  - standardisation and per-row statistics;
  - training, quantiles and sampling;
  - Bayesian layers and last-layer heads;
  - latent variables;
  - spectral and almost-orthogonal layers, and random Fourier features;
  - numerical embeddings;
  - TabM ensembles;
  - nested features;
  - serving;
  - evaluating predictive distributions;
  - the evaluation of every head.
- **Gallery:** complete tasks, each comparing alternatives (a selection is
  [above](#gallery)).

## License

Apache License 2.0; see `LICENSE`.
