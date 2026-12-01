# torch-kleros

Probabilistic output layers for PyTorch. A network that ends in a kleros **distribution
head** predicts the conditional distribution `p(y | x)` instead of a single value. It is
trained by maximum likelihood and served as a deterministic graph that returns summaries,
quantiles and samples.

```python
import torch
import torch.nn as nn

import kleros

x = torch.randn(512, 3)
y = 100 + 10 * (2 * x[:, :1] + 0.5 * torch.randn(512, 1))  # shape [N, 1]

head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y)
model = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, head.input_size), head)

loss_fn = kleros.losses.NLLLoss(head)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(200):
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()

params = model(x[:5])                          # {"loc": [5, 1], "scale": [5, 1]}
interval = head.quantiles(params, (0.05, 0.95))  # [5, 1, 2], in the units of y
kleros.serving.export_onnx(model, x[:8], "model.onnx", quantiles=(0.05, 0.5, 0.95))
```

Status: fourth release (`0.4.0`), not yet on PyPI. Before 1.0 a minor version may break
the API; `CHANGELOG.md` lists every break and how to migrate.

## Goal

Point regression hides the uncertainty of a prediction. Intervals, tail risks and
likelihood-based model comparison need the whole conditional distribution.
General-purpose probabilistic libraries provide distributions and inference, but usually
leave the parts specific to a network's output layer to the user:

- the map from unconstrained network outputs to valid distribution parameters;
- standardisation of targets of any scale;
- losses with masks and weights;
- numerically stable gradients at extreme parameters;
- an exported graph that a server can run without the training code.

kleros provides these as one layer per distribution family. It is designed for regression,
forecasting and classification models whose output must be a calibrated distribution.

## What is implemented

**Distribution heads (44).** Each head declares its distribution parameters and maps raw
outputs to them:

| Target | Heads |
|---|---|
| Real values | `IndependentNormal`, `IndependentStudentT`, `IndependentLaplace`, `IndependentLogistic`, `IndependentCauchy`, `IndependentGumbel`, `IndependentAsymmetricLaplace`, `IndependentJohnsonSU` |
| Positive values | `IndependentLogNormal`, `IndependentGamma`, `IndependentWeibull` |
| Bounded or censored | `IndependentTruncatedNormal`, `IndependentCensoredNormal`, `IndependentBeta` |
| Zeros and positive values | `IndependentHurdleGamma`, `IndependentHurdleLogNormal` |
| Counts | `IndependentPoisson`, `IndependentNegativeBinomial`, `IndependentZeroInflatedPoisson`, `IndependentZeroInflatedNegativeBinomial`, `IndependentBinomial`, `IndependentBetaBinomial` |
| Labels | `IndependentBernoulli`, `IndependentCategorical`, `IndependentOrdinalLogistic` |
| Angles and directions | `IndependentVonMises`, `VonMisesFisher`, `PowerSpherical` |
| Compositions | `Dirichlet` |
| Correlated vectors | `MultivariateNormalTriL`, `MultivariateNormalLowRank`, `MultivariateStudentTTriL`, `MultivariateStudentTLowRank`, `GaussianCopulaLowRank`, `MixtureMultivariateNormalDiag` |
| Multimodal | `IndependentMixtureNormal`, `IndependentMixtureLaplace`, `IndependentMixtureLogistic`, `IndependentMixtureLogNormal`, `IndependentMixtureStudentT` |
| With a Bayesian last layer | `VariationalRegressionNormal`, `VariationalRegressionStudentT`, `VariationalDiscriminativeClassificationCategorical`, `VariationalGenerativeClassificationCategorical` |

**Methods**, where the family defines them:
- `log_prob`, `nll` and `cdf`.
- `mean` and `stddev` where they exist.
- `quantile(s)`: closed form where one exists, bisection otherwise.
- `sample`, and `rsample` for reparameterisable families.
- `kl_divergence` in closed form for 16 families, and `kl_divergence_uniform` against the
  uniform prior on the sphere, enough to train variational autoencoders, hyperspherical
  ones included.
- `to_torch` for interoperability with `torch.distributions`.

**Training.**
- `kleros.losses.NLLLoss` takes masks, which may cover NaN targets, and per-sample or
  per-element weights. It runs eager checks of the support and of the target scale.
- `estimate_target_stats_` standardises targets internally. Per-row statistics carry a
  known exposure, a series' own history, or a group's scale.
- `init_bias_` sets the starting point in original units.

**Bayesian modules.** `BayesianLinear`, `BayesianConv1d`, `BayesianConv2d` and
`BayesianEmbedding` keep a mean-field Gaussian posterior over their weights and sample with the local
reparameterisation trick; `kleros.losses.ELBOLoss` trains them, and
`kleros.infer.mc_sample`, `mc_predict` and `kl_divergence` sample weights at prediction
time. The epistemic spread across weight samples grows away from the training data, while
`eval` mode and exports use the posterior mean.

**Variational last layers.** Four last-layer heads own the network's last linear layer and a
Gaussian posterior over it, and integrate over it in closed form: training needs no weight
samples, one forward pass gives the predictive distribution, and an exported graph serves
the epistemic uncertainty. Regression heads serve the noise and epistemic scales; the
discriminative classifier serves calibrated probabilities and an epistemic score; the
generative classifier has exact probabilities and a feature density, fitted after training,
for out-of-distribution detection. They implement variational Bayesian last layers with a
centred KL divergence, one-pass covariance products and per-output scales (design 0002).

**Serving.**
- `kleros.serving.export_onnx` writes an ONNX graph.
- `kleros.serving.export_pt2` writes a `torch.export` program, optionally compiled by
  AOTInductor.
- Both formats compute named summaries and quantiles and store metadata with the exact
  quantile levels. `load_pt2` returns a `ServedProgram` with named inputs and outputs.

**Evaluation.** `benchmarks/evaluate_heads.py` measures every head on the same synthetic
task:
- finite losses and gradients at extreme raw outputs;
- float32 accuracy against float64;
- convergence speed;
- serving latency in each format.

The results are part of the documentation.

**An Agent Skill** in `skills/kleros` documents the public API for coding agents. Its code
blocks and error table are tested against the library.


## Principles

1. **Numerical stability first, then speed, then ease of serving.** When these conflict,
   the earlier one wins.
2. **Centred formulas.** Variances, divergences and log densities are written as sums of
   non-negative terms, never as differences of large numbers. For example, the float32 KL
   divergence between two gamma distributions with concentration 1e7 stays within 1e-5,
   where the direct `lgamma` difference is off by about 10. Head methods compute in at
   least float32, and special functions carry documented error bounds.
3. **Tested against references.** Values, gradients and quantiles are compared with
   `torch.distributions`, SciPy or mpmath in float64. One contract test suite applies
   every rule of the specification to every head.
4. **Original units at the interface.** Targets, distribution parameters and predictions
   are in the units of `y`. Standardisation and target transforms happen inside the head,
   never in user code.
5. **Plain data, exact shapes.**
   - A head returns a plain `dict` of tensors and keeps no state besides its
     standardisation buffers.
   - Shapes must match exactly. There is no implicit broadcasting, and masks are boolean
     with `True` meaning observed.
6. **One code path for training and serving.** Serving methods use ONNX-compatible
   operations only, so the eager model and the exported graph run the same formulas.
   Exported graphs are deterministic: randomness enters as an explicit noise input.
7. **Errors that state the fix.** Every error message gives what was expected, what was
   received, and how to correct it.

The full rules are in [`SPEC.md`](SPEC.md). How to work on the repository, including the
checklist for adding a head, is in [`AGENTS.md`](AGENTS.md).

## Non-goals

- A general probabilistic programming language, or inference by MCMC. kleros provides
  output layers and losses for networks trained by gradient descent.
- A re-implementation of `torch.distributions`. It is the reference in the tests, and
  `head.to_torch(params)` converts to it.
- Support for frameworks other than PyTorch, or for `torch` versions before 2.14.

## Installation

From a clone of the repository (Python 3.11 or later, `torch >= 2.14`):

```bash
pip install -e .              # the library
pip install -e ".[export]"    # adds onnx, onnxscript, onnxruntime and scipy for ONNX export
pip install -e ".[dev]"       # every extra, plus the test, lint and docs tools
```

## Documentation

Build the documentation with:

```bash
sphinx-build -b html docs docs/_build/html
```

It has three parts:
- **API reference:** a page per namespace.
- **User guide:** choosing a head, standardisation, per-row statistics, training,
  quantiles, sampling, latent variables, serving, and the evaluation of every head.
- **Gallery:** complete examples, each comparing alternatives on one task.
