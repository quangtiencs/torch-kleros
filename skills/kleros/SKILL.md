---
name: kleros
description: Build, train and serve PyTorch models that predict a full probability distribution instead of a point value, with the torch-kleros library (import kleros). Use when a model needs predictive uncertainty, prediction intervals or quantiles, a likelihood (NLL) loss, heavy tails, counts, proportions, zeros, angles, correlated or multimodal targets, or an export of those predictions for serving (ONNX, torch.export .pt2, AOTInductor); or when code imports kleros or mentions distribution heads.
---

# kleros: distribution heads for PyTorch

A **head** is the last module of a network. It maps the raw outputs of a linear layer to the
**distribution parameters** of a family (for example `loc` and `scale` of a normal), returned as a
plain `dict` of tensors. The same head computes the loss, summaries, quantiles and samples, and
exports them as a deterministic ONNX graph.

```bash
pip install torch-kleros            # torch >= 2.14 only
pip install "torch-kleros[export]"  # adds onnx, onnxscript, onnxruntime for export_onnx
```

## Workflow

1. **Choose the head** from the target: see [choosing-a-head.md](references/choosing-a-head.md).
2. **Estimate the standardisation statistics** from training targets: `head.estimate_target_stats_(y_train)`.
3. **Size the projection from the head**: `proj = nn.Linear(n, head.input_size)`, then put the
   head last: `nn.Sequential(..., proj, head)`. Optionally `head.init_bias_(proj, ...)`.
4. **Train** with `kleros.losses.NLLLoss(head)`, or with `kleros.losses.CRPSLoss(head)`
   for `IndependentSplineQuantile` and, optionally, the other heads with a closed-form
   CRPS: see [training.md](references/training.md).
5. **Predict** with head methods on the params: see [predicting.md](references/predicting.md).
6. **Serve** with `kleros.serving.export_onnx` (any ONNX runtime) or
   `kleros.serving.export_pt2` (PyTorch, optionally compiled by AOTInductor): see
   [serving.md](references/serving.md).
7. **Evaluate** calibration and proper scores on held-out data with `kleros.metrics`
   (`pit`, `coverage`, `reliability`, ...), and recalibrate an overconfident Bernoulli or
   categorical head with `head.fit_temperature_(raw_val, y_val)`: see
   [evaluating.md](references/evaluating.md).

When an error appears, look it up in [errors.md](references/errors.md): every message says what
was expected and the fix.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x = torch.randn(512, 3)
y = 100 + 10 * (2 * x[:, :1] + 0.5 * torch.randn(512, 1))  # shape [N, 1]: event_shape=1

head = kleros.layers.IndependentNormal(event_shape=1)
head.estimate_target_stats_(y)  # the head standardises internally; never scale y yourself
proj = nn.Linear(32, head.input_size)
head.init_bias_(proj, loc=float(y.mean()), scale=float(y.std()))  # original units
model = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), proj, head)

loss_fn = kleros.losses.NLLLoss(head)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(200):
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)  # params and y both in original units
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    params = model(x[:5])  # {"loc": [5, 1], "scale": [5, 1]}
    mean = head.mean(params)  # [5, 1]
    interval = head.quantiles(params, (0.05, 0.95))  # [5, 1, 2]
    draws = head.sample(params, (100,))  # [100, 5, 1]
assert interval.shape == (5, 1, 2) and draws.shape == (100, 5, 1)
```

## Rules that are easy to get wrong

- **Shapes are exact.** `y` must be `[B..., *event_shape]`: with `event_shape=1`, `y` is `[B, 1]`,
  not `[B]`. Use `event_shape=()` for `y` of shape `[B]`. There is no implicit broadcasting.
- **Params are a plain dict**, not a `torch.distributions` object. Pass the dict to head methods
  and to `NLLLoss`. Call `head.to_torch(params)` only when a `torch.distributions` object is
  needed elsewhere.
- **Original units everywhere.** Targets, params, `init_bias_` values and every prediction are in
  the units of `y`. Never standardise, log-transform or rescale `y` by hand: the head does it
  (log-normal heads standardise `log y`; count and positive heads only rescale).
- **Epistemic uncertainty** (unknown inputs, sparse regions): make `proj` a
  `kleros.layers.BayesianLinear` and train with `kleros.losses.ELBOLoss`; see "Bayesian layers" in
  [training.md](references/training.md).
- **Rows with their own scale** (an exposure, a series' history, a group): pass
  `head(raw, target_loc=..., target_scale=...)` of shape `[B..., *event_shape]`, computed
  without the row's own target. See "Per-row statistics" in [training.md](references/training.md).
- **Nested sizes** (`MatryoshkaLinear`): its output has a nested dim before the features,
  like an ensemble's member dim; expand the target over it. See "Nested features" in
  [training.md](references/training.md).
- **Constructors are keyword-only**: `IndependentNormal(event_shape=1)`, not
  `IndependentNormal(1)`.
- **`mask` is bool, `True` = observed.** Masked targets may be NaN. `weight` and `mask` are
  per sample `[B...]` or per element `[B..., *event_shape]`.
- **Raw outputs are unconstrained.** The head applies the constraints (for example `scale > 0`);
  never add `softplus` or `exp` yourself.
- **The head is the last module** for `export_onnx`, and the model must return the params dict.
- **Precision**: heads compute in at least float32. Use `torch.autocast` for mixed precision,
  never `.half()` on the head.
- **Joint heads** (`MultivariateNormalTriL`, `MultivariateNormalLowRank`,
  `MixtureMultivariateNormalDiag`, `Dirichlet`) return a joint `log_prob` per vector; their
  `cdf`, `mean`, `stddev` and quantiles stay marginal, per element.

Every public name has a full docstring with the density, the meaning of each distribution
parameter, the quantile method and its accuracy: `help(kleros.layers.IndependentGamma)`.
