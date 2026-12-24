# Training

## Standardisation: `estimate_target_stats_`

Call it once, on the training targets, before training. It stores `target_loc` and
`target_scale` as buffers (saved in `state_dict` and baked into exported graphs). The network
then works in standardised units while every method of the head takes and returns original
units.

```python
import torch

import kleros

y = torch.tensor([[10.0, 200.0], [12.0, 260.0], [11.0, 230.0]])  # two targets per sample
head = kleros.layers.IndependentNormal(event_shape=2).estimate_target_stats_(y)
assert head.target_loc.shape == (2,)  # one statistic per target element
```

- Statistics are per element of `event_shape`, over every leading dim. NaNs and masked entries
  (`mask=`, bool, `True` = observed) are ignored.
- **Scale-only heads** (Gamma, Weibull, Poisson, negative binomial, zero-inflated, hurdle gamma)
  set `target_scale` to the mean of `y` and have no `target_loc`.
- **Heads without roles** (Beta, Bernoulli, Categorical, Dirichlet, von Mises) have no statistics;
  `estimate_target_stats_` raises `TypeError`. Skip it.
- **Extreme targets** (heavy tails, a Johnson SU or skewed family spanning orders of magnitude):
  `estimate_target_stats_(y, robust=True)` uses the median and `IQR / 1.349`, so a few extreme
  values cannot set the scale. Affine heads only; scale-only heads raise `TypeError`.
- To set statistics by hand, pass `target_loc=` / `target_scale=` to the constructor instead.

## Initialisation: `init_bias_`

Optional, but it speeds up training and avoids early NaNs on extreme targets. Values are in
**original units** and keyed by distribution-parameter name; `logits` names also accept a
probability alias (`probs=`, `gate_probs=`).

```python
import torch

import kleros

head = kleros.layers.IndependentZeroInflatedPoisson(event_shape=1)
head.estimate_target_stats_(torch.tensor([[0.0], [3.0], [0.0], [5.0]]))
proj = torch.nn.Linear(16, head.input_size)
head.init_bias_(proj, gate_probs=0.5, rate=4.0)  # half zeros, mean 4 otherwise
```

- Call it after `estimate_target_stats_`. Unnamed distribution parameters keep their bias.
- `zero_weight=True` also zeroes the matching weight rows, so the head starts exactly there.
- With `nn.LazyLinear`, run one forward pass first.

## The loss: `kleros.losses.NLLLoss`

```python
import torch

import kleros

head = kleros.layers.IndependentStudentT(event_shape=3, df=4.0)
loss_fn = kleros.losses.NLLLoss(head)  # reduction="mean", validate=True
params = head(torch.randn(8, head.input_size))
y = torch.randn(8, 3)
y[0, 1] = float("nan")  # a missing target
mask = ~torch.isnan(y)
weight = torch.rand(8)  # per sample; per element [8, 3] also works
loss = loss_fn(params, y, weight=weight, mask=mask)
```

- `reduction="mean"` divides by the **number of samples**, even with weights (not by the sum of
  the weights). `"sum"` and `"none"` (per sample, `[B...]`) are available.
- Masked targets may be NaN; they never produce NaN gradients.
- `validate=True` checks eagerly that observed targets are in the support and names the bad
  positions. On the first call it also warns if the targets are far from order one in
  standardised units (spread outside `[1e-3, 1e3]`): almost always a missing
  `head.estimate_target_stats_(y_train)`. Without statistics a head uses 0 and 1, which is
  right only for targets of order one and for latent heads. Pass `validate=False` under
  `torch.compile(fullgraph=True)`; it turns off both checks.
- `head.nll(params, y)` is the unmasked, unweighted NLL per sample, for evaluation.
- **Joint heads**: one term per vector. A per-element mask gives the exact marginal of the
  observed elements (`AnyOrderCategorical`: the chain of its conditionals over the observed
  labels, whose marginal has no closed form); weights must be constant within a vector.

## The CRPS loss: `kleros.losses.CRPSLoss`

The continuous ranked probability score is a proper scoring rule on the whole cdf, in the
units of the target. `CRPSLoss(head)` takes every head whose catalog row says CRPS yes
(`head.has_crps`): every `Independent*` head of a real, positive, bounded, count or
ordinal target except `IndependentJohnsonSU`, `IndependentStudentTLearnedDf`,
`IndependentStable`, `IndependentMixtureLogistic`, `IndependentMixtureStudentT` and the
right-censored heads. On counts and ordered classes it is the ranked probability score, `sum_k (F(k) - 1{y <=
k})^2`; for `IndependentVonMises` it is the circular score `E d(X, y) - E d(X, X') / 2`
with `d` the arc distance, whose gradient in `y` is also bounded by 1.

It is the only loss of `IndependentSplineQuantile`, which predicts quantiles and whose
density is a step function that maximum likelihood cannot fit: `NLLLoss(head)` raises
`TypeError`.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x = torch.randn(512, 3)
y = 100 + 10 * (x[:, :1] + torch.randn(512, 1).exp())  # skewed noise, shape [N, 1]

head = kleros.layers.IndependentSplineQuantile(event_shape=1)  # 19 knots, 21 raw values
head.estimate_target_stats_(y)
model = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, head.input_size), head)

loss_fn = kleros.losses.CRPSLoss(head)  # same reduction, weight, mask, validate as NLLLoss
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(200):
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()

with torch.no_grad():
    params = model(x[:5])
    interval = head.quantiles(params, (0.05, 0.5, 0.95))  # closed form, never crossing
    score = head.crps(params, y[:5])  # per element, in the units of y
assert interval.shape == (5, 1, 3) and bool((interval.diff(dim=-1) > 0).all())
assert score.shape == (5, 1)
```

For the other heads it replaces `NLLLoss` line for line:

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x = torch.randn(512, 3)
y = 100 + 10 * (x[:, :1] + torch.randn(512, 1))
y[::20] += 300 * torch.randn(26, 1)  # 5 % of the targets are far out

head = kleros.layers.IndependentNormal(event_shape=1)
head.estimate_target_stats_(y)
model = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, head.input_size), head)

loss_fn = kleros.losses.CRPSLoss(head)  # instead of kleros.losses.NLLLoss(head)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(200):
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()

with torch.no_grad():
    scale = head.stddev(model(x))
assert scale.shape == (512, 1)
```

**`NLLLoss` or `CRPSLoss`?** Both are proper, so both recover the true distribution when
the family contains it. Measured on synthetic tasks with known quantiles (design 0011;
quantile error in units of the interquartile range, 0.05 to 0.95):

| Training data | `NLLLoss` | `CRPSLoss` | Use |
|---|---|---|---|
| from the head's own family (10 heads) | 1 | 1.05 times the error | `NLLLoss` |
| 5 % of the targets far out, `IndependentNormal` | 1.02 | 0.065 | `CRPSLoss`, or a heavier-tailed head |
| the same, `IndependentStudentT(df=3)` | 0.110 | 0.110 | either: the family absorbs them |
| heavy-tailed noise, `IndependentNormal` | 0.216 | 0.093 | `CRPSLoss` for the centre; but its extreme quantiles (0.01, 0.99) are twice as far off and its 90 % interval covers 87 % |

- The gradient of the score in `y` is bounded by 1; that of the NLL grows with the
  distance of `y`. This is why distant targets widen an NLL fit and not a CRPS fit. The
  CRPS fits the centre and weighs the tails less: check the coverage of the intervals you
  serve.
- A heavier-tailed head with `NLLLoss` is the first choice when you can change the head;
  `CRPSLoss` when you cannot (the served contract is a mean and a standard deviation), or
  when no family fits.
- The loss is in **standardised units**: each element's score is divided by the head's
  `target_scale` (by `exp(target_loc) * target_scale` for `IndependentLogNormal`,
  `IndependentMixtureLogNormal` and `IndependentHurdleLogNormal`, whose statistics describe
  `log y`), so elements with large units do not dominate. `head.crps`
  returns original units. With per-row statistics pass `weight=1 / target_scale` of each
  row.
- The numbers of the two losses are not comparable: compare models by `head.crps` or
  `head.nll` on held-out data, the same one for every model.
- A head without `head.has_crps` raises `NotImplementedError`, which names `NLLLoss` or
  `ELBOLoss`. For such a head the score can be estimated from samples (the message of
  `head.crps` gives the formula), at two to three times the cost and with more noise; the
  estimate does not converge for a distribution without a mean.
- Cost of the loss and its gradient, per 4000 elements on one thread: the same as the NLL
  (0.1 ms) for the normal, Laplace, logistic, Cauchy and asymmetric Laplace heads; 0.5 to
  2.4 ms for Gumbel, the normal mixture, censored normal and log-normal; 0.65 ms for
  `IndependentStudentT` (its incomplete beta function has a Chebyshev form); 7 ms for
  gamma, which pays one incomplete gamma function per element. Measured against their own NLL: less for the ordinal head; 3 to 4 times
  for the discrete Laplace, beta-binomial, Poisson and skew Student's t heads (2.6 for
  the binomial, 2.7 for the truncated normal with two bounds); 7 to 11 times for the
  zero-inflated Poisson, truncated normal with one bound and Laplace mixture heads; 20 to 40 times for the negative binomial, beta, zero-one inflated
  beta, hurdle, zero-inflated negative binomial and von Mises heads; about 75 times
  for `IndependentMixtureLogNormal` and 100 times for `IndependentWeibull`.
- `IndependentStudentT` needs `df > 1/2` and `IndependentSkewStudentT` `df > 1`.
  `IndependentCauchy` has a finite score although it has no mean; the score of
  `IndependentLevy` is infinite, so it has no `crps` and trains with `NLLLoss`.
- `IndependentBetaBinomial`'s score is NaN where `total_count > max_total_count`, as its
  cdf.
- There is no ELBO with the CRPS: do not combine it with Bayesian layers.
- `IndependentSplineQuantile`: evaluate with `head.crps(params, y).mean()` or the coverage
  of its quantiles; `head.nll` works too, but penalises the step density.

## Per-row statistics: exposure, history, groups

When a row's scale or offset is **known before its target**, pass it to the head's `forward`
instead of letting the network learn it: `head(raw, target_loc=..., target_scale=...)`, tensors
of exactly `[B..., *event_shape]`, in place of the buffers. Each replaces only its own buffer.
Params come back in original units, so the loss, predictions and export are unchanged; each
statistic becomes a named input of the exported graph. The model needs its own `forward`
(`nn.Sequential` passes one input).

**Leakage rule: compute a per-row statistic only from what is known when predicting that row**
(its inputs, and training data only), and the same way in training and serving. `forward`
takes no target, so the head itself cannot leak.

| Source | Safe | Leaks the target |
|---|---|---|
| exposure (years in force, population, impressions) | pass it as an input | - |
| history window of a time series | window built within each series, ending before the target | window that includes the target time, or slides across series |
| group table (shop, sensor) | out of fold for training rows, all training rows for serving, global stats for small or unseen groups | estimated on all data, or in sample |
| baseline model | out-of-fold predictions | in-sample predictions |
| the row's own target | - | always (`target_scale = y.abs()`) |

**Exposure** (a count model; the exposure is an input, never a divisor of `y`):

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x, exposure = torch.randn(256, 3), torch.rand(256) * 2 + 0.1  # years in force
y = torch.poisson(0.3 * torch.exp(0.5 * x[:, 0]) * exposure)  # whole counts, shape [B]
claim_rate = y.sum() / exposure.sum()  # from the training split only


class ClaimsModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = kleros.layers.IndependentPoisson().estimate_target_stats_(y)
        self.body = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, self.head.input_size))
        self.register_buffer("claim_rate", claim_rate)

    def forward(self, x: torch.Tensor, exposure: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.body(x), target_scale=self.claim_rate * exposure)


model = ClaimsModel()
loss = kleros.losses.NLLLoss(model.head)(model(x, exposure), y)
loss.backward()
one = model(x[:1], torch.tensor([0.5]))  # one new policy, six months
assert model.head.mean(one).shape == (1,)
```

**History window** (standardise each row by its own past; fall back to the buffers for short
histories; reduce over time `-1`, never over the batch):

```python
import torch
import torch.nn as nn

import kleros

past, n_observed = 1e3 * torch.rand(64, 28), torch.randint(1, 29, (64,))  # before the target
y = 1e3 * torch.rand(64, 1)
head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y)
body = nn.Linear(28, head.input_size)

loc = past.mean(-1, keepdim=True)  # [B, 1]: within each row
scale = past.std(-1, keepdim=True).clamp(min=1e-3)
short = (n_observed < 7)[:, None]
loc = torch.where(short, head.target_loc, loc)
scale = torch.where(short, head.target_scale, scale)
params = head(body((past - loc) / scale), target_loc=loc, target_scale=scale)
assert params["loc"].shape == (64, 1)
```

Build the windows per series (`groupby(series)` then `unfold`), never by sliding over all
series concatenated.

**Group table** (out of fold for training rows; id `G` is the fallback for unseen groups):

```python
import torch
import torch.nn as nn

import kleros

G = 10
g_train = torch.randint(0, G, (500,))
y_train = (10.0 ** torch.arange(G))[g_train, None] * (1 + 0.1 * torch.randn(500, 1))
head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
body = nn.Linear(3, head.input_size)


def group_table(y, group, loc0, scale0, min_count=20):
    n = torch.zeros(G + 1).index_add_(0, group, torch.ones_like(y[:, 0]))
    mean = torch.zeros(G + 1).index_add_(0, group, y[:, 0]) / n.clamp(min=1)
    dev2 = (y[:, 0] - mean[group]) ** 2  # centred
    std = (torch.zeros(G + 1).index_add_(0, group, dev2) / n.clamp(min=1)).sqrt()
    own = (n >= min_count) & (std > 0)
    return torch.where(own, mean, loc0)[:, None], torch.where(own, std, scale0)[:, None]


loc0, scale0 = head.target_loc, head.target_scale
fold = torch.randint(0, 5, (500,))
loc_tr, scale_tr = torch.empty_like(y_train), torch.empty_like(y_train)
for k in range(5):  # a training row's statistics never contain its own target
    out = fold != k
    loc_k, scale_k = group_table(y_train[out], g_train[out], loc0, scale0)
    loc_tr[~out], scale_tr[~out] = loc_k[g_train[~out]], scale_k[g_train[~out]]
table_loc, table_scale = group_table(y_train, g_train, loc0, scale0)  # for serving

params = head(body(torch.randn(500, 3)), target_loc=loc_tr, target_scale=scale_tr)
g = torch.where(torch.tensor([3, 99]) < G, torch.tensor([3, 99]), G)  # id 99 is unseen
served = head(body(torch.randn(2, 3)), target_loc=table_loc[g], target_scale=table_scale[g])
assert torch.equal(table_loc[G], loc0)  # the fallback row holds the global statistics
```

- Scale-only heads take `target_scale` only. Values are not checked: pass a positive, finite
  `target_scale`.
- Still call `estimate_target_stats_`: the buffers are the fallback, and `NLLLoss`'s scale
  check and `init_bias_` use them, never the per-row statistics.
- Export with `input_names=("x", "exposure")` (or `"past"`, `"group"`, ...).

## Bayesian layers: epistemic uncertainty

A head models the noise of the data (aleatoric). A Bayesian layer keeps a posterior over its
weights, so predictions averaged over weight samples spread out where the data is scarce
(epistemic). The cheapest form is a **Bayesian last layer**: replace only `proj`.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x, y = torch.randn(256, 4), torch.randn(256, 1)
head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y)
proj = kleros.layers.BayesianLinear(in_features=32, out_features=head.input_size)
model = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), proj, head)

loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y))  # NLL + KL / num_train
loss = loss_fn(model(x), y)  # training mode: sampled pre-activations
loss.backward()

model.eval()  # posterior mean: deterministic, exports as a plain network
params = kleros.infer.mc_predict(model, x[:5], num_samples=50)  # {"loc": [50, 5, 1], ...}
draws = head.sample(params, (10,))  # [10, 50, 5, 1]: the predictive distribution
epistemic = params["loc"].std(0)  # spread across weight samples
assert draws.shape == (10, 50, 5, 1) and epistemic.shape == (5, 1)
```

- `num_train` is the training-set size, not the batch size. `kl_weight` below 1 for the first
  epochs (KL warm-up) helps the fit; it rises to 1.
- Use `kleros.infer.mc_sample(model)` as a context to sample in `eval` mode.
- Convolutions: `kleros.layers.BayesianConv1d` / `BayesianConv2d` take the arguments of
  `nn.Conv1d` / `nn.Conv2d` as keywords (`in_channels=`, `out_channels=`, `kernel_size=`, ...).
- Categorical inputs: `kleros.layers.BayesianEmbedding(num_embeddings=, embedding_dim=)`;
  rare categories keep a wide posterior.
- Every layer Bayesian with little data underfits (the prior dominates): prefer the last
  layer, fewer units, or KL warm-up. Mean-field posteriors understate the uncertainty
  between clusters of data; treat the spread as a lower bound.

## Variational last layers: epistemic uncertainty from one pass

A last-layer head owns the last linear layer and a Gaussian posterior over it, and integrates
over it in closed form: no weight samples in training or prediction, and the exported graph
serves the epistemic uncertainty. It replaces `proj` and the head, and takes the features.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x, y = torch.randn(256, 4), torch.randn(256, 1)
head = kleros.layers.VariationalRegressionNormal(in_features=32, event_shape=1)
head.estimate_target_stats_(y)
model = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), head)

loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y))  # NLLLoss refuses it
loss_fn(model(x), y).backward()

params = model(x[:5])  # loc, noise_scale, epistemic_scale: one deterministic pass
interval = head.quantiles(params, (0.05, 0.95))  # predictive, both uncertainties
epistemic = head.epistemic_stddev(params)  # grows away from the training features
assert interval.shape == (5, 1, 2) and epistemic.shape == (5, 1)
```

- `prior_scale=None` (`1/sqrt(in_features)`) assumes features of order 1 per dimension; the
  first loss call warns otherwise and suggests a value.
- `head.fit_posterior_(batches)` sets the posterior to the optimum of the bound for the
  given features: `model.eval()`, then under `torch.no_grad()`
  `head.fit_posterior_([(backbone(x_train), y_train)])` (or a generator over a loader; it
  is read once). Optional after training (a small gain), and the way to fit the head when
  the features are fixed (random Fourier features, a frozen backbone), where Adam is slow.
  It adds no parameter; masks work as in the loss. Not during training.
  - `VariationalRegressionNormal` (and `SparseGPRegressionNormal` below): closed form;
    `num_train` and `kl_weight` are those of `ELBOLoss`. `fit_noise=True` also sets the
    noise: use it for fixed features, since on a backbone trained with the head it
    shrinks the noise.
  - `VariationalRegressionStudentT`: the same, with the head's own `num_train` and
    `kl_weight` (no such arguments); `fit_noise=True` includes the Gamma prior.
  - `VariationalDiscriminativeClassificationCategorical` (and
    `SparseGPClassificationCategorical` below): `num_train`, `kl_weight`, `max_iter=1000`,
    `tol=1e-9`; majorize-minimize steps that never raise the bound, 15 to 40 usually; it
    keeps the batch features for the call and warns if `max_iter` is reached.
  - `VariationalGenerativeClassificationCategorical` has none: train it with `ELBOLoss`.
- `VariationalRegressionStudentT(in_features=, num_train=)`: also integrates over the noise
  level; its `df` is about `num_train`, so it pays off for small data sets only.
- Classification: `kleros.layers.VariationalDiscriminativeClassificationCategorical`
  (`epistemic_stddev` as an out-of-distribution score, with 64+ features) or
  `kleros.layers.VariationalGenerativeClassificationCategorical`, whose
  `estimate_feature_density_([(features, labels)])` after training enables
  `feature_log_density`, the best out-of-distribution score of design 0002. `probs` and
  `mode` work without it.

## Sparse GP last layers: an out-of-distribution score

A sparse GP head replaces the last layer by a Gaussian process on the features. Its
uncertainty grows with the distance from the nearest training features, also between
clusters, and it serves `ood_score` in `[0, 1]` (0 on the data, 1 far from it) from one
deterministic pass. Put spectral layers in the backbone (next section), so that distances
between inputs survive into the features.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x, y = torch.randn(256, 4), torch.randn(256, 1)
backbone = nn.Sequential(
    kleros.layers.SpectralLinear(in_features=4, out_features=32, coeff=0.95), nn.ReLU()
)
head = kleros.layers.SparseGPRegressionNormal(in_features=32, event_shape=1, num_inducing=20)
head.estimate_target_stats_(y)
with torch.no_grad():
    head.init_inducing_(backbone(x))  # inducing points: random training features
model = nn.Sequential(backbone, head)

loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y))
loss_fn(model(x), y).backward()

params = model.eval()(x[:5])  # loc, noise_scale, epistemic_scale, ood_score
score = head.ood_score(params)  # [5]: compare it within one model
assert score.shape == (5,) and head.quantiles(params, (0.05, 0.95)).shape == (5, 1, 2)
```

- `init_inducing_` is required: without it the inducing points lie far from the features
  and the head cannot fit (the first loss warns). `num_inducing=50` is the default.
- Both heads have `fit_posterior_` too (see the variational section): after training it
  sets `q(u)` and the constant, in closed form for regression and by majorize-minimize
  steps for classification (`expected_nll="jensen"` only; `"delta"` raises); the inducing
  points and the kernel's hyper-parameters stay as trained.
- `kernel="rbf"` is the default and fits smooth functions best. `kernel="matern52"` or
  `"matern32"` (twice or once differentiable) fit a function with kinks better and keep
  the spread higher between clusters of data; both classification and regression heads
  take it.
- Choose a threshold for `ood_score` on validation data; its scale depends on the learned
  lengthscale, so compare scores within one model.
- Serve it with `kleros.serving.export_onnx(model, x[:2], path, summaries=("mean",
  "ood_score"))`: the exporter turns the Cholesky factor into a constant.

For classes, `SparseGPClassificationCategorical` serves the entropy of its prediction and,
after training, the fitted density of the features: low density means an unfamiliar input,
high density with high entropy an ambiguous one.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x, y = torch.randn(256, 4), torch.randint(0, 3, (256,))
backbone = nn.Sequential(
    kleros.layers.SpectralLinear(in_features=4, out_features=32, coeff=0.95), nn.ReLU()
)
head = kleros.layers.SparseGPClassificationCategorical(
    in_features=32, num_categories=3, num_inducing=20  # expected_nll="jensen" by default
)
with torch.no_grad():
    head.init_inducing_(backbone(x))
model = nn.Sequential(backbone, head)
kleros.losses.ELBOLoss(head, model, num_train=len(y))(model(x), y).backward()

model.eval()
with torch.no_grad():
    head.estimate_feature_density_([(backbone(x), y)])  # after training, on training data
    params = model(x[:5])
unfamiliar = head.feature_log_density(params)  # [5], lower = further from the data
ambiguous = head.entropy(params)  # [5], in [0, log 3]
assert unfamiliar.shape == ambiguous.shape == (5,)
```

- `expected_nll="jensen"` favours the density score, `"delta"` the entropy; prediction and
  export are the same.
- Fit the density again whenever the backbone changes; `feature_log_density` raises until
  it is fitted, and is NaN in training mode.

The raw scores depend on the model (its lengthscale, its density), so a threshold chosen
for one model does not transfer. `ood_rank` ranks the score against held-out validation
data instead, the same way for both heads:

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x, y, x_val = torch.randn(256, 4), torch.randn(256, 1), torch.randn(128, 4)
backbone = nn.Sequential(
    kleros.layers.SpectralLinear(in_features=4, out_features=32, coeff=0.95), nn.ReLU()
)
head = kleros.layers.SparseGPRegressionNormal(in_features=32, event_shape=1, num_inducing=20)
with torch.no_grad():
    head.init_inducing_(backbone(x))
    # ... train, then on validation features, not training features:
    head.estimate_ood_reference_(backbone(x_val))  # the classifier: after estimate_feature_density_
model = nn.Sequential(backbone, head).eval()
rank = head.ood_rank(model(x[:5]))  # [5] in [0, 1]; > 0.99: more unfamiliar than 99 % of x_val
assert rank.shape == (5,)
```

- The classifier ranks `-feature_log_density`, the regression head `ood_score`.
- Estimate the reference again whenever the model or the density changes;
  `estimate_feature_density_` drops it.

## Spectral layers: distance-preserving backbones

A network can map unfamiliar inputs onto familiar features (feature collapse); a head on
those features is then confident everywhere. Spectral layers are drop-in replacements that
divide their weight by `max(1, σ / coeff)`, `σ` being their Lipschitz constant. In residual
blocks `x + f(x)` with `coeff < 1`, inputs far apart stay far apart in the features.

```python
import torch
import torch.nn as nn

import kleros


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = kleros.layers.SpectralLinear(in_features=width, out_features=width, coeff=0.95)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.relu(self.linear(x))  # slope between 0.05 and 1.95


torch.manual_seed(0)
head = kleros.layers.IndependentNormal(event_shape=1)
model = nn.Sequential(
    kleros.layers.SpectralLinear(in_features=4, out_features=64, coeff=0.95),
    Block(64),
    Block(64),
    nn.Linear(64, head.input_size),
    head,
)
params = model(torch.randn(8, 4))  # training mode: one power-iteration step per layer
model.eval()  # deterministic, exports like the plain layers
assert params["loc"].shape == (8, 1)
```

- `coeff` is required: below 1 (0.95) in fully connected residual networks; deep
  convolutional networks keep their accuracy with about 3, where the lower bound is only
  empirical.
- `kleros.layers.SpectralConv2d` (and `SpectralConv1d`) take the arguments of `nn.Conv2d` as
  keywords plus `input_size=`, the spatial size of their inputs: the operator norm depends
  on it, and other sizes raise.
- `kleros.layers.SpectralBatchNorm2d(num_features=, coeff=)` bounds the slope of the
  `eval`-mode map; `momentum=None` is not supported.
- `kleros.layers.AOLLinear`, `AOLConv1d` and `AOLConv2d` (almost-orthogonal layers) take
  the arguments of the plain layer, except `padding_mode`, string paddings, `device` and
  `dtype`, plus `coeff=1.0` and `weight_init` (below). They rescale each input column of
  the weight by a closed form instead: the bound holds for every weight, at every step,
  and for a convolution on inputs of every size (no `input_size`), in exact arithmetic:
  in float16 or bfloat16, and under `torch.autocast` to either even with float32
  weights, the rounded weight can exceed `coeff` slightly, so certify with float32
  weights and autocast off. No buffers, the same in `train` and `eval`. The bound is
  hard, so keep their orthogonal start; there is no batch-normalisation counterpart.
- `weight_init` sets the start of an AOL layer with fewer outputs than inputs; when the
  layer does not narrow, the three choices are the same draw. Choose by where the network
  narrows:
  - several narrowing layers in a row (784 → 512 → 256 → 128 → 64 → 10): try
    `weight_init="repeated"` on each of them, the last included, and compare it with the
    default on held-out data. `"orthogonal"` (default) starts a random draw below
    `coeff` (about `0.6 · coeff` for 64 → 16), the shrinking compounds, and no later
    layer can scale the signal up by more than its `coeff`; `"repeated"` starts each at
    `coeff` (up to `ε`). In design 0030 it gained 2 to 5 points of accuracy and
    certified accuracy in a classifier on FashionMNIST, but in a regression through
    three narrowing layers it fit faster and reached no better test NLL.
  - a backbone that keeps its width and narrows only at the last layer (64 → 2 or
    16 → 2 logits): keep the default. There the tight starts gained nothing in one
    network of design 0030 and lost about 20 points of certified accuracy in another.
  - `"balanced"` is `"repeated"` without unused directions; it gained nothing over it.
  - Do not add `nn.LayerNorm` or `nn.BatchNorm*` to an AOL network: they break the
    bound. `kleros.layers.SpectralBatchNorm1d` keeps it for the `eval`-mode map, but
    with `coeff <= 1` it can only shrink, so it cannot undo a contracting start either.

```python
import torch
import torch.nn as nn

import kleros

dims = [784, 512, 256, 128, 64, 10]  # narrows at every layer: start each one tight
layers = [
    kleros.layers.AOLLinear(in_features=a, out_features=b, weight_init="repeated")
    for a, b in zip(dims[:-1], dims[1:])
]
net = nn.Sequential(*layers)  # put a 1-Lipschitz activation, such as MaxMin, between them
assert net(torch.randn(2, 784)).shape == (2, 10)
```

```python
import torch

import kleros

layer = kleros.layers.AOLConv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1, coeff=0.95)
assert layer(torch.randn(2, 3, 16, 16)).shape == (2, 8, 16, 16)
assert layer(torch.randn(2, 3, 9, 12)).shape == (2, 8, 9, 12)  # any input size
```

- Spectral and almost-orthogonal layers give no uncertainty on their own: they keep the
  features informative for a head whose uncertainty grows with the distance from the
  training features.

## Random Fourier features: an approximate Gaussian process

`kleros.layers.RandomFourierFeatures` maps its input to cosines and sines of fixed random
projections; the inner product of two outputs estimates the RBF kernel of the two inputs
(Rahimi and Recht 2007), or a Matérn kernel with `kernel="matern52"` or `"matern32"`. A
`Variational*` head on top is then an approximate
Gaussian process on the features, with no inducing points and a graph of `MatMul`, `Cos`
and `Sin`.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x, y = torch.randn(256, 4), torch.randn(256, 1)
backbone = nn.Sequential(nn.Linear(4, 32), nn.SiLU())
features = kleros.layers.RandomFourierFeatures(in_features=32, out_features=128)
with torch.no_grad():
    features.estimate_lengthscale_(backbone(x))  # the inputs of the layer, training rows
head = kleros.layers.VariationalRegressionNormal(
    in_features=128, event_shape=1, prior_scale=1.0  # the outputs have norm 1
)
head.estimate_target_stats_(y)
model = nn.Sequential(backbone, features, head)

loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y))
loss_fn(model(x), y).backward()

phi = features(backbone(x[:5]))
assert phi.shape == (5, 128) and torch.allclose(phi.norm(dim=-1), torch.ones(5))
assert [name for name, _ in features.named_parameters()] == ["lengthscale_rho"]
```

- **`prior_scale=1.0` on the head.** Every output of the layer has norm 1, so weights
  `N(0, 1)` give a prior of one target spread. The head's default assumes features of order
  1 each and warns on the first loss.
- **A lengthscale is required**: `lengthscale=` in the constructor, or
  `estimate_lengthscale_(features)` on the tensor the layer will receive (the mean distance
  between training rows; it also centres the inputs). `forward` raises without one. For
  inputs in well-separated clusters the mean distance is too long: pass a shorter
  `lengthscale=`.
- **The frequencies are never trained** (they are buffers, saved in the `state_dict`);
  only the lengthscale is. Freeze it with `features.lengthscale_rho.requires_grad_(False)`.
  They are orthogonal within each block of `in_features` rows, which lowers the error of
  the kernel estimate at no cost in the graph.
- **`kernel="rbf"` is the best default here.** The Matérn kernels need more outputs for the
  same kernel error (about twice as many at 8 input dims, more in higher dims), and in design 0014 they fitted better only on raw
  inputs in one dim.
- **Inputs on one scale.** The kernel has one lengthscale for all input dims: standardise
  raw columns first, as for any network. Behind a backbone nothing is needed.
- **Limits.** `out_features` bounds the directions of uncertainty: with far more training
  rows than outputs, the epistemic spread shrinks everywhere, also far from the data. For an
  out-of-distribution score use a `SparseGP*` head, whose spread returns to the prior away
  from the data. On raw low-dimensional inputs the head trains slowly: for regression, set
  the lengthscale and fit the head with `head.fit_posterior_([(features(x), y)])` instead
  (`fit_noise=True` for regression); a sparse GP head also trains much faster.

## Numerical embeddings: tabular backbones

For numerical columns of a table, an embedding in front of the MLP maps each feature to a
vector, so that the MLP fits targets that change quickly or abruptly with one feature
(Gorishniy et al. 2022, ported from `rtdl_num_embeddings`). Each layer takes
`[B..., num_features]` and returns `[B..., num_features, embedding_dim]`; flatten it and
size the next layer with `embeddings.output_shape.numel()`.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x_train = torch.rand(512, 3)
y_train = torch.sin(12 * x_train[:, :1]) + 0.1 * torch.randn(512, 1)
x_std = (x_train - x_train.mean(0)) / x_train.std(0)  # standardise inputs, as for any MLP

embeddings = kleros.layers.PiecewiseLinearEmbeddings(num_features=3, embedding_dim=12)
embeddings.estimate_bins_(x_std)  # quantile bins from training rows only, once
head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
model = nn.Sequential(
    embeddings,  # [B, 3] -> [B, 3, 12]
    nn.Flatten(),  # -> [B, 36]
    nn.Linear(embeddings.output_shape.numel(), 64),
    nn.ReLU(),
    nn.Linear(64, head.input_size),
    head,
)
loss = kleros.losses.NLLLoss(head)(model(x_std), y_train)

fresh = kleros.layers.PiecewiseLinearEmbeddings(num_features=3, embedding_dim=12)
fresh.load_state_dict(embeddings.state_dict())  # the bins are buffers: a new layer loads them
assert torch.equal(fresh(x_std[:4]), embeddings(x_std[:4]))
```

- `kleros.layers.PiecewiseLinearEmbeddings` (defaults `version="B"`, `activation=False`) is
  the first choice; its `forward` and any export raise until `estimate_bins_` has run or a
  `state_dict` with bins is loaded. Only quantile bins: no tree-based bins.
- `kleros.layers.PeriodicEmbeddings(num_features=, lite=)` needs no bins; `lite=True` is
  lighter. Tune `frequency_init_scale` on a log scale from the default 0.01 up to about 1;
  too large hurts more than too small.
- `kleros.layers.LinearReLUEmbeddings` is the lightest; `kleros.layers.PiecewiseLinearEncoding`
  has no weights and returns `[B..., num_features * num_bins]`.
- Not for categorical or binary columns: embed only the numerical ones and concatenate.

## TabM: an ensemble backbone for tables

`kleros.layers.TabMBackbone` holds `k` MLPs (members) that share most of their weights
(TabM, Gorishniy et al. 2025, ported from `tabm`): `[B, in_features]` becomes
`[B, k, hidden_size]`. `kleros.layers.LinearEnsemble` is the output layer of each member,
so the head returns params `[B, k, ...]`: one distribution per member, whose disagreement is
the epistemic uncertainty. Defaults (`ensemble_size=32`, `num_layers=3`, `hidden_size=512`,
`dropout=0.1`, ReLU, `sharing="batch"`) are the authors'.

**Train each member on its own loss: the loss is the mean of the member losses, never the
loss of the averaged prediction** (averaged probabilities, mixture density, averaged mean).
The latter makes the members compensate for each other and destroys their disagreement.

`kleros.layers.EnsembleAverageDistribution(member=head, ensemble_size=k)` ends the model:
its methods and the exported graph give the average distribution of the members,
`p(y | x) = (1/k) Σ_i p_i(y | x)`. It is never trained: every loss raises `TypeError` for
it. The loss takes `head.member` and `head.member_target(y)` (`[B, *E]` → `[B, k, *E]`),
which is the mean of the member losses with `reduction="mean"`.

```python
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x_train, y_train = torch.randn(256, 6), torch.randn(256, 1)
k = 8
member = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=k)
backbone = kleros.layers.TabMBackbone(in_features=6, ensemble_size=k, hidden_size=32)
proj = kleros.layers.LinearEnsemble(
    in_features=backbone.hidden_size, out_features=head.input_size, ensemble_size=k
)
head.init_bias_(proj, loc=0.0, scale=1.0)  # the member's; the same start in every member
model = nn.Sequential(backbone, proj, head)
loss_fn = kleros.losses.NLLLoss(head.member)  # NLLLoss(head) raises TypeError

params = model(x_train)  # the member's params, [B, k, 1] each
loss = loss_fn(params, head.member_target(y_train))  # RIGHT: the mean of the member losses
loss.backward()

model.eval()
with torch.no_grad():  # evaluate and early-stop the ensemble: the average distribution
    params = model(x_train)
    ensemble_nll = head.nll(params, y_train).mean()
    mean = head.mean(params)  # [B, 1]
    noise, epistemic = head.noise_stddev(params), head.epistemic_stddev(params)
    upper = head.quantile(params, 0.95)  # quantile of the average, not mean of quantiles

kleros.layers.select_members_(model, [0, 3, 5])  # optional, after training: 3 members
assert head.ensemble_size == 3 and model(x_train)["loc"].shape == (256, 3, 1)
```

- `head.log_prob` and `head.nll` warn in training mode when their params require
  gradients: a loss built on them trains the members as one mixture.
- An `IndependentMixture*` head behind `LinearEnsemble` is not an ensemble; use
  `EnsembleAverageDistribution` with the one-component member.
- Members: categorical, ordinal, Bernoulli, histogram, normal, Laplace, logistic,
  log-normal, Student's t, the `IndependentMixture*` heads, `MixtureMultivariateNormalDiag`
  and the multivariate normal and Student's t heads. `noise_stddev` and
  `epistemic_stddev` exist where the member has `mean` and `stddev`
  (`stddev² = noise_stddev² + epistemic_stddev²`); label members serve `probs` and `mode`.
- Separately trained models (a deep ensemble) combine only for evaluation and serving:
  stack their raw outputs into `[B, k, input_size]` before the head. They need the same
  member configuration and the same target statistics.
- `epistemic_stddev` of TabM is smaller than that of separate models; check interval
  coverage on held-out rows.
- Behind numerical embeddings: `nn.Flatten(-2)` and
  `TabMBackbone(in_features=F * d, feature_sizes=d)`, so each feature gets one random start
  scale per member.
- `per_member_batches=True`: in training mode the input is `[B, k, in_features]`, one batch
  per member (`idx = torch.stack([torch.randperm(N) for _ in range(k)], 1)`, then
  `x[idx[i:i + B]]`, `y[idx[i:i + B]]`), and `y[idx]` is already the member target; in
  eval mode `[B, in_features]`.
- `select_members_(model, indices)` slices every `TabMBackbone` and `LinearEnsemble` with the
  same indices and sets `ensemble_size` of the head. Optional; pick the indices on held-out
  validation rows, never training rows.
- `sharing="mini"` is lighter (TabM-mini); `activation` also takes `"leaky_relu"`, `"gelu"`,
  `"silu"` for experiments.
- Without `EnsembleAverageDistribution` (the member head last), the exported model returns
  per-member summaries `[B, k, ...]`.

## Latent variables (VAE)

The encoder of a VAE ends in a head for the code `z`; the decoder ends in a head for the data.
The latent head takes **no** `estimate_target_stats_` (no observed target: the prior fixes its
scale); the decoder's head does. `head.kl_divergence(p, q)` is closed form for the heads whose
catalog row says KL yes; with `rsample` they can be latents (normal, both multivariate normals,
Dirichlet, gamma, beta, ...).

```python
import torch
import torch.nn as nn

import kleros

x = torch.randn(256, 8) * 3 + 10
latent = kleros.layers.IndependentNormal(event_shape=2)
encoder = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, latent.input_size), latent)
data_head = kleros.layers.IndependentNormal(event_shape=8).estimate_target_stats_(x)
decoder = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, data_head.input_size), data_head)

q = encoder(x)
prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
z = latent.rsample(q)  # reparameterised
kl = latent.kl_divergence(q, prior).sum(-1).mean()  # per element, then per sample
loss = kleros.losses.NLLLoss(data_head)(decoder(z), x) + kl  # negative ELBO
loss.backward()
```

- The prior is a parameter set of the same head with the same shape as the posterior.
- Quantiles have correct gradients, also where they bisect (implicit differentiation), so a
  pinball or interval loss on `head.quantiles(...)` trains; count quantiles have none.

## Nested features: codes that can be cut

`kleros.layers.MatryoshkaLinear(in_features=, out_features=, nested_sizes=)` reads the first
`m_i` coordinates of its input for each nested size, with weights of its own per size:
`[B, in_features]` becomes `[B, g, out_features]`, and the layers and head after it treat `g`
as a batch dim. One loss trains every prefix, so the vector before it (a VAE code, stored
features) can be cut to any of the sizes after training. It saves storage, not compute
inside one pass; with a head that needs two numbers (one scalar target) it brings nothing.

```python
import torch
import torch.nn as nn

import kleros

x = torch.bernoulli(torch.full((64, 20), 0.3))
sizes = (2, 4, 8)
latent = kleros.layers.IndependentNormal(event_shape=8)
encoder = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, latent.input_size), latent)
pixels = kleros.layers.IndependentBernoulli(event_shape=20)
nested = kleros.layers.MatryoshkaLinear(in_features=8, out_features=32, nested_sizes=sizes)
decoder = nn.Sequential(nested, nn.SiLU(), nn.Linear(32, pixels.input_size), pixels)

q = encoder(x)
prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
z = latent.rsample(q)
reconstruction = pixels.nll(decoder(z), x[:, None].expand(-1, len(sizes), -1))  # [B, 3]
kl = latent.kl_divergence(q, prior).cumsum(-1)[:, [m - 1 for m in sizes]]  # KL of each prefix
loss = (reconstruction + kl).mean()  # the negative ELBO of every size
loss.backward()

nested.select_size_(4)  # after training: one size, no nested dim
assert decoder(q["loc"][:, :4].detach())["logits"].shape == (64, 20)
```

- `nested_sizes` is required, strictly increasing, ending at `in_features`.
- The target of a head after the layer is expanded over the nested dim:
  `y[:, None].expand(-1, g, *y.shape[1:])`; per-size weights go in `weight=` as `[B, g]`.
- `select_size_(m)` drops the other sizes in place; the layer then takes `[B, m]` (the stored
  prefix) or `[B, in_features]`. Call it on a copy to serve several sizes, and before
  `load_state_dict` of a state saved after it. `head.init_bias_(proj, ...)` sets every size.
- Every layer after it runs once per size, in training and when every size is served.

## Optimizer and weight decay

Any optimizer works; the docs use `torch.optim.Adam`. Weight decay pulls parameters towards
0, which is not neutral for what kleros layers own: posteriors (Bayesian modules, last-layer
heads), inducing points and lengthscales (sparse GP, `RandomFourierFeatures`), cutpoints of
ordinal heads, the learned `df`. The harm grows with `lr * weight_decay * steps`: AdamW's
default 0.01 changed nothing measurable in 5000 steps, `weight_decay=0.1` on every
parameter took a `BayesianLinear` network from test NLL -0.149 to -0.006. With decay, put
only the weight matrices of plain torch layers in the decayed group:

```python
import torch
import kleros

head = kleros.layers.IndependentNormal()
model = torch.nn.Sequential(
    torch.nn.Linear(4, 32), torch.nn.ReLU(),
    kleros.layers.BayesianLinear(in_features=32, out_features=head.input_size), head,
)
plain = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d)
decay = [m.weight for m in model.modules() if isinstance(m, plain)]
ids = {id(p) for p in decay}
rest = [p for p in model.parameters() if id(p) not in ids]
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
    lr=3e-3,
)
```

No kleros layer subclasses a torch layer, so `plain` never matches one.

## Checklist

- [ ] `y` has shape `[N, *event_shape]` and lies in the head's support (positive, in (0, 1),
      whole numbers, ...).
- [ ] `estimate_target_stats_(y_train)` called on training data only (heads with roles).
- [ ] Per-row statistics, if any, computed without the row's own target: an exposure, a
      window ending before the target, out-of-fold group or baseline statistics.
- [ ] `proj = nn.Linear(n, head.input_size)`, head last in the model.
- [ ] No manual standardisation, log transform or output activation.
- [ ] Optimise the model's parameters; the head itself has no weights.
- [ ] Mixed precision through `torch.autocast`, not `.half()`.
- [ ] With weight decay, only the weight matrices of plain torch layers are decayed.
- [ ] Evaluate with test NLL and with interval coverage (`head.quantiles`), not only with the
      error of `head.mean`.
