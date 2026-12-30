# Kleros specification

The standards every Kleros layer follows. Where code and this file disagree, this file wins.
`CATALOG.md`, the catalog of every layer, is part of this specification (§13). `AGENTS.md`
says how to work in the repository and which sections each kind of change must read.

Contents: 1 Scope · 2 Terms · 3 Example · 4 API rules · 5 Declaring heads · 6 Shapes ·
7 Standardisation · 8 Numerics · 9 Head methods · 10 Training · 11 Initialisation ·
12 Bayesian modules · 13 Layer catalog · 14 Serving · 15 Persistence · 16 Dependencies ·
17 Metrics

**Rule IDs.** Every rule of §4 to §17 starts with its ID, `§8.6` for rule 6 of §8, and
holds every line indented below it; cite it as `SPEC §8.6`. IDs are never renumbered or
reused: a new rule takes the next free number of its section, wherever it is placed, and a
removed rule keeps its ID with the text "(retired)". `tests/test_spec.py` checks that IDs
are unique and that every cited ID exists.

---

## 1. Scope

Kleros provides probabilistic layers for PyTorch:

- **Distribution heads** map a network's output to the parameters of the conditional
  distribution `p(y | x)`. They are trained by maximum likelihood and served as deterministic
  ONNX graphs.
- **Bayesian modules** have a variational posterior over their own weights and are trained with
  the ELBO.
- **Spectral layers** and **almost-orthogonal layers** bound the Lipschitz constant of a
  backbone, so that distances between inputs survive into the features that distance-aware
  heads use (designs 0006 and 0030).
- **Numerical embeddings** map each scalar feature of a tabular input to a vector before the
  backbone mixes the features, so that an MLP fits targets that vary quickly or irregularly
  with a feature (design 0007, after `rtdl_num_embeddings`).
- **Random features** map the features of a backbone, or the inputs themselves, to a fixed
  random vector whose inner products estimate a kernel, so that a Bayesian linear last layer
  on top approximates a Gaussian process at a cost linear in the number of rows (design
  0012, after Rahimi and Recht, 2007).
- **Ensemble backbones**: `TabMBackbone` packs an ensemble of MLPs for tabular data into one
  module whose members share most of their weights (design 0008, after `tabm`); a head on
  each member gives an ensemble of predictive distributions, whose disagreement measures the
  epistemic uncertainty, from one forward pass.
- **Nested features**: `MatryoshkaLinear` reads nested prefixes of its input, the first
  `m_1 < … < m_g` coordinates, and trains every prefix on the loss of the model at once, so
  that a vector of features or a latent code can be cut to any of these sizes after training,
  each size with its own predictive distribution (design 0019, after Kusupati et al., 2022).
- **Out-of-distribution scores**: the sparse Gaussian-process last layers (design 0006) serve,
  next to their prediction, a score of how far an input lies from the training data, from the
  same deterministic forward pass; the classification head also serves the entropy of its
  prediction, so that unfamiliar inputs can be told from ambiguous ones.

**Non-goals**: a general probabilistic programming language, MCMC, re-implementing
`torch.distributions` (it is the test reference), frameworks other than PyTorch.

## 2. Terms

These words have one meaning everywhere in the code and docs.

| Term | Meaning |
|---|---|
| **head** | A module that maps the network output to the parameters of the conditional distribution `p(y \| x)`. Its `forward` returns **params**. Base class: `kleros.layers.DistributionHead`. |
| **raw** | The unconstrained input of a head, `[B..., input_size]`. Usually the output of an `nn.Linear` named `proj`. |
| **params** | The **distribution parameters**: the plain `dict[str, Tensor]` returned by a head, constrained and in original units. Not the network weights returned by `model.parameters()`. Docs always write "distribution parameters", never a bare "parameters". |
| **batch shape** `B...` | All dims of the head's input except the last. |
| **event shape** | The shape of one target. `event_shape=()` means one scalar target per sample. |
| **original units** | The units of `y`. Everything a user passes in or gets back is in original units. |
| **standardised units** | `(y − target_loc) / target_scale`: what the network predicts internally (§7). |
| **per-row statistics** | `target_loc` / `target_scale` passed to `forward` for each row, `[B..., *event_shape]`, in place of the head's buffers: an exposure, a baseline prediction, the scale of a row's own history (§7). Computed only from what is known when predicting. |
| **summary** | A served quantity: `mean`, `stddev`, `p50`, ... (§14). |
| **bound distribution** | `head.bind(params)`: a plain Python view pairing a head with params, so its methods need no `params` argument (§9). |
| **noise** | Standard random draws that do not depend on params; `transform_noise` maps them to samples (§9). |
| **Bayesian module** | A module with a posterior over its weights. Returns a plain tensor (or params, if it is also a head) and has `kl()` (§12). |
| **spectral layer** | A drop-in replacement for `nn.Linear`, `nn.Conv*d` or `nn.BatchNorm*d` that divides its weight by `max(1, σ / coeff)`, with `σ` its Lipschitz constant, so that the layer never stretches distances by more than `coeff` (`CATALOG.md`). Not a Bayesian module: it has no posterior. |
| **almost-orthogonal layer** | A drop-in replacement for `nn.Linear` or `nn.Conv*d` that rescales each input column (channel) of its weight `P` by `(Σ_j \|PᵀP\|_ij + ε)^(−1/2)`, for a convolution with the kernel of `AᵀA` in place of `PᵀP` (`A` the convolution), and multiplies by `coeff`, so that its Lipschitz constant is at most `coeff` by a closed-form bound, with no estimate and no state (`CATALOG.md`, design 0030). Not a spectral layer, nor a Bayesian module. |
| **numerical embedding** | A layer that maps numerical features `[B..., num_features]` to one vector per feature, `[B..., num_features, embedding_dim]`, before the backbone (`CATALOG.md`). Deterministic: not a Bayesian module. |
| **random features** | The output of a layer that applies fixed random projections and a nonlinearity, `[B..., in_features]` to `[B..., out_features]`, so that the inner product of two outputs estimates a kernel of the two inputs (`CATALOG.md`). The projections are buffers, never trained. Deterministic once drawn: not a Bayesian module. |
| **ensemble member** | One of the `k` networks of an ensemble module (`TabMBackbone`, `LinearEnsemble`). The member dim is dim −2 of their tensors, `[B..., k, features]`; a head on top treats it as one more batch dim, so params are `[B..., k, ...]` (§6, `CATALOG.md`). |
| **nested size** | One of the sizes `m_1 < … < m_g = in_features` of a `MatryoshkaLinear`: the layer reads the first `m_i` coordinates of its input for output `i`. The nested dim is dim −2 of its output, `[B..., g, out_features]`; the layers and the head after it treat it as one more batch dim (§6, `CATALOG.md`). |
| **bin edges** | The quantiles of each training feature that split its range into the bins of a piecewise-linear embedding: set by `estimate_bins_`, saved in the `state_dict` (§11, `CATALOG.md`). |
| **last-layer head** | A head that owns the last layer of the network and a posterior over its weights: a head and a Bayesian module at once. Its input is the features, not raw, and it integrates over its posterior in closed form instead of sampling (§12, `CATALOG.md`, design 0002). The sparse GP heads are last-layer heads whose posterior is over the values of a Gaussian process at inducing points (design 0006). |
| **inducing points** | The `M` points `Z` in feature space at which a sparse GP head keeps its posterior; variational parameters, not a model choice: more points never lower the optimal bound. `init_inducing_` sets them to training features (§11). |
| **OOD score** | A summary that grows with the distance of an input from the training data: `ood_score = min(1, σ_f²/σ₀²)` of the sparse GP heads, 0 on well-covered training features and 1 where only the prior remains (`CATALOG.md`). `feature_log_density` of the classification heads is one with the opposite sign: lower is further. |
| **OOD rank** | `ood_rank` of the sparse GP heads: the mid-rank of a raw OOD score (`ood_score` for regression, `−feature_log_density` for classification) among its quantiles on held-out validation data, in `[0, 1]`. Its thresholds mean the same for every model and both heads (`CATALOG.md`). |
| **calibration** | Agreement between predicted probabilities and observed frequencies: events given probability 0.8 happen 80 % of the time, targets fall below the predicted 0.9 quantile 90 % of the time. Measured on held-out targets by `kleros.metrics` (§17). |
| **sharpness** | How concentrated the predictive distributions are, a property of the predictions alone (for example the mean width of their 90 % intervals). Among calibrated models, the sharper is better. |
| **proper scoring rule** | A score of a predictive distribution and an observed target whose expectation is best when the prediction is the true distribution, so a model cannot gain by misreporting: the NLL (log score), the CRPS, and the scores of `kleros.metrics` (§17). |
| **PIT** | The probability integral transform `F(y)` of a target under its predictive cdf, drawn uniformly in `[P(Y < y), F(y)]` at an atom; uniform on `[0, 1]` for a calibrated model (`kleros.metrics.pit`, §9.14). |

**Statistical reading.** A head is a generalised linear model on top of the network:

| Statistics (GLM) | Kleros |
|---|---|
| linear predictor η | raw |
| inverse link function | constraint (§5), e.g. `softplus + min_positive` |
| family | head class, e.g. `IndependentNormal` |
| distribution parameters θ(x) | params |
| conditional distribution `p(y \| x)` | `head.bind(params)` |
| predictive distribution | what is served (§14) |
| functional of the distribution (mean, quantile) | summary |

## 3. Example

```python
import torch.nn as nn
import kleros

head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
proj = nn.Linear(64, head.input_size)            # or nn.LazyLinear(head.input_size)
model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), proj, head)

loss_fn = kleros.losses.NLLLoss(head)
params = model(x)                                 # {"loc": [B, 1], "scale": [B, 1]}
loss = loss_fn(params, y)                         # y: exactly [B, 1]

head.log_prob(params, y)                          # [B, 1]
head.cdf(params, y)
head.mean(params)
head.quantiles(params, (0.1, 0.5, 0.9))           # [B, 1, 3]

d = head.bind(params)                             # same methods, without passing params
d.quantile(0.9)                                   # [B, 1]
d.sample((100,))                                  # [100, B, 1], no gradient

kleros.serving.export_onnx(model, x[:8], "model.onnx", summaries=("mean",), quantiles=(0.5, 0.9))
# ONNX outputs: "mean", "p50", "p90", each [B, 1]
```

## 4. API rules

- **4.0 Namespaces, as in PyTorch** (`torch.nn`, `torch.optim`, ...). Every public name has exactly one
   import path; the top-level `kleros` package re-exports only these namespaces and `__version__`.

   | Namespace | Contents |
   |---|---|
   | `kleros.layers` | heads, Bayesian modules, last-layer heads, spectral layers, almost-orthogonal layers, numerical embeddings, random features, ensemble layers and `select_members_`, `MatryoshkaLinear`, `DistributionHead`, `BayesianModule`, `ParamSpec` |
   | `kleros.losses` | `NLLLoss`, `CRPSLoss`, `ELBOLoss` |
   | `kleros.infer` | `mc_sample`, `mc_predict`, `kl_divergence` |
   | `kleros.serving` | `export_onnx`, `export_pt2`, `load_pt2`, `ServedProgram`, `find_head` |
   | `kleros.metrics` | `pit`, `coverage`, `interval_score`, `quantile_score`, `energy_score`, `variogram_score`, `reliability` |
   | `kleros.constraints` | the constraint registry (§5) |

   A new kind of component (for example optimizers) gets its own namespace, added to this table.
- **4.1 Constructors are keyword-only.** Positional arguments raise `TypeError`.
- **4.2 Heads return a plain dict of tensors**, never a `torch.distributions.Distribution` and never
   a dict subclass (pytrees match the exact type, so a subclass breaks `torch.export`).
- **4.3 No hidden state** between calls. The only state is mode flags: `training` and Monte Carlo
   sampling (§12).
- **4.4 Size the projection from the head**: `nn.Linear(n, head.input_size)`, or
   `nn.LazyLinear(head.input_size)`. `kleros.layers.X.params_size(**same_kwargs)` gives the same number
   without an instance. A head takes `in_features` only if it owns weights (`CATALOG.md` says which).
- **4.5 The head does the transforms.** Head methods take `y` and return results in original units.
   The head applies standardisation and its own transforms (for example `log y` for LogNormal).
   Callers never standardise or transform by hand.
- **4.6 Pass objects, not indices**: `kleros.losses.NLLLoss(head)`, `head.init_bias_(proj, ...)`. Docs never
   use `model[-1]`.
- **4.7 Errors say what was expected, what was received, and the exact fix**, for example
   `"IndependentNormal(event_shape=1) expects 2 input features (= IndependentNormal.params_size(event_shape=1)), got 64"`.

## 5. Declaring heads

**5.1** `param_specs()` is the single source of truth for a head.

```python
@dataclass(frozen=True)
class ParamSpec:
    shape: tuple[int, ...]       # shape of the constrained distribution parameter
    constraint: str              # a name in the constraint table below
    role: str | None = None      # "location" | "scale" | None (unitless)
    source: str = "raw"          # "raw" | "known" | "head" (design 0003)

class IndependentNormal(DistributionHead):
    def param_specs(self) -> dict[str, ParamSpec]:
        E = self.event_shape
        return {
            "loc":   ParamSpec(E, "real", role="location"),
            "scale": ParamSpec(E, "positive", role="scale"),
        }
```

**5.2** From `param_specs()` the base class derives `input_size`, `params_size`, the raw layout, the
size-mismatch error, standardisation, `init_bias_` slices and the default `safe_value`.
Heads never override `input_size` or `params_size`. Constructors must stay cheap, because
`params_size` builds an instance.

**Constraints**

| Constraint | Forward (raw → value) | Inverse (for `init_bias_`) |
|---|---|---|
| `real` | identity | identity |
| `positive` | `softplus(x) + min_positive` | `inverse_softplus(v − min_positive)`; needs `v > min_positive` |
| `logits_softmax` | identity; consumers apply `softmax` on the last axis | `log(p)`; needs `p > 0`, summing to 1 on the last axis (tolerance 1e-6) |
| `logits_sigmoid` | identity; consumers apply `sigmoid` / `logsigmoid` | `log(p) − log1p(−p)`; needs `0 < p < 1` |
| `positive_exp` | `exp(min(x, 80)) + min_positive` (log link) | `log(v − min_positive)`; needs `v > min_positive` |
| `unit_interval` | `m + (1 − 2m)·sigmoid(x)`, `m = min_positive` | `logit((v − m)/(1 − 2m))`; needs `m < v < 1 − m` |
| `lower_cholesky` | lower triangle from the raw block; diagonal `softplus(x) + min_positive` | diagonal `inverse_softplus(v − min_positive)`; needs a lower-triangular matrix with finite entries and diagonal `> min_positive` |
| `unit_vector` (design 0005) | `x / ‖x‖` along the last axis, scaled by `max |x|` first, so that `x²` neither overflows nor underflows | the unit vector itself; needs `|‖v‖² − 1| <= 1e-6 · E` |

**5.3** A new constraint is added to this table together with its forward map, inverse and tests.

- **5.4 Raw size**: a constraint gives the raw size of a shape (`Constraint.raw_size`); every
  constraint but `lower_cholesky` uses `prod(shape)`. `lower_cholesky` stores the lower
  triangle of shape `(..., n, n)` in `n(n + 1)/2` raw values per matrix, row by row in
  `torch.tril_indices(n, n)` order: `[L00, L10, L11, L20, L21, L22, ...]`.

- **5.5 `min_positive`** (default `1e-6`) is the floor of every positive value. For role `scale` it
  is relative to `target_scale`; otherwise it is absolute.
- **5.6 Which positive constraint**: `positive` (softplus) for distribution parameters with role
  `scale`, which standardisation keeps near 1; `positive_exp` for unitless positive distribution
  parameters without a role (shape values such as `asymmetry` or `tailweight`), which span orders
  of magnitude, so a log link trains them better. The cap at 80 keeps `exp` finite in float32.
- **5.7 Probs alias**: a `logits` distribution parameter (`logits_softmax` or `logits_sigmoid`) also
  accepts `probs` (`gate_logits` → `gate_probs`) in `init_bias_`. Passing both is a
  `ValueError`.
- **5.8 Raw layout**: the raw last dim concatenates each distribution parameter, in `param_specs()` order,
  flattened row-major. `IndependentNormal(event_shape=3)` → `[loc0, loc1, loc2, s0, s1, s2]`.
- **5.9 Hyper-parameters** (`df`, `num_components`, `min_positive`, `bisection_steps`, ...) are
  Python values. Constants that depend only on them (for example `lgamma(df)`) are computed in
  Python.
- **5.10 Sources** (design 0003). A distribution parameter comes from raw (`source="raw"`, the
  default), is **known** (`"known"`: passed per row as `forward(raw, name=tensor)`, of shape
  `[B..., *spec.shape]`, or given to the constructor for every row; the number of trials of a
  binomial head), or is owned by the **head** as an `nn.Parameter` shared by all rows
  (`"head"`: the cutpoints of an ordinal head, the `df` of `IndependentStudentTLearnedDf`,
  the `alpha` and `beta` of `IndependentStable`).
  Only raw distribution parameters take raw values, a role or `init_bias_`, which raises
  `ValueError` for the others. A known parameter without a value raises `TypeError`, and so
  does an unknown keyword of `forward`.
- **5.11 Last-layer heads** (`CATALOG.md`) own their last layer. They declare `param_specs()` for names,
  shapes and roles, but there is no raw layout: they override the private hook
  `_unit_params(raw)`, which maps the features to the distribution parameters in standardised
  units (the constraint step of other heads), and `forward` applies the roles and per-row
  statistics as for every head. `input_size` equals `in_features`.

## 6. Shapes

| Tensor | Shape |
|---|---|
| raw | `[B..., input_size]` |
| known value passed to `forward` | `[B..., *spec.shape]` |
| each param | `[B..., *spec.shape]` |
| `y` | **exactly** `[B..., *event_shape]` |
| `log_prob`, `pdf`, `cdf` | `[B..., *event_shape]` |
| `nll` | `[B...]` (summed over event dims) |
| `mean`, `stddev`, `quantile` | `[B..., *event_shape]` |
| `quantiles` with `S` levels | `[B..., *event_shape, S]` |
| noise, `sample`, `rsample`, `transform_noise` output | `[*sample_shape, B..., *event_shape]` |

**6.1 Ensembles.** An ensemble module adds the member dim before the features:
`TabMBackbone` maps `[B..., in_features]` to `[B..., k, hidden_size]`, and the head after a
`LinearEnsemble` returns params `[B..., k, ...]`. The target is then exactly
`[B..., k, *event_shape]`: expand it, `y[:, None].expand(-1, k, *y.shape[1:])`, or take one
batch per member (§10, `CATALOG.md`).

**6.2** A head that reduces the member dim, `EnsembleAverageDistribution` (`CATALOG.md`), takes raw
`[B..., k, input_size]` and returns the member's params `[B..., k, ...]`. Its `y` is
`[B..., *event_shape]`, and its other outputs have the shapes of the table, without `k`.
Its losses take the member head and `head.member_target(y)`, `[B..., k, *event_shape]`
(§10). Raw or params with another member count raise `ValueError` with both shapes.

**6.3 Nested sizes.** `MatryoshkaLinear` adds the nested dim before the features:
`[B..., in_features]` maps to `[B..., g, out_features]`, one row per nested size. The layers
after it and the head treat `g` as one more batch dim, so params are `[B..., g, ...]` and the
target is exactly `[B..., g, *event_shape]`: `y[:, None].expand(-1, g, *y.shape[1:])`. After
`select_size_(m)` the layer returns `[B..., out_features]`, without the nested dim.

**6.4 Joint heads** (`head.joint_ndims = 1`, the `Multivariate*` heads) model the last event dim as
one random vector. `log_prob` and `pdf` are joint, of shape `[B..., *event_shape[:-1]]`, and `nll`
sums the remaining event dims to `[B...]`. `cdf`, `mean`, `stddev` and quantiles stay marginal,
per element, with the shapes above. Elementwise heads have `joint_ndims = 0`.

**6.5 No implicit right-aligned broadcasting.** It silently pairs the wrong axes (`y: [B]` against
`loc: [B, 1]` gives `[B, B]`). Therefore:

- **6.6** `y` must match exactly, otherwise `ValueError` with both shapes. If event dims are missing,
  the message suggests `y.unsqueeze(-1)` or `event_shape=()`.
- **6.7** `weight` and `mask` are `[B...]` (per sample) or `[B..., *event_shape]` (per element). A
  per-sample value is reshaped to `[B..., 1, ..., 1]`. Any other shape is a `ValueError`.
- **6.8 `mask` is `bool`, and `True` means observed.**
- **6.9** Target statistics are a scalar or exactly `event_shape` (§7); per-row statistics passed to
  `forward` are exactly `[B..., *event_shape]`. `init_bias_` values are a scalar,
  exactly `event_shape`, or exactly `spec.shape`; an `event_shape` value gets trailing size-1 dims
  appended to reach `spec.shape`.

## 7. Standardisation

**7.1** The roles in `param_specs()` decide the kind of standardisation. Buffers are float32, of shape
`event_shape`, defaulting to `0` and `1`:

| Kind | When | Buffers | `estimate_target_stats_(y)` |
|---|---|---|---|
| affine | some distribution parameter has role `location` | `target_loc`, `target_scale` | population mean and std (`IndependentStable`: the median and half the interquartile range, §7.2) |
| scale-only | role `scale` but no `location` (positive supports, counts) | `target_scale` | mean of `y` over observed entries (`IndependentLevy`: the harmonic mean; `IndependentLogLogistic`, `IndependentDagum`: the geometric mean, §7.2); needs mean `> 0` |
| none | no role | none | `TypeError` |

**7.2** Shifting `y` would leave a positive support, hence scale-only. Its statistic is the mean, not
the std or the median: it is defined for data with zeros and for constant data (design 0001,
Q2). `IndependentLevy`, whose mean does not exist (the mean of `n` targets grows with `n`), uses
the harmonic mean `n / Σ 1/y`, its maximum-likelihood scale, here and in the check of §10.8.
`IndependentLogLogistic` and `IndependentDagum`, whose mean exists only where the network makes
`concentration > 1`, use the geometric mean `exp(Σ log y / n)`, which exists for every
`concentration`: for the log-logistic head `log y` is logistic, so it estimates the median
`scale` (design 0031).
`IndependentStable` is affine, but neither its variance (`α < 2`) nor its mean (`α ≤ 1`) need
exist: it uses the median and half the interquartile range, which is the S0 scale for the
Cauchy distribution and between 0.95 and 2.6 times it for `β = 0` and `¼ ≤ α ≤ 2`, here, with `robust=True` alike, and in the check of §10.8.
Scale-only heads reject `target_loc=` and heads without a role reject both arguments, with
`TypeError`.

**Setting them**

- **7.3** Constructor: `target_loc=` / `target_scale=`, each a scalar or exactly `event_shape`.
- **7.4** `head.estimate_target_stats_(y, mask=None, *, robust=False) -> head`:
  - `y` is `[N..., *event_shape]`; reduces over all dims except the trailing event dims;
  - ignores masked entries and NaNs; population statistics (`ddof=0`), accumulated in float64;
  - applies the head's own target transform first (for example `log y`, requiring `y > 0` on
    observed entries);
  - raises `ValueError` if an element has fewer than 2 observed values or zero spread, and
    suggests passing `target_scale=`;
  - `robust=True` (affine heads, and `IndependentHistogram`, where it sets the bounds, `CATALOG.md`;
    `TypeError` for scale-only heads) uses the median and `IQR / 1.349`, linear
    interpolation between order statistics as `numpy.quantile`, so that a few extreme
    targets cannot set the scale of the bulk.
- **7.5** Both paths require finite values and `target_scale > 0`.

**7.6 Transforms by role** (the network predicts standardised `v`; `forward` returns original units)

| Role | Original units |
|---|---|
| `location` | `target_loc + target_scale * v` |
| `scale` | `target_scale * v` |
| `None` | unchanged |

**7.7** `target_loc` / `target_scale` are reshaped by appending trailing size-1 dims to match
`spec.shape` (§6).

**7.8 NLL offset**: NLL in original units = standardised NLL + `Σ log target_scale` over observed
elements, plus the log-Jacobian of the head's own target transform (`Σ log y` for `log y`).
Gradients match up to rounding.

**7.9 Per-row statistics**: `head(raw, target_loc=None, target_scale=None)` standardises each row
with its own statistics, tensors of exactly `[B..., *event_shape]` (§6), in place of the
buffers of the same name. Each one replaces only its own buffer, so an exposure passes only
`target_scale` and a baseline prediction only `target_loc`.

- **7.10** Scale-only heads take `target_scale` only and heads without a role neither, with
  `TypeError` (as in the constructor). A non-tensor is a `TypeError` that points to the
  constructor for a single value.
- **7.11** Values are not checked (that would read tensor values on the serving path, §8): the caller
  passes a positive, finite `target_scale`.
- **7.12** `min_positive` stays relative to the statistics of the row.
- **7.13** Only `forward` changes. The params are in original units, so every other method, the loss
  and the exported graph work unchanged; each statistic becomes a named input of the graph.
- **7.14 No target leakage.** `forward` takes no target. A per-row statistic must be computable
  when predicting, from the row's inputs and from training data only: an exposure, a window
  of history that ends before the target, a group statistic estimated out of fold, or a
  baseline predicted out of fold. Never from the row's own `y`.
- **7.15** The buffers stay the fallback for rows without statistics of their own (a new group, a
  short history) and are what the target-scale check of `NLLLoss` compares with (§10).
  Estimate them with `estimate_target_stats_` as usual.

**7.16 Buffer dtype**: if a head finds its buffers in a dtype other than float32 or float64 (for
example after `model.half()`), it raises `TypeError` saying to use `torch.autocast` instead of
`.half()`. fp16 overflows above 65504 and bf16 keeps only about 3 significant digits.

## 8. Numerics

- **8.1 Compute dtype**: head methods compute in `torch.promote_types(input.dtype, torch.float32)`
  and return that dtype. So fp16 and bf16 inputs give float32 outputs, and float64 stays float64.
- **8.2 Autocast**: head methods disable autocast for the input's device type, only when it is
  enabled there. No autocast context is traced into an exported graph.
- **8.3 Centred formulas only.** For example the mixture variance is `Σ w_k (s_k² + (μ_k − mean)²)`,
  never `Σ w_k (s_k² + μ_k²) − mean²`. With μ ≈ 250000 and s = 0.5, the second form gives 0
  instead of 0.707 in float32.
- **8.4 Precision floor**: float32 resolves `|target_loc| · 2⁻²⁴` (0.0156 at 250000). When
  `|target_loc| / target_scale > 1e4`, the docs recommend float64 inputs, or
  `include_params=True` with float64 post-processing.
- **8.5 Out-of-support `y`**: `log_prob` returns `-inf`, never NaN, and never raises. The eager check
  is in `NLLLoss(validate=True)` (§10).
- **8.6 Training path** (`log_prob`, `nll`, `train_nll`, `safe_value`, `rsample`, `kl`, `crps`): any
  differentiable op. No `.item()` and no Python `if` on tensor values, so
  `torch.compile(fullgraph=True)` works.
- **8.7 Exception: the eager checks of `NLLLoss(validate=True)`** (§10). They read tensor values on
  the host, which syncs the device, so that a wrong input fails or warns where it happens: the
  support check on every call, and once, on the first call of each loss, the target-scale
  check and the head's own warnings (`_loss_warnings`; for last-layer heads W1 and W4 of
  design 0002, D10). All are off with `validate=False`, which `torch.compile(fullgraph=True)`
  needs, and the one-time checks are also skipped while `torch.compiler.is_compiling()`. The
  exporters run a second eager check on the example inputs before tracing
  (`_export_warnings`; W2 and W3 of design 0002, §14), and evaluate the requested tail
  means once, so that an infinite one (no mean, §9.16) raises its `ValueError` before
  tracing. The sparse GP
  heads warn on the first loss and at export when `init_inducing_` has not run, and at export when the lengthscale
  exceeds the largest distance between inducing points, and the classification head at
  export when `num_inducing < 2 · num_categories` (design 0006, D9). No head method and nothing on the
  serving path takes part, so exported graphs are unaffected. Any new eager check belongs
  under `validate` or the exporters' check and must be listed here.
- **8.8 Serving path** (`forward`, `mean`, `stddev`, `quantile(s)`, `transform_noise`, and `cdf` when
  quantiles use it), and the `forward` of numerical embeddings and random features: ONNX-safe
  ops only: arithmetic,
  `sqrt`, `pow`, `atan`, `sin`, `cos`, `sinh`, `cosh`, `asinh`, `floor`, `exp`, `log`, `log1p`,
  `expm1`, `erf`, `sign`, `abs`, `softplus`, `sigmoid`, `softmax`, `log_softmax`, `logsumexp`,
  `where`, `cumsum`, `gather`, `clamp`, `matmul`, `concat`, reductions. Not allowed: `lgamma`, `digamma`,
  `erfinv`, `erfc`, `gammainc`, `betainc`, `searchsorted`, `torch.distributions`, random
  sampling, `.item()`.
- **8.9 Special functions**: the forbidden torch ops have ONNX-safe replacements in
  `kleros._math`, the same code in eager and exported graphs (design 0001, D7). `CATALOG.md`,
  "Special functions", lists each with its method and accuracy; `tests/test_math.py` checks
  every bound against scipy.
- **8.10 Sparse GP heads** (design 0006, D4): squared distances in the expanded form after
  centring both arguments on the mean of the inducing points, clamped at 0; `K_ZZ` factorised
  in float64 with a fixed jitter `1e-6·σ₀²` (no retry loop), or in float32 with `1e-4·σ₀²` on
  MPS, chosen by device type; always used through the explicit inverse `L⁻¹`, also in
  training; `σ_f²` clamped at 0 and the smallest normal float added before `sqrt`. ONNX has no
  Cholesky: the exporters compute `L⁻¹` once (§14).
- **8.11 Exported precision**: ONNX has no `Log1p` or `Expm1`; the exporter writes `log(1 + x)` and
  `exp(x) − 1`, which lose relative accuracy for small `x`. Where that matters on the serving
  path, use `_math.expm1` and `_math.log1p`. (`log1p(r − 1)` of a float `r` needs neither:
  `1 + (r − 1)` gives back `r` exactly.) onnxruntime's `Sigmoid` underflows to 0 below about −40 in float32;
  use `exp(−softplus(−x))` for probabilities that must keep relative accuracy.

## 9. Head methods

| Method | Returns | Path |
|---|---|---|
| `forward(raw, *, target_loc=None, target_scale=None)` | params | serving |
| `log_prob(p, y)`, `pdf(p, y)` | `[B..., *event_shape]` | training, research |
| `nll(p, y)` | `[B...]` | training |
| `train_nll(p, y)` | per-element training loss, `[B..., *event_shape]`; defaults to `-log_prob` | training |
| `cdf(p, y)` | `[B..., *event_shape]` | serving when quantiles use it; otherwise may use scipy (documented) |
| `cdf_below(p, y)` | `P(Y < y)`, `[B..., *event_shape]` | research (evaluation, §17) |
| `mean(p)`, `stddev(p)` | `[B..., *event_shape]` | serving |
| `quantile(p, q)`, `quantiles(p, qs)` | §6 | serving |
| `safe_value(p)` | detached, in-support, shape of `y` | training |
| `base_noise(p, sample_shape=(), generator=None)` | noise (§6) | research, training; never in a graph |
| `transform_noise(p, noise)` | samples (§6) | serving |
| `sample(p, sample_shape=(), generator=None)` | samples, detached | research, training |
| `rsample(p, sample_shape=(), generator=None)` | samples, differentiable w.r.t. `p` | training |
| `bind(p)` | a bound distribution | research, training; never returned by `forward` or exported |
| `to_torch(p)` | a `torch.distributions.Distribution` whose `log_prob(y)` equals `-nll` | research only, never exported |
| `kl_divergence(p, q)` | `KL(p ‖ q)` between two parameter sets of the head, shape of `log_prob`; heads with `has_kl` only, otherwise `NotImplementedError` | training |
| `crps(p, y)` | the continuous ranked probability score per element, `[B..., *event_shape]`, in original units; heads with `has_crps` only, otherwise `NotImplementedError` | training |
| `entropy(p)` | the entropy in nats, `[B..., *event_shape]` (per vector for joint heads), differential in original units for continuous heads; heads with `has_entropy` only, otherwise `NotImplementedError`; also the summary `"entropy"` | serving |
| `expected_excess(p, threshold)` | `E[(Y − k)⁺]` per element, `[B..., *event_shape]`, in original units; heads with `has_cvar` only, otherwise `NotImplementedError` | research |
| `upper_cvar(p, level)`, `lower_cvar(p, level)` | the conditional value at risk of the upper tail beyond `quantile(p, level)` and of the lower tail below it, `[B..., *event_shape]`; heads with `has_cvar` only, otherwise `NotImplementedError` | serving |

- **9.1** `pdf = exp(log_prob)`. Every head implements `cdf` (needed for calibration), except nominal
  heads (categorical), whose labels have no order, and directional heads (design 0005), whose
  unit vectors have none either: their `cdf` and `quantiles` raise `NotImplementedError`
  (design 0001, D11), and their `default_quantiles()` is `()`. `IndependentTweedie` has a
  cdf but no quantiles (design 0031, D7): its cdf is a series of incomplete gamma
  functions, whose graph a root finder would repeat at every step. Its `quantiles`,
  `base_noise` and `transform_noise` raise `NotImplementedError` with that reason
  (`_quantile_error`), and its `default_quantiles()` is `()`.
- **9.2 Quantile gradients**: quantiles that bisect (`_math.bisect`) get the implicit gradient
  `−(∂F/∂θ − ∂q/∂θ) / F'(Q)` at the result, never the gradient of the brackets; the loop
  runs without gradients. The extra cdf evaluation happens only while gradients are
  recorded, so exported graphs are unchanged. Integer quantiles have no gradient.
- **9.3 Samples lie in the support.** `sample`, `rsample` and `transform_noise` round a draw that
  float rounding puts on a bound or beyond the largest float to the nearest float inside
  (`_to_support`: `[tiny, 1 − eps/2]` on (0, 1), `[tiny, max]` on (0, ∞), `±max` on the
  real line, from `torch.finfo`), so `log_prob` of every sample is finite. `Wishart` and
  `InverseWishart` instead add `100·eps·max(diag)` to the diagonal of every sample, a relative
  shift of 1.2e-5 in float32, so that float rounding never leaves a sample singular.
- **9.4** `train_nll` is overridden only when a head trains with a different objective than its
  predictive NLL; `CATALOG.md` documents every override. Only `AnyOrderCategorical` draws in
  it (design 0037): in training mode it visits the labels in a random order per row, from
  torch's global generator, and in eval mode it is `−log_prob`, so that a validation loss
  stays exact and deterministic.
- **9.5 CRPS** (`has_crps`, designs 0010, 0011 and 0026): `CRPS(F, y) = ∫ (F(x) − 1{x ≥ y})² dx`,
  a proper scoring rule in the units of `y`, in closed form. Where `E|X|` is finite it equals
  `E|X − y| − ½E|X − X'|`; without a mean both expectations are infinite and only the
  integral defines it. It is non-negative, finite wherever `E|X|` is and for some
  distributions without a mean (the Cauchy, the Student's t for `df > ½`), and its
  derivative in `y` is `2F(y) − 1`. On the integers the integral is the ranked probability
  score `Σ_k (F(k) − 1{y ≤ k})²` at an integer `y`, linear between integers. A head without
  a closed form raises `NotImplementedError`, whose message gives the estimate from samples.
  - **Centred forms.** The published formulas subtract terms of the size of `y` or of the
    mean to leave a score of the size of the spread. The library's forms are written in
    `d = |y − loc|` and `z = d / scale`, with every term of the size of the result (§8),
    and are clamped at 0 where rounding could leave a few ulp below it:

    | Head | `crps(p, y)` |
    |---|---|
    | `IndependentNormal` | `A(y − loc, scale) − scale/√π`, with `A(m, s) = m·erf(m/(s√2)) + 2s·φ(m/s)`, the mean of `abs(N(m, s²))` (`_math.normal_abs_mean`) |
    | `IndependentLaplace` | `d + scale·(expm1(−z) + ¼)` |
    | `IndependentLogistic` | `d + scale·(2·softplus(−z) − 1)` |
    | `IndependentCauchy` | `(2/π)·d·atan(z) + scale·(2 log 2 − log1p(z²))/π`; finite although the mean is not |
    | `IndependentGumbel` | `scale·(u − γ − log 2 + 2·Ein(e^{−u}))`, `u = (y − loc)/scale` signed, `Ein` the entire exponential integral (`_math.ein_exp`) |
    | `IndependentStudentT(df=ν)`, `ν > ½` | `d·(1 − 2T(−z)) + scale·(K₁·expm1(−(ν − 1)·L/2) + K₀)`, `T` the standard cdf, `L = log1p(z²/ν)`, `c` the standard density at 0, `K₁ = 2νc/(ν − 1)` and `scale·K₀` the score at `y = loc`. At `ν = 1` the middle term is its limit `−νc·L` and `K₀ = 2νc·log 2` (the Cauchy score). `1 − 2T(−z)` is its series `2cz(1 − (ν + 1)z²/(6ν))` below `z = 1e-3`, where the incomplete beta function has no finite gradient. `ν <= ½`: the score is infinite and `crps` raises `ValueError` |
    | `IndependentAsymmetricLaplace` | `d + 2·w·s·expm1(−d/s) + ½(s₁p₀² + s₂(1 − p₀)²)`, with `s₁ = scale·κ` and `p₀ = κ²/(1 + κ²)` below `loc`, `s₂ = scale/κ` above, and `s`, `w` the scale and the probability of the side of `y` |
    | `IndependentLogNormal` | with `w = (log y − loc)/scale`, `M = exp(loc + scale²/2)`: for `scale >= 1`, `y·erf(w/√2) − 2M·Φ(w − scale) + 2M·Φ(−scale/√2)`, the products with `M` formed in log space; below, where those three terms are `1/scale` times their sum, `2y·(Φ(w) − Φ(w − scale)) − (M − y)·erf((w − scale)/√2) − M·erf(scale/2)`, the difference of cdfs by quadrature over the known width below `scale = 1e-3`, `M − y = y·expm1(log M − log y)` and `erf(scale/2)` from its series (`_math.erf_small`). `y <= 0`: `2M·Φ(−scale/√2) − y` |
    | `IndependentCensoredNormal` | `∫ Φ²` of the latent normal from `low` to `y` plus `∫ (1 − Φ)²` from `y` to `high`. With `R(x) = ∫_{−∞}^x Φ² − max(x, 0)`, which is bounded, each integral is a difference in original units plus `scale·(R(z) − R(α))`; a target beyond a bound adds its distance to it |
    | `IndependentGamma` | with `x = y/scale`, `k` the concentration: `scale·((x − k)(2P(k, x) − 1) + 2x·f(x) − 1/B(½, k))`, with `x·f(x) = exp(½ log k − log √(2π) − stirling_rem(k) − k·φ(x/k))` and `log(1/B(½, k))` from Stirling's formula from `k = 10`. `y <= 0`: `scale·(k − 1/B(½, k)) − y` |
    | `IndependentMixtureNormal` | `Σᵢ wᵢ·A(y − locᵢ, scaleᵢ) − ½ Σᵢⱼ wᵢwⱼ·A(locᵢ − locⱼ, hypot(scaleᵢ, scaleⱼ))`: every argument is a difference, at a cost of `K²` terms |
    | `IndependentSplineQuantile` | a sum of non-negative terms per piece and per tail, `CATALOG.md` |
    | `IndependentRationalQuadraticSpline` | `E|Y − y| − ∫₀¹(2a − 1)Q(a)da`, the first the excess plus the deficit at `y` (§9.16), the second per piece from `E R` and `∫ξR` in closed form, `CATALOG.md` |
    | `IndependentHistogram` | a sum of non-negative terms per bin, and per tail `π²σ/(2 − ξ) + d − 2π·E min(D, d)`, `CATALOG.md` |
    | `IndependentBernoulli` | `t·(1 − p)² + (1 − t)·p² + max(−y, 0) + max(y − 1, 0)` with `t = clamp(y, 0, 1)`, equal to the Brier score `(y − p)²` on `{0, 1}`, both squares from `exp(−2·softplus(±logits))` |
    | `IndependentOrdinalLogistic` | the ranked probability score `Σ_{k<K−1} (t_k·σ(c_k − η)² + (1 − t_k)·σ(η − c_k)²)`, `t_k = clamp(y − k, 0, 1)`, both squares from `exp(−2·softplus(∓(c_k − η)))`; beyond the labels the distance to the nearest is added |
    | `IndependentDiscreteLaplace` | the ranked probability score as two geometric series in closed form, with `D = 1 + s₊ + s₋`, the tails `s₊/D·p₊^k` and `(1 + s₋)/D·p₋^{−k}` and their partial sums from `expm1`, the two signs of `m = floor(y)` joined with `where` |
    | `IndependentBinomial` | Parseval's identity (`_math.parseval_rps`): `(1/π)∫₀^π |φ(θ) − e^{imθ}|²/(4 sin²(θ/2)) dθ`, `φ = ρe^{iα}` the characteristic function, as `(1 − ρ)² + 4ρ·sin²(ψ/2)`, `log ρ = (n/2)·log1p(−4pq·sin²(θ/2))`, `ψ = ((n − m)p − mq)·θ + n·arg(q·e^{−ipθ} + p·e^{iqθ})` from `sin(x) − x`; a midpoint rule on `tan(θ/2) = c·tan ω`, `c = min(1, 2/sd)`, 24 nodes in float32 and 40 in float64; linear between integers; a target beyond the window where each tail is below `e^{−20}` (`e^{−37}` in float64) by Bernstein's inequality scores the window's edge plus its distance |
    | `IndependentPoisson` | the same with `log ρ = −2λ·sin²(θ/2)` and `ψ = (λ − m)θ + λ(sin θ − θ)` |
    | `IndependentNegativeBinomial` | from `r = 10`: the same with `b = μ/r`, `log ρ = −(r/2)·log1p(4b(1 + b)·sin²(θ/2))`, `ψ = (μ − m)θ + r·(atan2(b sin θ, 1 + 2b·sin²(θ/2)) − bθ)` by a rotation where `bθ < 1`, `c` capped at `1/(b + ½)`, 48 nodes in float32 and 128 in float64. Below `r = 10`, with `n = floor(y)`, `fr = (1 + n/r)·P(n)` and `G = I_p(r + 1, n)`: `(y − μ)(2F − 1) + 2μ·fr − D` where `D < μ/2`, else `S₀ − y + 2yF − 2μG`, with `D = ½E|X − X'|` and `S₀ = E min(X, X')` by trapezoidal rules with non-negative integrands; a target above the Bernstein window (scale `1 + b`) scores the window's edge plus its distance |
    | `IndependentBetaBinomial` | the ranked probability score over the cdf's table of `max_total_count + 1` masses, `F` from the cumulative sum from 0 and `1 − F` from the one from `n`, both divided by the total mass; NaN where `n > max_total_count` |
    | `IndependentMixtureDiscretizedLogistic` | the ranked probability score over the cut points `k + ½`, `low ≤ k < high`, `F(k)²` below `y` and `(1 − F(k))²` above, each from its own sigmoid so that both tails keep their relative accuracy; the cell of `y` split at `y`; beyond the range the distance to it added |
    | `IndependentHurdleGamma`, `IndependentHurdleLogNormal`, `IndependentZeroInflatedPoisson`, `IndependentZeroInflatedNegativeBinomial` | with the base's score `CRPS_c` and `π = P(y = 0)`: `π|y| + (1 − π)²·CRPS_c(0) + (1 − π)·(CRPS_c(y) − CRPS_c(0))`, the last term 0 at `y = 0`, so that nothing cancels as `π → 1`; for the log-normal, `(1 − π)·CRPS_c` is the score with `loc + log(1 − π)` at `(1 − π)·y` |
    | `IndependentSkewStudentT(df=ν)`, `ν > 1` | `(y − loc)·(2F(y) − 1) + scale·(2sw·K₁·expm1(−(ν − 1)·L/2) + 2K₀·(p₀²/γ + (1 − p₀)²γ))`, `p₀ = 1/(1 + γ²)`, with `s`, `w`, `x` = `γ`, `1 − p₀`, `z/γ` above `loc` and `1/γ`, `p₀`, `γz` below, `L = log1p(x²/ν)`, `K₁`, `K₀` as for `IndependentStudentT`; `2T(|x|) − 1` from its series below `|x| = 1e-3` and the Student's t tail (`standard_log_tail`) above. `ν <= 1`: `crps` raises `ValueError` |
    | `IndependentWeibull` | with `a = 1/k`, `z = y/scale`, `u = z^k`: `scale·S`, the integral of `F²` and `(1 − F)²` in `w = (x/scale)^k`. Up to `u = ½`, `S = a·L(a, u) + 2^(−a)Γ(1 + a)·Q(a, 2u)` with `L(a, u) = ∫₀^u (1 − e^(−w))² w^(a−1) dw` by its power series; above, `S = a·L(a, ½) + (z − 2^(−a)) − 2Γ(1 + a)(P(a, u) − P(a, ½)) + 2^(−a)Γ(1 + a)·Q(a, 1)`, every term of the order of `a`: `z − 2^(−a)` from `expm1`, the difference of `P` as an integral over `[½, u]` (series below `u = 2`, Legendre's continued fraction above for `a ≤ 1`, `log_gammainc_pair` for `a > 1`), `Γ(a, ½)` and `Γ(a, 1)` from Chebyshev series, `log z = log1p((y − scale)/scale)` from `y = scale/2`. `y <= 0`: `scale·2^(−a)Γ(1 + a) − y` |
    | `IndependentBeta` | with `α = μφ`, `β = (1 − μ)φ`, `F = I_y(α, β)`, `g = y^α(1 − y)^β/B(α, β)` and `h = B(½, φ)/(B(½, α)B(½, β))`, both in log space: `(y − μ)(2F − 1) + (2g − h)/φ`. Near 0 (`y ≤ ½` and `yφ ≤ (α + 1)/2`) `CRPS(0) − y + 2A`, `A = E(y − X)₊ = (gy/α)·Σ m_n(1 + n(1 − μ))/(α + 1 + n)`, `m_0 = 1`, `m_(n+1) = m_n·y(φ + n)/(α + 1 + n)`, positive terms; near 1 the same for `1 − X`. `CRPS(0) = μ − h/φ = −μ·expm1(log(1 − μ) − ψ(α) − ψ(β) + ψ(φ))` with `ψ(x) = log(x·B(½, x))` from series that vanish at 0; `CRPS(1)` the mirror. `y <= 0`: `CRPS(0) − y`; `y >= 1`: `CRPS(1) + (y − 1)` |
    | `IndependentZeroOneInflatedBeta` | with `(p₀, p_mid, p₁)` the gate and `X` the beta part, for `0 ≤ y ≤ 1`: `p_mid²·CRPS_beta(y) + p₀²·y + p₁²·(1 − y) + 2p₀p_mid·E(y − X)₊ + 2p_mid·p₁·E(X − y)₊`, five non-negative terms; `E(y − X)₊ = (y − μ)F + g/φ` and `E(X − y)₊ = (μ − y)(1 − F) + g/φ`, near a bound the small one from the positive series of `IndependentBeta` and the other from their difference `μ − y`. Beyond `[0, 1]`: the score at the bound plus the distance |
    | `IndependentMixtureLaplace` | `½ Σᵢⱼ wᵢwⱼ·Bᵢⱼ` over `i ≤ j` (`2wᵢwⱼ` off the diagonal), `Bᵢⱼ = 2·max(0, min(locᵢ, locⱼ) − y, y − max(locᵢ, locⱼ)) + b₂e^{−d₂/b₂} + b₁(e^{−d₁/b₁} − e^{−a/b₁}) − e^{−a/b₁}·r²(b₁ + a·ψ(u))/(1 + r)`, with 1 the component of the larger scale, `a = |locᵢ − locⱼ|`, `dₖ = |y − locₖ|`, `r = b₂/b₁`, `u = a(b₁ − b₂)/(b₁b₂)`, `ψ(u) = (1 − e^{−u})/u` (its series below 0.1). Beyond the mixture (`|y − mean| > max(G, (|y| + |mean|)/8)`, `G = E|X − X'|`): `|y − mean| − G/2 + Σₖ wₖ(dₖ + bₖe^{−dₖ/bₖ} ∓ (y − locₖ))` |
    | `IndependentMixtureLogNormal` | `½ Σᵢⱼ wᵢwⱼ·Bᵢⱼ` over `i ≤ j`, with `E|Xᵢ − Xⱼ| = 2M_b·P(|Z + D/τ| < τ/2) + M_a(1 − e^{−D})·erf((τ/2 + D/τ)/√2)`, `τ = hypot(scaleᵢ, scaleⱼ)`, `D = |log Mᵢ − log Mⱼ|`, `a` the component of the larger mean, a target a component of scale 0, the normal mass over a width below 2 by Gauss–Legendre around its midpoint. Both scales below 1: `Bᵢⱼ = E|Xᵢ − y| + E|Xⱼ − y| − E|Xᵢ − Xⱼ|`; both at least 1: `2(y − E min(Xᵢ, y) − E min(Xⱼ, y) + E min(Xᵢ, Xⱼ))`, the products with the weights in log space; one of each: while `log M` of the narrow one is below `log y + ½`, differences of normal cdfs over widths formed from differences of the distribution parameters, beyond it the form of two wide components. `y <= 0`: `Bᵢⱼ = 2(E min(Xᵢ, Xⱼ) − y)`. Beyond the mixture, where every mean fits the float range: as `IndependentMixtureLaplace` |
    | `IndependentTruncatedNormal` | `|y − y_c| + scale·(N/D − W/D²)`, `y_c` the target clamped to `[low, high]`, `D`, `N`, `W` the integrals of the parent density, of `|t − z|` times it, and of `r − s` over pairs `s < r`. The interval is split at the parent median when it straddles it, into pieces from `a ≥ 0` on which the density is `φ(a)·exp(−s(a + s/2))`; per piece, closed forms in `T₁ = 1/M − x` (`M` the Mills ratio: a continued fraction from 3 in float32 and 4 in float64, a Chebyshev series in float32 below, `erfcx` in float64) and `e^{−L(c+L/2)}·M(c + L)/M(c)`, divided by `M(a)`, where `L(c + L/2) ≥ 3`, Gauss–Legendre below; `Z` is never formed |

  - **A target outside the support** gets the score that the definition gives it: the
    score at the bound plus the distance to it, finite where the NLL is `+inf`.
    `CRPSLoss(validate=True)` still rejects it, as `NLLLoss` does (§10): it usually is an
    error in the data.
  - **Limits**, measured in design 0011. The score overflows where the mean does
    (`IndependentLogNormal`: `exp(loc + scale²/2)`; `IndependentGamma`: a concentration
    above 1e32). `IndependentLogNormal` and `IndependentGamma` keep their relative accuracy
    down to the spread that their inputs resolve, the same floor as `log_prob`: a relative
    spread of `eps·|log y|` and `eps` respectively. The derivative of the
    `IndependentGamma` score in `y` loses its accuracy for `y` below 1e-7 of the mean,
    where its two terms cancel; the gradients in the distribution parameters do not.
    Measured in design 0026: in float32 the scores of `IndependentNegativeBinomial` and
    `IndependentBeta` are as accurate as the incomplete beta function, about 2e-5 of the
    score for the first and 4e-4 at a concentration of 1e6 for the second;
    `IndependentWeibull` overflows below a concentration of 0.03 (0.006 in float64), where `Γ(1 + 1/k)`
    does; the composition at a mass at zero loses `eps·E[Y_c]/CRPS` where the base is
    narrow and far from 0 (1.4e-5 for `IndependentZeroInflatedPoisson` at a rate of 2e4);
    the float32 error of `IndependentBinomial` grows with `n` (6e-6 at `n = 1e4`, 1.2e-4 at
    `n = 1e7`);
    `IndependentBetaBinomial` is NaN above `max_total_count`, as its cdf.
  - **Circular CRPS** (`IndependentVonMises`, design 0026): the integral of the definition
    has no meaning on the circle, so `crps` is the score of Grimit et al. (2006),
    `E d(X, y) − ½ E d(X, X')` with `d` the arc distance in `[0, π]`. It is proper, and
    strictly proper within the von Mises family; it ignores the even harmonics of a
    general distribution on the circle. Its derivative in `y` is `2P(X ∈ (y − π, y)) − 1`,
    bounded by 1 as on the line. With `a = |wrap(y − loc)|` and `κ` the concentration: a
    Fourier series in the Bessel ratios below `κ = 50`, an asymptotic series in `1/κ`
    above (`_math.vonmises_crps`).
  - **Infinite**: the score of `IndependentLevy`, whose `1 − F(x)` decays as `x^(−½)`, so
    that the integral of its square diverges; it has no `has_crps`.
  - **Not implemented, by decision** (design 0026, Q7): a closed form exists, but every form
    found loses its accuracy over part of the head's range.
    - `IndependentJohnsonSU`: `E|Y − y| − ½E|Y − Y′|`, with the expected excess and
      `E|Y − Y′| = 2λ e^{c²/2} cosh(γc) erf(c/2)`, `c = 1/δ`. Its two terms cancel as the
      tails grow heavy (1.5e-2 in float64 at `tailweight = 0.1`); a form without the
      cancellation needs `∫_y^∞ (1 − F)²`, a bivariate normal probability, and `_math`
      has no bivariate normal cdf.
    - `IndependentLogLogistic` and `IndependentDagum` (concentration `a`, shape `p`):
      `2E[(Y − y)⁺] + y − E[max(Y, Y′)]`, `E[max]` the mean of the Dagum of shape `2p`,
      which diverges as `a` nears 1 (0.15 in float32 at `a = 1.001`). The score is finite
      for `a > ½`; the form through the minimum, `2E[(y − Y)⁺] + E[min(Y, Y′)] − y`, with
      `E[min] = b Γ(1 − 1/a)(2Γ(p + 1/a)/Γ(p) − Γ(2p + 1/a)/Γ(2p))` (`α Γ(1 + 1/a)
      Γ(2 − 1/a)` for the log-logistic), holds there too, but `E[(y − Y)⁺]` needs the
      incomplete beta function with a negative parameter below `a = 1`, and the Dagum's
      `E[min]` has a removable singularity at `a = 1`. Both forms subtract terms of the
      size of the scale from a score of the size of the spread, `scale/a`.
    - `IndependentKumaraswamy` (concentrations `a`, `b`): `2E[(Y − y)⁺] + y −
      E[max(Y, Y′)]` where `F(y) ≥ ½`, `2E[(y − Y)⁺] + E[min(Y, Y′)] − y` elsewhere, with
      `E[min] = μ(a, 2b)`, `E[max] = 2μ(a, b) − μ(a, 2b)`, `μ(a, b) = b B(1 + 1/a, b)` the
      mean. Accurate in float64 (7e-12 up to `a = 1e4`), but in float32 its error grows
      with `a` as that of the excess: 6.9e-5 up to `a = 1000`, 2.7e-3 at `a = 1e4`.
  - **No closed form here**: no closed form is known for the mixtures of logistic or
    Student's t components, `IndependentStable` (design 0028; infinite for `α ≤ 1`) and
    `IndependentTweedie` (a double series over the numbers of events of two draws, design
    0031, D7), nor for the right-censored heads, whose score would need the censoring
    distribution. The CRPS is a score of one real variable: joint and nominal
    heads have none by definition, and of the directional heads only
    `IndependentVonMises` has one, the circular score above.
- **9.6 KL divergence** (`has_kl`): closed forms within a family, for the encoder of a variational
  autoencoder against its prior. `p` and `q` must have the same batch shape (no broadcasting,
  §6). The formulas are centred, so they keep their accuracy when `p` is close to `q` and at large
  concentrations: sums of non-negative terms such as `φ(r) = r − 1 − log r`, `e^x − 1 − x`, and the
  Bregman divergence of `lgamma` written with Stirling's formula (`_math.lgamma_bregman`), never
  differences of large `lgamma` terms. Heads: Normal, LogNormal, Laplace, Cauchy, Gumbel, Weibull,
  Gamma, Beta, Dirichlet, Lévy (`½·φ(c_q/c_p)`, the divergence of the gamma distributions of
  `1/Y`, with `log(c_q/c_p) = log1p((c_q − c_p)/c_p)`), `MultivariateNormalTriL` (with `M = L₂⁻¹L₁`:
  `(Σᵢ φ(Mᵢᵢ²) + Σᵢ>ⱼ Mᵢⱼ² + ‖L₂⁻¹Δ‖²)/2`), `MultivariateNormalLowRank` (Woodbury with the QR
  capacitance factors), Bernoulli, Categorical, Histogram (the categorical KL of the bins,
  whose widths cancel), Poisson, von Mises and von Mises-Fisher (the
  Bregman divergence of `log I_ν − ν log κ`, by 8-point Gauss–Legendre on `A` when
  `|κ₂ − κ₁| <= κ₁/2`; `κ₂ = 0` is the uniform). `PowerSpherical` has none between two of its
  parameter sets; both directional heads have `kl_divergence_uniform(p)`, the exact divergence
  from the uniform distribution on the sphere, the prior of a hyperspherical VAE. Other families have no
  closed form; the error message gives the Monte Carlo estimate with `rsample`.

**9.7 Bound distribution**: `d = head.bind(p)` stores `head` and `p` and nothing else. Every head
method that takes `p` is available on `d` without it: `d.log_prob(y)`, `d.cdf(y)`, `d.quantile(q)`,
`d.sample(...)`, ... Only `mean` and `stddev` become properties (`d.mean`, `d.stddev`), as in
`torch.distributions`. It is a plain Python object, not a pytree;
inside compiled or exported code, call the head methods directly.

**Quantiles**

- **9.8** Levels are converted with `float(q)`, must lie in `(0, 1)`, and must be distinct. They become a
  constant `[S]` tensor in the graph.
- **9.9 Closed form** where possible: `loc + scale * z`, with `z` computed in Python (stdlib, or
  `_math.student_t_ppf`). Monotone transforms reuse the base quantile.
- **9.10 Root finding** otherwise: an ONNX-safe `cdf` plus a bracket `(lo, hi)`, unrolled in the
  graph, with the implicit-function gradient (`_math.implicit_gradient`).
  - **Safeguarded Newton or Halley** where the cdf is an incomplete gamma or beta function,
    smooth and unimodal in density (design 0009): Gamma and HurdleGamma by Newton
    (`_math.newton_root`) in `log y`, 6 steps from Wilson–Hilferty; Beta, Dirichlet and
    PowerSpherical by Halley (`_math.halley_root`) in `logit y`, on the log of the smaller
    tail, 5 steps from the start of Numerical Recipes' `invbetai` with the corrections of
    design 0038 (a gamma limit, a power-law bound), in a bracket from the least subnormal to
    its mirror. The normal quantile of a served level in the start comes
    from Python (`ndtri` of a constant costs AOTInductor minutes of compilation). Each step
    takes the Newton or Halley step when it stays inside the current bracket and the
    midpoint otherwise, and costs one cdf evaluation; the slope is the centred prefactor of
    the series, and Halley's second derivative follows from it in closed form. The step
    counts are fixed: they reach the accuracy of the cdf.
  - **Bisection** (`_math.bisect`) for mixtures (multimodal or piecewise targets):
    `bisection_steps` iterations (default 30).
  - **`IndependentVonMises`** (design 0023): closed form above `κ = 50`, where its cdf is a
    normal cdf of `sin(d/2)`; below, safeguarded Newton on the series with the density as
    slope, 6 evaluations, keeping the evaluated point with the smallest residual
    (`_math.newton_bisect(best=True)`): in the far tails the series is rounding noise,
    and a step there can land anywhere in the bracket.
  - Accuracy tiers, for `q ∈ [1e-4, 1 − 1e-4]` in float32 and float64 (design 0001, D8 and
    Q3): **exact** (closed forms: rounding only), **erf** (`|cdf(Q(q)) − q| ≤ 1e-5`: the
    `ndtri` form and bisection on `erf`-based cdfs) and **special** (`≤ 1e-4`: root finding
    on `gammainc` or `betainc`). Each head's Notes name its tier. When a scale is near
    `min_positive` a bisection's error is bounded only in x, by
    `(hi − lo) · 2^−bisection_steps`; where the exact quantile is not representable (it
    rounds to a bound of the dtype), the result is the nearest representable value.
  - **Integer quantiles** (counts) are `min{k : F(k) ≥ q}`. `IndependentPoisson`, its
    zero-inflated head and `IndependentBinomial` solve `G(x) = Φ⁻¹(q)` for the
    signed root `G(x) = sgn(x − mean)·√(2D(x))` of twice the divergence from the member
    with mean `x`, by safeguarded Newton; proven bounds `F(k − 1) ≤ Φ(G(k)) ≤ F(k)` put the
    quantile at `⌈x⌉ − 1` or `⌈x⌉`. `IndependentNegativeBinomial` and its zero-inflated
    head solve `G(x) = G_Γ(x_q)` instead, for the quantile `x_q` of the gamma distribution
    with the same shape and mean, with the same conclusion. Two steps of integer bisection
    on `(⌈x − ½⌉ − 2, ⌈x + ½⌉]` pick the quantile (design 0024); no count head takes a
    number of steps. Where `q` lies within the accuracy of the cdf of a jump of `F`, a
    neighbouring count can come out; the level error stays within the tier.

**9.11 Sampling** is split into a random step and a deterministic step:

| Step | Random? | Gradient w.r.t. `p` | Purpose |
|---|---|---|---|
| `base_noise` | yes | — (uses only shapes and hyper-parameters) | draw standard noise |
| `transform_noise` | no | yes; ONNX-safe | map noise to samples in original units |
| `sample` | yes | no (`torch.no_grad`) | `transform_noise(p, base_noise(p, ...))`; every head has it |
| `rsample` | yes | yes | the same with gradients; reparameterisable heads only, otherwise `NotImplementedError` |

A head without quantiles (`IndependentTweedie`, §9.1) has no `transform_noise` and no
`base_noise`: a Poisson number of gamma amounts is no fixed map of noise without its inverse
cdf. Both raise `NotImplementedError`; its `sample` draws directly.
- **9.12** Noise is a tensor, or a dict of tensors for multi-part noise, each `[*sample_shape, B..., *event_shape]`.
- **9.13** `generator=` is a `torch.Generator`; otherwise the torch global generator is used.
- **9.14 `cdf_below(p, y) = P(Y < y)`**, the cdf without the mass at `y` (design 0025, D1). It equals
  `cdf` where the distribution has no atom, and `cdf − cdf_below` is the probability of `y` where it
  has one. A head whose distribution has atoms (integer support, a point mass at a bound or at 0)
  implements the hook `_cdf_below`; the default returns `_cdf`, which is right only without atoms.
  It raises where `cdf` raises (§9.1). The contract test compares it with the reference cdf minus the
  reference mass.
- **9.15 Entropy** (`has_entropy`, design 0027): `−E[log p(Y)]` in nats, with the density of
  `log_prob`: differential in original units for continuous heads (it moves by `log c` when `y`
  is scaled by `c`, so it may be negative), Shannon for discrete heads. It is a summary: a head
  with `has_entropy` lists `"entropy"` in `supported_summaries()` and the reverse (every
  override of `supported_summaries` appends `self._entropy_summary()`; a head that delegates its
  summaries to a member, a component or a marginal drops theirs, and a copula serves its joint
  one). It is served, so it is
  ONNX-safe (§8.8). Its accuracy is absolute, in nats, relative to `max(1, |h|)`: terms of the
  size of `k log k` never cancel (Stirling's series, `_math.stirling_rem` and
  `_math.stirling_rem_derivative_safe`); constants of a fixed hyper-parameter are computed in
  Python.

  | Head | `entropy(p)` |
  |---|---|
  | `IndependentNormal` | `log scale + ½ log(2πe)` |
  | `IndependentLaplace` | `log scale + 1 + log 2` |
  | `IndependentLogistic` | `log scale + 2` |
  | `IndependentGumbel` | `log scale + γ + 1` |
  | `IndependentCauchy` | `log scale + log 4π` |
  | `IndependentStudentT(df=ν)` | `log scale + H(ν)`, `H(ν) = (ν + 1)/2·(ψ((ν + 1)/2) − ψ(ν/2)) + log(√ν B(ν/2, ½))` in Python (`_math.student_t_entropy_float`): the difference of digammas as positive shifts and series, the beta term from Stirling's formula from `ν = 40`; error 5e-15 |
  | `IndependentStudentTLearnedDf` | `log scale + H(ν)` in torch for the learned `ν = df`, `x = ν/2`: `log √2π + x·φ((x + ½)/x) + rem(x) − rem(x + ½)` for the beta term (`φ(r) = r − 1 − log r`) and `(x + ½)·(log1p(1/(2x)) + 1/(2x) − 1/(2x + 1) + rem′(x + ½) − rem′(x))` for the digamma term, ONNX-safe |
  | `IndependentAsymmetricLaplace` | `1 + log scale + softplus(2 log κ) − log κ` |
  | `IndependentLogNormal` | `loc + log scale + ½ + log √(2π)` |
  | `IndependentTruncatedNormal` | `log(σ√(2πe) Z) + (αφ(α) − βφ(β))/(2Z)`, `Z = Φ(β) − Φ(α)`; for an interval on one side of the median, in `s = z − a` from the bound `a` nearest it (mirrored below): `½ + (a·m − w h(w)/M(a))/(2d) + log d − log(1/M(a))`, `h(s) = e^{−s(a + s/2)}`, `d = ∫h/M(a)`, `m = ∫s h/M(a)`, so that the terms of size `a²` in `log Z` and `αφ(α)/Z` never meet; by quadrature in shifted coordinates for a narrow interval |
  | `IndependentSkewStudentT(df=ν)` | `log scale + log((1 + γ²)/(2γ)) + H(ν)`, `H` of the Student's t, the middle term `softplus(2 log γ) − log 2γ` |
  | `IndependentWeibull` | `γ(1 − 1/k) + log(scale/k) + 1` |
  | `IndependentLogLogistic` | `log(scale/β) + 2`, `β` = `concentration` |
  | `IndependentDagum` | `log(b/(ap)) + 1 + (1 + c)(ψ(p + 1) + γ) − c/p`, `b` = `scale`, `a` = `concentration`, `p` = `shape`, `c = 1/a` |
  | `IndependentLevy` | `log scale + ½(1 + 3γ + log 16π)` |
  | `IndependentGamma` | `log scale + ½(1 + log 2πk) + rem(k) − 1/(2k) + (1 − k)·rem′(k)`, the exact `k + log Γ(k) + (1 − k)ψ(k) + log scale` with the terms of size `k log k` cancelled by hand |
  | `IndependentKumaraswamy` | `1 − 1/b + (1 − c)(ψ(b + 1) + γ) − log(ab)`, `a` = `concentration1`, `b` = `concentration0`, `c = 1/a` |
  | `IndependentBeta`, `Dirichlet` | `log B(α) + (α₀ − K)ψ(α₀) − Σ(αᵢ − 1)ψ(αᵢ)`, `α₀ = Σαᵢ`, `K = 2` for the beta head (`α = μφ`, `β = (1 − μ)φ`, `α₀ = φ`), written with Stirling's formula as `½Σ log αᵢ + (½ − K) log α₀ + (K − 1)(½ + log √2π) + K/(2α₀) − Σ 1/(2αᵢ) + Σ rem(αᵢ) − rem(α₀) + (α₀ − K)·rem′(α₀) − Σ(αᵢ − 1)·rem′(αᵢ)`: the terms of size `α log α` cancelled by hand |
  | `MultivariateNormalTriL` | `Σ log Lᵢᵢ + E·½ log(2πe)` |
  | `MultivariateNormalLowRank` | `Σ log dᵢ + log √det(I + W′D⁻²W) + E·½ log(2πe)`, the determinant from the diagonal of the triangular factor of `[I; D⁻¹W]` by Gram–Schmidt with one reorthogonalisation, unrolled over the rank (ONNX has no QR), never from `W′D⁻²W` |
  | `MultivariateStudentTTriL`, `MultivariateStudentTLowRank` | `log det` of the scale factor (as for the normal heads) `+ H_E(ν)`, `H_E(ν) = (ν + E)/2·(ψ((ν + E)/2) − ψ(ν/2)) + E/2·log(νπ) + log Γ(ν/2) − log Γ((ν + E)/2)` in Python (`_math.multivariate_student_t_entropy_float`): the digammas as `E/2` positive steps, the rest from Stirling's formula from `ν = 40`; error 2e-15 |
  | `GaussianCopulaLowRank` | `Σ Hᵢ + log √det C`: the marginal entropies and the copula's, the entropy of the normal scores minus that of independent ones, at most 0; `log √det C = Σ log d̃ᵢ + log √det(I + W̃′D̃⁻²W̃)` as for `MultivariateNormalLowRank`, `C` from the unit rows of `[W, d]`; `−∞` where `C` is singular (design 0045) |
  | `StudentTCopulaLowRank` | `Σ Hᵢ + log √det C + H_E(ν) − E·H_1(ν)`, the constant in Python: not 0 for `C = I`, whose t scores are uncorrelated but not independent (−0.110 for `ν = 3`, `E = 3`) (design 0045) |
  | `VariationalRegressionNormal`, `SparseGPRegressionNormal` | `log s + ½ log(2πe)` of the predictive normal, `s = √(noise_scale² + epistemic_scale²)` |
  | `VariationalRegressionStudentT` | `log s + H(ν)` of the predictive Student's t |
  | `IndependentBernoulli` | `p·softplus(−logits) + (1 − p)·softplus(logits)` |
  | `IndependentDiscreteLaplace` | `log(1 + s₊ + s₋) + Σ± s±·((1 + s±)/Z)·log(1 + 1/s±)`, `Z = 1 + s₊ + s₋`: positive terms, `(1 + s)/Z ≤ 1` first so that `s(1 + s)` never overflows |
  | `IndependentBetaBinomial` | `−Σⱼ P(j) log P(j)` over the cdf's table of `max_total_count + 1` masses, positive terms, `log P(j)` from the centred log mass with the full Stirling remainder; NaN where `n > max_total_count` |
  | `IndependentMixtureDiscretizedLogistic` | `−Σₖ P(k) log P(k)` over `low, …, high`, positive terms, each component's log mass from a form without cancellation (`CATALOG.md`) |
  | `IndependentHistogram` | `−Σ πₖ log πₖ + Σ πₖ hₖ` from `log_softmax`, `hₖ = log wₖ` for a bin of width `wₖ` and `log σ + ξ + 1` for a tail |
  | `IndependentRightCensoredWeibull`, `IndependentRightCensoredLogNormal` | the Weibull's or log-normal's, of the latent time `T` |
  | `IndependentVonMises` | `log 2π + (log I₀(κ) − κ) − κ·expm1(log A(κ))`, `A = I₁/I₀`, the scaled `log I₀` and `1 − A` from ONNX-safe helpers of `_math`, so that neither `κ` nor `I₀(κ)` overflows |
  | `VonMisesFisher`, `PowerSpherical` | `log |S^{E−1}| − KL(p ‖ uniform)`, the KL the head already serves |
  | `Wishart`, `InverseWishart` | `(p + 1)·Σ log diag L + c`, `c = ±p(p + 1)/2·log 2 + log Γ_p(ν/2) − s/2·ψ_p(ν/2) + νp/2` with `+` and `s = ν − p − 1` for the Wishart, `−` and `s = ν + p + 1` for the inverse (the Jacobian `|X|^{−(p+1)}`), in Python once |
  | `VariationalDiscriminativeClassificationCategorical`, `VariationalGenerativeClassificationCategorical` | the categorical's, of the predictive class probabilities that `log_prob` gives |
  | `IndependentSplineQuantile` | `Σ wᵢ log(gᵢ/wᵢ) + a(1 + log(s_l/a)) + b(1 + log(s_r/b))`, `wᵢ` the level width and `gᵢ` the gap of a piece, `a` and `b` the masses of the tails |
  | `IndependentRationalQuadraticSpline` | `Σ wᵢ(log(gᵢ/wᵢ) − log Aᵢ + Jᵢ − 2Lᵢ) + a(1 + log(s_l/a)) + b(1 + log(s_r/b))`: per piece `∫ log Q'`, with `Aᵢ = (2 + δ₀ + δ₁)/4`, `Jᵢ` half the integral of the log of the numerator of `R'` from its roots and `Lᵢ` the mean log of the denominator, `CATALOG.md` |
  | `IndependentOrdinalLogistic` | `−Σ πₖ log πₖ` of the class log-probabilities, each from `softplus` without a difference of sigmoids |
  | `IndependentCategorical`, `SparseGPClassificationCategorical` | `−Σ softmax·log_softmax` of the (mean-field) logits |

- **9.16 Expected excess and conditional value at risk** (`has_cvar`, design 0027):
  `expected_excess(p, k) = E[(Y − k)⁺] = ∫_k^∞ P(Y > x) dx`, and with `Q` the quantile function,
  `upper_cvar(p, α) = (1/(1 − α)) ∫_α^1 Q(u) du = Q(α) + E[(Y − Q(α))⁺]/(1 − α)` and
  `lower_cvar(p, α) = (1/α) ∫_0^α Q(u) du = Q(α) − E[(Q(α) − Y)⁺]/α` (Rockafellar and Uryasev,
  2002), which hold for discrete distributions too. `level` is the level of the quantile in both:
  `upper_cvar(p, 0.95)` is the mean of the worst 5 % for a loss, `lower_cvar(p, 0.05)` for a gain.
  Two methods, not a `tail=` argument, so that the tail is never left to a default.
  - **Hooks.** A head implements `_expected_excess(p, k)` and either `_tail_means(p, levels,
    upper)` or `_expected_deficit(p, k) = E[(k − Y)⁺]`; the default `_tail_means` is the formula
    above at `_quantiles`, so both hooks it calls must be ONNX-safe. A location-scale head
    implements `_standard_excess(z)` and `_standard_tail_means(levels, upper)`, the constants
    `c` of the standard distribution in Python, and serves `loc + scale·c`. Each tail is computed
    directly, never as `mean` minus the other, which would lose a small tail.
  - **Without a mean** the excess and the upper value are infinite, and so is the lower value
    where the support is unbounded below: `has_cvar` heads raise `ValueError` for each
    infinite one (`IndependentStudentT` and `IndependentSkewStudentT` with `df <= 1`: all three; `IndependentLevy`:
    `expected_excess` and `upper_cvar`, while its `lower_cvar` is finite, its support being
    positive); `IndependentCauchy` has no `has_cvar`. Where the existence of the mean
    depends on a distribution parameter that the network sets, no error can be raised
    without reading tensor values (§8.6): `IndependentLogLogistic` and `IndependentDagum`
    return `inf` for the
    excess and the upper value, element by element where `concentration <= 1` (design 0031,
    D2). Their lower value stays finite there, `inf` only beyond the float range, and
    `IndependentDagum` serves it up to `shape <= 20`, NaN above (designs 0033, 0045).
  - **Served**: `export_onnx(upper_cvar=..., lower_cvar=...)` (§14), by every head with
    `has_cvar` but `IndependentJohnsonSU`: no light enough graph is known for its tails
    (both forms of its row are needed and together multiply the size and run time of its
    graph by tens, design 0045), so the exporters raise `ValueError` (`_serve_tail_error`)
    and the head computes them in PyTorch only.

    | Head | `expected_excess(p, k)` | `upper_cvar`, `lower_cvar` |
    |---|---|---|
    | `IndependentNormal` | `scale·(max(−z, 0) + φ(a)·T₁(a)/(a + T₁(a)))`, `z = (k − loc)/scale`, `a = |z|`, `T₁ = 1/M − a` from the Mills ratio `M` (no cancellation of `φ − aQ`) | `loc ± scale·φ(z_α)/(1 − α)` and `/α` |
    | `IndependentLaplace` | `scale·(max(−z, 0) + ½e^{−|z|})` | `z_α + 1` beyond the median, `α(1 − z_α)/(1 − α)` before it; the mirror below |
    | `IndependentLogistic` | `scale·softplus(−z)` | `z_α − log(α)/(1 − α)` and `z_α + log1p(−α)/α` |
    | `IndependentGumbel` | `scale·Ein(e^{−z})` (`_math.ein_exp`) | with `x = −log α`: `z_α + Ein(x)/(1 − α)` and `z_α − e^x E₁(x)` (`_math.ein_float`, `e1_cf_float`, `e1_float`) |
    | `IndependentStudentT(df=ν)`, `ν > 1` | `scale·(max(−z, 0) + (ν + a²)/(ν − 1)·f(a) − a·P(T > a))`, whose two terms cancel by a factor of at most `ν` | `±(ν + z_α²)/(ν − 1)·f(z_α)/(1 − α)` and `/α` |
    | `IndependentStudentTLearnedDf` | as `IndependentStudentT`, with the learned `ν = df` a tensor: `c = exp(log_norm(ν))`, `P(T > a)` from the head's cdf, autograd giving its gradient in `ν` (design 0045) | `loc + scale·c(ν, α)`, the constants of `IndependentStudentT` in Python for the current `ν`, as the quantiles; plus, in training, the gradient in `ν` of `t + E[(T − t)⁺]/(1 − α)` at the fixed quantile `t`, whose derivative in `t` is 0 there (Rockafellar–Uryasev), so that the tail means have their full gradient in `ν`, which the quantiles do not (design 0045) |
    | `IndependentJohnsonSU` | with `V = e^{(Z−γ)/δ}`, `u = asinh((k − ξ)/λ)`: `(Y − k)⁺ = λ/2·((V − e^u)⁺ + (e^{−u} − V⁻¹)⁺)`, the excess of the log-normal `λV/2` at `λe^u/2` plus the deficit of `λV⁻¹/2` at `λe^{−u}/2` (the forms of `IndependentLogNormal`), their common normal score `γ + δu` given directly; the deficit swaps them (design 0045) | Rockafellar–Uryasev at the quantile, or `ξ + λ/2·(A − B)`, `A = e^{c²/2 − γc}Q(z_α − c)/(1 − α)`, `B = e^{c²/2 + γc}Q(z_α + c)/(1 − α)`, `c = 1/δ` (`Φ` and `α` below), in log space, per element the one that loses fewer digits (`(|q − ξ| + E/(1 − α))/|result − ξ|` against `coth(|log A − log B|/2)`), the second alone where the first's exponents could leave the float range; `±inf` beyond it. Not served (above) |
    | `IndependentAsymmetricLaplace` | `q₀s₂e^{−d/s₂}` above `loc`; `q₀a + p₀s₁(e^{−a/s₁} − 1 + a/s₁) + q₀s₂` below, `a = loc − k`, `s₁ = scale·κ`, `s₂ = scale/κ`, `p₀ = κ²/(1 + κ²)`; the deficit is the mirror | Rockafellar–Uryasev at the closed-form quantile |
    | `IndependentLogNormal` | with `w = (log k − loc)/scale`, `M(x)` the Mills ratio and `T₁`: `kφ(w)(s + T₁(w) − T₁(w − s))/(M(w)⁻¹M(w − s)⁻¹)` for `w ≥ s`; `mean·(1 − e^{−x})`, `x = s(s/2 − w)`, plus the deficit in the same form for `w ≤ 0`; `s + T₁(·) − T₁(·)` as the integral of `M⁻¹T₁ > 0`, by quadrature below `s = ½`; between, below `s = 1`, `k(expm1(x)Φ(s − w) + Φ(s − w) − Φ(−w))` with the mass by quadrature below `s = ½`, and from `s = 1` the difference `mean·Φ(s − w) − kΦ(−w)` itself (its second term is at most 0.53 of the first there, the largest ratio of the Mills ratios over the band from `s = 1`); `k <= 0`: `mean − k` | `exp(loc + s²/2 + log Φ(s − z_α) − log(1 − α))` and `exp(… + log Φ(z_α − s) − log α)` (`log_ndtr_safe`) |
    | `IndependentWeibull` | `λ Γ(1 + a) Q(a, u)` with `λ` = `scale`, `a = 1/c`, `c` = `concentration`, `u = (k/λ)^c`: one positive term, in log space (`log_gammainc_pair`); `k <= 0`: `mean − k` | `λ Γ(1 + a) Q(1 + a, u_α)/(1 − α)` and `λ Γ(1 + a) P(1 + a, u_α)/α`, `u_α = −log(1 − α)` in Python |
    | `IndependentLogLogistic` | with `a = 1/β`, `mean = scale·πa/sin(πa)`, `t = β log(k/scale)`: `mean·I_{1−F}(1 − a, a)`, `B(1 − a, a) = π/sin(πa)`, one positive term from `log(1 − F) = logsigmoid(−t)`, the incomplete beta function from the side below ½ (`log_betainc_lower`) and below `e^{−60}` its first term from the log of its argument; `1 − a` as `(β − 1)/β`; `k <= 0`: `mean − k`; `inf` for `β <= 1` | `mean·I_{1−α}(1 − a, 1 + a)/(1 − α)` and `mean·I_α(1 + a, 1 − a)/α`, in log space; beyond `α = ½` the lower one is the integral to ½ plus the binomial series of `(1 − v)^a` over `v ∈ [1 − α, ½]`, which stays finite as `β → 1`; `inf` for `β <= 1`, where the lower one is the Dagum head's below with `p = 1` |
    | `IndependentDagum` | with `c = 1/a`, `t = a log(k/b)`, `v = sigmoid(t) = F(k)^{1/p}`: the integral of the quantile function above `F(k)` minus `k(1 − F(k))` (Rockafellar and Uryasev), which cancels by a factor of about `a` far above the median; `k <= 0`: `mean − k`; `inf` for `a <= 1` | `∫` of the quantile function over each tail, `mean·I_{1−v}(1 − c, p + c)` and `mean·I_v(p + c, 1 − c)` with `v = α^{1/p}`, by the positive series on the side where it converges for `p < 10`; from `p = 10` the expansion `b p^c Σ_k e_k p^{−2k} λ^{c−1−2k} Γ(2k + 1 − c, λL)`, `λ = 1 + c/(2p)`, `L = −log α`, eleven terms, where `L ≤ p` (a series in `L/p`, convergent below 2π; the beta series beyond; design 0031, D4); `inf` for `a <= 1`. There, for `p <= 20`, the lower one is `p·B_v(A, B)/α`, `A = p + c`, `B = 1 − c <= 0`, `B_v` the unnormalised incomplete beta function, finite for `v < 1`: its positive series up to `w = 1 − u*`, `u* = min(½, 1/(A − 1))`, and beyond, the binomial series of `(1 − u)^{A−1}` over `u = 1 − w ∈ [1 − v, u*]`, terms `(u*^e − lo^e)/e`, `e = n + B`, from `exprel` where they cancel (design 0033), the coefficients carried as `d_n u*^n` and the terms scaled by `lo^B` where `B < 0`, so that no factor overflows (design 0045); `inf` where the value exceeds the float range; NaN for `p > 20` |
    | `IndependentGamma` | with `x = k/θ`, `θ` = `scale`, `a` = `concentration`: `θ (x f(x) + (a − x) Q(a, x))`, two positive terms up to the mean, the same form up to `a + c√a + 1` (`c = 1` below `a = 300`, 2.5 from there); beyond, `θ Q(a, x)(1 − δ)`, `δ = (1 − a)/D₁` from Legendre's continued fraction `Γ(a, x) = x^a e^{−x}/D₀`, evaluated from the bottom; `k <= 0`: `mean − k` | Rockafellar–Uryasev at the quantile `q`, written `θ a Q(a + 1, x)/(1 − α) − q expm1(log Q(a, x) − log(1 − α))`, `x = q/θ`, and the mirror with `P` and `α`: a positive term and a correction of the order of the error of `q` |
    | `IndependentTruncatedNormal` | `scale·∫_c^β (z − c)φ(z)dz/Z` with `c` the clamped standardised threshold, plus `low − k` below `low`: in pieces from the bound nearest the median, `Q(c)·(T₁(c) − r(L + T₁(c + L)))`, `r` the ratio of the densities at the ends of a piece of length `L` (by Gauss–Legendre for a short piece), and the piece's share of `Q` instead of `log Z`; the distances to the bounds and the width from original units; quadrature in shifted coordinates for a narrow interval; the deficit is the mirror | Rockafellar–Uryasev at the bisected quantile |
    | `IndependentCensoredNormal` | `scale·∫_c^β Q(t)dt` of the latent normal, `c` the standardised `max(k, low)`, plus `low − k` below `low`: `Q(c)·(U + L·Q(β)/Q(c))` above the median, two positive terms (`U` the truncated normal's), `L − ∫Φ` below it, the two pieces from 0 across it; the deficit is the mirror | Rockafellar–Uryasev at the closed-form quantile |
    | `IndependentSkewStudentT(df=ν)`, `ν > 1` | with `c = 2γ/(1 + γ²)`, `x = z`: `scale·cγ²·e(x/γ)` for `x ≥ 0`, `e` the Student's t excess; for `x < 0`, `w = −γx`, `scale·c(γ²M₁/2 + w/2 + A(w)/γ²)`, `A(w) = ∫₀^w (w − v)f(v)dv`, below `w = ½` from its power series `f(0)w²Σ bₙw²ⁿ/((2n + 1)(2n + 2))` (30 terms, ratios at most ¼), above as `w·P(0 < T < w) − (M₁/2)(1 − (1 + w²/ν)^{−(ν−1)/2})` with `expm1` and `log1p`; all terms positive; the deficit is the mirror, `γ → 1/γ` | Rockafellar–Uryasev at the quantile |
    | `IndependentKumaraswamy` | with `a` = `concentration1`, `b` = `concentration0`, `c = 1/a`, `mean = Γ(1 + c)Γ(1 + b)/Γ(1 + b + c)`: `mean·I_{1−k^a}(b + 1, c)`, one positive term (`log(1 − k^a) = log1mexp(a log k)`); `k <= 0`: `mean − k`; `k >= 1`: 0. From `b = 10` while `c ≤ b^(2/3)` and `T ≤ b`, `(c/b)` times the expansion below with `σ = c − 1`, `τ = (c + 1)/2` above `T = −b log(1 − k^a)` | with `v = (1 − α)^{1/b}`: `mean·I_v(b, 1 + c)/(1 − α)` and `mean·I_{1−v}(1 + c, b)/α`, by the positive series on the side where it converges, for `b < 10`; from `b = 10` while `c ≤ b^(2/3)` and `L ≤ b`, `b^{−σ} Σ_k e_k(σ) b^{−2k} λ^{−s_k} Γ(s_k){Q, P}(s_k, λL)`, `s_k = σ + 2k + 1`, `σ = c`, `λ = 1 + c/(2b)`, `L = −log(1 − α)`, eleven terms (the Dagum head's expansion with `σ = −c`; design 0031, D5) |
    | `IndependentBeta`, `Dirichlet` (each element's beta marginal) | with `X ~ Beta(a, b)`, `φ = a + b`, `μ = a/φ`: `(μ − k)S + g/φ`, `S = I_{1−k}(b, a)`, `g = kᵃ(1 − k)ᵇ/B(a, b)` (`log_beta_prefactor`), positive terms up to the mean; beyond it where `1 − k ≤ ¾` and `(1 − k)φ ≤ ¾(b + 1)`, the positive series of the beta CRPS (term ratios at most ¾, 80 terms in float32 and 150 in float64); `μ − k` below 0, 0 above 1; the deficit is the mirror `(b, a, 1 − k)`, with `k` passed exactly | upper: Rockafellar–Uryasev at the quantile, positive terms; lower: the same where the quantile `y > ½`, and `μ I_y(a + 1, b)/α − y·expm1(log I_y(a, b) − log α)` where `y ≤ ½`, the incomplete beta function then its own series (a small `a` puts the tail far below its quantile) |
    | `IndependentZeroOneInflatedBeta` | `p₁(1 − k)⁺ + p₀(−k)⁺ + p_mid·E[(X − k)⁺]`, the beta's; the deficit the mirror | Rockafellar–Uryasev at the quantile |
    | `IndependentLevy` | infinite: `ValueError` | `upper_cvar` infinite (`ValueError`); `lower_cvar` `scale·T₁(a)/a` with `erfc(a/√2) = α`, `T₁(a) = 1/M(a) − a` in Python: the difference below `a = 1`, the continued fraction `1/(a + 2/(a + 3/(a + …)))` above, to depth 400 |
    | `IndependentBernoulli` | `p·max(1 − k, 0) + (1 − p)·max(−k, 0)`; the deficit the mirror | Rockafellar–Uryasev at the integer quantile |
    | `IndependentPoisson` | with `n = ⌊k⌋` and the dual `G ~ Gamma(n + 1, 1)`: `E[(λ − G)⁺] + (n + 1 − k)·P(n + 1, λ)`, positive terms; `E[(λ − G)⁺] = (λ − a)P(a, λ) + λf(λ)` from the mean of `G` down, and below it the positive series `Σ i·sᵢ`, `sᵢ = λ^{a+i}e^{−λ}/Γ(a + i + 1)`, where it converges within 80 (float32) or 150 terms; `λ − k` below 0. The deficit: `E[(G − λ)⁺]` of `G ~ Gamma(m, 1)`, `m = ⌊k⌋ ≥ 1` (the gamma head's excess), plus `(k − m)·Q(m + 1, λ)` | Rockafellar–Uryasev at the integer quantile |
    | `IndependentNegativeBinomial` | Poisson given a gamma rate, so the Poisson head's dual mixed over the rate: with `n = ⌊k⌋`, `prob = r/(r + μ)` and `U ~ Beta(r, n + 1)`, `(r + n + 1)/prob·E[(U − prob)⁺] + (n + 1 − k)·P(Y ≥ n + 1)`, positive terms, the beta excess of `IndependentBeta` (design 0045); `μ − k` below 0. The deficit: `(r + m)/prob·E[(prob − U)⁺]`, `U ~ Beta(r, m)`, `m = ⌊k⌋ ≥ 1`, plus `(k − m)·P(Y ≤ m)` | upper: Rockafellar–Uryasev at the integer quantile; lower: the counts below the quantile `m` from `y·p(y) = μ·p′(y − 1)`, `p′` with concentration `r + 1`: `(μF′(m − 2) + m(α − F(m − 1)))/α`, two positive terms, where `q − E[(q − Y)⁺]/α` would cancel for a small `r` |
    | `IndependentBinomial` | with `j = ⌊k⌋ + 1` and `1 ≤ j ≤ n − 1`: `n·E[(p − B)⁺]`, `B ~ Beta(j, n − j)`, the integral over `p` of the derivative `n·P(Bin(n − 1, p) ≥ j)`, plus `(j − k)·P(Y ≥ j)` (design 0045); `np − k` below 0 and 0 from `n` on. The deficit is the mirror through `n − Y ~ Bin(n, 1 − p)` | upper: Rockafellar–Uryasev at the integer quantile; lower: `(np·F′(m − 2) + m(α − F(m − 1)))/α`, `F′` the cdf with `n − 1` trials |
    | `IndependentDiscreteLaplace` | from `k ≥ −1`, `p₊ʲ(1 + s₊)(j − k + s₊)/Z`, `j = ⌊k⌋ + 1`; below, `((1 + s₊)(s₊ + d) + B)/Z`, `d = −k`, `B = Σ_{m=1}^{M}(d − m)p₋ᵐ` summed directly up to `M < 32`, from there `−Mf − (M + 1)δ(f + s₋) + (1 + s₋)(f + s₋)E(x)` with `f = M + 1 − d`, `x = (M + 1)log(1 + 1/s₋)`, `δ = (1 + s₋)log(1 + 1/s₋) − 1` and `E(x) = e^{−x} − 1 + x` from their series: the terms of size `s₋²` cancelled by hand; the deficit swaps the rates | Rockafellar–Uryasev at the integer quantile |
    | `IndependentBetaBinomial` | `Σⱼ (j − k)⁺ P(j)` over the cdf's table, positive terms; the deficit `Σⱼ (k − j)⁺ P(j)`; NaN where `n > max_total_count` | Rockafellar–Uryasev at the integer quantile |
    | `IndependentMixtureDiscretizedLogistic` | `Σⱼ (j − k)⁺ P(j)` over `low, …, high`, positive terms; the deficit `Σⱼ (k − j)⁺ P(j)` | Rockafellar–Uryasev at the integer quantile |
    | `IndependentHistogram` | `Σᵢ πᵢ((bᵢ − k)⁺ + wᵢ(1 − tᵢ)²/2)` over the bins, `tᵢ = clamp((k − bᵢ)/wᵢ, 0, 1)`; the right tail `π_{K−1}((b_{K−1} − k)⁺ + E(D − (k − b_{K−1})⁺)⁺)`, the left `π₀(x − E min(D, x))`, `x = (b₁ − k)⁺`; the deficit the mirror | Rockafellar–Uryasev at the quantile |
    | `IndependentSplineQuantile` | per piece `wᵢ((oᵢ − r)⁺ + gᵢ(1 − t)²/2)`, `r = k − loc`; the right tail `b((o_K − r)⁺ + s_r e^{−(r − o_K)⁺/s_r})`, the left `a·s_l·E((o₁ − r)⁺/s_l)`; the deficit the mirror | Rockafellar–Uryasev at the closed-form quantile |
    | `IndependentRationalQuadraticSpline` | per piece `wᵢ((oᵢ − r)⁺ + gᵢ(∫_ξ¹ R − ρ(1 − ξ)))`, `ρ` the share of the gap below `r = k − loc` and `ξ` its level in the piece; the tails those of `IndependentSplineQuantile`; the deficit the mirror, the piece reflected with `δ₀` and `δ₁` swapped | Rockafellar–Uryasev at the closed-form quantile |
    | `MultivariateNormalTriL`, `MultivariateNormalLowRank`, `VariationalRegressionNormal`, `SparseGPRegressionNormal` | the normal's, per element, of the marginal or predictive `N(loc, σ)` (`σ` the norm of a row of the scale factor, or `s`) | the normal's: `loc ± σ·φ(z_α)/(1 − α)` and `/α` |
    | `MultivariateStudentTTriL`, `MultivariateStudentTLowRank`, `VariationalRegressionStudentT`, `ν > 1` | the Student's t's, per element, of the marginal or predictive `loc + σ·T` | the Student's t's |
    | `IndependentMixtureNormal`, `IndependentMixtureLaplace`, `IndependentMixtureLogistic`, `IndependentMixtureStudentT` (`ν > 1`), `IndependentMixtureLogNormal`, `MixtureMultivariateNormalDiag` (per element) | `Σⱼ wⱼ·Eⱼ[(Y − k)⁺]`, the components' own forms; the deficit likewise | Rockafellar–Uryasev at the bisected quantile, whose error enters to second order |
    | `IndependentHurdleGamma`, `IndependentHurdleLogNormal`, `IndependentZeroInflatedPoisson` | `π·(−k)⁺ + (1 − π)·E_B[(B − k)⁺]` with the base `B`; the deficit `π·k⁺ + (1 − π)·E_B[(k − B)⁺]` | Rockafellar–Uryasev at the quantile |
    | `IndependentZeroInflatedNegativeBinomial` | as the row above, with the negative binomial base | upper: Rockafellar–Uryasev at the integer quantile; lower: as its base, the zeros adding no count: `((1 − π)μF′_B(m − 2) + m(α − F(m − 1)))/α`, `F(m − 1) = π + (1 − π)F_B(m − 1)` from `m = 1` |
    | `IndependentRightCensoredWeibull`, `IndependentRightCensoredLogNormal` | the Weibull's or log-normal's, of the latent time `T` | the Weibull's or log-normal's |

    `GaussianCopulaLowRank` and `StudentTCopulaLowRank` serve the tails of each element
    from their marginal head, and set `has_cvar` on the instance to the marginal's.
    `EnsembleAverageDistribution` serves those of the view that gives its quantiles: the
    member with the averaged probabilities for histogram and Bernoulli members, else the
    mixture head of the members' components, whose excess is the weighted sum
    `Σᵢ wᵢ Eᵢ[(Y − k)⁺]` of its components' (`wᵢ = 1/M` for `M` members of one
    component each); it sets `has_cvar` on the instance for every member but the label
    ones, and raises `ValueError` without a mean (Student's t members with `df <= 1`).

- **9.17 Coverage of §9.15 and §9.16.** A new head, or a head that gains a closed form, implements
  `_entropy` and the hooks of §9.16 wherever a closed form exists, in the same change, with its
  row above, its columns in the catalog of the skill (`tests/test_skill.py`) and its formula in
  its Notes. Every other head is listed here, under one of the four headings below, with the
  reason checked against its design record or a measurement: a closed form that exists is
  never left unwritten without a decision recorded here. Its methods raise
  `NotImplementedError`; a gap that depends on the value of a distribution parameter returns
  NaN instead, since the graph cannot branch on a value (§8.6). `tests/layers/heads/test_risk.py`
  keeps the headings to these four.
  - **No closed form**: the entropy of mixtures (`IndependentMixture*` but
    `IndependentMixtureDiscretizedLogistic`, whose support is finite,
    `MixtureMultivariateNormalDiag`, `EnsembleAverageDistribution`), of `IndependentPoisson`,
    `IndependentNegativeBinomial` and the zero-inflated count heads (infinite series), of
    `IndependentJohnsonSU` (it needs `E[log cosh((Z − γ)/δ)]` of a standard normal `Z`), of
    `IndependentStable` (whose density has none) and of `AnyOrderCategorical` (a sum over
    all `C^E` label vectors, design 0037); the CVaR of `IndependentStable` (learned `α` and
    `β`, design 0028) and the expected excess of `IndependentTweedie`, a series of
    incomplete gamma functions like its cdf, whose CVaR would also need the quantiles that
    it does not have (§9.1, design 0031, D7).
  - **Not defined**: the differential entropy of a distribution with atoms besides a density
    (`IndependentCensoredNormal`, the hurdle heads, `IndependentZeroOneInflatedBeta`,
    `IndependentTweedie`).
  - **Not implemented, by decision** (design 0045): the entropy of `IndependentBinomial`,
    which has no closed form; its exact sum over the `total_count + 1` values needs a bound
    on `total_count` in the graph, as the `max_total_count` of `IndependentBetaBinomial`,
    which the head does not take. The lower CVaR of `IndependentDagum` without a mean
    where `shape > 20` (NaN): the series of design 0033 loses its digits there, and the
    expansion of design 0031, D4 needs `Γ(s, x)` of an order `s <= 0`, which `_math` does
    not have.
  - **No meaning**: CVaR for nominal (`IndependentCategorical`, `AnyOrderCategorical`), ordinal
    (`IndependentOrdinalLogistic`: its classes are ordered but have no distance, so it serves
    no mean), directional (`IndependentVonMises`, `VonMisesFisher`, `PowerSpherical`) and
    matrix (`Wishart`, `InverseWishart`) heads. Their tail methods raise `NotImplementedError`
    with that reason and the summaries to use instead, not the estimate from samples of the
    other heads, which would average labels or directions too.

## 10. Training

```python
loss_fn = kleros.losses.NLLLoss(head, reduction="mean", validate=True)
loss = loss_fn(params, y, weight=None, mask=None)
```

- **10.1** The head is stored with `object.__setattr__`, not registered as a submodule. So
  `loss_fn.state_dict()` is empty and `loss_fn.to(...)` does not touch the head.
- **10.2** The per-element loss is `head.train_nll`.
- **10.3 Masked targets may be NaN.** Masked `y` is replaced by `head.safe_value(p)` before the loss,
  and masked terms are removed with `torch.where`, never by multiplying (`NaN * 0 = NaN`).
- **10.4** `safe_value` defaults to the `location` distribution parameter. A head overrides it when that is not
  in-support or not finite (`CATALOG.md`). It never calls `mean`.
- **10.5 Reductions**: masked per-element terms are summed over event dims to `[B...]`, weighted,
  then:
  - `"mean"` divides by the number of samples, even with `weight` (unlike torch's weighted mean;
    the docstring says so);
  - `"sum"` returns the total; `"none"` returns `[B...]`.
- **10.6 Joint heads** give one term per vector. With a per-element `mask` the term is the exact
  marginal density of the observed elements of the vector; a vector with no observed element
  contributes nothing. `AnyOrderCategorical`, whose marginals have no closed form, gives the
  chain of its conditionals over the observed labels instead, in a random order in training
  mode as in its `train_nll` (§9.4, design 0037). `weight` must be constant within a vector, otherwise `ValueError`.
- **10.7** `validate=True` checks the support of observed `y` eagerly, given params where the support
  depends on them (`y <= total_count` for the binomial heads) (for a joint head, of the observed
  part of each vector) and raises `ValueError` naming the
  positions. Use `validate=False` under `torch.compile`.
- **10.8** `validate=True` also checks the target scale **once**, on the first call of each loss: it
  standardises the observed `y` of that batch with the head's statistics (after the head's
  target transform and stats mask) and issues a `UserWarning` if, for some element, the
  spread is outside `[1e-3, 1e3]` or an affine head's mean exceeds `1e3` in absolute value.
  The spread is the std for affine heads (judged with at least 8 observed values) and the
  mean for scale-only heads (the harmonic mean for `IndependentLevy` and the geometric mean
  for `IndependentLogLogistic` and `IndependentDagum`, §7.2; for
  `IndependentStable` the median and half the interquartile range); zero spreads are
  not judged. The message names the element and
  the statistics, and says to call `estimate_target_stats_` or pass the statistics. Heads
  without statistics are not checked. The check uses the head's buffers, not per-row
  statistics passed to `forward`, which the loss never sees.
- **10.9 Ensembles train their members, not the ensemble** (design 0008, D8): the loss is the mean
  of the members' losses, each on its own prediction, never the loss of the averaged
  prediction, which couples the members and removes their disagreement. `NLLLoss` with
  `reduction="mean"` on params `[B, k, ...]` and the target `[B, k, ...]` is this mean. The
  ensemble (the mixture of the members) is what is evaluated and early-stopped.
- **10.10** Every loss of `kleros.losses` raises `TypeError` for `EnsembleAverageDistribution`
  (design 0018, D5): it is for evaluation and serving, and the message says to train each
  member on its own loss, `NLLLoss(head.member)` with the target `head.member_target(y)`.
  Its `log_prob` and `nll` issue a `UserWarning` when gradients are enabled, the params
  require them and the head is in training mode, which catches a loss written by hand on
  the average density.
- **10.11** `NLLLoss` raises `TypeError` for a head that is a Bayesian module (a last-layer head): it
  trains with `ELBOLoss`, because without the KL divergence its posterior covariance collapses.
- **10.12** `NLLLoss` and `ELBOLoss` raise `TypeError` for a head that maximum likelihood does not
  train (`IndependentSplineQuantile`, whose density is piecewise constant): it trains with
  `CRPSLoss`. The message says why and names the loss; the objective is never switched
  silently.
- **10.13** If `params` is not a dict with the head's names, raise `TypeError` explaining that heads
  return params and that `head.to_torch(params)` gives a distribution.

**10.14 CRPS** for heads with `has_crps` (design 0010):

```python
loss_fn = kleros.losses.CRPSLoss(head, reduction="mean", validate=True)
loss = loss_fn(params, y, weight=None, mask=None)
```

- **10.15** The same storage of the head, masks, weights, reductions and checks as `NLLLoss`, with
  its own name in every message. The per-element loss is `head.crps(params, y)` divided by
  the unit of `y` that the head's buffers define (1 for a head without statistics): the
  score has the units of `y`, so a sum over elements in original units would be dominated
  by the element with the largest unit. The unit is `target_scale`, and
  `exp(target_loc)·target_scale` for `IndependentLogNormal`, `IndependentMixtureLogNormal`
  and `IndependentHurdleLogNormal`, whose statistics describe `log y`: a relative spread
  times the typical size of `y`. `head.crps` itself is in
  original units (§4).
- **10.16** `NLLLoss` and `CRPSLoss` are both proper, so both recover the true distribution when the
  head's family contains it. They differ in what one target can do to the fit: the
  gradient of the CRPS in `y` is bounded by 1, that of the NLL grows with the distance of
  `y` (for the normal, as its square). The user guide gives the measured differences.
- **10.17** The loss sees the head's buffers only. With per-row statistics (§7), pass
  `weight = 1 / target_scale` of each row.
- **10.18** A head without `has_crps` raises `NotImplementedError` when the loss is built; the
  message names the loss that trains it. `IndependentStudentT` with `df <= 1/2`, whose
  score is infinite, and `IndependentSkewStudentT` with `df <= 1`, whose score has no
  closed form there, raise `ValueError` at the first call.

**10.19 ELBO** for models with Bayesian modules:

```python
loss_fn = kleros.losses.ELBOLoss(head, model, num_train=N, kl_weight=1.0)
loss = loss_fn(params, y, weight=None, mask=None)
# = NLLLoss(head, reduction="mean")(params, y, ...) + kl_weight * kleros.infer.kl_divergence(model) / N
```

**10.20** Neither `head` nor `model` is registered as a submodule.

## 11. Initialisation

**11.1** `head.init_bias_(proj, zero_weight=False, **values)` sets the slice of `proj.bias` for each named
distribution parameter. Each value goes through its role's inverse (to standardised units), then its
constraint's inverse.

- **11.2** Keywords are distribution-parameter names or the probs alias. Unknown keywords, out-of-constraint values and
  wrong shapes (§6) raise `ValueError`.
- **11.3** Distribution parameters not passed keep their current bias.
- **11.4** `proj` must be the `nn.Linear`, `nn.LazyLinear`, `LinearEnsemble` or `MatryoshkaLinear`
  feeding the head, with `out_features == input_size`. A `LinearEnsemble` gets the same bias
  in every member, a `MatryoshkaLinear` in every nested size (`zero_weight=True` zeroes the
  matching columns of every member's or size's weight). An uninitialised `LazyLinear` raises
  `ValueError("proj is a LazyLinear that has not been initialised yet; run one forward pass first, e.g. model(x[:2])")`.
- **11.5** Last-layer heads have no `proj`: their `init_bias_` raises `TypeError`, pointing to
  `estimate_target_stats_`, which sets their starting point (`loc ≈ target_loc`,
  `noise_scale = target_scale`).
- **11.6 Sparse GP heads** also need `head.init_inducing_(features, generator=None)` before
  training, under `torch.no_grad()`: `num_inducing` rows of `features` (`[N, in_features]`)
  drawn without replacement become the inducing points, the lengthscale becomes the mean
  pairwise distance of at most 1000 rows (float64), and the variational posterior restarts
  at the prior; it sets the buffer `inducing_initialised` and returns the head. Fewer rows
  than `num_inducing`, the wrong width, non-finite or all-equal features raise `ValueError`.
  Not k-means (design 0006, §6).
- **11.7 Posterior fit** (designs 0016 and 0020), optional: `VariationalRegressionNormal`
  and `SparseGPRegressionNormal` have `fit_posterior_(batches, *, num_train=None,
  kl_weight=1.0, fit_noise=False)`; `VariationalRegressionStudentT` has
  `fit_posterior_(batches, *, fit_noise=False)`, with its own `num_train` and `kl_weight`;
  `VariationalDiscriminativeClassificationCategorical` and
  `SparseGPClassificationCategorical` have `fit_posterior_(batches, *, num_train=None,
  kl_weight=1.0, max_iter=1000, tol=1e-9)`. It is called under `torch.no_grad()` after
  training, or in place of training the posterior when the features are fixed. `batches`
  yields `(features, y)` or `(features, y, mask)` as the loss takes them and is read once,
  so a generator works; targets are standardised with the head's buffers, and per-row
  statistics and weights are not supported. It writes the optimum of the bound of
  `ELBOLoss(head, model, num_train, kl_weight)` for the given features into the existing
  posterior parameters (`weight_loc`, `bias_loc`, `scale_tril_raw`, `cov_log_scale`; or
  `inducing_loc`, `constant`, `scale_tril_raw`), and `noise_rho` by alternating (EM) with
  `fit_noise=True`, the Gamma prior of the Student-t's noise precision included; it adds no
  parameter or buffer, keeps nothing between calls and returns the head. The regression
  heads accumulate sufficient statistics in float64 on the CPU (also for a head on MPS) and
  solve in closed form. The classification heads keep the features of `batches` for the
  call, set the covariance in closed form, and minimise the convex problem in the means by
  majorize-minimize steps with Böhning's bound on the Hessian of the cross-entropy,
  accelerated by SQUAREM and computed in float64: the bound never rises, and reaching
  `max_iter` before its relative change falls below `tol` warns (`UserWarning`) and keeps
  the last step. `SparseGPClassificationCategorical` needs `expected_nll="jensen"`. The
  generative classifier has no fit (design 0020, D5). Covariance factors come from the
  Cholesky factor of the precision, reversed, never from an inverse. A malformed batch, an
  observed non-finite target or a label that is not a class index, no rows, an invalid
  argument, `expected_nll="delta"`, an output of the GP head with no observed target, or a
  posterior conditional standard deviation (a diagonal entry of the Cholesky factor of the
  whitened covariance, the marginal one for a diagonal covariance) below `2e-6` times the
  prior's raise `ValueError`.
- **11.8 Piecewise-linear embeddings** need `layer.estimate_bins_(x_train)` before training, under
  `torch.no_grad()`: `x_train` is `[N, num_features]` with `N > num_bins`; the bin edges become
  its quantiles (`CATALOG.md`). It sets the buffer `bins_estimated` and returns the layer. The wrong
  shape, too few rows, non-finite values or a feature with one distinct value raise
  `ValueError`; a feature with a single bin warns. Their `forward` raises `ValueError` until
  the bins are estimated or loaded, so an export without bins fails too.
- **11.9 Random Fourier features** need a lengthscale before training: the constructor argument
  `lengthscale`, or `layer.estimate_lengthscale_(features, generator=None)` under
  `torch.no_grad()`, with `features` `[N, in_features]`, `N >= 2`, the inputs of the layer for
  training rows. The lengthscale becomes the mean pairwise distance of at most 1000 rows drawn
  without replacement and `input_loc` the mean of all rows, both in float64 (the rule of
  `init_inducing_`); it sets the buffer `lengthscale_initialised` and returns the layer. The
  wrong shape, fewer than two rows, non-finite or all-equal features raise `ValueError`.
  `forward` raises `ValueError` until a lengthscale is passed, estimated or loaded, so an
  export without one fails too: no default is right for every input scale.
- **11.10** `zero_weight=True` also zeroes the matching rows of `proj.weight`. For `num_components > 1`, at
  least one passed value must differ across components; otherwise `ValueError`, because identical
  components never separate.
- **11.11 Calibration after training** (designs 0029, 0034), optional:
  `head.fit_calibration_(raw, y, mask=None, *, method=None, target_loc=None,
  target_scale=None, **known)` under `torch.no_grad()` takes the raw output of the network
  on held-out rows, `[N..., input_size]`, their targets, and the keywords of `forward`, and
  sets the buffers of one map to minimise the mean NLL of the observed entries (NaN targets
  are unobserved), in float64 on the CPU whatever the device of the head (MPS has no
  float64): a head with a tensor elsewhere fits a CPU copy of itself and copies the
  fitted buffers back, in their device and dtype. `head.calibration_methods` lists the maps, the default
  first; `method=None` takes it, another name raises `ValueError`, and a head with none
  raises `NotImplementedError`. A fit resets the buffers of the other maps to the
  identity, never depends on their current values, and returns the head.
  - `IndependentBernoulli` and `IndependentCategorical` serve
    `logits = logit_scale * ℓ / temperature + logit_bias`, with `ℓ` the logits at
    temperature 1 (after the link of the Bernoulli head); `init_bias_` inverts the map, so
    that the values passed are those of the params. `temperature=1.0` is a constructor
    argument (finite, `> 0`, otherwise `ValueError`), a float32 buffer of shape `()`;
    `_constructor_kwargs` records it, so the export metadata does (§14.10).
    `logit_scale` (1) and `logit_bias` (0) are float32 buffers of the shape of `logits`.
  - `"temperature"` (their default) fits `T` by Newton's method on `1 / T`, safeguarded by
    bisection. `"platt"` (Bernoulli) fits `logit_scale` and `logit_bias` per element and
    `"vector"` (categorical) per element and class, by Newton's method with a backtracking
    line search, the last bias held at 0 and the biases centred afterwards.
  - `"sigma"` is the map of every head with a location and a scale role: the float32
    buffer `calibration_scale` of shape `event_shape` (1) multiplies `target_scale` (or the
    per-row `target_scale`) for the role scale only (§7), and `init_bias_` divides by it,
    so that the values passed are those of the params. One factor per element, one per
    vector of a joint head (constant along it); a grid of `log s` over
    `[log 1e-3, log 1e3]` in 111 equal steps of about 1/8, then golden-section search.
  - The wrong shapes, observed targets outside the support, no observed entry, non-finite
    raw values on observed rows, logits that predict no better than equal probabilities
    (or the opposite of `y`), logits that separate the targets (the NLL still decreases at
    `T = 2⁻³⁰`, or Newton's method does not converge in 100 steps), a Platt element whose
    targets are all equal, a class that no target of an element takes (vector scaling), a
    fitted `logit_scale <= 0`, an element without an observed target and a best factor at
    an end of the grid (σ) raise `ValueError`.
  - A `state_dict` without these buffers loads with the identity.

## 12. Bayesian modules

**12.1** Every Bayesian module subclasses `kleros.layers.BayesianModule` and follows these rules:

- **12.2** `forward` returns a plain tensor (or params, if it is also a head).
- **12.3** `kl() -> scalar tensor`: the closed-form KL divergence from its posterior to its prior,
  recomputed on every call, never cached.
- **12.4 Sampling** happens when `module.training` is `True`, or inside `kleros.infer.mc_sample(model)`.
  Otherwise the module is deterministic (posterior mean), so exported graphs are deterministic.
- **12.5** `with kleros.infer.mc_sample(model):` enables sampling in every Bayesian module of `model` and restores
  the previous state on exit, even on error.
- **12.6** `kleros.infer.mc_predict(model, *inputs, num_samples=)` runs the model `num_samples` times inside
  `mc_sample` and stacks the params on a new leading dim `[num_samples, B..., ...]`. Full
  predictive samples: `head.sample(kleros.infer.mc_predict(...), (n,))`.
- **12.7** `kleros.infer.kl_divergence(model)` sums `kl()` over all Bayesian modules in `model`; 0 for a
  model without one. `mc_predict` raises `ValueError` for such a model (every pass would agree).
- **12.8** Randomness uses the torch global generator. Tests fix the seed.
- **12.9 Posterior and prior**: mean-field Gaussian `N(μ, σ²)` per weight with
  `σ = softplus(ρ) + 1e-6·σ_p`, and a fixed prior `N(0, σ_p²)`; `prior_scale=None` means
  `σ_p = 1/√fan_in`. Means start as in the plain layer, `σ = init_scale·σ_p` (default 0.1).
  `BayesianEmbedding` has `σ_p = 1` by default and draws its means from the prior,
  `N(0, σ_p²)`, which is the plain layer's `N(0, 1)` at the default.
- **12.10 KL** is closed form and centred, `½ Σ (φ(σ²/σ_p²) + μ²/σ_p²)` with `φ(r) = r − 1 − log r`
  (`_math.phi_ratio`), computed in at least float32 (§8).
- **12.11 Sampling** uses the local reparameterisation trick for linear and convolutional layers:
  the pre-activation is drawn from `N(x·μ, x²·σ²)` with its variance in at least float32, also
  under autocast, plus the smallest normal float before the square root, so a zero input keeps
  a finite gradient. The outputs of one sample that share weights (the positions of a
  convolution) are drawn independently: each keeps its marginal, and the loss is then not an
  unbiased estimate of the ELBO.
- **12.12 Export**: `export_onnx` and `export_pt2` turn sampling off in every Bayesian module for the
  export, also inside `mc_sample`, and restore it: exported graphs are the posterior mean.
- **12.13** `ELBOLoss` raises `ValueError` for a model without a Bayesian module (use `NLLLoss`), a
  `num_train` that is not a positive int, or a negative or non-finite `kl_weight`, and when
  its head was built for another `num_train` or `kl_weight` (`VariationalRegressionStudentT`).
- **12.14 Last-layer heads** (`CATALOG.md`) are Bayesian modules that **never sample their weights**: their
  `forward` integrates over the posterior in closed form, so `sampling` is always `False`, and
  training mode and `mc_sample` do not change their output. Their `train_nll` is the negative
  expected log likelihood under the posterior (a deterministic bound; with
  `expected_nll="delta"` the sparse GP classification head uses a second-order approximation
  instead, which is not a bound, design 0006, D3), and their `kl()` is
  centred in the whitened factor of design 0002 (of the inducing values for the sparse GP heads,
  design 0006). `mc_predict` raises `ValueError` when every
  Bayesian module of the model is a last-layer head; with sampling modules below them, it
  stacks their analytic params.

## 13. Layer catalog

`CATALOG.md` lists every layer: its distribution parameters (shape, constraint, role), the
target transform if any, how quantiles and `transform_noise` are computed, whether `rsample`
exists, overrides of `safe_value` or `train_nll`, extra summaries, and restrictions. It is
part of this specification. A new layer adds its entry there in the same change that adds
its code.

## 14. Serving

```python
kleros.serving.export_onnx(
    model, example_inputs, path, *,
    summaries=None,          # e.g. ("mean", "stddev"); None -> the head's defaults (CATALOG.md)
    quantiles=None,          # e.g. (0.05, 0.5, 0.95); None -> the head's defaults
    upper_cvar=(),           # e.g. (0.95,): outputs "upper_cvar95" (§9.16), has_cvar heads but Johnson SU
    lower_cvar=(),           # e.g. (0.05,): outputs "lower_cvar5"
    include_params=False,    # also export params as "params.<name>"
    input_names=None,        # required when the model takes more than one input
    head=None,               # found with kleros.serving.find_head(model) when omitted
    dynamic_batch=True,      # dim 0 of every input is dynamic
    noise_input=False,       # add input "noise" and output "sample" (transform_noise)
    **export_kwargs,         # passed to torch.onnx.export, e.g. opset_version, dynamic_shapes
)
```

- **14.1 Mode**: the model is exported in `eval()` under `torch.no_grad()`, outside `mc_sample`.
  Previous modes are restored afterwards (`try`/`finally`).
- **14.2 Constants**: inside the export, each sparse GP head computes the inverse Cholesky factor of
  its inducing points once and uses it as a constant (`_export_constants`), and computes it
  again on every call outside (design 0006, D5): ONNX has no Cholesky, and the head keeps no
  hidden state.
- **14.3 Summaries** are head methods that take `p`: `mean` and `stddev` for most heads, `probs` and
  `mode` for categorical heads, `mean` and `circular_stddev` for von Mises heads, `mean` (a
  vector inside the ball) and `stddev` per coordinate for directional heads,
  `noise_stddev` and `epistemic_stddev` for the regression last-layer heads, `ood_score` for
  the sparse GP heads (and `ood_rank` once estimated), `entropy` for every head with
  `has_entropy` (§9.15), the sparse GP classification head included, and
  `feature_log_density` for the generative and sparse GP classification heads once estimated
  (`head.supported_summaries()` lists them).
- **14.4 Export warnings**: before tracing, the exporters pass the params of the example inputs to
  the head's eager check, which may warn (W2, W3 of design 0002) or name the missing step for
  an unsupported summary.
- **14.5 Names**: `"mean"`, `"stddev"`, `"p50"`, `"upper_cvar95"`, `"lower_cvar5"`, `"params.loc"`,
  ... An unsupported summary raises `ValueError` listing the supported ones, and so do
  `upper_cvar` or `lower_cvar` levels for a head without `has_cvar`. Outputs follow the order
  summaries, quantiles, upper and lower tail means, params, sample. Quantile names use plain
  decimals, without exponents, and the tail means the same digits after `upper_cvar` or
  `lower_cvar`:

  ```python
  dec = (Decimal(repr(float(q))) * 100).normalize()
  s = format(dec, "f")
  if "." in s:
      s = s.rstrip("0").rstrip(".")
  name = "p" + s.replace(".", "_")
  # 0.5 -> p50 · 0.025 -> p2_5 · 0.9999999 -> p99_99999 · 1e-7 -> p0_00001
  ```

- **14.6 Inputs**: `example_inputs` is a tensor or a tuple of tensors, positional to `model.forward`.
  Names default to `("x",)`. With a dynamic batch, each example input needs batch size ≥ 2
  (`torch.export` specialises size-1 dims), otherwise `ValueError`.
- **14.7 Noise input**: with `noise_input=True` the graph takes an extra input `"noise"` (a dict of
  noise becomes `"noise.<name>"`) of shape `[S, B..., *event_shape]` with a dynamic `S`, and
  returns `"sample"` = `transform_noise(params, noise)`. The caller draws the noise, so the graph
  stays deterministic.
- **14.8 Wiring check**: `model(*example_inputs)` must return a dict with exactly the head's names and
  shapes; otherwise raise, explaining that the model must end in the head.
- **14.9 `find_head`** returns the outermost head. Zero or several raise an error asking for `head=`.
- **14.10 Metadata** (JSON under the ONNX key `"kleros"`): `kleros_version`, `torch_version`,
  `opset_version`, the head's class name and constructor arguments (without `target_loc` / `target_scale`), input names and shapes, and
  output names and shapes with the exact float level of each quantile and tail mean.

**14.11 PyTorch programs**: `kleros.serving.export_pt2(model, example_inputs, path, *, ...,
aoti=False, inductor_configs=None, **export_kwargs)` takes every argument of `export_onnx`
with the same rules (mode, summaries, names, inputs, noise, wiring check), and exports the same
served module with `torch.export.export` (`export_kwargs` go there).

- **14.12** `aoti=False` writes a `torch.export` archive (`torch.export.save`) with the metadata JSON in
  its extra file `kleros.json`. Results equal eager exactly.
- **14.13** `aoti=True` compiles it with `torch._inductor.aoti_compile_and_package`; the metadata JSON is
  under the key `"kleros"` of the package metadata (`aot_inductor.metadata`, which user
  `inductor_configs` may extend). `inductor_configs` without `aoti=True` is a `ValueError`.
- **14.14** The metadata is that of `export_onnx` without `opset_version`, plus `"format"`:
  `"exported_program"` or `"aoti"`.
- **14.15** `kleros.serving.load_pt2(path)` loads either format (an AOTInductor package holds
  `data/aotinductor/`) and returns a `ServedProgram`: `metadata`, `input_names`,
  `output_names`, `format`, and `__call__(inputs)` taking a tensor (one input) or a mapping by
  input name and returning a dict by output name, under `torch.no_grad()`. A file that is not a
  `.pt2` archive or has no kleros metadata is a `ValueError`; so are wrong input names.

## 15. Persistence

- **15.1** Save weights with `state_dict` (safetensors, or `torch.save` loaded with `weights_only=True`).
  Never pickle modules.
- **15.2** `select_members_` replaces the parameters of the ensemble modules by smaller ones: the
  `state_dict` of a pruned model loads into the same model built with `ensemble_size=m`.
- **15.3** The raw layout gives meaning to `proj`'s weights, so a layout change is a breaking change:
  update `tests/layers/heads/test_golden_layout.py` first, then the code, and note it in `CHANGELOG.md`.

## 16. Dependencies

- **16.1** Python ≥ 3.11, `torch >= 2.14`. CI runs 2.14 and the latest release. No compatibility code for
  older versions.
- **16.2** Extras: `[export]` = onnx, onnxscript and onnxruntime;
  `[docs]` = sphinx, numpydoc, sphinx-gallery, matplotlib, torchvision and scipy (for the
  gallery; scipy is the reference of the accuracy example, design 0021) and the theme;
  `[dev]` = every extra plus pytest, ruff, mypy and pre-commit.
- **16.3** Optional dependencies are imported lazily inside functions, never at module import or in
  constructors. A missing one raises `ImportError` naming the extra.

## 17. Metrics

`kleros.metrics` evaluates predictive distributions on held-out targets: calibration (§2), sharpness
and proper scoring rules (design 0025).

- **17.1 Evaluation path only.** Metrics run eagerly and are never exported or used as a training
  loss, so §8.6 and §8.8 do not bind them.
- **17.2 Head first.** A metric takes `(head, p, y)` and checks them as the head's methods do (§6),
  keyword-only arguments after them (§4.1). It returns a value per element (`[B..., *event_shape]`,
  with a trailing dim for several levels) or per row (`[B...]`) for joint scores, in the units of `y`
  (§4.5); it does not reduce, so masks and weights are a mean over the selected entries.
- **17.3 Precision.** Pair sums and other cancelling sums run in float64; results have the dtype of `p`.
- **17.4 Randomness** enters only through `generator=` (§9.13): the uniform draws of the PIT at atoms,
  the samples of the energy and variogram scores, the resampled labels of `ece_reference`.
- **17.5 Estimates name their bias.** A score estimated from samples uses an unbiased estimator where
  one exists (the energy score divides its pair sum by `m(m − 1)`). The binned expected calibration
  error is always returned with `ece_reference`, the error of a perfectly calibrated classifier on the
  same predictions (design 0025, D2 and D3).
