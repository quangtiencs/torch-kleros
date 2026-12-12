# Kleros specification

The standards every Kleros layer follows. Where code and this file disagree, this file wins.
`AGENTS.md` says how to work in the repository.

Contents: 1 Scope · 2 Terms · 3 Example · 4 API rules · 5 Declaring heads · 6 Shapes ·
7 Standardisation · 8 Numerics · 9 Head methods · 10 Training · 11 Initialisation ·
12 Bayesian modules · 13 Layer catalog · 14 Serving · 15 Persistence · 16 Dependencies

---

## 1. Scope

Kleros provides probabilistic layers for PyTorch:

- **Distribution heads** map a network's output to the parameters of the conditional
  distribution `p(y | x)`. They are trained by maximum likelihood and served as deterministic
  ONNX graphs.
- **Bayesian modules** have a variational posterior over their own weights and are trained with
  the ELBO.
- **Spectral layers** bound the Lipschitz constant of a backbone, so that distances between
  inputs survive into the features that distance-aware heads use (design 0006).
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
| **spectral layer** | A drop-in replacement for `nn.Linear`, `nn.Conv*d` or `nn.BatchNorm*d` that divides its weight by `max(1, σ / coeff)`, with `σ` its Lipschitz constant, so that the layer never stretches distances by more than `coeff` (§13). Not a Bayesian module: it has no posterior. |
| **numerical embedding** | A layer that maps numerical features `[B..., num_features]` to one vector per feature, `[B..., num_features, embedding_dim]`, before the backbone (§13). Deterministic: not a Bayesian module. |
| **random features** | The output of a layer that applies fixed random projections and a nonlinearity, `[B..., in_features]` to `[B..., out_features]`, so that the inner product of two outputs estimates a kernel of the two inputs (§13). The projections are buffers, never trained. Deterministic once drawn: not a Bayesian module. |
| **ensemble member** | One of the `k` networks of an ensemble module (`TabMBackbone`, `LinearEnsemble`). The member dim is dim −2 of their tensors, `[B..., k, features]`; a head on top treats it as one more batch dim, so params are `[B..., k, ...]` (§6, §13). |
| **nested size** | One of the sizes `m_1 < … < m_g = in_features` of a `MatryoshkaLinear`: the layer reads the first `m_i` coordinates of its input for output `i`. The nested dim is dim −2 of its output, `[B..., g, out_features]`; the layers and the head after it treat it as one more batch dim (§6, §13). |
| **bin edges** | The quantiles of each training feature that split its range into the bins of a piecewise-linear embedding: set by `estimate_bins_`, saved in the `state_dict` (§11, §13). |
| **last-layer head** | A head that owns the last layer of the network and a posterior over its weights: a head and a Bayesian module at once. Its input is the features, not raw, and it integrates over its posterior in closed form instead of sampling (§12, §13, design 0002). The sparse GP heads are last-layer heads whose posterior is over the values of a Gaussian process at inducing points (design 0006). |
| **inducing points** | The `M` points `Z` in feature space at which a sparse GP head keeps its posterior; variational parameters, not a model choice: more points never lower the optimal bound. `init_inducing_` sets them to training features (§11). |
| **OOD score** | A summary that grows with the distance of an input from the training data: `ood_score = min(1, σ_f²/σ₀²)` of the sparse GP heads, 0 on well-covered training features and 1 where only the prior remains (§13). `feature_log_density` of the classification heads is one with the opposite sign: lower is further. |
| **OOD rank** | `ood_rank` of the sparse GP heads: the mid-rank of a raw OOD score (`ood_score` for regression, `−feature_log_density` for classification) among its quantiles on held-out validation data, in `[0, 1]`. Its thresholds mean the same for every model and both heads (§13). |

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

0. **Namespaces, as in PyTorch** (`torch.nn`, `torch.optim`, ...). Every public name has exactly one
   import path; the top-level `kleros` package re-exports only these namespaces and `__version__`.

   | Namespace | Contents |
   |---|---|
   | `kleros.layers` | heads, Bayesian modules, last-layer heads, spectral layers, numerical embeddings, random features, ensemble layers and `select_members_`, `MatryoshkaLinear`, `DistributionHead`, `BayesianModule`, `ParamSpec` |
   | `kleros.losses` | `NLLLoss`, `CRPSLoss`, `ELBOLoss` |
   | `kleros.infer` | `mc_sample`, `mc_predict`, `kl_divergence` |
   | `kleros.serving` | `export_onnx`, `export_pt2`, `load_pt2`, `ServedProgram`, `find_head` |
   | `kleros.constraints` | the constraint registry (§5) |

   A new kind of component (for example optimizers) gets its own namespace, added to this table.
1. **Constructors are keyword-only.** Positional arguments raise `TypeError`.
2. **Heads return a plain dict of tensors**, never a `torch.distributions.Distribution` and never
   a dict subclass (pytrees match the exact type, so a subclass breaks `torch.export`).
3. **No hidden state** between calls. The only state is mode flags: `training` and Monte Carlo
   sampling (§12).
4. **Size the projection from the head**: `nn.Linear(n, head.input_size)`, or
   `nn.LazyLinear(head.input_size)`. `kleros.layers.X.params_size(**same_kwargs)` gives the same number
   without an instance. A head takes `in_features` only if it owns weights (§13 says which).
5. **The head does the transforms.** Head methods take `y` and return results in original units.
   The head applies standardisation and its own transforms (for example `log y` for LogNormal).
   Callers never standardise or transform by hand.
6. **Pass objects, not indices**: `kleros.losses.NLLLoss(head)`, `head.init_bias_(proj, ...)`. Docs never
   use `model[-1]`.
7. **Errors say what was expected, what was received, and the exact fix**, for example
   `"IndependentNormal(event_shape=1) expects 2 input features (= IndependentNormal.params_size(event_shape=1)), got 64"`.

## 5. Declaring heads

`param_specs()` is the single source of truth for a head.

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

From `param_specs()` the base class derives `input_size`, `params_size`, the raw layout, the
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
| `lower_cholesky` | lower triangle from the raw block; diagonal `softplus(x) + min_positive` | diagonal `inverse_softplus(v − min_positive)`; needs a lower-triangular matrix with diagonal `> min_positive` |
| `unit_vector` (design 0005) | `x / ‖x‖` along the last axis, scaled by `max |x|` first, so that `x²` neither overflows nor underflows | the unit vector itself; needs `|‖v‖² − 1| <= 1e-6 · E` |

A new constraint is added to this table together with its forward map, inverse and tests.

- **Raw size**: a constraint gives the raw size of a shape (`Constraint.raw_size`); every
  constraint but `lower_cholesky` uses `prod(shape)`. `lower_cholesky` stores the lower
  triangle of shape `(..., n, n)` in `n(n + 1)/2` raw values per matrix, row by row in
  `torch.tril_indices(n, n)` order: `[L00, L10, L11, L20, L21, L22, ...]`.

- **`min_positive`** (default `1e-6`) is the floor of every positive value. For role `scale` it
  is relative to `target_scale`; otherwise it is absolute.
- **Which positive constraint**: `positive` (softplus) for distribution parameters with role
  `scale`, which standardisation keeps near 1; `positive_exp` for unitless positive distribution
  parameters without a role (shape values such as `asymmetry` or `tailweight`), which span orders
  of magnitude, so a log link trains them better. The cap at 80 keeps `exp` finite in float32.
- **Probs alias**: a `logits` distribution parameter (`logits_softmax` or `logits_sigmoid`) also
  accepts `probs` (`gate_logits` → `gate_probs`) in `init_bias_`. Passing both is a
  `ValueError`.
- **Raw layout**: the raw last dim concatenates each distribution parameter, in `param_specs()` order,
  flattened row-major. `IndependentNormal(event_shape=3)` → `[loc0, loc1, loc2, s0, s1, s2]`.
- **Hyper-parameters** (`df`, `num_components`, `min_positive`, `bisection_steps`, ...) are
  Python values. Constants that depend only on them (for example `lgamma(df)`) are computed in
  Python.
- **Sources** (design 0003). A distribution parameter comes from raw (`source="raw"`, the
  default), is **known** (`"known"`: passed per row as `forward(raw, name=tensor)`, of shape
  `[B..., *spec.shape]`, or given to the constructor for every row; the number of trials of a
  binomial head), or is owned by the **head** as an `nn.Parameter` shared by all rows
  (`"head"`: the cutpoints of an ordinal head, the `df` of `IndependentStudentTLearnedDf`).
  Only raw distribution parameters take raw values, a role or `init_bias_`, which raises
  `ValueError` for the others. A known parameter without a value raises `TypeError`, and so
  does an unknown keyword of `forward`.
- **Last-layer heads** (§13) own their last layer. They declare `param_specs()` for names,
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

**Ensembles.** An ensemble module adds the member dim before the features:
`TabMBackbone` maps `[B..., in_features]` to `[B..., k, hidden_size]`, and the head after a
`LinearEnsemble` returns params `[B..., k, ...]`. The target is then exactly
`[B..., k, *event_shape]`: expand it, `y[:, None].expand(-1, k, *y.shape[1:])`, or take one
batch per member (§10, §13).

A head that reduces the member dim, `EnsembleAverageDistribution` (§13), takes raw
`[B..., k, input_size]` and returns the member's params `[B..., k, ...]`. Its `y` is
`[B..., *event_shape]`, and its other outputs have the shapes of the table, without `k`.
Its losses take the member head and `head.member_target(y)`, `[B..., k, *event_shape]`
(§10). Raw or params with another member count raise `ValueError` with both shapes.

**Nested sizes.** `MatryoshkaLinear` adds the nested dim before the features:
`[B..., in_features]` maps to `[B..., g, out_features]`, one row per nested size. The layers
after it and the head treat `g` as one more batch dim, so params are `[B..., g, ...]` and the
target is exactly `[B..., g, *event_shape]`: `y[:, None].expand(-1, g, *y.shape[1:])`. After
`select_size_(m)` the layer returns `[B..., out_features]`, without the nested dim.

**Joint heads** (`head.joint_ndims = 1`, the `Multivariate*` heads) model the last event dim as
one random vector. `log_prob` and `pdf` are joint, of shape `[B..., *event_shape[:-1]]`, and `nll`
sums the remaining event dims to `[B...]`. `cdf`, `mean`, `stddev` and quantiles stay marginal,
per element, with the shapes above. Elementwise heads have `joint_ndims = 0`.

**No implicit right-aligned broadcasting.** It silently pairs the wrong axes (`y: [B]` against
`loc: [B, 1]` gives `[B, B]`). Therefore:

- `y` must match exactly, otherwise `ValueError` with both shapes. If event dims are missing,
  the message suggests `y.unsqueeze(-1)` or `event_shape=()`.
- `weight` and `mask` are `[B...]` (per sample) or `[B..., *event_shape]` (per element). A
  per-sample value is reshaped to `[B..., 1, ..., 1]`. Any other shape is a `ValueError`.
- **`mask` is `bool`, and `True` means observed.**
- Target statistics are a scalar or exactly `event_shape` (§7); per-row statistics passed to
  `forward` are exactly `[B..., *event_shape]`. `init_bias_` values are a scalar,
  exactly `event_shape`, or exactly `spec.shape`; an `event_shape` value gets trailing size-1 dims
  appended to reach `spec.shape`.

## 7. Standardisation

The roles in `param_specs()` decide the kind of standardisation. Buffers are float32, of shape
`event_shape`, defaulting to `0` and `1`:

| Kind | When | Buffers | `estimate_target_stats_(y)` |
|---|---|---|---|
| affine | some distribution parameter has role `location` | `target_loc`, `target_scale` | population mean and std |
| scale-only | role `scale` but no `location` (positive supports, counts) | `target_scale` | mean of `y` over observed entries; needs mean `> 0` |
| none | no role | none | `TypeError` |

Shifting `y` would leave a positive support, hence scale-only. Its statistic is the mean, not
the std or the median: it is defined for data with zeros and for constant data (design 0001,
Q2). Scale-only heads reject `target_loc=` and heads without a role reject both arguments, with
`TypeError`.

**Setting them**

- Constructor: `target_loc=` / `target_scale=`, each a scalar or exactly `event_shape`.
- `head.estimate_target_stats_(y, mask=None, *, robust=False) -> head`:
  - `y` is `[N..., *event_shape]`; reduces over all dims except the trailing event dims;
  - ignores masked entries and NaNs; population statistics (`ddof=0`), accumulated in float64;
  - applies the head's own target transform first (for example `log y`, requiring `y > 0` on
    observed entries);
  - raises `ValueError` if an element has fewer than 2 observed values or zero spread, and
    suggests passing `target_scale=`;
  - `robust=True` (affine heads, and `IndependentHistogram`, where it sets the bounds, §13;
    `TypeError` for scale-only heads) uses the median and `IQR / 1.349`, linear
    interpolation between order statistics as `numpy.quantile`, so that a few extreme
    targets cannot set the scale of the bulk.
- Both paths require finite values and `target_scale > 0`.

**Transforms by role** (the network predicts standardised `v`; `forward` returns original units)

| Role | Original units |
|---|---|
| `location` | `target_loc + target_scale * v` |
| `scale` | `target_scale * v` |
| `None` | unchanged |

`target_loc` / `target_scale` are reshaped by appending trailing size-1 dims to match
`spec.shape` (§6).

**NLL offset**: NLL in original units = standardised NLL + `Σ log target_scale` over observed
elements, plus the log-Jacobian of the head's own target transform (`Σ log y` for `log y`).
Gradients match up to rounding.

**Per-row statistics**: `head(raw, target_loc=None, target_scale=None)` standardises each row
with its own statistics, tensors of exactly `[B..., *event_shape]` (§6), in place of the
buffers of the same name. Each one replaces only its own buffer, so an exposure passes only
`target_scale` and a baseline prediction only `target_loc`.

- Scale-only heads take `target_scale` only and heads without a role neither, with
  `TypeError` (as in the constructor). A non-tensor is a `TypeError` that points to the
  constructor for a single value.
- Values are not checked (that would read tensor values on the serving path, §8): the caller
  passes a positive, finite `target_scale`.
- `min_positive` stays relative to the statistics of the row.
- Only `forward` changes. The params are in original units, so every other method, the loss
  and the exported graph work unchanged; each statistic becomes a named input of the graph.
- **No target leakage.** `forward` takes no target. A per-row statistic must be computable
  when predicting, from the row's inputs and from training data only: an exposure, a window
  of history that ends before the target, a group statistic estimated out of fold, or a
  baseline predicted out of fold. Never from the row's own `y`.
- The buffers stay the fallback for rows without statistics of their own (a new group, a
  short history) and are what the target-scale check of `NLLLoss` compares with (§10).
  Estimate them with `estimate_target_stats_` as usual.

**Buffer dtype**: if a head finds its buffers in a dtype other than float32 or float64 (for
example after `model.half()`), it raises `TypeError` saying to use `torch.autocast` instead of
`.half()`. fp16 overflows above 65504 and bf16 keeps only about 3 significant digits.

## 8. Numerics

- **Compute dtype**: head methods compute in `torch.promote_types(input.dtype, torch.float32)`
  and return that dtype. So fp16 and bf16 inputs give float32 outputs, and float64 stays float64.
- **Autocast**: head methods disable autocast for the input's device type, only when it is
  enabled there. No autocast context is traced into an exported graph.
- **Centred formulas only.** For example the mixture variance is `Σ w_k (s_k² + (μ_k − mean)²)`,
  never `Σ w_k (s_k² + μ_k²) − mean²`. With μ ≈ 250000 and s = 0.5, the second form gives 0
  instead of 0.707 in float32.
- **Precision floor**: float32 resolves `|target_loc| · 2⁻²⁴` (0.0156 at 250000). When
  `|target_loc| / target_scale > 1e4`, the docs recommend float64 inputs, or
  `include_params=True` with float64 post-processing.
- **Out-of-support `y`**: `log_prob` returns `-inf`, never NaN, and never raises. The eager check
  is in `NLLLoss(validate=True)` (§10).
- **Training path** (`log_prob`, `nll`, `train_nll`, `safe_value`, `rsample`, `kl`, `crps`): any
  differentiable op. No `.item()` and no Python `if` on tensor values, so
  `torch.compile(fullgraph=True)` works.
- **Exception: the eager checks of `NLLLoss(validate=True)`** (§10). They read tensor values on
  the host, which syncs the device, so that a wrong input fails or warns where it happens: the
  support check on every call, and once, on the first call of each loss, the target-scale
  check and the head's own warnings (`_loss_warnings`; for last-layer heads W1 and W4 of
  design 0002, D10). All are off with `validate=False`, which `torch.compile(fullgraph=True)`
  needs, and the one-time checks are also skipped while `torch.compiler.is_compiling()`. The
  exporters run a second eager check on the example inputs before tracing
  (`_export_warnings`; W2 and W3 of design 0002, §14). The sparse GP heads warn on the first
  loss and at export when `init_inducing_` has not run, and at export when the lengthscale
  exceeds the largest distance between inducing points, and the classification head at
  export when `num_inducing < 2 · num_categories` (design 0006, D9). No head method and nothing on the
  serving path takes part, so exported graphs are unaffected. Any new eager check belongs
  under `validate` or the exporters' check and must be listed here.
- **Serving path** (`forward`, `mean`, `stddev`, `quantile(s)`, `transform_noise`, and `cdf` when
  quantiles use it), and the `forward` of numerical embeddings and random features: ONNX-safe
  ops only: arithmetic,
  `sqrt`, `pow`, `atan`, `sin`, `cos`, `sinh`, `cosh`, `asinh`, `floor`, `exp`, `log`, `log1p`,
  `expm1`, `erf`, `sign`, `abs`, `softplus`, `sigmoid`, `softmax`, `log_softmax`, `logsumexp`,
  `where`, `cumsum`, `gather`, `clamp`, `matmul`, `concat`, reductions. Not allowed: `lgamma`, `digamma`,
  `erfinv`, `erfc`, `gammainc`, `betainc`, `searchsorted`, `torch.distributions`, random
  sampling, `.item()`.
- **Special functions**: the forbidden torch ops have ONNX-safe replacements in `_math.py`, the
  same code in eager and exported graphs (design 0001, D7):

  | Function | Method | Absolute error |
  |---|---|---|
  | `lgamma` | Lanczos (g = 7, n = 9) | relative 2e-6 (float32) |
  | `ndtr`, `ndtri(p, 1 − p)` | `erf` above −1.5, rational `erfc` approximations below (Cephes in float64, Numerical Recipes in float32); `ndtri`: Acklam's approximation and two log-space Newton steps | `ndtr` relative 1e-13 (float64) and 6e-7 (float32) in the lower tail; `ndtri` 1e-13 (float64), 2e-6 (float32) |
  | `gammainc(a, x)` | centred prefactor and a 256-term series, summed in one block, for `a < 300`, Wilson–Hilferty above | 2e-5 |
  | `log_gammainc_pair(a, x)` | `log P` from the series of `gammainc` below `a + √a + 1`, `log Q` from Legendre's continued fraction above (16 steps in float32, 48 in float64), a small-`a` form of `Q`, `log1mexp` for the other log; Wilson–Hilferty from `a = 300` | either log 1e-11 (float64), 5e-5 (float32), for normal-float `x` |
  | `expm1(x)` | Taylor series for `abs(x) < 0.1` (to `x⁶` in float32, `x¹²` in float64), `exp(x) − 1` above | relative 3e-16 / 1e-15 (float64), 2e-7 / 6e-7 (float32), below / above the switch |
  | `betainc(a, b, x, 1 − x)` | centred prefactor and a 512-term series (swap at `x > ½`), summed in blocks of 128, for `ab/(a + b) ≤ 1000`, Paulson's approximation above | 3e-5 (float32, `min(a, b) < 1e5`), 2e-6 (float64) |
  | `weibull_moments(k)` | `lgamma`, and a zeta series for `k ≥ 4` | relative 3e-6 (float32) |
  | `student_t_ppf(q, df)` | pure Python, bisection on the float64 cdf | relative 1e-10 |
  | `log_ndtr_safe(x)` (serving path) | the log of `ndtr`'s `erfc` factors below `x = -1.5`, so it never underflows; `log1p(-ndtr(-x))` above | relative 2e-12 (float64), 2e-7 (float32) |
| `ndtri_log(log p, log(1 − p))` | Acklam's tail formula from `log t` of the smaller tail and three Newton steps on `log_ndtr_safe`, with the Mills ratio taken directly | relative 1e-15 (float64), 2e-6 (float32), for `log p` down to `-6e8` |
| `log_bessel_iv_scaled(ν, κ)` (design 0005) | `log I_ν(κ) − ν log κ − κ`: power series (40 terms) for `√(ν² + κ²) < 15`, Debye's uniform expansion (8 terms, in `s = √(ν² + κ²)` and `ν/s`, regular at `ν = 0`) above | relative 1e-9 (float64), 3e-7 (float32), `ν <= 511.5`, `κ <= 1e6` |
| `bessel_ratio_moments(ν, κ)` | `log A` and `A' = Var(μᵀy)` for `A = I_{ν+1}/I_ν`: the term-by-term difference of two Debye expansions and its derivative, or the ratio of the series | relative 5e-7 (float64), 5e-5 (float32) for `1 − A` and `A'` |
| `log_ndtr(x)` (training path) | the asymptotic series below `x = -10` (float32) or `-40` (float64), so that float32 gradients stay correct (torch's are 0 at `x = -1e6`); `log1p(-ndtr(-x))` above `x = 5`, where torch's value loses its relative accuracy (8 % at `x = 15` in float64); `torch.special.log_ndtr` in between | relative 2e-6 (float32) for values and gradients |
| `ein_exp(t)` (training path, design 0011) | `Ein(e^t)`, the entire exponential integral `∫₀^x (1 − e^{−u})/u du`: its power series (30 terms) up to `t = 1.375`, `t + γ + E₁(e^t)` from 20 steps of the continued fraction of `E₁` above, which never forms `log(e^t)` | relative 1e-15 (float64), 3e-7 (float32); 1e-6 for the derivative |
| `erf_small(x)` (training path) | the Maclaurin series of `erf` (13 terms) for `abs(x) <= ½`; `torch.erf` is accurate in absolute terms only, 1e-4 of `erf(0.003)` in float32 | relative 5e-16 (float64), 2e-7 (float32) |

  Truncated series return 1 when their terms peak beyond the series length, which happens
  only far above the mean. `tests/test_math.py` checks every bound against scipy.
- **Sparse GP heads** (design 0006, D4): squared distances in the expanded form after
  centring both arguments on the mean of the inducing points, clamped at 0; `K_ZZ` factorised
  in float64 with a fixed jitter `1e-6·σ₀²` (no retry loop), or in float32 with `1e-4·σ₀²` on
  MPS, chosen by device type; always used through the explicit inverse `L⁻¹`, also in
  training; `σ_f²` clamped at 0 and the smallest normal float added before `sqrt`. ONNX has no
  Cholesky: the exporters compute `L⁻¹` once (§14).
- **Exported precision**: ONNX has no `Log1p` or `Expm1`; the exporter writes `log(1 + x)` and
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

- `pdf = exp(log_prob)`. Every head implements `cdf` (needed for calibration), except nominal
  heads (categorical), whose labels have no order, and directional heads (design 0005), whose
  unit vectors have none either: their `cdf` and `quantiles` raise `NotImplementedError`
  (design 0001, D11), and their `default_quantiles()` is `()`.
- **Quantile gradients**: quantiles that bisect (`_math.bisect`) get the implicit gradient
  `−(∂F/∂θ − ∂q/∂θ) / F'(Q)` at the result, never the gradient of the brackets; the loop
  runs without gradients. The extra cdf evaluation happens only while gradients are
  recorded, so exported graphs are unchanged. Integer quantiles have no gradient.
- **Samples lie in the support.** `sample`, `rsample` and `transform_noise` round a draw that
  float rounding puts on a bound or beyond the largest float to the nearest float inside
  (`_to_support`: `[tiny, 1 − eps/2]` on (0, 1), `[tiny, max]` on (0, ∞), `±max` on the
  real line, from `torch.finfo`), so `log_prob` of every sample is finite.
- `train_nll` is overridden only when a head trains with a different objective than its
  predictive NLL; §13 documents every override.
- **CRPS** (`has_crps`, designs 0010 and 0011): `CRPS(F, y) = ∫ (F(x) − 1{x ≥ y})² dx
  = E|X − y| − ½E|X − X'|`, a proper scoring rule in the units of `y`, in closed form. It
  is non-negative, finite wherever `E|X|` is, and its derivative in `y` is `2F(y) − 1`. A
  head without a closed form raises `NotImplementedError`, whose message gives the estimate
  from samples.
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
    | `IndependentSplineQuantile` | a sum of non-negative terms per piece and per tail, §13 |
    | `IndependentHistogram` | a sum of non-negative terms per bin, §13 |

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
  - **No closed form here**: `IndependentTruncatedNormal`, `IndependentWeibull`,
    `IndependentBeta` and the count heads have published forms, not yet implemented
    (design 0011 says what each needs); `IndependentJohnsonSU` and the mixtures of other
    families have none. The CRPS is a score of one real variable: joint, directional and
    nominal heads have none by definition.
- **KL divergence** (`has_kl`): closed forms within a family, for the encoder of a variational
  autoencoder against its prior. `p` and `q` must have the same batch shape (no broadcasting,
  §6). The formulas are centred, so they keep their accuracy when `p` is close to `q` and at large
  concentrations: sums of non-negative terms such as `φ(r) = r − 1 − log r`, `e^x − 1 − x`, and the
  Bregman divergence of `lgamma` written with Stirling's formula (`_math.lgamma_bregman`), never
  differences of large `lgamma` terms. Heads: Normal, LogNormal, Laplace, Cauchy, Gumbel, Weibull,
  Gamma, Beta, Dirichlet, `MultivariateNormalTriL` (with `M = L₂⁻¹L₁`:
  `(Σᵢ φ(Mᵢᵢ²) + Σᵢ>ⱼ Mᵢⱼ² + ‖L₂⁻¹Δ‖²)/2`), `MultivariateNormalLowRank` (Woodbury with the QR
  capacitance factors), Bernoulli, Categorical, Histogram (the categorical KL of the bins,
  whose widths cancel), Poisson, von Mises and von Mises-Fisher (the
  Bregman divergence of `log I_ν − ν log κ`, by 8-point Gauss–Legendre on `A` when
  `|κ₂ − κ₁| <= κ₁/2`; `κ₂ = 0` is the uniform). `PowerSpherical` has none between two of its
  parameter sets; both directional heads have `kl_divergence_uniform(p)`, the exact divergence
  from the uniform distribution on the sphere, the prior of a hyperspherical VAE. Other families have no
  closed form; the error message gives the Monte Carlo estimate with `rsample`.

**Bound distribution**: `d = head.bind(p)` stores `head` and `p` and nothing else. Every head
method that takes `p` is available on `d` without it: `d.log_prob(y)`, `d.cdf(y)`, `d.quantile(q)`,
`d.sample(...)`, ... Only `mean` and `stddev` become properties (`d.mean`, `d.stddev`), as in
`torch.distributions`. It is a plain Python object, not a pytree;
inside compiled or exported code, call the head methods directly.

**Quantiles**

- Levels are converted with `float(q)`, must lie in `(0, 1)`, and must be distinct. They become a
  constant `[S]` tensor in the graph.
- **Closed form** where possible: `loc + scale * z`, with `z` computed in Python (stdlib, or
  `_math.student_t_ppf`). Monotone transforms reuse the base quantile.
- **Root finding** otherwise: an ONNX-safe `cdf` plus a bracket `(lo, hi)`, unrolled in the
  graph, with the implicit-function gradient (`_math.implicit_gradient`).
  - **Safeguarded Newton or Halley** where the cdf is an incomplete gamma or beta function,
    smooth and unimodal in density (design 0009): Gamma and HurdleGamma by Newton
    (`_math.newton_root`) in `log y`, 6 steps from Wilson–Hilferty; Beta, Dirichlet and
    PowerSpherical by Halley (`_math.halley_root`) in `logit y`, on the log of the smaller
    tail, 7 steps from the start of Numerical Recipes' `invbetai`, in a bracket from the
    least subnormal to its mirror. The normal quantile of a served level in the start comes
    from Python (`ndtri` of a constant costs AOTInductor minutes of compilation). Each step
    takes the Newton or Halley step when it stays inside the current bracket and the
    midpoint otherwise, and costs one cdf evaluation; the slope is the centred prefactor of
    the series, and Halley's second derivative follows from it in closed form. The step
    counts are fixed: they reach the accuracy of the cdf.
  - **Bisection** (`_math.bisect`) for mixtures and `IndependentVonMises` (multimodal or
    piecewise targets): `bisection_steps` iterations (default 30).
  - Accuracy tiers, for `q ∈ [1e-4, 1 − 1e-4]` in float32 and float64 (design 0001, D8 and
    Q3): **exact** (closed forms: rounding only), **erf** (`|cdf(Q(q)) − q| ≤ 1e-5`: the
    `ndtri` form and bisection on `erf`-based cdfs) and **special** (`≤ 1e-4`: root finding
    on `gammainc` or `betainc`). Each head's Notes name its tier. When a scale is near
    `min_positive` a bisection's error is bounded only in x, by
    `(hi − lo) · 2^−bisection_steps`; where the exact quantile is not representable (it
    rounds to a bound of the dtype), the result is the nearest representable value.
  - **Integer quantiles** (counts) are `min{k : F(k) ≥ q}` by integer bisection between
    Cantelli brackets; they may be off by one when `q` lies within the tier of a jump of `F`.

**Sampling** is split into a random step and a deterministic step:

| Step | Random? | Gradient w.r.t. `p` | Purpose |
|---|---|---|---|
| `base_noise` | yes | — (uses only shapes and hyper-parameters) | draw standard noise |
| `transform_noise` | no | yes; ONNX-safe | map noise to samples in original units |
| `sample` | yes | no (`torch.no_grad`) | `transform_noise(p, base_noise(p, ...))`; every head has it |
| `rsample` | yes | yes | the same with gradients; reparameterisable heads only, otherwise `NotImplementedError` |

- Noise is a tensor, or a dict of tensors for multi-part noise, each `[*sample_shape, B..., *event_shape]`.
- `generator=` is a `torch.Generator`; otherwise the torch global generator is used.

## 10. Training

```python
loss_fn = kleros.losses.NLLLoss(head, reduction="mean", validate=True)
loss = loss_fn(params, y, weight=None, mask=None)
```

- The head is stored with `object.__setattr__`, not registered as a submodule. So
  `loss_fn.state_dict()` is empty and `loss_fn.to(...)` does not touch the head.
- The per-element loss is `head.train_nll`.
- **Masked targets may be NaN.** Masked `y` is replaced by `head.safe_value(p)` before the loss,
  and masked terms are removed with `torch.where`, never by multiplying (`NaN * 0 = NaN`).
- `safe_value` defaults to the `location` distribution parameter. A head overrides it when that is not
  in-support or not finite (§13). It never calls `mean`.
- **Reductions**: masked per-element terms are summed over event dims to `[B...]`, weighted,
  then:
  - `"mean"` divides by the number of samples, even with `weight` (unlike torch's weighted mean;
    the docstring says so);
  - `"sum"` returns the total; `"none"` returns `[B...]`.
- **Joint heads** give one term per vector. With a per-element `mask` the term is the exact
  marginal density of the observed elements of the vector; a vector with no observed element
  contributes nothing. `weight` must be constant within a vector, otherwise `ValueError`.
- `validate=True` checks the support of observed `y` eagerly, given params where the support
  depends on them (`y <= total_count` for the binomial heads) (for a joint head, of the observed
  part of each vector) and raises `ValueError` naming the
  positions. Use `validate=False` under `torch.compile`.
- `validate=True` also checks the target scale **once**, on the first call of each loss: it
  standardises the observed `y` of that batch with the head's statistics (after the head's
  target transform and stats mask) and issues a `UserWarning` if, for some element, the
  spread is outside `[1e-3, 1e3]` or an affine head's mean exceeds `1e3` in absolute value.
  The spread is the std for affine heads (judged with at least 8 observed values) and the
  mean for scale-only heads; zero spreads are not judged. The message names the element and
  the statistics, and says to call `estimate_target_stats_` or pass the statistics. Heads
  without statistics are not checked. The check uses the head's buffers, not per-row
  statistics passed to `forward`, which the loss never sees.
- **Ensembles train their members, not the ensemble** (design 0008, D8): the loss is the mean
  of the members' losses, each on its own prediction, never the loss of the averaged
  prediction, which couples the members and removes their disagreement. `NLLLoss` with
  `reduction="mean"` on params `[B, k, ...]` and the target `[B, k, ...]` is this mean. The
  ensemble (the mixture of the members) is what is evaluated and early-stopped.
- Every loss of `kleros.losses` raises `TypeError` for `EnsembleAverageDistribution`
  (design 0018, D5): it is for evaluation and serving, and the message says to train each
  member on its own loss, `NLLLoss(head.member)` with the target `head.member_target(y)`.
  Its `log_prob` and `nll` issue a `UserWarning` when gradients are enabled, the params
  require them and the head is in training mode, which catches a loss written by hand on
  the average density.
- `NLLLoss` raises `TypeError` for a head that is a Bayesian module (a last-layer head): it
  trains with `ELBOLoss`, because without the KL divergence its posterior covariance collapses.
- `NLLLoss` and `ELBOLoss` raise `TypeError` for a head that maximum likelihood does not
  train (`IndependentSplineQuantile`, whose density is piecewise constant): it trains with
  `CRPSLoss`. The message says why and names the loss; the objective is never switched
  silently.
- If `params` is not a dict with the head's names, raise `TypeError` explaining that heads
  return params and that `head.to_torch(params)` gives a distribution.

**CRPS** for heads with `has_crps` (design 0010):

```python
loss_fn = kleros.losses.CRPSLoss(head, reduction="mean", validate=True)
loss = loss_fn(params, y, weight=None, mask=None)
```

- The same storage of the head, masks, weights, reductions and checks as `NLLLoss`, with
  its own name in every message. The per-element loss is `head.crps(params, y)` divided by
  the unit of `y` that the head's buffers define (1 for a head without statistics): the
  score has the units of `y`, so a sum over elements in original units would be dominated
  by the element with the largest unit. The unit is `target_scale`, and
  `exp(target_loc)·target_scale` for `IndependentLogNormal`, whose statistics describe
  `log y`: a relative spread times the typical size of `y`. `head.crps` itself is in
  original units (§4).
- `NLLLoss` and `CRPSLoss` are both proper, so both recover the true distribution when the
  head's family contains it. They differ in what one target can do to the fit: the
  gradient of the CRPS in `y` is bounded by 1, that of the NLL grows with the distance of
  `y` (for the normal, as its square). The user guide gives the measured differences.
- The loss sees the head's buffers only. With per-row statistics (§7), pass
  `weight = 1 / target_scale` of each row.
- A head without `has_crps` raises `NotImplementedError` when the loss is built; the
  message names the loss that trains it. `IndependentStudentT` with `df <= 1/2`, whose
  score is infinite, raises `ValueError` at the first call.

**ELBO** for models with Bayesian modules:

```python
loss_fn = kleros.losses.ELBOLoss(head, model, num_train=N, kl_weight=1.0)
loss = loss_fn(params, y, weight=None, mask=None)
# = NLLLoss(head, reduction="mean")(params, y, ...) + kl_weight * kleros.infer.kl_divergence(model) / N
```

Neither `head` nor `model` is registered as a submodule.

## 11. Initialisation

`head.init_bias_(proj, zero_weight=False, **values)` sets the slice of `proj.bias` for each named
distribution parameter. Each value goes through its role's inverse (to standardised units), then its
constraint's inverse.

- Keywords are distribution-parameter names or the probs alias. Unknown keywords, out-of-constraint values and
  wrong shapes (§6) raise `ValueError`.
- Distribution parameters not passed keep their current bias.
- `proj` must be the `nn.Linear`, `nn.LazyLinear`, `LinearEnsemble` or `MatryoshkaLinear`
  feeding the head, with `out_features == input_size`. A `LinearEnsemble` gets the same bias
  in every member, a `MatryoshkaLinear` in every nested size (`zero_weight=True` zeroes the
  matching columns of every member's or size's weight). An uninitialised `LazyLinear` raises
  `ValueError("proj is a LazyLinear that has not been initialised yet; run one forward pass first, e.g. model(x[:2])")`.
- Last-layer heads have no `proj`: their `init_bias_` raises `TypeError`, pointing to
  `estimate_target_stats_`, which sets their starting point (`loc ≈ target_loc`,
  `noise_scale = target_scale`).
- **Sparse GP heads** also need `head.init_inducing_(features, generator=None)` before
  training, under `torch.no_grad()`: `num_inducing` rows of `features` (`[N, in_features]`)
  drawn without replacement become the inducing points, the lengthscale becomes the mean
  pairwise distance of at most 1000 rows (float64), and the variational posterior restarts
  at the prior; it sets the buffer `inducing_initialised` and returns the head. Fewer rows
  than `num_inducing`, the wrong width, non-finite or all-equal features raise `ValueError`.
  Not k-means (design 0006, §6).
- **Closed-form posterior** (design 0016), optional: `VariationalRegressionNormal` and
  `SparseGPRegressionNormal` have `fit_posterior_(batches, *, num_train=None, kl_weight=1.0,
  fit_noise=False)`, called under `torch.no_grad()` after training, or in place of training
  the posterior when the features are fixed. `batches` yields `(features, y)` or
  `(features, y, mask)` as the loss takes them; targets are standardised with the head's
  buffers, and per-row statistics and weights are not supported. The sufficient statistics
  are float64 on the CPU (also for a head on MPS). It writes the maximiser of the bound of
  `ELBOLoss(head, model, num_train, kl_weight)` for the given features into the existing
  posterior parameters (`weight_loc`, `bias_loc`, `scale_tril_raw`, `cov_log_scale`; or
  `inducing_loc`, `constant`, `scale_tril_raw`), and `noise_rho` by alternating (EM) with
  `fit_noise=True`; it adds no parameter or buffer, keeps nothing between calls and returns
  the head. The covariance factor comes from the Cholesky factor of the precision, reversed,
  never from an inverse. A malformed batch, an observed non-finite target, no rows, an
  invalid argument, an output of the GP head with no observed target, or a posterior
  standard deviation below `2e-6` times the prior's raise `ValueError`.
- **Piecewise-linear embeddings** need `layer.estimate_bins_(x_train)` before training, under
  `torch.no_grad()`: `x_train` is `[N, num_features]` with `N > num_bins`; the bin edges become
  its quantiles (§13). It sets the buffer `bins_estimated` and returns the layer. The wrong
  shape, too few rows, non-finite values or a feature with one distinct value raise
  `ValueError`; a feature with a single bin warns. Their `forward` raises `ValueError` until
  the bins are estimated or loaded, so an export without bins fails too.
- **Random Fourier features** need a lengthscale before training: the constructor argument
  `lengthscale`, or `layer.estimate_lengthscale_(features, generator=None)` under
  `torch.no_grad()`, with `features` `[N, in_features]`, `N >= 2`, the inputs of the layer for
  training rows. The lengthscale becomes the mean pairwise distance of at most 1000 rows drawn
  without replacement and `input_loc` the mean of all rows, both in float64 (the rule of
  `init_inducing_`); it sets the buffer `lengthscale_initialised` and returns the layer. The
  wrong shape, fewer than two rows, non-finite or all-equal features raise `ValueError`.
  `forward` raises `ValueError` until a lengthscale is passed, estimated or loaded, so an
  export without one fails too: no default is right for every input scale.
- `zero_weight=True` also zeroes the matching rows of `proj.weight`. For `num_components > 1`, at
  least one passed value must differ across components; otherwise `ValueError`, because identical
  components never separate.

## 12. Bayesian modules

Every Bayesian module subclasses `kleros.layers.BayesianModule` and follows these rules:

- `forward` returns a plain tensor (or params, if it is also a head).
- `kl() -> scalar tensor`: the closed-form KL divergence from its posterior to its prior,
  recomputed on every call, never cached.
- **Sampling** happens when `module.training` is `True`, or inside `kleros.infer.mc_sample(model)`.
  Otherwise the module is deterministic (posterior mean), so exported graphs are deterministic.
- `with kleros.infer.mc_sample(model):` enables sampling in every Bayesian module of `model` and restores
  the previous state on exit, even on error.
- `kleros.infer.mc_predict(model, *inputs, num_samples=)` runs the model `num_samples` times inside
  `mc_sample` and stacks the params on a new leading dim `[num_samples, B..., ...]`. Full
  predictive samples: `head.sample(kleros.infer.mc_predict(...), (n,))`.
- `kleros.infer.kl_divergence(model)` sums `kl()` over all Bayesian modules in `model`; 0 for a
  model without one. `mc_predict` raises `ValueError` for such a model (every pass would agree).
- Randomness uses the torch global generator. Tests fix the seed.
- **Posterior and prior**: mean-field Gaussian `N(μ, σ²)` per weight with
  `σ = softplus(ρ) + 1e-6·σ_p`, and a fixed prior `N(0, σ_p²)`; `prior_scale=None` means
  `σ_p = 1/√fan_in`. Means start as in the plain layer, `σ = init_scale·σ_p` (default 0.1).
- **KL** is closed form and centred, `½ Σ (φ(σ²/σ_p²) + μ²/σ_p²)` with `φ(r) = r − 1 − log r`
  (`_math.phi_ratio`), computed in at least float32 (§8).
- **Sampling** uses the local reparameterisation trick for linear and convolutional layers:
  the pre-activation is drawn from `N(x·μ, x²·σ²)` with its variance in at least float32, also
  under autocast, plus the smallest normal float before the square root, so a zero input keeps
  a finite gradient.
- **Export**: `export_onnx` and `export_pt2` turn sampling off in every Bayesian module for the
  export, also inside `mc_sample`, and restore it: exported graphs are the posterior mean.
- `ELBOLoss` raises `ValueError` for a model without a Bayesian module (use `NLLLoss`), a
  `num_train` that is not a positive int, or a negative or non-finite `kl_weight`, and when
  its head was built for another `num_train` or `kl_weight` (`VariationalRegressionStudentT`).
- **Last-layer heads** (§13) are Bayesian modules that **never sample their weights**: their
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

Every layer is listed here. A new layer adds its entry in the same change that adds its code.
An entry states: params (shape, constraint, role), the target transform if any, how quantiles and
`transform_noise` are computed, whether `rsample` exists, overrides of `safe_value` or
`train_nll`, extra summaries, and restrictions.

Unless stated otherwise, `loc` is `real` / `location`, `scale` is `positive` / `scale`, and `logits`
is `logits_softmax` with no role.

| Head | Params (shape) | Quantile | Noise → sample | `rsample` |
|---|---|---|---|---|
| `IndependentNormal` | `loc`, `scale` (E) | closed form, `statistics.NormalDist` | `ε ~ N(0,1)`; `loc + scale·ε` | yes |
| `IndependentLaplace` | `loc`, `scale` (E) | closed form, `z = −sign(q − ½)·log(1 − 2·abs(q − ½))` | `ε ~ Laplace(0,1)`; `loc + scale·ε` | yes |
| `IndependentLogNormal` | `loc`, `scale` (E) of `log y` | `exp` of the Normal quantile | `ε ~ N(0,1)`; `exp(loc + scale·ε)` | yes |
| `IndependentStudentT(df=)` | `loc`, `scale` (E) | closed form, `_math.student_t_ppf` in Python | `ε ~ StudentT(df)`; `loc + scale·ε` | yes |
| `IndependentStudentTLearnedDf` | `loc`, `scale` (E), `df` (E, `source="head"`: `ν = 2 + 1e-6 + exp(θ_max − softplus(θ_max − θ))`, `θ_max = log(1000 − 2 − 1e-6)`) | closed form, `_math.student_t_ppf` in Python for the head's current `ν`, frozen by the exporters | `ε ~ StudentT(ν)` of the head's current `ν`; `loc + scale·ε`. `sample` and `rsample` draw directly (implicit reparameterisation of the gamma) | yes |
| `IndependentMixtureNormal(num_components=K)` | `logits`, `loc`, `scale` (E, K) | bisection | `{"u": U(0,1), "eps": N(0,1)}`; component `k = min(Σ_j [cumsum(probs)_j < u], K − 1)` via `gather`, then `loc_k + scale_k·ε` | no |
| `IndependentLogistic` | `loc`, `scale` (E) | closed form, `loc + scale·log(q/(1 − q))` | `ε = log(u) − log1p(−u)`, `u ~ U(0,1)` kept in the open interval; `loc + scale·ε` | yes |
| `IndependentGumbel` | `loc`, `scale` (E) | closed form, `loc − scale·log(−log q)` | `ε = −log(−log u)`, `u ~ U(0,1)` kept in the open interval; `loc + scale·ε` | yes |
| `IndependentCauchy` | `loc`, `scale` (E) | closed form, `loc + scale·tan(π(q − ½))`, tan in Python | `ε ~ Cauchy(0,1)`; `loc + scale·ε` | yes |
| `IndependentAsymmetricLaplace` | `loc`, `scale`, `asymmetry` (E; `asymmetry` is `positive_exp`, no role) | closed form, piecewise around `p₀ = κ²/(1 + κ²)` | `{"neg": Exp(1), "pos": Exp(1)}`; `loc + scale·(pos/κ − κ·neg)` | yes |
| `IndependentJohnsonSU` | `loc`, `scale`, `skewness`, `tailweight` (E; `skewness` real and `tailweight` `positive_exp`, no roles) | closed form, `loc + scale·sinh((z_q − skewness)/tailweight)`, `statistics.NormalDist` | `ε ~ N(0,1)`; `loc + scale·sinh((ε − skewness)/tailweight)` | yes |
| `IndependentSplineQuantile(num_knots=19, levels=None)` | `loc` (E), `gaps` (E, K − 1; `positive`, `scale`), `left_scale`, `right_scale` (E; `positive`, `scale`) | closed form: the piece of each level is found in Python, `loc + offset_i + gaps_i·share`, or a tail with the logarithm of a constant | `u ~ U(0,1)` kept in the open interval; `Q(u)`, every piece adding its clamped share | yes |
| `IndependentHistogram(bounds=, num_bins=64)` | `logits` (E, K) | closed form: the first bin whose cumulative mass reaches `q`, found with a comparison and a sum, then linear within it | `u ~ U(0,1)` kept in the open interval; `Q(u)` | no |
| `IndependentBernoulli` | `logits` (E, `logits_sigmoid`) | closed form, `[logits > −logit(q)]` | `u ~ U(0,1)`; `[u ≥ 1 − p]` | no |
| `IndependentWeibull` | `scale`, `concentration` (E; `concentration` is `positive_exp`, no role) | closed form, `scale·exp(log(c_q)/k)`, `c_q = −log1p(−q)` in Python | `E ~ Exp(1)`; `scale·E^(1/k)` | yes |
| `IndependentGamma` | `concentration` (E, `positive_exp`, no role), `scale` (E) | safeguarded Newton in `log y` (6 steps, Wilson–Hilferty start), bracket `θ(qΓ(k + 1))^{1/k}` to Cantelli `θ(k + √k·√(q/(1 − q)))` | `u ~ U(0,1)`; inverse cdf. `sample` and `rsample` draw directly (implicit reparameterisation) | yes |
| `IndependentBeta` | `proportion` (E, `unit_interval`), `concentration` (E, `positive_exp`); no roles | safeguarded Halley in `logit y` (7 steps, `invbetai` start), bracket from the dtype's least subnormal to its mirror, cdf from `y` and `1 − y` | `u ~ U(0,1)`; inverse cdf. `sample` and `rsample`: `sigmoid(log G_α − log G_β)` from log-space gamma draws | yes |
| `IndependentPoisson(bisection_steps=30)` | `rate` (E, `positive_exp`, `scale`) | integer bisection between Cantelli brackets | `u ~ U(0,1)`; inverse cdf. `sample` uses `torch.poisson` | no |
| `IndependentNegativeBinomial(bisection_steps=30)` | `rate` (E, `positive_exp`, `scale`), `concentration` (E, `positive_exp`) | integer bisection between Cantelli brackets | `u ~ U(0,1)`; inverse cdf. `sample` draws `Gamma(r, r/μ)`, then Poisson | no |
| `IndependentCategorical(num_categories=K)` | `logits` (E, K) | none: labels have no order (`NotImplementedError`) | `u ~ U(0,1)`; `min(Σ_j [cumsum(probs)_j < u], K − 1)` | no |
| `IndependentTruncatedNormal(low=, high=)` | `loc`, `scale` (E) of the parent normal | closed form, `loc + scale·ndtri_log(log(Φ(α) + qZ), log(Φ(−β) + (1 − q)Z))`, levels formed in log space; quadrature on narrow intervals | `u ~ U(0,1)`; quantile, also for `sample` and `rsample` | yes |
| `IndependentCensoredNormal(low=, high=)` | `loc`, `scale` (E) of the latent normal | closed form, `clamp(loc + scale·z_q, low, high)` | `ε ~ N(0,1)`; `clamp(loc + scale·ε, low, high)` | yes |
| `IndependentMixtureLaplace(num_components=K)`, `IndependentMixtureLogistic`, `IndependentMixtureLogNormal`, `IndependentMixtureStudentT(df=)` | `logits`, `loc`, `scale` (E, K) | bisection, component min/max bracket | `{"eps": standard component noise, "u": U(0,1)}`, as `IndependentMixtureNormal` | no |
| `IndependentHurdleLogNormal` | `gate_logits` (E, `logits_sigmoid`), `loc`, `scale` (E) of `log y` for `y > 0` | `q ≤ π`: 0, else `exp(loc + scale·ndtri((q − π)/(1 − π), (1 − q)/(1 − π)))` | `u ~ U(0,1)`; quantile. `sample` draws the gate and the base | no |
| `IndependentHurdleGamma` | `gate_logits`, `concentration` (`positive_exp`), `scale` (E) | `q ≤ π`: 0, else the gamma quantile of `(q − π)/(1 − π)` | `u ~ U(0,1)`; quantile. `sample` draws the gate and the base | no |
| `IndependentZeroInflatedPoisson(bisection_steps=30)` | `gate_logits`, `rate` (E, `positive_exp`, `scale`) | 0 if `q ≤ π`, else the base's integer bisection at `(q − π)/(1 − π)` | `u ~ U(0,1)`; inverse cdf. `sample` draws the gate and the base | no |
| `IndependentZeroInflatedNegativeBinomial(bisection_steps=30)` | `gate_logits`, `rate` (`positive_exp`, `scale`), `concentration` (`positive_exp`) | 0 if `q ≤ π`, else the base's integer bisection at `(q − π)/(1 − π)` | as the zero-inflated Poisson head | no |
| `MultivariateNormalTriL` | `loc` (E), `scale_tril` (E, E, `lower_cholesky`, role `scale`: row `i` times `target_scale[i]`) | marginal closed form, `σ_i = ‖L_i·‖` | `ε ~ N(0, I)`; `loc + L ε` | yes |
| `MultivariateNormalLowRank(rank)` | `loc` (E), `cov_factor` (E, R, role `scale`), `scale_diag` (E, `positive`); `Σ = W Wᵀ + diag(d²)` | marginal closed form, `σ_i = √(‖W_i·‖² + d_i²)` | noise parts `factor` `(R,)`, `diag` `(E,)`; `loc + W ε₁ + d ⊙ ε₂` | yes |
| `MultivariateStudentTTriL(df=)` | as `MultivariateNormalTriL` | marginal closed form, `t_ν(loc_i, σ_i)`, `σ_i = ‖L_i·‖` | noise parts `eps` `(E,)`, `w` `()` (`Gamma(ν/2, ν/2)`, one per vector); `loc + L ε / √w` | yes |
| `MultivariateStudentTLowRank(df=, rank=)` | as `MultivariateNormalLowRank` | marginal closed form, `σ_i = √(‖W_i·‖² + d_i²)` | noise parts `factor` `(R,)`, `diag` `(E,)`, `w` `()`; `loc + (W ε₁ + d ⊙ ε₂) / √w` | yes |
| `GaussianCopulaLowRank(marginal=, rank=)` | the marginal's, then `cov_factor` (E, R, `real`, no role), `scale_diag` (E, `positive`, no role); `C` from the unit rows of `[W, d]` | the marginal's | noise parts `factor` `(R,)`, `diag` `(E,)`; `z = W̃ε₁ + d̃ ⊙ ε₂`, `y_i = F_i⁻¹(Φ(z_i))` | no |
| `StudentTCopulaLowRank(marginal=, df=, rank=)` | as `GaussianCopulaLowRank` | the marginal's | noise parts `factor` `(R,)`, `diag` `(E,)`, `w` `()` (`Gamma(ν/2, ν/2)`); `t = (W̃ε₁ + d̃ ⊙ ε₂)/√w`, `z_i = Φ⁻¹(T_ν(t_i))`, `y_i = F_i⁻¹(Φ(z_i))` | no |
| `MixtureMultivariateNormalDiag(num_components)` | `logits` (K), `loc`, `scale` (E, K) | marginal bisection, as `IndependentMixtureNormal` | noise parts `u` `()` (one component per vector), `eps` `(E,)` | no |
| `Dirichlet` | `concentration` (E, `positive_exp`, no role) | marginal `Beta(α_i, α₀ − α_i)` quantile, as `IndependentBeta` | `u ~ U(0,1)` of shape `(E − 1,)`; stick-breaking beta quantiles. `sample`/`rsample`: log-gamma draws, softmax | yes (implicit) |
| `IndependentVonMises(bisection_steps=30)` | `loc` (E, real, no role), `concentration` (E, `positive_exp`, no role) | bisection of the centred cdf on `(m − π, m + π]`, `m = wrap(loc)` | `u ~ U(0,1)`; quantile. `sample`: `torch.distributions.VonMises` (inversion when given a generator) | no |
| `IndependentSkewStudentT(df=)` | `loc`, `scale`, `asymmetry` (E; `asymmetry` `positive_exp`, no role) | safeguarded Newton on the active half-t tail (`standard_from_log_tail`), implicit gradient | `{"u": U(0,1), "t": StudentT(df)}`; `loc + scale·where(u < p₀, −|t|/γ, γ|t|)` | no |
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
  `ValueError`. Its cdf, `_math.betainc(ν/2, ½, ν/(ν + z²), z²/(ν + z²))` mirrored below the
  median, is ONNX-safe; no extra is needed (design 0001, Q8).
- **`IndependentStudentTLearnedDf`** (design 0013): `ν` is the head's weight `df_raw`, one per
  element, shared by every row, starting at 5; `2 < ν < 1000`, so `mean` and `stddev` always
  exist. The normalising constant is `lgamma((ν + 1)/2) − lgamma(ν/2) − ½ log(νπ)` below
  `ν = 20` and its series `−½ log 2π − 1/(4ν) + 1/(24ν³) − 1/(20ν⁵)` from 20 on. Quantiles are
  computed in Python on every call, never cached; the exporters enter `_export_constants`,
  which freezes `ν` as Python floats. The cdf is that of `IndependentStudentT` with a tensor
  `ν`. No CRPS. `base_noise` depends on the head's `ν`, a weight that is constant in an
  exported graph.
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
  `var = ½·scale²·(w − 1)(w·cosh(2·skewness/tailweight) + 1)`, `w − 1` from `_math.expm1`. In
  float32 the moments overflow when `tailweight < 0.107`; quantiles overflow only when the
  quantile itself exceeds the float32 range. `to_torch` raises
  `NotImplementedError`.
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
  - **Trained with `CRPSLoss`**: `has_crps`; `NLLLoss` raises `TypeError` (§10), because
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
- **`IndependentHistogram`** (design 0017): `K = num_bins ≥ 2` equal bins of width
  `w = (high − low)/K` over `[low, high]`, density `π_k / w` in bin `k`, `π = softmax(logits)`,
  0 outside (`log_prob = −inf`). `K` raw values per element, the bin index fastest.
  - **Bounds** are required: `bounds=(low, high)`, scalars or tensors of shape E, finite,
    `high > low`; or `bounds="auto"`, which leaves the float32 buffers `low`, `high` at NaN
    until `estimate_target_stats_(y, mask)` sets them to the range of the observed targets
    widened by 5 % on each side, or, with `robust=True`, to their 0.5 % and 99.5 %
    quantiles (interpolated as `robust=True` of §7), with no margin. Until then `forward` and every method raise
    `RuntimeError` naming the fix; the check is a Python flag, set again by
    `load_state_dict`. `bounds=None` raises `ValueError` naming both options. With fixed
    bounds `estimate_target_stats_` raises `TypeError`, as for heads without a role (§7);
    `logits` has no role, so there is no standardisation.
  - **`train_nll`** is the cross-entropy `−Σ_k t_k log π_k + log w` of a target `t` over
    the bins, with `y` clamped into `[low, high]` first: `"none"`, one-hot, equals
    `−log_prob`; `"two_hot"` splits the mass between the two bins whose centres surround
    `y`, which keeps the mean; `"gaussian"` (default) gives each bin the mass of
    `N(y, (smoothing_width·w)²)` in it, normalised over `[low, high]`. Smoothing is not a
    proper score for the histogram: it trains a distribution wider by about the
    smoothing, as a regulariser. The loss warns once (§10) with the number of targets
    outside the bounds.
  - In bin units `u = (y − low)/w`: the cdf is the exclusive cumulative sum at
    `j = clamp(floor(u), 0, K − 1)` plus `π_j·(u − j)`; `mean = low + w·Σ π_k (k + ½)`;
    the variance is `w²·(Σ π_k (k + ½ − m)² + 1/12)` around the mean `m` in bin units.
    Quantiles are of the exact tier and cannot cross. The CRPS splits each bin at `y`
    clamped into it, with `t = clamp(u − k, 0, 1)`, `F_k` the cdf at its left edge,
    `G_k = 1 − F_{k+1}` from a reversed cumulative sum, `f = F_k + π_k t` and
    `g = G_k + π_k (1 − t)`: `w·[t(F_k² + F_k f + f²) + (1 − t)(g² + g G_k + G_k²)]/3`,
    plus the distance of `y` beyond a bound. `safe_value` is the middle of the range;
    `_to_support` clamps samples into `[low, high]`. `to_torch` raises
    `NotImplementedError`.
- **`IndependentBernoulli`**: no standardisation (no role). `y` in any real, integer or bool
  dtype; values other than 0 and 1 have `log_prob = −inf`. `log_prob` is
  `−binary_cross_entropy_with_logits`; `p = exp(−softplus(−logits))` and `1 − p` likewise, so
  rare events keep relative accuracy in ONNX. The cdf is a step. `safe_value` is 0.
  `init_bias_(proj, probs=...)` works through the alias.
- **`IndependentWeibull`**: `y > 0`, scale-only standardisation. The cdf is
  `−expm1(−(y/scale)^k)` with `_math.expm1`; `mean` and `stddev` come from
  `_math.weibull_moments`. `safe_value` is `scale`.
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
- **`IndependentPoisson`**: counts in any dtype; non-integer or negative `y` has
  `log_prob = −inf`. Scale-only on `rate`: `y` is never transformed and there is no NLL offset
  (a mass has no Jacobian). `log_prob` is centred, `−k·φ(λ/k) − ½log(2πk) − r(k)` for `k ≥ 1`
  and `−λ` for `k = 0`. The cdf is `1 − gammainc(⌊y⌋ + 1, λ)`. Quantiles may be off by one when
  `q` lies within 1e-4 of a jump of `F`; float32 represents counts exactly up to `2^24`.
  `safe_value` is 0.
- **`IndependentNegativeBinomial`**: NB2, `rate` = mean `μ`, `concentration` = `r`,
  `var = μ + μ²/r`; `rate` differs from NumPyro's `GammaPoisson` rate. Scale-only on `rate`, as
  for Poisson. `log_prob = log_beta_prefactor(r, k + 1, p, 1 − p) − log(k + r) − log(1 − p)` with
  `p = r/(r + μ)`, `1 − p = μ/(r + μ)` (centred). The cdf is `betainc(r, ⌊y⌋ + 1, p, 1 − p)`.
  `to_torch` passes `total_count = r`, `logits = log(μ/r)`. `safe_value` is 0.
- **`IndependentCategorical`**: `y` holds class indices of exact shape `[B..., *E]` in any
  dtype; other values have `log_prob = −inf`. No standardisation. `cdf` and `quantiles` raise
  `NotImplementedError`; `mean` and `stddev` do not exist. Summaries `probs` (`[B..., *E, K]`)
  and `mode` (`argmax`, `int64`), both head methods; the default is `probs`. `safe_value` is 0.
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
  centred integral of the clipped variable, in which the `1/Z` terms cancel; narrow intervals
  use quadrature. `safe_value` is `clamp(loc, low, high)`. `to_torch` raises
  `NotImplementedError`.
- **Mixtures of other families** share a private base with `IndependentMixtureNormal`
  (`layers/heads/_mixture.py`). Component cdfs are ONNX-safe: Laplace and logistic in closed
  form, log-normal via `ndtr` of `log y`, Student's t via `betainc(ν/2, ½, ·, ·)` (special
  tier). The log-normal mixture lives on `log y` (transform, Jacobian and statistics as for
  `IndependentLogNormal`). Moments exist when the components' do. `to_torch` builds a
  `MixtureSameFamily`.
- **Hurdle and zero-inflated heads** share a private base (`layers/heads/_zero.py`): a gate
  `π = sigmoid(gate_logits)` and a base head whose distribution parameters follow
  `gate_logits` in the raw layout. `P(0) = π + (1 − π)·P_c(0)`, `P(y) = (1 − π)·P_c(y)`;
  continuous bases have `P_c(0) = 0` (hurdle). Hurdle heads standardise over `y > 0` only.
  Moments are centred: `var = (1 − π)·Var_c + π(1 − π)·E_c²`. `safe_value` is 0. `to_torch`
  raises `NotImplementedError`. `init_bias_` accepts `gate_probs=`.
- **Joint heads** (`joint_ndims = 1`, §6): `MultivariateNormalTriL` takes `event_shape = E ≥ 2`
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
  `betainc` at small `x` for Student-t; `log_gammainc_pair` for Gamma: series, a small-`a`
  form of `Q`, and Legendre's continued fraction above `a + √a + 1`), and
  `_from_normal_score(p, w) = F⁻¹(Φ(w))` (closed forms; for Student-t and Gamma, eight steps
  of safeguarded Newton, `newton_bisect`, on the log of the smaller tail, in `asinh t` and
  `log x`). Never `ndtri(F)`: from `F` alone every score beyond about 5 is
  wrong in float32. `cdf`, quantiles and summaries are the marginal's.
- `StudentTCopulaLowRank` couples the same continuous marginals through a Student's t copula
  with fixed `df > 0` and unit-row correlation `C`, giving symmetric tail dependence. Scores
  `t_i = T_ν⁻¹(Φ(z_i))` come from the marginal's tail-accurate normal scores by safeguarded
  Newton on the log tail with exact chain-rule gradients `φ(z_i)/t_ν(t_i)`. `log_prob` uses
  Woodbury whitening and `_log1p_maha`; a mask gives the exact observed sub-copula. `cdf`,
  quantiles and summaries are the marginal's. The Student's t log tail (`standard_log_tail`)
  keeps its relative accuracy for every `df`: below `df = 10` the incomplete beta series;
  from `df = 10` on, Hill's transform (ACM 395) at `t² < df`, where the series would cancel,
  and the series without its symmetry, in log space, beyond.
- `MixtureMultivariateNormalDiag` shares the weights across the vector: `log_prob` is
  `logsumexp_k(log π_k + Σ_i log N(y_i | μ_ik, σ_ik))`; a mask drops unobserved elements from the
  sum (exact marginal). Marginal methods use the per-element mixture with the same weights.
- `Dirichlet` is joint (`joint_ndims = 1`) over the last dim of `event_shape = (..., E)`, `E ≥ 2`. Its support is shares in `(0, 1]` that sum to 1
  within `1e-6·E`; for a partially observed vector, the observed shares sum to at most 1
  (`_in_support_observed`). `log_prob` is centred: `−Σ α_i φ(y_i α₀/α_i) + ½(Σ log α_i − log α₀)`
  plus Stirling remainders, with `φ(r) = r − 1 − log r` (direct form for `r > 2`). With a mask,
  the observed shares and their remainder follow `Dirichlet(α_O, Σ_{i∉O} α_i)`. `safe_value`
  is the mean.
- `IndependentVonMises`: `log_prob = −2κ sin²((y − μ)/2) − log(2π i0e(κ))` (centred, periodic:
  every finite `y` is in the support). Summaries `mean` (`loc` wrapped to `[−π, π)` with
  `floor`) and `circular_stddev` (`√(−2 log(I₁/I₀))`); `stddev` does not exist. cdf, quantiles
  and samples cut the circle opposite `m = wrap(loc)` (as scipy): `cdf(y) = ½ + G(wrap(y − m))`.
  The cdf is Hill's algorithm (ACM 518): 52-term series with backward Bessel ratios below
  `κ = 50`, `ndtr(2√κ sin(d/2)/i0e·√(2πκ))` above; error ≤ 3e-6 ("erf" tier). `safe_value`
  is `m`. `_math.log1p` replaces `log1p`, which ONNX lacks.
- **`IndependentSkewStudentT`**: two-piece Student's t (Fernández & Steel, 1998) with fixed
  `df > 0` and learned `asymmetry` `γ > 0`; `γ = 1` recovers `IndependentStudentT`. `mean`
  exists for `df > 1` and `stddev` (centred, `(M₂ − M₁²)(γ − γ⁻¹)² + M₂`) for `df > 2`.
  Quantiles meet the special tier. `to_torch` raises `NotImplementedError`.
- **`Wishart` and `InverseWishart`**: joint (`joint_ndims = 2`) over `(..., p, p)` SPD
  matrices (`p ≥ 2`) with fixed `df > p − 1`. `log_prob` uses `cholesky_ex` and triangular
  solves (`‖L⁻¹ L_Y‖_F²` for Wishart, `‖L_Y⁻¹ L‖_F²` for InverseWishart); non-SPD or
  asymmetric targets get `−inf`, and a partial mask puts a matrix out of support.
  `InverseWishart` `mean` exists for `df > p + 1` and `stddev` for `df > p + 3`. Both have
  closed-form centred KL divergences and `rsample` via Bartlett factors; `safe_value` is `I_p`.
  No standardisation role: `min_positive` is an absolute floor on the diagonal of
  `scale_tril`, and `init_bias_(proj, scale_tril=...)` starts the head at the data's scale.
- **`IndependentRightCensoredWeibull` and `IndependentRightCensoredLogNormal`**: survival
  heads with a known `uncensored ∈ {0, 1}` indicator (`source="known"`). Its constructor
  default `1.0` lets serving run without an indicator input, since no summary depends on it;
  a training call that forgets `head(raw, uncensored=...)` falls back to it, so the loss warns
  once (§10) when no observed target of the batch is censored. `uncensored == 1` contributes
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

**Default summaries** (§14): `mean`, `p50`, `p90` for every head above, except
`IndependentStudentT` and `IndependentSkewStudentT`, which drop `mean` when `df <= 1` and do
not support `stddev` when `df <= 2`, `IndependentCauchy`, which serves `p50` and `p90` only,
`IndependentBernoulli`, which serves `mean` only, `Wishart`, which serves `mean` only (no
quantiles), and `InverseWishart`, which serves `mean` only, and nothing when `df <= p + 1`
(`stddev` needs `df > p + 3`).

**Ordinal and binomial heads** (design 0003)

| Head | Params (shape) | Quantile | Noise → sample | `rsample` |
|---|---|---|---|---|
| `IndependentOrdinalLogistic(num_categories=K)` | `loc` (E, real, no role), `cutpoints` (E, K − 1, `source="head"`: `c_0 = θ_0`, `c_k = c_{k−1} + softplus(θ_k) + 1e-6`) | closed form: count of `c_k − loc < logit(q)` | `u ~ U(0,1)`; quantile | no |
| `IndependentBinomial(total_count=None, bisection_steps=30)` | `logits` (E, `logits_sigmoid`), `total_count` (E, `source="known"`) | integer bisection between Cantelli brackets, capped at `n` | `u`; quantile. `sample` uses `torch.binomial` | no |
| `IndependentBetaBinomial(total_count=None, max_total_count=1000)` | `proportion` (E, `unit_interval`), `concentration` (E, `positive_exp`), `total_count` (E, known); no roles | exact: count of the cumulative mass over `0, …, max_total_count`; NaN above | `u`; quantile. `sample` draws `p` from the beta (log-space gammas), then `torch.binomial` | no |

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
  `√(np(1 − p))`; default `mean`. `safe_value` is 0.
- **`IndependentBetaBinomial`**: `α = πc`, `β = (1 − π)c`. `log_prob` is
  `−c KL(π ‖ p̃) − (n + 2) KL(p₁ ‖ p̃) − log p̃ − log(1 − p̃) − log(n + 1)` plus moderate
  logarithms and Stirling remainders, `p̃ = (k + α)/(n + c)`, `p₁ = (k + 1)/(n + 2)`. `mean`
  `nπ`, `stddev` `√(nπ(1 − π)(c + n)/(c + 1))`; default `mean`. `to_torch` raises
  `NotImplementedError`. `safe_value` is 0.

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
  mid-rank, computed with comparisons and a mean only (no `searchsorted`, §8); NaN until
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

**Bayesian modules**

| Module | Replaces | Parameters | Sampling |
|---|---|---|---|
| `BayesianLinear(in_features=, out_features=, bias=True, prior_scale=None, init_scale=0.1)` | `nn.Linear` | `weight_loc`, `weight_rho` `[out, in]`; `bias_loc`, `bias_rho` `[out]` | local reparameterisation |
| `BayesianConv1d`, `BayesianConv2d(in_channels=, out_channels=, kernel_size=, stride=1, padding=0, dilation=1, groups=1, bias=True, prior_scale=None, init_scale=0.1)` | `nn.Conv1d`, `nn.Conv2d` | `weight_*` `[out, in / groups, *kernel]`, `bias_*` `[out]`; `fan_in = in / groups · prod(kernel)` | local reparameterisation: `conv(x, μ)`, `conv(x², σ²)` |
| `BayesianEmbedding(num_embeddings=, embedding_dim=, prior_scale=1.0, init_scale=0.1)` | `nn.Embedding` | `weight_loc`, `weight_rho` `[num, dim]`; means start from the prior | each looked-up row drawn, a new draw per index; KL over the whole table |

**Spectral layers** (design 0006, D8; `layers/spectral/`). Each divides its weight by
`max(1, σ̂ / coeff)`: weights whose Lipschitz constant `σ̂` is already below `coeff` are left
unchanged (soft normalisation, as in DUE), unlike `torch.nn.utils.spectral_norm`, which always
divides by `σ̂`. `coeff` is a finite float `> 0`, required. The power iteration that estimates
`σ̂` runs in training mode only, without gradient, `n_power_iterations` steps per forward pass
(default 1) and 15 when the layer is built or reset; `σ̂ = uᵀ A v` carries the gradient. In
`eval` mode the stored vectors are used as they are, so the layer is deterministic and exports
to ONNX and `.pt2` like the plain layer. `σ̂` is computed in at least float32 with autocast
off (§8). The vectors are buffers, saved in the `state_dict`.

| Layer | Replaces | Buffers | `σ̂` |
|---|---|---|---|
| `SpectralLinear(in_features=, out_features=, coeff=, bias=True, n_power_iterations=1)` | `nn.Linear` | `weight_u` `[out]`, `weight_v` `[in]` | spectral norm of `weight` |
| `SpectralConv1d`, `SpectralConv2d(in_channels=, out_channels=, kernel_size=, input_size=, coeff=, stride=1, padding=0, dilation=1, groups=1, bias=True, n_power_iterations=1)` | `nn.Conv1d`, `nn.Conv2d` | `weight_u` `[1, out, *output_size]`, `weight_v` `[1, in, *input_size]` | operator norm of the convolution on inputs of spatial size `input_size`, by the convolution and its adjoint (`torch.nn.grad.conv*d_input`); another input size raises `ValueError` |
| `SpectralBatchNorm1d`, `SpectralBatchNorm2d(num_features=, coeff=, eps=1e-5, momentum=0.1, affine=True)` | `nn.BatchNorm1d`, `nn.BatchNorm2d` | `running_mean`, `running_var`, `num_batches_tracked` | `max_j abs(γ_j) / sqrt(running_var_j + eps)`: the slope of the `eval`-mode map; `γ` is divided, the batch statistics still normalise in training; `momentum=None` is not supported |

**Numerical embeddings** (design 0007; `layers/embeddings/`), ported from
`rtdl_num_embeddings` 0.0.12 (Gorishniy et al., NeurIPS 2022; Apache 2.0, its notice in
`LICENSE`). Input `[B..., num_features]`, any batch shape; output
`[B..., num_features, embedding_dim]` (the encoding: `[B..., num_features · num_bins]`); the
attribute `output_shape` is the output shape without the batch dims. Parameter names are
those of `rtdl_num_embeddings`, so its weights load. The input is cast to the dtype of the
weights; the periodic phase `2π c x`, its cosine and sine, and the piecewise-linear offsets
are computed in `promote_types(x.dtype, weight or buffer dtype, float32)` with autocast off
(§8). Deterministic: no mode changes the output.

| Layer | Map of one feature `x_i` | Weights, start |
|---|---|---|
| `LinearEmbeddings(num_features=, embedding_dim=)` | `w_i x_i + b_i` | `weight`, `bias` `[F, d]`, uniform `±1/√d` |
| `LinearReLUEmbeddings(num_features=, embedding_dim=32)` | `ReLU(w_i x_i + b_i)` | `linear` as above |
| `PeriodicEmbeddings(num_features=, embedding_dim=24, num_frequencies=48, frequency_init_scale=0.01, activation=True, lite=)` | `ReLU(W_i [cos(2π c_i x_i), sin(2π c_i x_i)] + b_i)`; no ReLU with `activation=False`; `W, b` shared by every feature with `lite=True`, which needs `activation=True` | `periodic.weight` `c` `[F, k]`, `N(0, σ²)` truncated at `±3σ`; `linear` `[F, 2k, d]` and `[F, d]` (or `nn.Linear(2k, d)`), uniform `±1/√(2k)` |
| `PiecewiseLinearEncoding(num_features=, num_bins=48)` | `ple(x_i) ∈ R^num_bins` below | none |
| `PiecewiseLinearEmbeddings(num_features=, embedding_dim=, num_bins=48, activation=False, version="B")` | `"B"`: `w_i x_i + b_i + φ(V_i ple(x_i))`; `"A"`: `φ(V_i ple(x_i) + c_i)`; `φ` = ReLU if `activation` | `linear0` (`"B"`) as `LinearEmbeddings`; `linear.weight` `V` `[F, num_bins, d]`, zero for `"B"` (no bias), uniform `±1/√num_bins` for `"A"` (bias `c`) |

- **Bin edges**: `estimate_bins_` (§11) sorts each feature in float64 and takes the quantiles
  at levels `0, 1/num_bins, …, 1` by linear interpolation between order statistics (the
  result of `torch.quantile`, without its limit of `2²⁴` rows), casts them to the buffer
  dtype, and merges equal ones, so a feature has `T ≤ num_bins` bins. Buffers:
  `bin_edges` `[F, num_bins + 1]` (the last edge repeated after the `T + 1` used),
  `bin_counts` `[F]` (long), `bins_estimated` (bool). The affine map and the clamp bounds are
  derived, not saved, and rebuilt by `load_state_dict`, so a new layer of the same
  `num_bins` loads a trained one (§15). No tree-based bins: they would need scikit-learn.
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
| `RandomFourierFeatures(in_features=, out_features=, kernel="rbf", lengthscale=None)` | `√(2/R) [cos z, sin z]`, `z = Ω (x − c) / ℓ`, `R` = `out_features` (even) | `frequencies` `Ω` `[R/2, in_features]` from the spectral density of the kernel, orthogonal in blocks, redrawn by `reset_parameters()`; `input_loc` `c` `[in_features]`, 0; `lengthscale_initialised` (bool) | `lengthscale_rho` `[]`, `ℓ = softplus(ρ) + 1e-6`: the argument, or set by `estimate_lengthscale_` (§11) |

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
  centred 250 spreads from 0 (§8). The phase, its cosine and its sine are computed in
  `promote_types(x.dtype, buffer dtype, float32)` with autocast off and returned in that
  dtype. Exported with `Sub`, `MatMul`, `Cos`, `Sin`, `Concat`, `Mul`.
- **Limits**: a Bayesian linear layer on `R` outputs has `R` directions of uncertainty.
  Once the training rows have filled them, its epistemic spread is small everywhere,
  also far from the data, where a Gaussian process returns to its prior; the sparse GP
  heads keep that property. One lengthscale for every input dim.

**Ensemble layers** (design 0008; `layers/ensemble/`), ported from `tabm` 0.0.3 (Gorishniy
et al., ICLR 2025; Apache 2.0, its notice in `LICENSE`). The member dim is dim −2 (§6).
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
  `cdf` = mean of the members' cdfs; `mean` = mean of the members' means; `stddev² =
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
  with the members' marginal `loc` and `σ_i` (§13 table). Ordinal members: the smallest
  class whose cumulative averaged probability reaches `q`; nominal classes have no cdf or
  quantiles (`NotImplementedError`). `has_kl` for label and histogram members, `has_crps`
  for `IndependentNormal`, `IndependentMixtureNormal` and `IndependentHistogram` members.
- **Summaries**: the member's, plus `noise_stddev` and `epistemic_stddev` when the member
  has `mean` and `stddev`; defaults and default quantiles are the member's.
- **Noise → sample**: parts `member` `(*E')`, `U(0,1)`, with `E'` the event shape without
  the joint dim, choosing member `min(⌊u k⌋, k − 1)` per element (per vector), then the
  member's parts (`noise` for one tensor). The chosen member's params are taken with
  `gather`, then the member's `transform_noise`. No `rsample`. `to_torch` is a
  `MixtureSameFamily` with equal weights (the categorical with averaged probabilities for
  label members).

**Nested features** (design 0019; `layers/matryoshka/`), after Kusupati et al. (NeurIPS
2022, the MRL variant). The nested dim is dim −2 of the output (§6). Deterministic: no mode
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

## 14. Serving

```python
kleros.serving.export_onnx(
    model, example_inputs, path, *,
    summaries=None,          # e.g. ("mean", "stddev"); None -> the head's defaults (§13)
    quantiles=None,          # e.g. (0.05, 0.5, 0.95); None -> the head's defaults
    include_params=False,    # also export params as "params.<name>"
    input_names=None,        # required when the model takes more than one input
    head=None,               # found with kleros.serving.find_head(model) when omitted
    dynamic_batch=True,      # dim 0 of every input is dynamic
    noise_input=False,       # add input "noise" and output "sample" (transform_noise)
    **export_kwargs,         # passed to torch.onnx.export, e.g. opset_version, dynamic_shapes
)
```

- **Mode**: the model is exported in `eval()` under `torch.no_grad()`, outside `mc_sample`.
  Previous modes are restored afterwards (`try`/`finally`).
- **Constants**: inside the export, each sparse GP head computes the inverse Cholesky factor of
  its inducing points once and uses it as a constant (`_export_constants`), and computes it
  again on every call outside (design 0006, D5): ONNX has no Cholesky, and the head keeps no
  hidden state.
- **Summaries** are head methods that take `p`: `mean` and `stddev` for most heads, `probs` and
  `mode` for categorical heads, `mean` and `circular_stddev` for von Mises heads, `mean` (a
  vector inside the ball) and `stddev` per coordinate for directional heads,
  `noise_stddev` and `epistemic_stddev` for the regression last-layer heads, `ood_score` for
  the sparse GP heads (and `ood_rank` once estimated), `entropy` for the sparse GP
  classification head, and
  `feature_log_density` for the generative and sparse GP classification heads once estimated
  (`head.supported_summaries()` lists them).
- **Export warnings**: before tracing, the exporters pass the params of the example inputs to
  the head's eager check, which may warn (W2, W3 of design 0002) or name the missing step for
  an unsupported summary.
- **Names**: `"mean"`, `"stddev"`, `"p50"`, `"params.loc"`, ... An unsupported summary raises
  `ValueError` listing the supported ones. Quantile names use plain decimals, without exponents:

  ```python
  dec = (Decimal(repr(float(q))) * 100).normalize()
  s = format(dec, "f")
  if "." in s:
      s = s.rstrip("0").rstrip(".")
  name = "p" + s.replace(".", "_")
  # 0.5 -> p50 · 0.025 -> p2_5 · 0.9999999 -> p99_99999 · 1e-7 -> p0_00001
  ```

- **Inputs**: `example_inputs` is a tensor or a tuple of tensors, positional to `model.forward`.
  Names default to `("x",)`. With a dynamic batch, each example input needs batch size ≥ 2
  (`torch.export` specialises size-1 dims), otherwise `ValueError`.
- **Noise input**: with `noise_input=True` the graph takes an extra input `"noise"` (a dict of
  noise becomes `"noise.<name>"`) of shape `[S, B..., *event_shape]` with a dynamic `S`, and
  returns `"sample"` = `transform_noise(params, noise)`. The caller draws the noise, so the graph
  stays deterministic.
- **Wiring check**: `model(*example_inputs)` must return a dict with exactly the head's names and
  shapes; otherwise raise, explaining that the model must end in the head.
- **`find_head`** returns the outermost head. Zero or several raise an error asking for `head=`.
- **Metadata** (JSON under the ONNX key `"kleros"`): `kleros_version`, `torch_version`,
  `opset_version`, the head's class name and constructor arguments (without `target_loc` / `target_scale`), input names and shapes, and
  output names and shapes with each quantile's exact float level.

**PyTorch programs**: `kleros.serving.export_pt2(model, example_inputs, path, *, ...,
aoti=False, inductor_configs=None, **export_kwargs)` takes every argument of `export_onnx`
with the same rules (mode, summaries, names, inputs, noise, wiring check), and exports the same
served module with `torch.export.export` (`export_kwargs` go there).

- `aoti=False` writes a `torch.export` archive (`torch.export.save`) with the metadata JSON in
  its extra file `kleros.json`. Results equal eager exactly.
- `aoti=True` compiles it with `torch._inductor.aoti_compile_and_package`; the metadata JSON is
  under the key `"kleros"` of the package metadata (`aot_inductor.metadata`, which user
  `inductor_configs` may extend). `inductor_configs` without `aoti=True` is a `ValueError`.
- The metadata is that of `export_onnx` without `opset_version`, plus `"format"`:
  `"exported_program"` or `"aoti"`.
- `kleros.serving.load_pt2(path)` loads either format (an AOTInductor package holds
  `data/aotinductor/`) and returns a `ServedProgram`: `metadata`, `input_names`,
  `output_names`, `format`, and `__call__(inputs)` taking a tensor (one input) or a mapping by
  input name and returning a dict by output name, under `torch.no_grad()`. A file that is not a
  `.pt2` archive or has no kleros metadata is a `ValueError`; so are wrong input names.

## 15. Persistence

- Save weights with `state_dict` (safetensors, or `torch.save` loaded with `weights_only=True`).
  Never pickle modules.
- `select_members_` replaces the parameters of the ensemble modules by smaller ones: the
  `state_dict` of a pruned model loads into the same model built with `ensemble_size=m`.
- The raw layout gives meaning to `proj`'s weights, so a layout change is a breaking change:
  update `tests/layers/heads/test_golden_layout.py` first, then the code, and note it in `CHANGELOG.md`.

## 16. Dependencies

- Python ≥ 3.11, `torch >= 2.14`. CI runs 2.14 and the latest release. No compatibility code for
  older versions.
- Extras: `[export]` = onnx, onnxscript and onnxruntime;
  `[docs]` = sphinx, numpydoc, sphinx-gallery, matplotlib and torchvision (for the gallery)
  and the theme;
  `[dev]` = every extra plus scipy (the test references), pytest, ruff, mypy and pre-commit.
- Optional dependencies are imported lazily inside functions, never at module import or in
  constructors. A missing one raises `ImportError` naming the extra.
