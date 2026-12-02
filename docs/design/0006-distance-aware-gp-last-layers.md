# 0006 — Distance-aware Gaussian-process last layers (DUE)

- **Status**: accepted
- **Prototypes**: measured (appendix A, code in `0006/`)
- **Date**: proposed and accepted 2026-12-03
- **Amends**: `SPEC.md` §1 (scope), §2 (terms), §8 (numerics), §11
  (initialisation), §12 (Bayesian modules), §13 (catalog), §14 (serving)

Design 0002 gave Kleros last-layer heads whose epistemic term is a Mahalanobis distance from
**one** ellipsoid around the training features. That term misses inputs that fall between
clusters of training features (P6f of design 0002: AUROC 0.005), and with plain features it
barely grows in a gap of the inputs (E1). DUE [1] replaces the last layer with a sparse
variational Gaussian process (GP) with a stationary kernel, on top of a residual backbone
with spectral normalisation. The uncertainty then grows away from the training data in
every direction, including between clusters.

Goal of this design: one pair of layers that
- classifies and regresses as accurately as a plain head on the same backbone;
- returns, in one deterministic forward pass that exports to ONNX, an **out-of-distribution
  (OOD) score** with the same definition for classification and regression, which data
  scientists can reuse downstream (filtering, deferral to a human, monitoring drift);
- for classification also returns the **predictive entropy**, so epistemic ("this input is
  unfamiliar") and total ("this input is ambiguous") uncertainty can be told apart.

| Component | Proposal |
|---|---|
| `SparseGPRegressionNormal` | GP last layer, Gaussian noise, Normal predictive in closed form |
| `SparseGPClassificationCategorical` | GP last layer, one latent function per class, mean-field predictive |
| `ood_score`, `entropy`, `feature_log_density`, `ood_rank` | summaries, exported like every other summary (§14); `ood_rank` is the common OOD score of both heads (Q6) |
| soft spectral normalisation | backbone constraint without which no last layer is distance-aware (Q1) |

The rules become binding only when they move into `SPEC.md`, in the same commit as the code
that implements them (AGENTS.md, "Commits").

Contents: 1 Scope · 2 Review of the reference implementation · 3 Model · 4 Design (D1–D9) ·
5 Deviations from DUE · 6 Rejected alternatives · 7 Tests · 8 Prototypes and acceptance ·
9 Milestones · 10 Questions · 11 Findings of the prototypes · References ·
Appendix A Measurements

---

## 1. Scope

| In | Out (later designs, if wanted) |
|---|---|
| Regression with homoscedastic noise (point estimate), `event_shape` `()` or `(E,)` | Heteroscedastic noise; a Student-t predictive |
| Classification, `K >= 2` classes, `event_shape = ()` | Per-class kernels or covariances (§5, C) |
| RBF kernel, isotropic, one lengthscale | Matérn and rational-quadratic kernels; ARD (rejected, D2) |
| Variational covariance `S` shared by all outputs or classes | One `S` per output or class |
| `ood_score`, `entropy` (classification), `ood_rank` | `entropy` for the other categorical heads (rejected, Q4) |
| Soft spectral normalisation for `Linear`, `Conv1d`, `Conv2d`, `BatchNorm` (Q1) | Backbones (WideResNet, FC-ResNet): documented as recipes, not shipped |

## 2. Review of the reference implementation

`y0ast/DUE` (`main`) and the GPyTorch code it relies on were read from source, not run:
`due/dkl.py`, `due/wide_resnet.py`, `due/layers/spectral_norm_conv.py`, `train_due.py`,
`lib/evaluate_ood.py`, `toy_regression.ipynb`; GPyTorch `variational/variational_strategy.py`
and `settings.py`. `SpectralBatchNorm2d`, `spectral_norm_fc`, `due/sngp.py` and
`due/fc_resnet.py` were **not** read yet; they must be before D8 is implemented.

- **Backbone.** WRN-28-10 with pre-activation residual blocks. Spectral normalisation is on
  by default and soft: each forward divides the weight by `max(1, σ/coeff)`, with `σ` from one
  power-iteration step (training mode only). `coeff = 3` for the WRN and 0.95 for the
  toy FC-ResNet. 3×3 convolutions bound the operator norm of the convolution (power
  iteration through `conv2d` / `conv_transpose2d`); 1×1 convolutions use the matrix norm.
  BatchNorm is bounded too (`SpectralBatchNorm2d`).
- **GP.** `ApproximateGP` with `CholeskyVariationalDistribution` and `VariationalStrategy`,
  which is **whitened** (GPyTorch docstring: "uses 'whitening'"; prior `N(0, I)`). For
  `num_outputs > 1`, `IndependentMultitaskVariationalStrategy`: every output has its own
  `m`, `S`, constant mean, lengthscale and outputscale; the inducing points are shared.
  The Cholesky factor of `K_ZZ` uses `psd_safe_cholesky`, which retries with growing jitter.
- **Initialisation.** Inducing points: `MiniBatchKMeans` centres of the features of 1000
  random training inputs, passed through the **untrained** backbone. Lengthscale: mean
  pairwise distance of the same features. `M = 10` for CIFAR-10, 20 for the toy regression,
  100 for IHDP.
- **Training.** `VariationalELBO(likelihood, gp, num_data=N)`, no `β`. Classification:
  `SoftmaxLikelihood(mixing_weights=False)`, expected log likelihood by Monte Carlo with
  GPyTorch's default of 10 samples. Regression: `GaussianLikelihood` (exact expectation).
- **Prediction and OOD.** Classification: 32 Monte Carlo samples, OOD score = entropy of the
  averaged probabilities; AUROC CIFAR-10/100 against SVHN. Regression (paper §5.3, IHDP):
  variance of the GP posterior, evaluated by deferral (RMSE after removing the most
  uncertain points), not by an OOD AUROC. The toy notebook plots the total predictive
  standard deviation (noise included) and evaluates on the training data.

## 3. Model

Features `φ ∈ R^D` (the backbone output), inducing inputs `Z ∈ R^{M×D}` shared by all outputs,
kernel

```
k(φ, φ') = σ₀² exp(−‖φ − φ'‖² / (2ℓ²))        one lengthscale ℓ, one outputscale σ₀²
```

**Whitened sparse GP.** `L = chol(K_ZZ + jitter·σ₀² I)`, `u = f(Z) = L v`, prior `v ~ N(0, I)`,
posterior `q(v) = N(m_j, S)` per output (regression) or class (classification) `j`, with
`S = L_S L_Sᵀ` shared. For an input `φ`, with `a(φ) = L⁻¹ k(Z, φ)` (length `M`):

```
μ_j(φ)   = c_j + aᵀ m_j                         c_j: constant mean
σ_f²(φ)  = σ₀² − ‖a‖² + ‖L_Sᵀ a‖²              ≥ 0 (clamped), shared by every j
KL       = Σ_j ½ (‖m_j‖² + tr S − M − log|S|)   centred form of `factor_kl`
```

**What the inducing points are.** `Z` are variational parameters, not model parameters: the
model stays the full GP and the bound still sums over all `N` training points.
`ELBO = log p(y) − KL(q ‖ exact posterior)`, so better `Z` gives a higher bound, and adding a
point never lowers the optimal bound (the family with `M` points is inside the one with
`M + 1`). `M` is a cost knob, not a model-selection choice. A badly placed `z` (far from
the data) keeps `q` at the prior there (`S ≈ I` in its direction), so `aᵀSa ≈ ‖a‖²` and
`σ_f² ≈ σ₀²`: it wastes capacity and can raise false alarms, but it does not create false
confidence. G5 (§8) measures this.

**Regression** (`E` outputs, standardised units, §7). `y_j = f_j(φ) + ε_j`,
`ε_j ~ N(0, noise_j²)`, noise a point estimate as in `VariationalRegressionNormal`.

```
train_nll  = −log N(y | μ, noise) + ½ σ_f² / noise²                 exact expectation
predictive   N(μ, √(noise² + σ_f²))  in original units
```

**Classification** (`K` classes). Logit `j` is `f_j(φ)`; all logits share `σ_f²`.

```
train_nll  = CE(μ, y) + ½ σ_f²                       expected_nll="jensen" (default): a bound
train_nll  = CE(μ, y) + ½ Σ_k σ_f² p_k (1 − p_k)     expected_nll="delta": second order, p = softmax(μ)
probs      = softmax(z̃),  z̃ = μ / √(1 + λ_K σ_f²),  λ_K = (π/8)·K/(K − 1)     mean field [4]
entropy    = −Σ_k softmax(z̃)_k · log_softmax(z̃)_k
```

With a shared `σ_f²` the penalty `½σ_f²` does not depend on the label, so at the optimum `S`
and `Z` reflect where the training features are, not how hard they are to classify: `σ_f²`
becomes a coverage measure, which is what the OOD score needs (§5, B gives the risk).

**OOD score** (both tasks):

```
ood_score(φ) = clamp(σ_f²(φ) / σ₀², 0, 1)
```

0 on well-covered training features, 1 where only the prior remains. It has no units and no
noise term, so it means the same for both heads. The clamp is needed because the variational
`S` is not constrained to `S ≼ I`.

**Feature density** (classification, Q6). After training,
`estimate_feature_density_(batches)` fits per-class means and full covariances to the GP
head's training features, with the estimator of the generative head of design 0002 (centred
float64 merges, jitter `1e-4` times the mean variance, class prior from the counts), and
`feature_log_density(φ) = log Σ_k π_k N(φ | μ_k, Σ_k)` becomes a summary. G3: AUROC 0.993
(Jensen) and 0.984 (delta) on MNIST against FashionMNIST, the best score measured; the
`ood_score` of the same head reaches 0.94. Labels make the components: no count is chosen.

**OOD rank: the common score** (Q3, Q6). Raw scores depend on the learned `ℓ` or density,
so thresholds do not transfer across models, and the two heads have different raw scores:

| Head | Raw score `r(φ)`, higher = more unfamiliar |
|---|---|
| `SparseGPRegressionNormal` | `ood_score(φ)` |
| `SparseGPClassificationCategorical` | `−feature_log_density(φ)` |

`estimate_ood_reference_(batches)` stores `R = 1001` quantiles of `r` on held-out
in-distribution features (validation data, not training data, whose scores are biased low).
Then

```
ood_rank(φ) = ½ (mean(r(φ) > ref) + mean(r(φ) ≥ ref))     mid-rank, in [0, 1]
```

"more unfamiliar than this fraction of validation inputs": a threshold of 0.99 means the same
for every model and both heads. The mid-rank handles the ties at the clamp. Only comparisons
and a mean, so it is ONNX-safe (`searchsorted` is forbidden, §8). For classification,
`estimate_ood_reference_` raises until `estimate_feature_density_` has run, naming that step.

**How the outputs combine** (as in DDU [2]):

| `ood_rank` | `entropy` | Reading |
|---|---|---|
| high | any | unfamiliar input: do not trust the prediction |
| low | high | familiar but ambiguous input (aleatoric): defer to a human |
| low | low | trustworthy prediction |

## 4. Design

- **D1 — One kernel, shared `S`.** One `ℓ`, one `σ₀`, one `S` for all outputs or classes.
  This gives one `σ_f²` per input, so one OOD score, and it keeps the mean-field predictive
  accurate: with different variances per class every deterministic approximation measured
  in design 0002 (P4) has a mean KL up to 0.2 (K = 10). Means `m_j` and constants `c_j` stay
  per output or class.
- **D2 — Isotropic RBF, no ARD.** Spectral normalisation keeps distances in every direction
  of the feature space. A lengthscale per dimension would let the head ignore directions,
  and OOD inputs that differ only along them would be missed. Same choice as DUE (GPyTorch
  `RBFKernel` without `ard_num_dims`).
- **D3 — Deterministic training.** Last-layer heads never sample (§12). Regression uses the
  exact expectation. Classification takes `expected_nll={"jensen", "delta"}, default="jensen"`
  (Q5):
  - `"jensen"`: the bound `E log softmax(f)_y ≥ μ_y − logsumexp(μ + ½σ_f²)` of design 0002.
    It penalises `σ_f²` equally everywhere, so `σ_f²` and the features measure coverage:
    the better choice for OOD detection (G3: `ood_score` 0.94, GDA on the features 0.993).
  - `"delta"`: the second-order expansion of `E logsumexp(f)` around `μ`,
    `logsumexp(μ) + ½ Σ_k σ_f² p_k(1 − p_k)`. It leaves `σ_f²` free where the prediction is
    confident, as Monte Carlo does (G3: accuracy 0.978, ECE 0.004, entropy AUROC 0.95, the
    values of DUE's 10-sample Monte Carlo) at no sampling cost. It is an approximation, not
    a bound, so the training loss is then not a lower bound on the evidence (§12 amended).
  - Prediction, `entropy`, `ood_score` and the exported graph are the same for both: the
    argument changes training only.
- **D4 — Numerics** (§8).
  - Distances in the expanded form **after subtracting the mean of the inducing points**
    from both arguments: `‖φ̄‖² − 2φ̄ᵀz̄ + ‖z̄‖²`, clamped at 0, with `φ̄ = φ − z_mean`,
    `z̄ = z − z_mean`. P1b: as accurate as direct differences (score error ≤ 6e-6 in float32
    with a common offset of 1000), where the plain expanded form errs by 0.47; P3: 5 to 25
    times faster than direct differences and without their `B·M·D` memory. (Revised after
    the prototypes; the draft used direct differences.)
  - `K_ZZ`, its Cholesky factor and `L⁻¹ = solve_triangular(L, I)` in float64, with a
    **fixed** jitter `1e-6·σ₀²`. No retry loop: a Python `if` on a tensor value is forbidden
    on the training path, and the fixed jitter bounds the eigenvalues away from 0.
  - MPS has no float64: on that device, float32 with jitter `1e-4·σ₀²` (GPyTorch's float32
    default), chosen by device type (not a tensor value). P2 measures its accuracy.
  - `σ_f²` clamped at 0 (the difference `σ₀² − ‖a‖²` cancels near inducing points), and the
    smallest normal float added before `sqrt`, so the gradient stays finite (as §12).
  - The predictive always uses the explicit `L⁻¹` and `matmul`, in training, in eval and in
    the exported graph, so eager and `.pt2` results are equal exactly (§14).
- **D5 — Serving without Cholesky.** ONNX has no Cholesky. The exporters already turn
  sampling off for the export and restore it (§12); in the same way they call the head's
  `_export_constants()` context, which computes `L⁻¹` (and `L_S`) once and makes `forward`
  use them as constants, then restores the head. Outside an export, `forward` always
  recomputes them, so there is **no hidden state** (§4.3) and no stale cache. (Rejected:
  caching on `eval()`; see §6.) The exported graph uses `sub`, `mul`, reductions, `exp`,
  `matmul`, `clamp`, `sqrt`, `softmax`, `log_softmax`, all on the §8 list.
- **D6 — Initialisation.** `head.init_inducing_(features, generator=None)` sets `Z` to `M`
  rows drawn without replacement from `features` (a `ValueError` with the fix when there
  are fewer than `M` rows), and `ℓ` to the mean pairwise distance of at most 1000 rows
  (float64). Not k-means: see §6. The constants `c_j` and the noise start from
  `estimate_target_stats_`, as for the other last-layer heads (§11). If G5 shows `Z`
  getting stuck, the documented remedy is to call `init_inducing_` again after a few
  warm-up epochs, on features that already have structure.
- **D7 — Summaries.**
  - Regression: `mean`, `stddev`, `noise_stddev`, `epistemic_stddev` (`= σ_f` in original
    units), `ood_score`, and `ood_rank` once estimated; defaults as
    `VariationalRegressionNormal` (`mean`, `p5`, `p50`, `p90`).
  - Classification: `probs`, `mode`, `entropy`, `ood_score` (secondary), and
    `feature_log_density` and `ood_rank` once estimated; default `probs`.
  - `feature_log_density` is unsupported until `estimate_feature_density_` has run, and
    `ood_rank` until `estimate_ood_reference_` has; each error names the missing step (as
    `feature_log_density` of the generative head). The estimator is shared with the
    generative head, not copied (one private helper in `last_layer/_base.py`).
  - No `entropy` for regression: for a Normal it is `½ log(2πe·stddev²)`, nothing beyond
    `stddev`.
- **D8 — Soft spectral normalisation** (Q1). Drop-in classes `SpectralLinear`,
  `SpectralConv1d`, `SpectralConv2d`, `SpectralBatchNorm1d`, `SpectralBatchNorm2d` (chosen
  over a parametrization: one import, a `repr` that shows `coeff`, the input size of a
  convolution checked in the constructor), with a required `coeff` and
  `n_power_iterations=1`, that divide the weight by `max(1, σ/coeff)`:
  - `Linear`: matrix norm; `Conv1d`/`Conv2d`: the operator norm of the convolution, by power
    iteration through the convolution and its adjoint, on a fixed `input_size` given to the
    constructor (another size raises); `BatchNorm`: bounds `|γ|/√(running_var + eps)` by
    `coeff`.
  - Power iteration only in training mode, so eval and exported graphs are deterministic.
  - Why not `torch.nn.utils.parametrizations.spectral_norm`: it forces `σ = 1` exactly (no
    `coeff`; DUE needs 3 on a WRN to keep accuracy), it normalises the reshaped weight of a
    convolution, which does not bound the operator norm, and it does not touch BatchNorm.
  - The lower Lipschitz bound, which prevents feature collapse, comes from residual blocks
    `x + g(x)` with `Lip(g) < 1`; with `coeff > 1` it is empirical only. The user guide says
    so, and shows the residual recipe.
- **D9 — Warnings** (eager checks, §8). Export warns when `M < 2·K` (classification) or
  when the learned `ℓ` exceeds the largest pairwise distance of the inducing points (every
  input looks close: the score loses its meaning).

## 5. Deviations from DUE

| | DUE | This design | Risk | Checked by |
|---|---|---|---|---|
| A | soft spectral norm, `coeff` 3, conv operator norm, BatchNorm bounded | same (D8, Q1) | none; it would be **large** with `torch`'s `spectral_norm` instead | G1–G3 with and without |
| B | classification trained with 10-sample Monte Carlo | Jensen by default, delta as an option (D3) | measured (G3): Jensen trades entropy (0.86 against 0.94) for OOD; delta matches Monte Carlo | G3 |
| C | kernel, `m`, `S` per class | shared kernel and `S`, `m` per class (D1) | medium | G3 |
| D | prediction by 32-sample Monte Carlo | mean field | small in distribution (design 0002, E4: KL ~1e-7); larger only at large `σ_f²`, i.e. on OOD inputs | P4 |
| E | OOD score = entropy | `ood_score` **and** `entropy` | none: both served | G3 |
| F | k-means initialisation | random subset (D6) | small to medium; `Z` is learned afterwards | G5 |
| G | expanded, mean-shifted distances | direct distances (D4) | none on results; memory only | P3 |
| H | regression: Gaussian likelihood, exact expectation, `num_data = N` | identical (`ELBOLoss` ≡ `VariationalELBO`) | none | — |
| I | Cholesky retries with growing jitter | fixed jitter, float64 | none expected; float32 on MPS | P1, P2 |

## 6. Rejected alternatives

- **Unlabelled feature density (GMM with k-means components) for regression.** Rejected by
  the user (2026-12-03): unstable, and it needs `n_components` chosen. Binning `y` into
  pseudo-classes for a DDU-style fit needs a bin count chosen, for the same objection.
- **k-means for the inducing points.** Lloyd's algorithm reaches a local optimum that depends
  on its start, is sensitive to scale and outliers, and can leave empty clusters; DUE runs
  it on the features of an untrained backbone, whose geometry training then replaces. With
  `M` smaller than the number of modes, a centre can land in a gap between clusters, a
  wasted point. A random subset is as random, but every point lies on real data, it adds no
  hyperparameter and no dependency. k-means stays a prototype baseline (G5) only.
- **Caching `L⁻¹` when the head enters `eval()`.** Breaks §4.3, and is wrong in practice:
  models are often trained in `eval()` to freeze BatchNorm, and the stale cache would then
  stop the gradients to `Z` and `ℓ`.
- **Monte Carlo training or prediction.** Breaks §12 for last-layer heads, and the exported
  graph must be deterministic.
- **GPyTorch as a dependency.** Its retry loop and Monte Carlo likelihoods break §8 and §12,
  and its expanded distances lose accuracy on shifted features.

## 7. Tests

`tests/layers/last_layer/`, float64 references with fixed seeds (`rtol=1e-6`), float32 and
ONNX with the round-trip tolerances of AGENTS.md:

- with `Z` = all training inputs and the optimal `q`, the regression predictive equals the
  exact GP posterior (closed form);
- `train_nll` of the regression head equals the expectation by quadrature; the classification
  bound is below the Monte Carlo expected log likelihood;
- `kl()` equals `torch.distributions.kl_divergence` of the whitened Gaussians;
- `expected_nll="delta"` agrees with the Monte Carlo expected log likelihood to `O(σ_f⁴)`
  for small `σ_f²`, and both settings give the same predictions for the same weights;
- `ood_score` → 1 far from `Z`, → 0 at an inducing point as `S` → 0, always in `[0, 1]`;
  `ood_rank` is monotone in `ood_score` and gives ½ on the reference median;
- `entropy` equals `torch.distributions.Categorical(probs).entropy()`;
- eager equals `.pt2` exactly; ONNX round-trip with a different batch size and large
  positive and negative features; the head is restored after an export, also on error;
- `init_inducing_`, `estimate_ood_reference_`: shapes, errors, and no state kept between
  calls apart from the documented buffers;
- D8: the bound `σ ≤ coeff` after power iteration, against `torch.linalg.matrix_norm` and,
  for convolutions, against the norm of the explicit convolution matrix on small inputs.

## 8. Prototypes and acceptance

Prototypes are written for this design, in the style of design 0002, appendix A, and run on
this machine (CPU and MPS). CIFAR-10 against SVHN with a WRN-28-10 (200 epochs) is out of
reach here: the paper's headline experiment is **not** reproduced, smaller tasks stand in.

| # | Task | Compared with | Accepted when |
|---|---|---|---|
| G1 | DUE toy regression (design 0002, E1 data) | `VariationalRegressionNormal` | `ood_score` separates the gap and the outside from the data (AUROC); test NLL not worse |
| G2 | 2-D blobs, OOD outside the data (P6d) and between classes (P6f) | both VBLL classifiers, DDU GDA | high AUROC in **both** cases (VBLL: 0.005 in P6f) |
| G3 | MNIST against FashionMNIST (design 0002, E2/E5) | plain head, VBLL heads, DDU GDA (0.97); DUE's Monte Carlo + per-class variant | accuracy ≈ plain head; AUROC of `ood_score` near GDA; Jensen + shared not clearly worse than Monte Carlo + per class (B, C) |
| G4 | IHDP covariate shift [5] (or a UCI set split along one feature) | `VariationalRegressionNormal` | `ood_score` separates the shifted part (AUROC); RMSE after deferral not worse |
| G5 | `M ∈ {10, 50, 200}` × init {random, k-means} × 3 seeds, on G2 and G3 | — | random init not clearly less stable than k-means (seed spread of accuracy, AUROC, false-alarm rate); no missed OOD caused by `Z` |

Every task runs with and without soft spectral normalisation (A).

| # | Measurement |
|---|---|
| P1 | float32 against float64 error of `σ_f²` and `ood_score` near and far from `Z` |
| P2 | float32 Cholesky with jitter `1e-4·σ₀²` (MPS path) against float64 |
| P3 | time and memory per step against `M`, `D`, `B`; direct against expanded distances |
| P4 | mean-field error against Monte Carlo, in and out of distribution, `K ∈ {2, 10, 100}` |

## 9. Milestones

Each `feat` commit carries its code, `SPEC.md` amendments, tests, docstrings, API page,
user-guide section, gallery example, skill catalog, README and evaluation entry (AGENTS.md,
"Adding a layer").

1. `docs: add design 0006`, with the prototypes and appendix A (measurements). No code.
2. `feat(…): add soft spectral normalisation` (D8, Q1); its scope joins the AGENTS.md
   table and the `commit-msg` hook in the same commit.
3. `feat(last-layer): add SparseGPRegressionNormal`, with the exporter hook of D5 and the
   §1, §2, §8, §11, §12, §13, §14 amendments. Gallery: G1 as a figure, with and without
   spectral normalisation, against `VariationalRegressionNormal`.
4. `feat(last-layer): add SparseGPClassificationCategorical`, with `expected_nll`,
   `entropy` and `estimate_feature_density_` (the generative head's estimator moved to a
   shared helper, no change in its behaviour). Gallery: G3, reading `feature_log_density`
   and `entropy` together, Jensen against delta.
5. `feat(last-layer): add ood_rank to the sparse GP heads` (Q3, Q6): `ood_score` under the
   regression head, `−feature_log_density` under the classification head.

## 10. Questions

| # | Question | Decision (2026-12-03) |
|---|---|---|
| Q1 | Ship soft spectral normalisation (D8)? It is not a probabilistic layer, so §1 grows. | **Yes.** Without it neither the accuracy nor the OOD score of DUE carries over, and `torch`'s version is not a substitute (D8). |
| Q2 | Names. The naming rule is `<inference method><task><family>`, and `Variational…` already names the VBLL heads. | **`SparseGPRegressionNormal`, `SparseGPClassificationCategorical`**: "sparse GP" names the approximation, as the literature does. |
| Q3 | `ood_rank` in the first release of the heads, or later? | **Its own commit right after the heads**: it is what makes the score reusable across models. |
| Q4 | `entropy` for the other categorical heads (`IndependentCategorical`, the VBLL classifiers)? | **No.** Entropy is informative here because it complements a distance-aware `ood_score`; on the other heads it adds little beyond `probs`. |

Also decided with the user: no unlabelled GMM / k-means feature density; serve both
`ood_score` and `entropy`; deterministic training; inducing points from a random subset.

## 11. Findings of the prototypes

Appendix A has the numbers. In short:

1. **Regression meets its criteria.** `SparseGPRegressionNormal` (with soft spectral
   normalisation) has the best test NLL and RMSE of the three heads on the DUE toy (G1) and
   on IHDP (G4), and its `ood_score` separates the gap and the outside of the toy data
   (AUROC 1.000). On IHDP every head detects our covariate shift poorly (AUROC 0.57–0.60):
   the shift is mild, so G4 says little about the method.
2. **The raw score is small away from the data but separable**: 0.015 in the toy gap and
   0.06–0.08 between the blobs, against 0.000–0.003 on the data. A fixed threshold on the
   raw score is meaningless; `ood_rank` (Q3) is needed, not optional.
3. **Classification has a trade-off set by the training objective, not by sharing (C).**
   On MNIST (G3, ablation): the Jensen bound penalises `σ_f²` equally at every point, so
   `σ_f²` measures coverage (AUROC 0.94) but the entropy is poor (0.86); Monte Carlo
   training, and its deterministic second-order approximation
   `CE(μ, y) + ½ Σ_k σ_f² p_k(1 − p_k)` ("delta"), leave `σ_f²` free where the prediction is
   confident, so the entropy is good (0.95) and `σ_f²` is not (0.83). Sharing the kernel
   and `S` is not the cause: shared + Monte Carlo is better than DUE's per-class version.
   Measuring the distance to the inducing points alone (`1 − ‖a‖²/σ₀²`) does not recover
   the score under delta training (0.84): the objective moves `Z` and `ℓ` themselves.
4. **No `ood_score` of a GP head reaches DDU** on MNIST (GDA on a plain head: 0.976). But
   **GDA fitted post hoc on the features of the GP head is the best score measured**:
   0.993 after Jensen training, 0.984 after delta training. The spectrally normalised
   backbone trained through a GP head gives features that a class-conditional density
   separates better.
5. **Inducing points**: random-subset initialisation is as stable as k-means (G5: seed
   spread ≤ 0.02 for both, no systematic winner). `M = 10` (DUE's CIFAR-10 choice) costs
   one point of accuracy and gives an ECE of 0.067 on MNIST; `M = 50` is the default to
   propose; `M = 200` adds 0.3 points at 3.6 times the cost.
6. **Spectral normalisation** is essential on small data (G4: without it every head
   overfits, NLL 9–37) and neutral on the 2-D task; on MNIST with an FC-ResNet it costs
   0.4 points of accuracy for the Jensen head and does not improve OOD. The paper's
   CIFAR-10/WRN evidence is not reproduced here (§8).
7. **Numerics** pass: float32 with a float64 Cholesky matches float64 to 6e-7 (score); the
   MPS path (float32 Cholesky, jitter `1e-4·σ₀²`) to 1e-4. MPS has a float32 Cholesky and
   triangular solve, but no float64. The mean-field error is ≤ 1.6e-4 (KL) for
   `σ_f² ≤ 0.1` at every `K`, and 0.086 only at `K = 100, σ_f² = 10`, i.e. far out of
   distribution. D4 was revised (centred expanded distances).

**Revisions** (Q5, Q6 decided): the classification head serves the post-hoc GDA density
as its OOD score, and `ood_rank` becomes the common, reusable score of both heads
(percentile against validation data, whatever the raw score underneath).

| # | Question | Proposal |
|---|---|---|
| Q5 | Training objective of `SparseGPClassificationCategorical` | **Decided (2026-12-03): `expected_nll={"jensen", "delta"}, default="jensen"`** (D3). Jensen favours the OOD score (GDA 0.993), delta accuracy and entropy (as DUE's Monte Carlo). §12 says that with `"delta"` `train_nll` is a deterministic approximation, not a bound. |
| Q6 | OOD score of the classification head | **Decided (2026-12-03):** `estimate_feature_density_` (per-class GDA, as the generative head of design 0002) on the GP head's own features, served as `feature_log_density`; `ood_rank` ranks it against validation data. `ood_score` (`σ_f²/σ₀²`) stays as a secondary summary. Regression keeps `ood_score` as the raw score under `ood_rank`. |

## References

1. van Amersfoort, J., Smith, L., Jesson, A., Key, O. and Gal, Y. (2021). On feature collapse
   and deep kernel learning for single forward pass uncertainty. arXiv:2102.11409
2. Mukhoti, J., Kirsch, A., van Amersfoort, J., Torr, P. H. S. and Gal, Y. (2023). Deep
   deterministic uncertainty: a new simple baseline. *CVPR*. arXiv:2102.11582
3. Hensman, J., Fusi, N. and Lawrence, N. D. (2013). Gaussian processes for big data.
   *UAI*. arXiv:1309.6835 (whitened stochastic variational GP, after Titsias, 2009)
4. Lu, Z., Ie, E. and Sha, F. (2020). Mean-field approximation to Gaussian-softmax integral
   with application to uncertainty estimation. arXiv:2006.07584
5. Hill, J. L. (2011). Bayesian nonparametric modeling for causal inference. *Journal of
   Computational and Graphical Statistics* 20(1), 217–240.
6. Miyato, T., Kataoka, T., Koyama, M. and Yoshida, Y. (2018). Spectral normalization for
   generative adversarial networks. *ICLR*. arXiv:1802.05957
7. Gouk, H., Frank, E., Pfahringer, B. and Cree, M. J. (2021). Regularisation of neural
   networks by enforcing Lipschitz continuity. *Machine Learning* 110, 393–416.
   arXiv:1804.04368
8. Liu, J. Z., Lin, Z., Padhy, S., Tran, D., Bedrax-Weiss, T. and Lakshminarayanan, B.
   (2020). Simple and principled uncertainty estimation with deterministic deep learning via
   distance awareness. *NeurIPS*. arXiv:2006.10108


## Appendix A — Measurements

Prototype code written for this design (pure torch; `kleros` 0.5.0 for the baselines), not
the library; it is kept in `docs/design/0006/` with its raw results (`README.md` there). CPU (Apple Silicon, 2–8 threads) unless stated. AUROC: higher score = more
out of distribution; 0.5 = chance.

**P1 — float32 accuracy** (Titsias-optimal `q` for a regression problem, `M = 50`,
`D = 128`, max abs error against float64):

| Features | Points | design path (float64 Cholesky): mean, score | MPS path (float32 Cholesky, jitter 1e-4): mean, score |
|---|---|---|---|
| offset 0 | at `Z`, data, near | 6e-7, 2e-7 | 2e-4, 1e-4 |
| offset 0 | far | 1e-13, 4e-14 | 1e-11, 4e-14 |
| offset 100 | at `Z`, data, near | 8e-7, 6e-7 | 5e-5, 1e-4 |

**P1b — distance forms in float32** (score error, near the data):

| Offset of the features | direct | centred expanded | plain expanded |
|---|---|---|---|
| 0 | 2e-7 | 1e-6 | 1e-6 |
| 100 | 7e-7 | 1e-6 | **1e-2** |
| 1000 | 6e-6 | 6e-6 | **0.47** |

**P2 — MPS**: `cholesky` and `solve_triangular` in float32 work; float64 tensors raise
`TypeError`.

**P3 — cost**, forward and backward, `B = 256`, `J = 10`, ms (direct | expanded):

| `M` | `D = 128` | `D = 640` |
|---|---|---|
| 10 | 1.1 \| 0.8 | 3.1 \| 1.6 |
| 50 | 3.3 \| 1.0 | 12 \| 1.6 |
| 200 | 20 \| 3.8 | 92 \| 6.2 |
| 500 | 106 \| 16 | 502 \| 21 |

Direct differences also hold `B·M·D` floats (312 MiB at `D = 640, M = 500`).

**P4 — mean field against 4000 Monte Carlo draws** (logits `N(0, 3²)`, equal variance `v`):
KL | mean absolute entropy error.

| `K` | `v = 0.01` | 0.1 | 1 | 10 |
|---|---|---|---|---|
| 2 | 4e-7 \| 3e-4 | 1e-5 \| 2e-3 | 4e-4 \| 1e-2 | 4e-4 \| 1e-2 |
| 10 | 1e-6 \| 5e-4 | 4e-5 \| 3e-3 | 2e-3 \| 2e-2 | 7e-3 \| 6e-2 |
| 100 | 2e-6 \| 2e-3 | 2e-4 \| 2e-2 | 9e-3 \| 0.18 | 9e-2 \| 0.53 |

**G1 — DUE toy regression** (`toy_regression.ipynb` data: 1000 points around `x = ±5`,
noise 0.05; FC-ResNet 128 × 4, soft SN 0.95; Adam 1e-3, batch 128, 5000 steps; `M = 20`;
mean of 3 seeds). Gap: `|x| < 2`; outside: `9 < |x| < 15`. Score: `ood_score` (GP),
`epistemic_stddev` (VBLL), `stddev` (plain).

| Backbone | Head | test NLL | RMSE | noise | std data / gap / out | score data / gap / out | AUROC gap, out |
|---|---|---|---|---|---|---|---|
| SN | GP | **−1.05** | **0.070** | 0.105 | 0.11 / 0.42 / 2.70 | 0.000 / 0.015 / 0.64 | 1.000, 1.000 |
| SN | VBLL | −0.95 | 0.093 | 0.098 | 0.10 / 0.13 / 0.40 | 0.020 / 0.081 / 0.39 | 1.000, 1.000 |
| SN | plain | −0.77 | 0.101 | 0.081 | 0.08 / 0.32 / 0.82 | — | 0.996, 1.000 |
| no SN | GP | −0.81 | 0.087 | 0.128 | 0.14 / 0.51 / 2.23 | 0.001 / 0.044 / 0.81 | 0.999, 1.000 |
| no SN | VBLL | −0.80 | 0.098 | 0.129 | 0.14 / 0.48 / 2.25 | — | 1.000, 1.000 |
| no SN | plain | 3.62 | 2.908 | 1.19 | diverged | — | 0.64, 0.51 |

**G2 — 2-D blobs** (re-created P6d/P6f: 3 classes at radius 3; 3000 training points;
OOD ring at radius `3 + 5·std` to `+2`; hole: disk `r < 0.8`; FC-ResNet 64 × 4; Adam 1e-3,
batch 256, 4000 steps; `M = 20`; mean of 3 seeds). GP design = Jensen, shared, mean field;
GP DUE = Monte Carlo 10, per class, Monte Carlo 32. "own": `ood_score`, `−v` (VBLL),
`−log p(φ)` by GDA (plain).

| std | SN | Head | acc | NLL | AUROC ring: entropy, own | AUROC hole: entropy, own |
|---|---|---|---|---|---|---|
| 0.8 | yes | GP design | 0.999 | 0.006 | 0.994, 1.000 | 0.997, 0.994 |
| 0.8 | yes | GP DUE | 0.999 | 0.006 | 0.997, 1.000 | 0.997, 0.994 |
| 0.8 | yes | VBLL | 0.999 | 0.004 | 0.292, 1.000 | 0.998, **0.540** |
| 0.8 | yes | plain + GDA | 0.999 | 0.003 | 0.287, 0.999 | 0.996, 0.997 |
| 0.8 | no | GP design | 0.999 | 0.008 | 0.996, 0.999 | 0.998, 0.997 |
| 0.8 | no | VBLL | 0.999 | 0.004 | 0.259, 1.000 | 0.997, 0.997 |
| 1.8 | yes | GP design | 0.874 | 0.331 | 0.511, 1.000 | — |
| 1.8 | yes | GP DUE | 0.874 | 0.330 | 0.739, 1.000 | — |
| 1.8 | yes | VBLL | 0.873 | 0.328 | 0.140, 1.000 | — |
| 1.8 | yes | plain + GDA | 0.873 | 0.331 | 0.125, 1.000 | — |

**G3 — MNIST against FashionMNIST** (FC-ResNet 784 → 128 × 3, ELU, soft SN 0.95; AdamW,
batch 512, 30 epochs, lr 1e-3 plain and 3e-3 last-layer heads, weight decay 1e-4 on the
backbone; `M = 50`; mean of 2 seeds). "own" as G2; "GDA on GP" fits the per-class GDA post
hoc on the GP head's features.

| SN | Head | acc | NLL | ECE | AUROC maxprob | entropy | own |
|---|---|---|---|---|---|---|---|
| yes | GP, Jensen, shared (design) | 0.975 | 0.082 | 0.008 | 0.857 | 0.859 | 0.940 |
| yes | GP, delta, shared | **0.978** | 0.072 | 0.004 | 0.943 | 0.949 | 0.828 |
| yes | GP, Monte Carlo, shared | 0.978 | 0.071 | 0.003 | 0.948 | **0.954** | 0.843 |
| yes | GP, Jensen, per class | 0.976 | 0.081 | 0.007 | 0.850 | 0.852 | 0.750 |
| yes | GP, Monte Carlo, per class (DUE) | 0.978 | 0.071 | 0.003 | 0.936 | 0.941 | 0.832 |
| yes | VBLL | 0.978 | 0.074 | 0.003 | 0.808 | 0.807 | 0.940 |
| yes | plain + GDA | 0.979 | 0.073 | 0.006 | 0.824 | 0.825 | 0.976 |
| no | GP, Jensen, shared | 0.978 | 0.074 | 0.005 | 0.960 | 0.964 | 0.919 |
| no | GP, Monte Carlo, per class (DUE) | 0.978 | 0.084 | 0.007 | 0.972 | 0.975 | 0.765 |
| no | VBLL | 0.981 | 0.080 | 0.011 | 0.878 | 0.879 | 0.914 |
| no | plain + GDA | 0.979 | 0.109 | 0.015 | 0.890 | 0.895 | 0.958 |

- GDA on GP features (SN): **0.993** (Jensen), **0.984** (delta).
- Distance to the inducing points only, `1 − ‖a‖²/σ₀²` (SN): 0.936 (Jensen), 0.843 (delta),
  0.858 (Monte Carlo).
- Time per run (30 epochs): Jensen 28 s, delta 18 s, Monte Carlo shared 25–38 s, DUE 51 s,
  VBLL 13 s, plain 12 s.

**G4 — IHDP factual outcome** (replications 1–5; inputs: treatment and 25 covariates;
shifted set: first continuous covariate above its 85 % quantile; 20 % of the rest as test;
FC-ResNet 128 × 3, ELU; Adam 1e-3, batch 64, 3000 steps; `M = 100`). Deferral: RMSE on the
pooled test and shifted sets after dropping the 20 % with the highest score, against a
random 20 %.

| SN | Head | RMSE in | NLL in | AUROC shift | RMSE deferral / random |
|---|---|---|---|---|---|
| yes | GP | **1.144** | **1.59** | 0.57 | 1.077 / 1.107 |
| yes | VBLL | 1.190 | 1.66 | 0.60 | 1.127 / 1.170 |
| yes | plain | 1.278 | 2.72 | 0.60 | 1.266 / 1.237 |
| no | GP | 1.603 | 9.29 | 0.63 | 1.543 / 1.599 |
| no | VBLL | 1.521 | 12.5 | 0.70 | 1.455 / 1.559 |
| no | plain | 1.391 | 37.2 | 0.52 | 1.439 / 1.402 |

**G5 — inducing points** (GP design, SN). Mean ± spread over seeds.

| `M` | init | blobs (3 seeds): AUROC hole | MNIST (2 seeds, 15 epochs): acc, ECE, AUROC own | time per MNIST run |
|---|---|---|---|---|
| 10 | random | 0.995 ± 0.000 | 0.956, 0.067, 0.915 ± 0.002 | 8 s |
| 10 | k-means | 0.996 ± 0.001 | 0.958, 0.056, 0.903 ± 0.018 | 8 s |
| 50 | random | 0.993 ± 0.000 | 0.966, 0.018, 0.939 ± 0.003 | 15 s |
| 50 | k-means | 0.993 ± 0.001 | 0.965, 0.018, 0.959 ± 0.004 | 17 s |
| 200 | random | 0.994 ± 0.000 | 0.969, 0.009, 0.947 ± 0.006 | 54 s |
| 200 | k-means | 0.993 ± 0.000 | 0.970, 0.012, 0.941 ± 0.008 | 56 s |

The false-alarm rate at the 99 % quantile of the training scores stayed at 0.9–1.2 % in
every MNIST run.
