# 0002 — Variational Bayesian last layers

- **Status**: accepted
- **Date**: proposed and accepted 2026-11-30
- **Amends**: `SPEC.md` §2, §4, §5, §8, §10, §11, §12, §13, §14

Bayesian last layers are a family of methods. Each puts a posterior over the weights of a
network's last layer only: Laplace approximations, conjugate refits, variational inference,
and others. This document designs the variational member [1], VBLL, as four
**last-layer heads**:

| Head | Model | Predictive |
|---|---|---|
| `VariationalRegressionNormal` | `y = wᵀφ + ε`, Gaussian posterior over `w` | Normal, closed form |
| `VariationalRegressionStudentT` | as above, with a Gamma posterior over the noise precision | Student-t, closed form (approximates a scale mixture, §3) |
| `VariationalDiscriminativeClassificationCategorical` | `softmax(Wφ)`, Gaussian posterior over `W` | Categorical, mean-field approximation |
| `VariationalGenerativeClassificationCategorical` | `φ \| y = k ~ N(μ_k, Σ)`, Gaussian posterior over the class means | Categorical, closed form |

Each head is a distribution head and a Bayesian module at the same time. It owns its last
layer and is trained with a deterministic lower bound on the evidence, without sampling.
Its value for Kleros: an exported graph carries **epistemic uncertainty without sampling**,
whereas a model with `BayesianLinear` exports only its posterior mean (§12).

The rules become binding only when they move into `SPEC.md`, in the same commit as the code
that implements them (AGENTS.md, "Commits"). Until then `SPEC.md` wins.

Contents: 1 Scope · 2 Review of the reference implementation · 3 Model · 4 Design (D1–D9) ·
5 Usage · 6 Tests · 7 Milestones · 8 Questions · References · Appendix A Measurements

---

## 1. Scope

| In | Out (later designs, if wanted) |
|---|---|
| Regression with a homoscedastic noise point estimate (Normal predictive), and with a Gamma posterior over the noise precision (Student-t predictive, the `tRegression` of [1]) | A learned degrees-of-freedom likelihood for heavy-tailed noise |
| Dense (Cholesky) and diagonal covariance for the discriminative heads | Low-rank covariance |
| Regression: one covariance shared by all outputs (default) or one per output | Heteroscedastic noise (`HetRegression`, `HetClassification`) |
| Discriminative classification, shared covariance, Jensen bound | Knowles–Minka bound [3] (`tDiscClassification`); closed-form posterior refits |
| Generative classification, diagonal covariances, fixed class prior | Dense feature covariance (LDA-like), Dirichlet or learned class prior, a Wishart prior on `Σ` |

The user-facing decisions (made 2026-11-30):
- noise is a point estimate (`VariationalRegressionNormal`), and `tRegression` is added as
  `VariationalRegressionStudentT`;
- both covariance sharings exist for regression, and the shared one is the default;
- discriminative classification serves the mean-field approximation;
- generative classification is included;
- names distinguish discriminative and generative heads (D9).

## 2. Review of the reference implementation

`VectorInstitute/vbll` at commit `142f21e` was read in full: `vbll/layers/regression.py`,
`classification.py`, `utils/distributions.py` and the JAX port. It has seven classes:
`Regression`, `tRegression`, `HetRegression`, `DiscClassification`, `tDiscClassification`,
`HetClassification` and `GenClassification`.

The ideas are sound, and Kleros keeps them: deterministic bounds, closed-form predictives,
`φᵀSφ` computed as `‖Lᵀφ‖²`, and a Cholesky parameterisation of `S`. The defects below were
found by reading the code. P1–P6 (Appendix A) measure the ones that concern this design, with
code written for these prototypes. The library itself was not run.

**Wrong results**

| # | Where | Defect |
|---|---|---|
| A1 | `regression.py:133` | Output `j`'s trace term is multiplied by `Σ_k 1/σ_k²`, not `1/σ_j²`. P1 measures it at 26× and 417× too large for the outputs with σ = 0.5 and 2 next to one with σ = 0.1. Correct only for one output. |
| A2 | `regression.py:137` vs `:146` | The train loss averages over outputs; the KL and the validation loss sum over them. With `O` outputs, the KL weighs `O` times too much. |
| A3 | `classification.py:313` | `E[1/τ]` of `Gamma(α, β)` is computed as `e·β/α` instead of `β/(α − 1)`. |
| A4 | `regression.py:82` | Noise initialised as `randn · log(1e-2)`. log σ ~ N(0, 4.6²), so the initial σ spans 1e-7 to 1e7. |
| A5 | `classification.py:422` | `0.5·log(noise_prior_scale)` is added to every off-diagonal Cholesky entry of `M`. |
| A6 | `HetRegression`, `HetClassification` | The KL of the global `W` is scaled by each sample's `E[1/σ²(x)]`: a data-dependent prior, which is not a joint model. |
| A7 | `GenClassification` | No class prior `log p(y)`: every class is assumed equally likely. `noise_logdiag` and `mu_logdiag` start at `randn`, so feature and posterior scales start at `e^{±2}` at random. |
| A8 | JAX `regression.py:70` | `[B, O, 1] · diag(1/σ²)` gives `[B, O, O]`, subtracted from `[B, O]`. This is a shape error for `O > 1` (silently wrong when `B == O`). `jnp.diag` of the 2-D `exp(W_logdiag)` extracts a diagonal instead of building matrices, so `L` is not triangular. `W()` is dense even for `"diagonal"`. |
| A9 | `classification.py:176`, `:671` | `log(mean(softmax samples))` and `log(softmax(...))` are `-inf` once the softmax underflows. |

**Numerics.** The KL is `trace/v − logdet` minus constants, which cancels: P3 shows a float32
relative error of 1e-3 near the prior at `D = 2048`, against 7e-8 for the centred form. Scales use
`exp` without a floor. `sqrt(clip(var, 1e-12))` has gradient 5e5 just above the floor and 0
below it. The low-rank log-determinant is `det(...).log()`. `prior_scale` is a variance,
scaled differently in each class: `1/D`, `2/D`, `200/D`, `2/(E[σ²]·D)` or 1.
`exp(W_logdiag)` is a standard deviation for dense and diagonal covariances but a variance
for low-rank ones.

**Cost.**
- `[B, 1, D, 1]` is broadcast against `[O, D, D]`, so the `[B, O, D, D]` copy is
  materialised. P2: 437 ms and 2.5 GiB at `B = 256, D = 512, O = 10`, against 3.5 ms and
  5 MiB for one reshaped matmul.
- `linalg.solve` (LU) is used on triangular matrices; `torch.inverse` gives the trace.
- `MultivariateNormal(precision_matrix=LLᵀ)` refactorises every call, which squares the
  condition number.
- `torch.distributions` objects with validation are rebuilt several times per step.
- Discriminative classification draws 20 Monte Carlo samples in every forward pass, training
  included.
- `cholupdate` loops in Python over samples and columns.

**Crashes.** `torch.eye` without a device (`distributions.py:27`, `:327`) breaks the low-rank
KL on CUDA. `DenseNormalPrec.squeeze` names an undefined class. `tDiscClassification` with
`dof ≤ 1` gives a negative prior variance.

**API.**
- `forward` returns a dataclass of closures and `torch.distributions` objects, which
  `nn.Sequential`, `torch.export` and ONNX cannot handle.
- The user sets `regularization_weight = 1/N` by hand.
- No masks, weights or target standardisation; the prior is in the units of `y`.
- Inputs must be `[B, D]`.
- The tests check types and shapes only. None compares with a closed form, which is why
  A1–A2 survived.

## 3. Model

Notation:
- **Features** `φ ∈ ℝ^D` from the network, augmented to `φ̃ = [φ, 1]` (`D' = D + 1`) when
  `bias=True`.
- **Discriminative heads:**
  - outputs `j = 1…E` with `E = prod(event_shape)`, in standardised units (§7);
  - prior scales `s = (s_w, …, s_w, s_b)`, with `s_w = prior_scale` (`None` means `1/√D`, as
    `BayesianLinear`) and `s_b = bias_prior_scale` (default 1, Q3) for the bias;
    `D_s = diag(s)`.
  - `1/√D` assumes features of order 1 each, so that the prior predictive spread
    `‖s ⊙ φ‖` is of order 1 target spread. Features of another scale need their own
    `prior_scale`. For example, random Fourier features `√(2/R)·a·cos(·)` need `1/a`, as
    for a GP with amplitude 1. On the authors' SNGP example the default underfits (test
    NLL 0.46), and `prior_scale = 1` or 2 gives the best fit of every run (−1.41 to
    −1.42; Appendix A, E1). The docstring and the user guide say so.

**Whitened parameterisation** (discriminative heads).
- The posterior covariance of a weight row is `S = D_s L̃ L̃ᵀ D_s`; the shared regression form
  scales it by a learned `c_j`, below. `L̃` is lower triangular with diagonal
  `d̃ = softplus(ρ) + 1e-6`, and it is unit-free: `L̃ = I` is the prior.
- The KL to the prior `N(0, D_s²)` loses every `s`:

  ```
  KL = ½ [ Σ_i φ(d̃_i²) + Σ_{i>k} L̃_ik² + ‖m ⊘ s‖² ],   φ(r) = r − 1 − log r   (_math.phi_ratio)
  ```

  It is a sum of non-negative terms, exact when the posterior equals the prior (SPEC §8).
- The epistemic variance of an output is `φ̃ᵀSφ̃ = ‖L̃ᵀ(s ⊙ φ̃)‖²`, a sum of squares.

### `VariationalRegressionNormal`

Model: `y_j = w_jᵀφ̃ + ε_j`, `ε_j ~ N(0, σ̃_j²)`.

| | per output (`shared_covariance=False`) | shared (default) |
|---|---|---|
| `q(w_j)` | `N(m_j, D_s L̃_j L̃_jᵀ D_s)` | `N(m_j, c_j D_s L̃ L̃ᵀ D_s)`, `c_j = exp(γ_j − mean γ)` |
| epistemic variance `e_j²` | `‖L̃_jᵀ(s ⊙ φ̃)‖²` | `c_j ‖L̃ᵀ(s ⊙ φ̃)‖²` |
| KL | `Σ_j ½[Σ_i φ(d̃_ji²) + Σ L̃_j,ik² + ‖m_j ⊘ s‖²]` | `Σ_j ½[Σ_i φ(c_j d̃_i²) + c_j Σ L̃_ik² + ‖m_j ⊘ s‖²]` |
| bound = evidence at the optimum | always | when the exact covariances are proportional, e.g. equal `σ̃_j`; otherwise at most the gap of `c_j = σ̃_j²`, 9e-5 relative (P1b) |

**Prior.** The prior is `N(0, D_s²)` in both forms.

**Why a learned `c_j`.** The exact posterior `σ̃_j²(ΦᵀΦ + σ̃_j² D_s⁻²)⁻¹` is close to
`σ̃_j²·(common matrix)` when the data dominate the prior. So the shared form needs one scale per
output. Three ways to get it were measured (P5, P5c, E1):

| Scale of output `j` | Result |
|---|---|
| none (`S` shared as is) | epistemic std wrong by 36–80 % when outputs differ in signal-to-noise ratio (P5c) |
| `σ̃_j²`, tied to the noise | `σ̃` enters the KL `D'` times: with few data or `kl_weight > 1` the KL pushes the noise up. On the authors' example the noise grows from 0.08 to 0.61 at `kl_weight = 10` and the fit collapses (E1) |
| `σ̃_j²` with the conjugate prior `N(0, σ̃_j² D_s²)` | exact sharing, but the prior claims `‖w_j‖ ≲ σ̃_j·s`, false for high signal-to-noise outputs: σ biased to 0.234 for a true 0.2 (P5) |
| **learned `c_j`, `Σ_j log c_j = 0`** | as accurate as per-output covariances (0.2–0.5 %), unbiased noise, independent of the KL weight (P5c) |

The constraint `Σ_j log c_j = 0` removes the direction that trades the scale of `L̃` against
the `c_j`. With one output, `c = 1` and the two forms coincide.

**Bound and predictive.** Per sample and output, the expected log likelihood under `q` is
exact:

```
E_q log N(y_j | w_jᵀφ̃, σ̃_j²) = log N(y_j | μ_j, σ̃_j²) − ½ e_j² / σ̃_j²,   μ_j = m_jᵀφ̃
```

so per element:

```
train_nll = −log N(y | loc, noise_scale) + ½ (epistemic_scale / noise_scale)²
```

The predictive
distribution is `N(loc, √(noise_scale² + epistemic_scale²))`. It is used by `log_prob`, `cdf`,
quantiles, sampling and serving.

### `VariationalRegressionStudentT`

The `tRegression` of [1]: the noise precision `τ_j = 1/σ_j²` gets a posterior
`q(τ_j) = Gamma(α_j, β_j)` under a prior `Gamma(a₀, b₀)`, so the predictive integrates over the
noise level.

**Three forms were measured** on the authors' regression task (E3):

| Form | `q` and prior | Result |
|---|---|---|
| F1, conjugate (vbll) | `q(w \| τ) = N(m, S/τ)`, prior `w \| τ ~ N(0, s²/τ)` | exact Student-t predictive, but the prior ties `‖w‖` to the noise (as in P5): noise 0.093–0.109 against 0.077, NLL worse than the Normal head |
| F2, coupled | `q(w \| τ) = N(m, S/τ)`, prior `N(0, s²)` | exact Student-t, but `E[1/τ]` enters the KL `D'` times, as `σ̃²` did in E1: noise 0.49–0.93, the fit collapses |
| **F3, mean field (chosen)** | `q(w) q(τ)`, prior `N(0, s²)` | best of the three; same weight posterior as the Normal head |

**The shape has a closed form.** In F3, the optimal shape is
`α* = a₀ + N/(2·kl_weight)` whatever the data are, as in every conjugate-exponential mean-field
update. Learning `α` by gradient converges slowly: E3 learns `2α ≈ 12` where `2α* = 130`. So
`α` is fixed at `α*`, and the head takes `num_train` (Q9).

With `α` fixed and `σ̂² = β/α = 1/E[τ]` as `noise_scale`, the bound is

```
E_q log N(y | wᵀφ̃, 1/τ) = −½(ψ(α) − log α) − log σ̂ − ½ log 2π − ½((y − μ)² + e²)/σ̂²
```

This is the Normal head's bound plus a constant. The only other difference is the KL term
`KL(Gamma(α, ασ̂²) ‖ Gamma(a₀, b₀)) = a₀ log σ̂² + b₀/σ̂² + const`, a weak prior on the noise. The
constants depend only on `α` and `a₀`, so they are computed in Python in float64 (SPEC §5).

**Predictive.** `∫ N(y | μ, e² + 1/τ) Gamma(τ | α, β) dτ` is a scale mixture without a closed
form. The head serves `StudentT(df = 2α, loc = μ, scale = √(σ̂² + e²))`.
- This is exact when `e = 0` and when `α → ∞`.
- E3 measures its NLL within 0.01 nats of the exact mixture (quadrature) on test points.
- Far from the data (`e ≫ σ̂`) its tails are heavier than the mixture's.

Because `df = 2a₀ + num_train/kl_weight` is a Python constant, `cdf` uses the ONNX-safe
`_math.betainc` and quantiles use the closed form of `IndependentStudentT`
(`_math.student_t_ppf` in Python, no bisection).

**What it is for.** `df ≈ N/kl_weight` measures how well the data pin down the noise level.
It does not model heavy-tailed noise. With thousands of samples the predictive is Normal for
all purposes. E3 shows a gain only where the effective sample size is small: test NLL −1.10
against −0.85 for the Normal head at `kl_weight = 50`, and equal at weight 1 or with 24
points. The docs say so, and point to `IndependentStudentT` for heavy-tailed noise.

### `VariationalDiscriminativeClassificationCategorical`

Logits `z_{e,k} = w_{e,k}ᵀφ̃` for event element `e` and class `k`. All `E·K` rows share
`q(w_{e,k}) = N(m_{e,k}, D_s L̃ L̃ᵀ D_s)`. So every logit has the same variance
`v = ‖L̃ᵀ(s ⊙ φ̃)‖²`, and the logits are independent given `φ̃`.

- **Bound** (Jensen, [1]):
  `E_q log softmax(z)_y ≥ z̄_y − logsumexp(z̄ + ½v) = z̄_y − logsumexp(z̄) − ½v`.
  - So `train_nll = cross_entropy(z̄, y) + ½v`, and the KL counts the shared `L̃` terms `E·K`
    times.
  - Its optimum is `L̃L̃ᵀ = (I + D_s ΦᵀΦ D_s / K)⁻¹`. This depends on the features only, not on
    labels or logits.
  - The epistemic variance is then a Mahalanobis distance from the training features, with
    the data weighted `1/K`. For large `K` this weight is close to the softmax curvature
    `p(1 − p) ≈ 1/K` at uniform probabilities.
- **Predictive.** The exact predictive `E[softmax(z)]` has no closed form. `log_prob` and
  `probs` use the mean-field approximation [2]:

  ```
  probs = softmax(z̄ / √(1 + λ_K v)),   λ_K = (π/8)·K/(K − 1)
  ```

  - For `K = 2` this is the probit approximation [4], `sigmoid(Δz̄/√(1 + (π/8)·2v))`.
  - P4b measures a mean KL to Monte Carlo of 3e-4 (K = 2) to 3e-3 (K = 10). For `K ≥ 100` it
    is 4e-2 to 1.3e-1. That is still well below the cost of ignoring `v` (P4: 0.4 and 1.9 at
    `v = 10` and 100, K = 100), but no fixed `λ` is accurate there, because the best value
    depends on the spread of the logits.
  - Exact predictive draws stay available through noise (D7). For an exact predictive in
    closed form, use the generative head.
- **Feature dimension** (E4). Accuracy, NLL, calibration and the max-probability score do
  not depend on `D` from 16 to 1024, and the mean-field error stays below 1e-6 because `v` is
  small. The epistemic score `−v` does depend on it: AUROC 0.45 at `D = 16` (useless), 0.83 at
  64, 0.87 at 256 and 0.91 at 1024. With few dimensions the out-of-distribution features fall
  inside the ellipsoid of the training features. The docs recommend the max probability as
  the score below `D ≈ 64`.
- **Why shared only.** With a covariance per class, the logit variances differ. Every
  deterministic approximation P4 tried then has a mean KL up to 0.2 (K = 10) and 1.3 (K = 100)
  to Monte Carlo. The class-specific covariance also costs `K·D'²` weights: 4·10⁹ at
  `D = 2048, K = 1000`. See Q1.

### `VariationalGenerativeClassificationCategorical`

Model: `y ~ Categorical(π)` with a fixed `π` (Q5), and `φ | y = k ~ N(μ_k, Σ)`, with
`Σ = diag(σ²)` shared by the classes and estimated as a point estimate. The posterior is
`q(μ_k) = N(m_k, S_k)` with `S_k = diag(s² d̃_k²)`, and the prior is `μ_k ~ N(0, s² I)` with
`s = prior_scale` (default 1, in feature units). There is no bias and no standardisation:
the features are not targets.

- **Predictive** (exact under `q`):
  - `log p(φ, y = k) = log π_k + log N(φ | m_k, Σ + S_k)`, since `∫ N(φ | μ, Σ) q(μ) dμ` is
    Gaussian. These are the head's `logits`.
  - `p(y | φ) = softmax(logits)`, exact, without an approximation constant.
  - The logits are distances to the class means, so the confidence `max_k p(y = k | φ)`
    falls for features that are near no class or near two of them. On MNIST against
    FashionMNIST it is the best max-probability score (AUROC 0.89 against 0.83 for the
    discriminative head and 0.77 for a plain softmax), with the best accuracy and NLL (E2).
- **Bound.**
  `E_q log p(y | φ, μ) = E_q log π_y N(φ | μ_y, Σ) − E_q log Σ_k π_k N(φ | μ_k, Σ)`.
  Jensen on the second term, `E log Σ ≤ log E Σ`, gives:

  ```
  E_q log p(y | φ, μ) ≥ log π_y + log N(φ | m_y, Σ) − ½ Σ_d S_yd / σ_d² − logsumexp(logits)
  ```

  It is exact when `S = 0`. Then `train_nll = −bound_logits_y + logsumexp(logits)`, with
  `bound_logits_k = log π_k + log N(φ | m_k, Σ) − ½ Σ_d S_kd/σ_d²`. The KL is
  `½ Σ_{k,d} [φ(d̃_kd²) + (m_kd/s)²]`.
- **Training is conditional** (on `y` given `φ`), as in [1]. Nothing fits `p(φ)` by maximum
  likelihood, so `logsumexp(logits)` is **not** a usable feature density.
  - The bound rewards a feature for being far from the *other* classes' means. Being close to
    its own mean does not matter.
  - On MNIST, in-distribution features end up beyond their class means (norm 11 against 5
    for the means). FashionMNIST features are closer to the nearest mean (Mahalanobis² 29
    against 40), so `log p(φ)` ranks them as *more* in-distribution: AUROC 0.31 (E2).
  - On the 2-D blobs it happened to work (0.98, P6d–f).
  - So the head serves a density fitted after training instead (Q7, E5: AUROC 0.97–0.98).
- **Restrictions.**
  - One label per sample (`event_shape = ()`): the features cannot have one class-conditional
    model per event element.
  - Diagonal covariances only: with `Σ + S_k` different per class, a dense `Σ` would need `K`
    solves.

## 4. Design

### D1. Last-layer heads (SPEC §2, §5, §11)

A **last-layer head** owns the last layer: its input is the features, not raw.

- §2 adds the term. §4 rule 4 already allows it: "A head takes `in_features` only if it owns
  weights".
- The class subclasses both `DistributionHead` and `BayesianModule`. The MRO
  `[head, DistributionHead, BayesianModule, nn.Module]` initialises both.
- `DistributionHead.forward` gets one private hook, `_unit_params(raw) -> Params`. It returns
  the distribution parameters in standardised units: the constraint step that `forward` does
  today. `forward` then applies the roles and per-row statistics unchanged. A last-layer head
  overrides only the hook. Its `_input_size` is `in_features`, so `input_size`,
  `params_size` and the size error keep working. §5 still holds: no head overrides
  `input_size`.
- `param_specs()` declares names, shapes and roles. These drive standardisation, validation,
  export and the contract tests.
- There is no raw layout: `init_bias_` raises `TypeError` with the fix.
  - The Normal head starts at `loc ≈ target_loc` and `noise_scale = target_scale`, so its
    starting point is set with `estimate_target_stats_`.
  - The categorical heads start with the class prior `π`.
- Code: `layers/last_layer/` with one file per head (`discriminative_normal.py`, ...) and
  `_base.py` for the whitened covariance and its KL. It is re-exported from `kleros.layers`.
  A separate `refactor(heads)` commit first moves the constraint step into `_unit_params`,
  with no change of behaviour.

### D2. Parameters and initialisation

| Head | Weight | Shape | Initial value |
|---|---|---|---|
| discriminative | `weight_loc` | `[E, D]` (Categorical `[E, K, D]`) | as `nn.Linear` (Kaiming uniform), so means start as in the plain layer (§12) |
| discriminative | `bias_loc` | `[E]` (Categorical `[E, K]`), if `bias` | 0 |
| discriminative | `scale_tril_raw` | `[C, D'(D' + 1)/2]` (dense) or `[C, D']` (diagonal); `C = 1` shared, `E` per output | `L̃ = init_scale · I` (default 0.1, as `BayesianLinear`) |
| Normal | `noise_rho` | `[E]` | `σ̃ = 1`, the target's own spread after `estimate_target_stats_` |
| Normal, shared | `cov_log_scale` (`γ`) | `[E]` | 0, so `c_j = 1` |
| generative | `class_loc` | `[K, D]` | `0.1 · s · N(0, 1)`, so classes start apart |
| generative | `class_scale_raw` | `[K, D]` | `d̃ = init_scale` |
| generative | `noise_rho` | `[D]` | `σ = 1` |
| generative | buffer `class_log_prior` | `[K]` | `log class_probs`; `None` means uniform |

Dense `L̃` reuses the `lower_cholesky` constraint (packed row by row, diagonal
`softplus + 1e-6`). The floor is unit-free, because `L̃` is. The generative `σ` has the floor
`min_positive`, in feature units.

### D3. Forward pass and cost

**Discriminative heads:**

```
u = (s ⊙ φ̃) @ L̃                          # shared: [B..., D'], one matmul
u = (s ⊙ φ̃) @ L̃.permute(1, 0, 2).reshape(D', C·D')   # per output: [B..., C, D'] after reshape
e = √(Σ u² + tiny)                        # tiny = finfo.tiny, as sample_preactivation (§12)
```

The `[B, C, D', D']` broadcast of the reference is never formed. A test asserts the peak
memory of one forward and backward pass.

**Generative head** (direct, centred):

```
r = (φ[..., None, :] − m)²                # [B..., K, D], computed once
logits       = log π − ½ Σ_d (r / (σ² + S) + log 2π(σ² + S))
bound_logits = log π − ½ Σ_d (r / σ² + log 2πσ² + S / σ²)
```

The expanded form `φ²/c − 2φm/c + m²/c` needs only `[B, K]` and is up to 66× faster. It was
rejected for numerical stability (§8, principle 1). A common offset of the features makes its
float32 logits wrong by 12 nats at `D = 512` (P6a). Subtracting the mean of the class means
first fixes the offset, but the error stays about 10× that of the direct form, up to 3 nats
for points far out of distribution (P6c).

Cost, with `D' = D + 1`:

| Head and form | Weights | Forward FLOPs | Largest intermediate | P2, P6b (`B = 256, D = 512`) |
|---|---|---|---|---|
| Normal, shared dense | `D'(D' + 1)/2` | `B·D'²` | `B·D'` | 0.4 ms, 0.5 MiB (`E = 10`) |
| Normal, per-output dense | `E·D'(D' + 1)/2` | `B·E·D'²` | `B·E·D'` | 3.5 ms, 5 MiB (`E = 10`) |
| diagonal forms | `D'` or `E·D'` | `B·D'` or `B·E·D'` | same | — |
| generative | `2·K·D + D` | `B·K·D` | `B·K·D` | 1.4 / 16 / 153 ms; 5 / 50 / 500 MiB (`K = 10 / 100 / 1000`) |

The docs state these limits:
- the dense memory of the per-output Normal head, `E·D'²/2` (2·10⁹ at `D = 2048, E = 1000`);
- the `B·K·D` intermediate of the generative head, which is saved for the backward pass;
- for wide outputs or many classes, the shared, diagonal or discriminative forms.

### D4. Numerics (SPEC §8)

- `forward` runs without autocast and in at least float32, as every head. Under autocast
  the backbone's bf16 features are cast up for this last layer only.
- The KLs are centred, as in §3. Every term is computed from `d̃`, never from
  `log(exp(...))`.
- `predictive_scale = √(noise_scale² + epistemic_scale²)`. Both are ≥ 0 and in standardised
  range before the roles, so the square root neither overflows nor needs a clip. `tiny`
  keeps the gradient of `e` finite at `φ̃ = 0`, which is possible only with `bias=False`.
- **Accuracy:**
  - float64 matches the closed form to 1e-15 (P1);
  - float32 bounds are within 1.3e-7 relative (P1), and the float32 KL within 1e-7 (P3);
  - the generative float32 logits of in-distribution points are within 1e-3 nats for class
    separations up to 30 standard deviations, and within 8e-3 nats at 100 (P6c). Far out of
    distribution the logits are large and lose up to 0.2 nats, which leaves the
    probabilities saturated.
- Training-path code has no `.item()` and no Python `if` on tensor values, so
  `torch.compile(fullgraph=True)` works.

### D5. Training (SPEC §10)

- `kleros.losses.ELBOLoss(head, model, num_train=N)` is unchanged. Its mean `train_nll` sums
  over outputs, so A2 cannot occur, and `kl_divergence(model)` includes the head's `kl()`.
- **`NLLLoss` refuses a head that is a Bayesian module**, with
  `TypeError("VariationalRegressionNormal is a Bayesian module: train it with "`
  `"kleros.losses.ELBOLoss(head, model, num_train=N); without the KL its covariance "`
  `"collapses to 0")`. Without the KL, the bound drives the covariance to 0 and the head
  degrades to a point estimate. See Q4.
- Masks, weights, NaN targets and per-row statistics work as for any elementwise head.

### D6. Sampling and Monte Carlo (SPEC §12)

Last-layer heads **never sample their weights**: the predictive already integrates over the
posterior in closed form, or with the mean-field approximation.
- `training` and `mc_sample` do not change their output.
- In a model that also has sampling modules (a `BayesianLinear` below), `mc_predict` stacks
  the analytic params of each pass, which is correct.
- `mc_predict` raises `ValueError` when every Bayesian module of the model is a last-layer
  head, because every pass would agree. The message says to call `model(x)`.
- Export needs no change: §14 already exports in `eval()` outside `mc_sample`.

### D7. Methods, summaries and noise (SPEC §13, §14)

| | `VariationalRegressionNormal` | `VariationalDiscriminativeClassificationCategorical` | `VariationalGenerativeClassificationCategorical` |
|---|---|---|---|
| params | `loc` (E, real, location), `noise_scale` (E, positive, scale), `epistemic_scale` (E, positive, scale) | `logits` (E, K) mean logits, `epistemic_scale` (E) std of each logit; no roles | `logits` (K) `= log p(φ, y = k)`, `bound_logits` (K); no roles |
| `log_prob` | Normal with `predictive_scale` | `log_softmax` of the mean-field logits | `log_softmax(logits)` (exact) |
| `cdf`, quantiles | closed form | none, as `IndependentCategorical` | none |
| `train_nll` | §3 bound | `cross_entropy(z̄, y) + ½v` | `−bound_logits_y + logsumexp(logits)` |
| `mean`, `stddev` | `loc`, `predictive_scale` | do not exist | do not exist |
| extra summaries | `noise_stddev`, `epistemic_stddev` | `probs` (mean-field), `mode` (`argmax z̄`), `epistemic_stddev` | `probs`, `mode`, `feature_log_density` (after `estimate_feature_density_`, Q7) |
| default summaries | `mean`, `p05`, `p50`, `p90` (also for the Student-t head) | `probs` | `probs` |
| noise → sample | `ε ~ N(0, 1)`; `loc + predictive_scale·ε`; `rsample` yes | `{"eps": N(0, 1) (E, K), "u": U(0, 1) (E,)}`: `z = z̄ + √v·eps`, then the inverse cdf of `softmax(z)` at `u`, an exact predictive draw; `rsample` no | `u ~ U(0, 1)`; inverse cdf of `probs` (exact); `rsample` no |
| `to_torch` | `Normal(loc, predictive_scale)` | `Categorical(probs)` (mean-field) | `Categorical(logits=logits)` |
| `safe_value` | `loc` | 0 | 0 |

`VariationalRegressionStudentT` has the Normal head's params, `train_nll` and summaries.
- Its predictive is `StudentT(df, loc, predictive_scale)`, where `df = 2a₀ + num_train/kl_weight`
  is a constant attribute, as in `IndependentStudentT`.
- `mean` exists for `df > 1`, and `stddev = predictive_scale·√(df/(df − 2))` for `df > 2`;
  otherwise they raise `ValueError`, as in `IndependentStudentT`.
- Noise: `ε ~ StudentT(df)`, then `loc + predictive_scale·ε`; `rsample` yes.
- `to_torch` returns `StudentT(df, loc, predictive_scale)`.

For the discriminative Categorical head, `noise_input=True` in `export_onnx` serves exact
draws, for users who need more accuracy than the mean-field `probs`. Averaging the one-hot
draws over `S` noise rows estimates `E[softmax(z)]` to `O(1/√S)`.

### D8. ONNX

The serving path uses `matmul`, `concat` (the bias feature), `reshape`, `mul`, `pow`, sums,
`sqrt`, `log`, `softplus`, `softmax`, `log_softmax`, `logsumexp`, `cumsum` and `gather`. All are
on the §8 list except `concat` (ONNX `Concat`), which §8 gains. With `bias=False` it is not
used.

### D10. Warnings (SPEC §8, §10, §14)

Situations that degrade the results without an error get a `UserWarning` that names the fix
(AGENTS.md rule 8). SPEC §8 forbids reading tensor values on the serving path. So every
check runs either in the one-time eager check of the loss (`validate=True`, first call, as
the target-scale check of §10) or in `export_onnx` and `export_pt2`, which run the model
eagerly on the example inputs. §8 lists them.

| # | When | Condition | Message and fix |
|---|---|---|---|
| W1 (Q8) | first loss call | the prior predictive spread `‖s ⊙ φ̃‖` of the discriminative heads is outside `[0.1, 10]` target spreads on that batch. The head bounds it from `epistemic_scale` and the extreme singular values of `L̃`, so a trained `L̃` gives no false alarm. | "prior_scale=… assumes features of order 1 per dimension; these features give a prior spread of …; pass prior_scale≈…" (E1: random Fourier features give 0.04) |
| W2 (Q1) | export | `VariationalDiscriminativeClassificationCategorical` serves `probs` with `K ≥ 100`, and the median `v` on the example inputs is ≥ 1 | "mean-field probs are approximate here (KL up to 0.1, design 0002 P4b); export with noise_input=True and average the draws for exact probabilities" |
| W3 (Q1) | export | it serves `epistemic_stddev` with `in_features < 64` | "with few features the epistemic score misses out-of-distribution inputs (E4: AUROC 0.45 at D = 16); use max(probs), or more features" |
| W4 (Q1) | first loss call | the batch has at least `10·K` labels, and its most frequent class is at least 20 times as frequent as the least frequent observed class | "the shared covariance gives every class the same epistemic width, so rare classes look more certain than they are; use VariationalGenerativeClassificationCategorical, which has one covariance per class, or rebalance the batches" |

The thresholds of W1–W4 come from E1, E4, P4 and P4b. They are checked again on the
benchmarks of milestone 3, and changed in the same commit if the evaluation disagrees.

### D9. Names (SPEC §4)

The naming rule is `<inference method><task><family>` (decided 2026-11-30):
- **Inference method:** `Variational` (this design). Later members of the Bayesian last-layer
  family would be, for example, `Laplace` or `Conjugate`.
- **Task:** `Regression`, `DiscriminativeClassification` or `GenerativeClassification`. A
  discriminative classifier models `p(y | φ)`, a generative one `p(φ | y) p(y)`. Regression is
  always discriminative here, so it needs no qualifier.
- **Family:** the family of the predictive distribution, as for heads (design 0001, D1):
  `VariationalRegressionNormal`, `VariationalRegressionStudentT`,
  `VariationalDiscriminativeClassificationCategorical`,
  `VariationalGenerativeClassificationCategorical`.

`Bayesian*` stays the prefix of modules that sample their weights (`BayesianLinear`, ...);
`Variational*` heads never do (D6). The term **last-layer head** (§2) names the kind, so the
class names need not repeat "LastLayer".

Distribution parameters:
- `epistemic_scale` and `noise_scale` follow the `*_scale` convention of `scale_diag` and
  `scale_tril`.
- `bound_logits` are the logits of the training bound.

Constructors:
- Discriminative heads take `covariance={"dense", "diagonal"}, default="dense"`. The Normal
  head also takes `shared_covariance=True`; the Categorical head has no such argument (§3,
  Q1).
- The generative head takes `num_categories`, `class_probs=None`, `prior_scale=1.0` and
  `init_scale=0.1`.

## 5. Usage

```python
import torch
import torch.nn as nn
import kleros

head = kleros.layers.VariationalRegressionNormal(in_features=64, event_shape=1)
model = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), head)
head.estimate_target_stats_(y_train)
loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y_train))

for x, y in loader:
    loss = loss_fn(model(x), y)            # deterministic: no weight sampling
    ...

params = model(x_test)                     # loc, noise_scale, epistemic_scale
head.stddev(params)                        # sqrt(noise^2 + epistemic^2), original units
kleros.serving.export_onnx(
    model, (x_test[:2],), "model.onnx",
    summaries=("mean", "noise_stddev", "epistemic_stddev"),
)                                          # epistemic uncertainty in a deterministic graph

counts = torch.bincount(labels, minlength=10)
clf = kleros.layers.VariationalGenerativeClassificationCategorical(
    in_features=64, num_categories=10, class_probs=counts / counts.sum()
)
classifier = nn.Sequential(backbone, clf)
# probs; max(probs) is a distance-aware out-of-distribution score (E2)
kleros.serving.export_onnx(classifier, (x_test[:2],), "clf.onnx", summaries=("probs",))
```

## 6. Tests

- **Closed-form reference, Normal head** (float64, `rtol=1e-6`). With fixed features, set
  `q` to the exact Bayesian linear-regression posterior, for `E ≥ 2` and distinct `σ̃_j` in
  the per-output form. Then:
  - the summed bound equals the log evidence `Σ_j log N(y_j | 0, σ_j²I + Φ D_s² Φᵀ)`;
  - its gradient with respect to every weight is 0 (P1).
  - A1 and A2 would fail this test. The shared form is checked the same way with equal
    `σ̃_j`.
- **Discriminative Categorical:** the bound is stationary at
  `L̃L̃ᵀ = (I + D_sΦᵀΦD_s/K)⁻¹`. The mean-field `probs` are checked against Monte Carlo of
  `E[softmax(z)]`, with a tolerance derived from the P4b table and the sample size.
- **Generative Categorical:**
  - `logits` equal `log π_k` plus the float64 `torch.distributions.Normal(m_k, √(σ² + S_k))`
    log density, summed over `D`, to `rtol=1e-6`;
  - with `S = 0`, `train_nll` equals the cross-entropy of the plug-in Gaussian discriminant;
  - with `S > 0`, the bound stays below a Monte Carlo estimate of `E_q log p(y | φ, μ)`, with
    a tolerance from the sample size;
  - a constant shift of the features changes the float32 logits by less than 1e-3 nats
    (P6a).
- **Convergence:** minibatch Adam on fixed features reaches the exact posterior's epistemic
  standard deviation within 2 % (P5 reaches 1 %).
- **Contract tests:** the existing `cases.py` suite with a flag for heads that own their
  weights. `raw` is the features; `init_bias_` and golden-layout tests are skipped and
  replaced by the `TypeError` test. The reference of the Normal head is
  `torch.distributions.Normal(loc, predictive_scale)`.
- **Cost:**
  - the peak memory of forward plus backward stays below the intermediates of D3 plus the
    weights;
  - `kl()` of the whitened form equals a float64 `torch.distributions.kl_divergence` to
    1e-6;
  - the float32 KL stays within 1e-6 relative near the prior at `D = 2048` (P3).
- **Errors:**
  - `NLLLoss(head)` raises `TypeError`;
  - `mc_predict` raises on a model whose only Bayesian module is a last-layer head;
  - `init_bias_` raises `TypeError`;
  - constructor errors for `in_features`, `covariance`, `prior_scale`, `init_scale` and
    `class_probs` (positive, summing to 1 within 1e-6, of shape `(K,)`).
- **ONNX and `.pt2` round trips** (`onnx`, `pt2` marks), with a batch size different from the
  export example and large positive and negative features.

## 7. Milestones

Each step is one commit (AGENTS.md, "One commit, one logical change").

1. `docs: propose the design of variational Bayesian last layers` (this document).
2. `refactor(heads): split the constraint step out of DistributionHead.forward` (D1).
3. `feat(last-layer): add VariationalRegressionNormal`. It includes:
   - the code, the shared `_base.py`, and the SPEC §2, §4, §5, §8, §10, §11, §12, §13 and
     §14 changes;
   - the tests;
   - the docs: API page, a user-guide page `user_guide/last_layer.rst`, and a gallery
     example `plot_variational_last_layer.py` comparing it with `BayesianLinear` +
     `mc_predict` and with `IndependentNormal` on a 1-D task with a gap in the inputs (cost
     per step, epistemic spread in the gap, exported graph);
   - the skill catalog, the README head table and counts, and the evaluation entry.

   The new scope `last-layer` joins the commit-scope table of AGENTS.md and the
   `commit-msg` hook in the same commit (Q6).
4. `feat(last-layer): add VariationalRegressionStudentT`, with the same contents. It
   reuses the Normal head's weights and bound, and adds the closed-form shape and the
   Student-t predictive.
5. `feat(last-layer): add VariationalDiscriminativeClassificationCategorical`, with the
   same contents. The subject is exactly 72 characters, the AGENTS.md limit.
6. `feat(last-layer): add VariationalGenerativeClassificationCategorical`, with the same
   contents. Its gallery example compares the three classifiers (`IndependentCategorical`
   and both variational heads) on accuracy, calibration and out-of-distribution scores, as
   E2.

## 8. Questions

| # | Question | Proposal |
|---|---|---|
| Q1 | Covariance per class for `VariationalDiscriminativeClassificationCategorical`? | **Decided: shared only** (§3), with the warnings W2–W4 of D10 where it degrades results. |
| Q2 | Default summaries of the regression heads | **Decided:** `mean`, `p05`, `p50`, `p90`. `noise_stddev` and `epistemic_stddev` are supported, not served by default. The categorical heads serve `probs`. |
| Q3 | Prior of the discriminative bias | **Decided:** `N(0, bias_prior_scale²)` in standardised units, `bias_prior_scale=1.0` by default: within one target spread of `target_loc`. |
| Q4 | `NLLLoss` refuses Bayesian heads | **Decided: yes**, `TypeError` naming `ELBOLoss` (D5). |
| Q5 | Class prior of the generative head | **Decided: fixed**, from `class_probs` (uniform by default). |
| Q6 | Where the heads live | **Decided:** `layers/last_layer/`, scope `last-layer`. |
| Q7 | How to serve a feature density | **Decided: post-hoc fit on the generative head** (E5). `VariationalGenerativeClassificationCategorical.estimate_feature_density_(batches)` takes an iterable of `(features, labels)`, accumulates per-class sums in float64 within the call (no state between calls), and stores buffers: class means, inverse Cholesky factors per class (jitter 1e-4 relative to the mean variance) and `log π`. The summary `feature_log_density` needs only `matmul` (ONNX-safe), at `B·K·D²` per batch, and is a supported summary only once the density is estimated (otherwise the error says to estimate it). The trained `logsumexp(logits)` is not served (E2: AUROC 0.31). A separate component for any classifier is a later design. |
| Q8 | Default `prior_scale` of the discriminative heads | **Decided:** `1/√D`, documented, with the warning W1 (D10). |
| Q9 | Shape `α` of `VariationalRegressionStudentT` | **Decided: fixed** at `a₀ + num_train/(2·kl_weight)`. The head takes `num_train` and `kl_weight=1.0`, and `ELBOLoss` raises `ValueError` when its own differ. |
| Q10 | Noise prior of `VariationalRegressionStudentT` | **Decided:** `Gamma(1, 0.01)` in standardised units, as `noise_prior_concentration=1.0`, `noise_prior_rate=0.01`. |

## References

1. Harrison, J., Willes, J. and Snoek, J. (2024). Variational Bayesian last layers.
   *International Conference on Learning Representations*. arXiv:2404.11599
2. Lu, Z., Ie, E. and Sha, F. (2020). Mean-field approximation to Gaussian-softmax integral
   with application to uncertainty estimation. arXiv:2006.07584
3. Knowles, D. A. and Minka, T. (2011). Non-conjugate variational message passing for
   multinomial and binary regression. *Advances in Neural Information Processing Systems* 24.
4. MacKay, D. J. C. (1992). The evidence framework applied to classification networks.
   *Neural Computation* 4(5), 720–736. doi:10.1162/neco.1992.4.5.720
5. Mukhoti, J., Kirsch, A., van Amersfoort, J., Torr, P. H. S. and Gal, Y. (2023). Deep
   deterministic uncertainty: a new simple baseline. *IEEE/CVF Conference on Computer Vision
   and Pattern Recognition*. arXiv:2102.11582

## Appendix A — Measurements

Prototypes in eager torch on CPU, written for this design (not the reference library).

- **P1 — bound at the exact posterior** (`N = 200, D = 16, E = 3`, σ = 0.1, 0.5, 2, float64).
  - Per-output form: the bound equals the log evidence to 7e-16 relative, max |gradient|
    6e-12. A perturbed `q` gives a smaller bound. The float32 bound is within 1.3e-7.
  - The vbll trace term, re-implemented from `regression.py:133`, is 1.0×, 26× and 417×
    the correct one for the three outputs.
- **P1b — shared form, fixed prior, `c_j = σ̃_j²`** (a member of the learned-`c_j` family):
  - equal σ = 0.5: the bound equals the evidence exactly (gap 0);
  - σ = 0.1, 0.5, 2: the best `L̃` (LBFGS) leaves a gap of 0.24 nats over 600
    observations (9e-5 relative).
- **P2 — cost of `φᵀSφ`** (`B = 256, D = 512, O = 10`, forward plus backward, median of 5):
  - broadcast `[B, O, D, D]`: 437 ms, largest intermediate 2560 MiB;
  - reshaped matmul: 3.5 ms, 5 MiB (same values to 3e-7);
  - shared `S`: 0.4 ms, 0.5 MiB.
- **P3 — float32 KL**, relative error against float64, centred | naive. The naive form loses
  three to four digits near the prior:

  | `D` | near the prior | posterior (scale 0.1 of the prior) |
  |---|---|---|
  | 64 | 1.1e-6 \| 4.4e-4 | 3.5e-8 \| 9.7e-8 |
  | 512 | 6.1e-8 \| 4.4e-5 | 1.2e-8 \| 3.2e-7 |
  | 2048 | 7.3e-8 \| 1.0e-3 | 6.4e-8 \| 2.7e-7 |

- **P4 — deterministic `E[softmax(z)]`** against Monte Carlo (4·10⁵ draws). Logit means
  `3·N(0, 1)`, 200 cases per cell. Mean KL(MC ‖ approximation) at v = 1 | 10 | 100:

  | Logit variances | `K` | `softmax(z̄)` | pairwise mean field, π/8 | single temperature, π/8 |
  |---|---|---|---|---|
  | equal (shared) | 2 | 9e-3 \| 2e-1 \| 6e-1 | 4e-4 \| 4e-4 \| 3e-6 | 1e-3 \| 9e-3 \| 3e-3 |
  | equal (shared) | 10 | 2e-2 \| 4e-1 \| 1.5 | 8e-3 \| 4e-2 \| 1e-2 | 2e-3 \| 5e-3 \| 6e-4 |
  | equal (shared) | 100 | 1e-2 \| 4e-1 \| 1.9 | 5e-2 \| 2e-1 \| 7e-2 | 9e-3 \| 8e-2 \| 3e-2 |
  | per class (×`e^{N(0,1)}`) | 10 | 7e-2 \| 7e-1 \| 2.0 | 2e-2 \| 1e-1 \| 2e-1 | 1e-1 \| 3e-1 \| 3e-1 |
  | per class (×`e^{N(0,1)}`) | 100 | 2e-1 \| 2.2 \| 4.3 | 2e-1 \| 9e-1 \| 1.3 | 6e-1 \| 1.7 \| 1.4 |

- **P4b — temperature constant**, equal variances, v from 0.3 to 100. Mean KL with
  `λ = π/8` | `λ_K = (π/8)·K/(K − 1)` | the best `λ` on a grid from 0.2 to 1:

  | `K` | `λ = π/8` | `λ_K` | best `λ` |
  |---|---|---|---|
  | 2 | 4.0e-3 | 2.8e-4 | 1.7e-4 (λ = 0.71) |
  | 3 | 3.4e-3 | 4.5e-4 | 4.4e-4 (0.60) |
  | 5 | 1.8e-3 | 1.0e-3 | 1.0e-3 (0.48) |
  | 10 | 2.2e-3 | 2.9e-3 | 2.1e-3 (0.37) |
  | 100 | 3.9e-2 | 4.0e-2 | 6.9e-3 (≤ 0.2, at the grid edge) |
  | 1000 | 1.3e-1 | 1.3e-1 | 4.0e-2 (≤ 0.2, at the grid edge) |

- **P5 — minibatch training** (`N = 4000, D = 32, E = 2`, true σ = 0.2 and 1, Adam 1e-2 with
  cosine decay, batch 256, 6000 steps). The noise is learned; the reference is the exact
  posterior at the learned σ.

  | Form | learned σ | KL(q ‖ exact) per output | max relative error of the epistemic std |
  |---|---|---|---|
  | shared, `c_j = σ̃_j²`, fixed prior | 0.198, 1.006 | 0.36, 0.35 | 0.8 %, 0.9 % |
  | per output | 0.199, 1.004 | 0.49, 0.29 | 1.2 %, 0.9 % |
  | shared, conjugate prior (rejected) | **0.234**, 1.005 | 0.33, 0.24 | 0.8 %, 0.9 % |

- **P5c — scale of the shared covariance** (`D = 32, E = 2`, fixed features, standardised
  targets; output 0 has noise 0.1 and output 1 noise 0.71 in standardised units; Adam as P5).
  Median relative error of the epistemic std against the exact posterior at the learned σ:

  | Form | `N = 128`: σ (true 0.100, 0.707) | error | `N = 4000`: σ | error |
  |---|---|---|---|---|
  | per output | 0.133, 0.658 | 0.3 %, 0.2 % | 0.100, 0.712 | 0.2 %, 0.2 % |
  | `c_j = σ̃_j²` | 0.133, 0.657 | 2.1 %, 2.1 % | 0.100, 0.712 | 0.2 %, 0.2 % |
  | no scale | 0.157, 0.585 | **36 %, 62 %** | 0.100, 0.709 | **40 %, 80 %** |
  | learned `c_j` (chosen) | 0.133, 0.658 | 0.5 %, 0.4 % | 0.100, 0.712 | 0.2 %, 0.2 % |

- **E1 — the authors' regression tutorial** (`docs/tutorials/VBLL_Regression.ipynb`).
  - Setup: the DUE/SNGP toy (128 points in two clusters, noise 0.05, seed 2) and the
    tutorial's MLP `1 → 64` plus 4 × (`64 → 64`, ELU). AdamW lr 1e-3, weight decay 1e-4 on
    the backbone and 0 on the head, batch 32, 1000 epochs, gradient clipping 1. KL weight 1,
    10 and 50 is the tutorial's `REG_WEIGHT` × 1, 10, 50. The test set has 2000 points from
    the same clusters.
  - Columns: test NLL, then the learned noise, then the predictive std on the data
    (`x = 0.5`), in the gap (`x = 0`) and outside (`x = 1.5`). Mean of 3 seeds:

  | Covariance | KL weight | test NLL | noise | std data / gap / outside |
  |---|---|---|---|---|
  | `σ̃²`-scaled | 1 | −1.21 | 0.094 | 0.095 / 0.103 / 0.216 |
  | `σ̃²`-scaled | 10 | **0.51** | **0.611** | 0.642 / 0.808 / 0.739 |
  | `σ̃²`-scaled | 50 | **0.99** | **0.821** | 0.899 / 0.899 / 0.899 |
  | not scaled (= learned `c`, one output) | 1 | −1.28 | 0.077 | 0.079 / 0.114 / 0.531 |
  | not scaled | 10 | −1.27 | 0.077 | 0.082 / 0.120 / 0.311 |
  | not scaled | 50 | −0.84 | 0.119 | 0.146 / 0.263 / 0.381 |

  - The tutorial's SNGP-style features (3 residual spectral-normalised layers, 128 random
    Fourier features, kernel scale 0.5, lr 3e-3), seed 0:

  | `prior_scale` | test NLL | noise | std data / gap / outside |
  |---|---|---|---|
  | `None` (`1/√D`) | 0.46 | 0.378 | 0.380 / 0.380 / 0.380 (underfit) |
  | 1 | −1.41 | 0.057 | 0.061 / 0.230 / 0.259 |
  | 2 | **−1.42** | 0.060 | 0.066 / 0.378 / 0.549 |

  - With plain MLP features the uncertainty grows outside the data but barely in the gap
    (0.08 → 0.11–0.13): the features interpolate linearly there. This is a limit of every
    last-layer method, not of the bound. Distance-aware features (SNGP) fix it once
    `prior_scale` matches their scale.

- **P6a — generative logits, float32**: max abs error of the softmax logits (nats) against
  float64, `K = 10`, in-distribution points. Direct | expanded; `sep` is the distance between
  class means in within-class standard deviations, and the offset is a common shift of every
  feature:

  | `D` | sep 1, offset 0 | sep 1, offset 100 | sep 100, offset 0 | sep 100, offset 100 |
  |---|---|---|---|---|
  | 64 | 2e-5 \| 3e-5 | 1e-4 \| 0.57 | 3e-3 \| 6e-3 | 4e-3 \| 0.45 |
  | 512 | 1e-4 \| 5e-4 | 4e-4 \| **12** | 2e-3 \| 2e-2 | 3e-3 \| **13** |

- **P6b — generative cost** (`B = 256, D = 512`, forward plus backward): direct
  1.4 | 16 | 153 ms and 5 | 50 | 500 MiB at `K = 10 | 100 | 1000`; expanded 0.2 | 0.7 | 2.3 ms.
  Chunks of 64 classes cap the memory at 32 MiB but not the time.
- **P6c — expanded after subtracting the mean of the class means**: the offset error is
  gone, but the error is about 10× that of the direct form. At `D = 2048`, sep 100, it is
  4e-2 nats in distribution (direct 3e-3) and 3 nats for points far out of distribution
  (direct 0.2).
- **P6d–e — training** on 2-D blobs (3 classes, radius 3), MLP `2 → 64 → 64 → 16` with SiLU,
  Adam 1e-3, batch 256, 4000 steps, 3 seeds. Out-of-distribution points lie on a ring outside
  the data. AUROC uses the head's own score:

  | Classes | Head | accuracy | NLL | ECE | AUROC, max prob | AUROC, own score |
  |---|---|---|---|---|---|---|
  | separated (std 0.8) | plain softmax | 0.998 | 0.006 | 0.002 | 0.17 | — |
  | separated (std 0.8) | discriminative | 0.999 | 0.004 | 0.002 | 0.35 | 1.000 (−`v`) |
  | separated (std 0.8) | generative | 0.999 | 0.005 | 0.001 | 0.30 | 0.983 (`log p(φ)`) |
  | overlapping (std 1.8) | plain softmax | 0.866 | 0.347 | 0.018 | 0.19 | — |
  | overlapping (std 1.8) | discriminative | 0.867 | 0.346 | 0.017 | 0.18 | 0.998 (−`v`) |
  | overlapping (std 1.8) | generative | 0.866 | 0.345 | 0.018 | 0.20 | 0.978 (`log p(φ)`) |

  - Both variational heads detect the out-of-distribution points with their own score,
    where every max probability fails (AUROC < 0.5): far from the data the softmax is
    confident.
  - For points outside the data, the generative density is not better than the
    discriminative epistemic variance.

- **P6f — out-of-distribution points between the classes** (separated blobs as P6d,
  out-of-distribution points uniform on the disk `r < 0.8` around the origin, inside the
  hull of the data):

  | Head | AUROC, max prob | AUROC, own score |
  |---|---|---|
  | plain softmax | 0.997 | — |
  | discriminative | 0.996 | **0.005** (−`v`) |
  | generative | 0.880 | **0.985** (`log p(φ)`) |

  - The discriminative `v = φ̃ᵀSφ̃` with `S ≈ (I + D_sΦᵀΦD_s/K)⁻¹` is a convex quadratic: a
    leverage that measures the distance from **one** ellipsoid around all training features.
    It is smallest near their centre, so points in a hole between the classes score as
    *more* in-distribution than the data.
  - The generative `log p(φ)` is low between the clusters here, but E2 shows it is not
    reliable once the backbone is trained on real data: it does not carry over from this toy
    task.

- **E2 — the authors' classification tutorial** (`docs/tutorials/VBLL_Classification.ipynb`).
  - Setup: MNIST train and test, FashionMNIST test as out-of-distribution data. MLP
    `784 → 128` plus 2 × (`128 → 128`, ELU). AdamW, batch 512, 30 epochs; lr 1e-3 for the
    plain MLP and 3e-3 for the variational heads; weight decay 1e-4, 0 on the variational
    heads; KL weight 1/N. Data read from the IDX files, without torchvision.
  - Mean of 3 seeds (seed range in brackets). The tutorial scores out-of-distribution data
    with the maximum predictive probability for every model.

  | Head | accuracy | NLL | ECE | AUROC, max prob | AUROC, own score | train time |
  |---|---|---|---|---|---|---|
  | plain MLP | 0.9757 | 0.100 | 0.015 | 0.77 [0.75, 0.78] | — | 4.8 s |
  | discriminative, dense | 0.9770 | 0.095 | 0.012 | 0.83 [0.73, 0.88] | **0.91** [0.88, 0.96] (−`v`) | 6.9 s |
  | discriminative, diagonal | 0.9775 | 0.086 | 0.012 | 0.77 [0.69, 0.82] | 0.82 [0.69, 0.94] (−`v`) | 6.5 s |
  | generative, diagonal | **0.9792** | **0.085** | 0.012 | **0.89** [0.87, 0.91] | **0.31** [0.24, 0.37] (`log p(φ)`) | 11.2 s |

  - Every variational head improves calibration and out-of-distribution detection over the
    plain MLP.
  - The best scores are the discriminative epistemic variance (dense covariance, which beats
    the diagonal one) and the generative max probability.
  - The generative `log p(φ)` is inverted. A diagnostic run (seed 0) gives the reason:

    | Data | feature norm | Mahalanobis² to the nearest class mean | to the second nearest |
    |---|---|---|---|
    | MNIST | 11.0 | 40 | 65 |
    | FashionMNIST | 8.1 | 29 | 37 |

    The out-of-distribution features are closer to a mean but less separated from the
    runner-up. Max probability reads that gap; the density reads only the distance.

- **E3 — `tRegression` forms** on the E1 task: mean of 3 seeds, `a₀ = 1`, `b₀ = 0.01`. The
  columns are the test NLL with the exact predictive (quadrature over `τ` for F3), the learned
  noise std, and the degrees of freedom `2α`:

  | Form | KL weight 1 | 10 | 50 | 24 points, KL weight 1 |
  |---|---|---|---|---|
  | Normal head | −1.336, 0.077 | −1.316, 0.077 | −0.850, 0.119 | −0.051, 0.270 |
  | F1 conjugate (vbll) | −1.146, 0.093, df 11 | −1.008, 0.109, df 10 | −0.957, 0.098, df 5 | 0.053, 0.292, df 7 |
  | F2 coupled | −1.123, 0.093, df 13 | **0.307, 0.493** | **0.507, 0.501** | **0.964, 0.926** |
  | F3 mean field, learned `α` | −1.274, 0.077, df 13 | −1.280, 0.076, df 11 | −1.115, 0.077, df 5 | −0.052, 0.272, df 7 |
  | **F3, `α = α*` (chosen)** | −1.300, 0.076, df 130 | −1.285, 0.076, df 15 | −1.098, 0.078, df 4.6 | −0.056, 0.272, df 26 |

  - The Student-t approximation of the F3 predictive changes the test NLL by at most 0.01
    nats.
  - F2 fails as the `σ̃²`-scaled covariance did in E1. F1 biases the noise up through its
    conjugate prior.

- **E4 — feature dimension** of `VariationalDiscriminativeClassificationCategorical` (shared
  dense `S`).
  - Setup: MNIST against FashionMNIST, backbone `784 → 512 → 512` (ELU), then a feature layer
    `512 → D` (ELU); AdamW, batch 512, 10 epochs, lr 1e-3 (plain) and 3e-3 (variational), KL
    weight 1/N, mean of 2 seeds. The two AUROC columns are max probability and −`v`; "MF KL"
    is the mean-field error against 2000 Monte Carlo draws.

  | `D` | head | accuracy | NLL | ECE | AUROC max prob | AUROC −`v` | `v` in / out | MF KL | time |
  |---|---|---|---|---|---|---|---|---|---|
  | 16 | plain | 0.977 | 0.079 | 0.006 | 0.83 | — | — | — | 3.2 s |
  | 16 | variational | 0.980 | 0.073 | 0.009 | 0.92 | **0.45** | 0.008 / 0.008 | 5e-8 | 3.7 s |
  | 64 | plain | 0.978 | 0.073 | 0.006 | 0.84 | — | — | — | 3.9 s |
  | 64 | variational | 0.980 | 0.074 | 0.009 | 0.90 | 0.83 | 0.011 / 0.021 | 1e-7 | 4.7 s |
  | 256 | plain | 0.976 | 0.078 | 0.009 | 0.83 | — | — | — | 4.6 s |
  | 256 | variational | 0.979 | 0.071 | 0.008 | 0.95 | 0.87 | 0.017 / 0.030 | 3e-7 | 6.7 s |
  | 1024 | plain | 0.975 | 0.089 | 0.010 | 0.83 | — | — | — | 5.9 s |
  | 1024 | variational | 0.977 | 0.082 | 0.009 | 0.90 | 0.91 | 0.018 / 0.037 | 3e-7 | 12.0 s |

  - The in-distribution `v` grows much more slowly than `K·D/N` (0.17 at `D = 1024`),
    because the features are strongly correlated.
  - The feature size per dimension, `‖φ‖/√D`, falls from 9.6 at `D = 16` to 1.5 at 1024. The
    `1/√D` prior assumes 1 (Q8). With 60 000 samples the prior hardly matters here.

- **E5 — post-hoc feature density** (Q7). E2 setup, 30 epochs, mean of 2 seeds. After
  training, class means and covariances are fitted by maximum likelihood on the training
  features in float64, as DDU [5]. The table gives the AUROC of `log p(φ)`, MNIST test against
  FashionMNIST:

  | Backbone and head | trained `log p(φ)` | shared diagonal | shared full (LDA) | per-class full (GDA) |
  |---|---|---|---|---|
  | plain MLP | — | 0.911 | 0.936 | **0.970** |
  | discriminative, dense | — | 0.914 | 0.957 | **0.971** |
  | generative, diagonal | 0.278 | 0.929 | 0.922 | **0.978** |

  - The post-hoc per-class fit is the best out-of-distribution score of all experiments. The
    previous best were 0.91 (−`v`) and 0.89 (generative max probability).
  - It works on every backbone, including the plain MLP: the trained generative density
    failed because conditional training misplaces the means (E2), not because the features
    lack the information.
