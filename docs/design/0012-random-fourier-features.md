# 0012 — Random Fourier features

- **Status**: accepted
- **Prototypes**: measured (appendices A to D, code in `0012/`); the library in
  "As implemented"
- **Date**: proposed and accepted 2026-12-08
- **Source**: Rahimi and Recht [1]; the cosine and sine form and its variance from
  Sutherland and Schneider [2]. No code is taken from another library
- **Amends**: `SPEC.md` §1 (scope), §2 (terms), §4.0 (namespaces), §8 (ONNX-safe ops),
  §11 (initialisation), §13 (catalog); `AGENTS.md` (repository, commit scopes)

A Gaussian process gives an epistemic uncertainty that grows with the distance from the
training data, and costs `O(n³)` in the number of rows. The sparse GP heads (design 0006)
bring this to `O(M³)` with `M` inducing points, which have to be initialised from data and
trained. Rahimi and Recht [1] take another route: a fixed random map `φ` such that
`φ(x)ᵀφ(x') ≈ k(x, x')`. A linear model on `φ` is then an approximate kernel machine, and a
Bayesian linear model an approximate Gaussian process, at a cost linear in `n`.

kleros already has the Bayesian linear layer: the `Variational*` heads (design 0002). Its
user guide tells users twice that random Fourier features under such a head make its
uncertainty grow in a gap of the data, and gives them no layer for it. This design adds the
layer.

Goal: one layer, `kleros.layers.RandomFourierFeatures`, that pairs with the existing
last-layer heads. No new head.

## The claim that random features overfit

Two different things carry this name, and a prior on the output weights fixes one of them.

- **Least squares at `R ≈ n`.** Without a prior, the minimum-norm fit on `R` features of
  `n` rows has a test error that peaks at `R = n` [3]: RMSE 30.6 at `R = n = 200`, against
  1.0 at `R = 400` (appendix D). A prior `N(0, I)` on the weights removes the peak (1.17).
  A variational head has that prior.
- **Learned frequencies.** A model that trains its frequencies has `R · in_features` more
  weights and is no longer an estimate of a kernel; it fits the data with them [4]. The
  remedy in the literature is a posterior over the frequencies [5]. The simpler remedy is
  not to train them (D4).

The Bayesian model has a limit of its own, which a prior does not fix: **variance
starvation** [6]. A Bayesian linear layer on `R` features has `R` directions of
uncertainty. Rows fill them, and when they are full the posterior is narrow everywhere,
also far from the data, where an exact Gaussian process returns to its prior. With
`n = 4000` rows in eight dims, the epistemic standard deviation four lengthscales from the
data is 0.03 for `R = 128`, 0.11 for `R = 512` and 0.45 for `R = 2048`; the exact process
gives 0.98 (appendix D). The documentation says so, and the layer serves no
out-of-distribution score.

## The map

For `R` = `out_features` (even), frequencies `ω_i ~ N(0, I)`, `i = 1 … R/2`, a centre `c`
and a lengthscale `ℓ`:

```
z_i = ω_iᵀ (x − c) / ℓ
φ(x) = √(2/R) · [cos z_1, …, cos z_{R/2}, sin z_1, …, sin z_{R/2}]

φ(x)ᵀ φ(x') = (2/R) Σ_i cos(z_i − z_i')  ≈  exp(−‖x − x'‖² / 2ℓ²)
```

The estimate is unbiased, exact for `x = x'`, and has variance
`(1 + k(2Δ) − 2 k(Δ)²) / R` for `Δ = x − x'` [2].

## Decisions

- **D1 — Placement and name.** `src/kleros/layers/random_features/fourier.py`, re-exported
  flat as `kleros.layers.RandomFourierFeatures` (§4.0, as for the embeddings); commit scope
  `random-features`. Not under `embeddings/`: those map each scalar column to a vector
  before the backbone, and `PeriodicEmbeddings` already holds learned frequencies of single
  columns; this layer mixes all its inputs and usually sits after the backbone. Not under
  `last_layer/`: it is not a head. Arguments as `nn.Linear`: `in_features`, `out_features`.
- **D2 — A cosine and a sine per frequency**, not one cosine with a random phase. Both are
  in [1]. For the Gaussian kernel the paired form has the lower variance for every pair of
  inputs [2], and every output has norm exactly 1, so the estimate is exact on the
  diagonal. Measured (appendix A): RMS error 0.015 against 0.043 at half a lengthscale,
  0 against 0.044 at distance 0, equal from two lengthscales on.
- **D3 — Outputs of norm 1, and `prior_scale=1.0` on the head.** The alternative scales
  every feature to mean square 1, so that the head's default prior `1/√in_features` is
  right and no argument is needed. It is the same model, and it trains worse: Adam moves
  every weight by about the learning rate, which is a larger relative step for weights of
  size `1/√R`. On fixed features (appendix C) the norm-1 form is better in 8 of 10
  settings, by more than 0.1 nat in 6 (−1.44 against −0.58 with full batches), and
  slightly worse at a learning rate of 1e-3 with 20 000 steps (−1.49 against −1.52). With
  a trained lengthscale it is better with 512 outputs (−0.22 against 0.22) and worse with
  64 (−0.58 against −0.82, appendix B1). Behind a backbone: −0.70 against −0.65 (appendix
  B3). It is the more robust form, not the better one everywhere. The head already warns
  when its prior does not match the features (W1 of design 0002) and suggests the value.
- **D4 — The frequencies are buffers.** Drawn from a standard normal distribution at
  construction (and by `reset_parameters()`), saved in the `state_dict`, never trained. No
  option to train them: that model is the sparse spectrum GP [4], with its overfitting.
  Orthogonal frequencies are out of scope.
- **D5 — The lengthscale is trained.** One scalar parameter, `ℓ = softplus(ρ) + 1e-6`, as
  for the sparse GP heads. A fixed lengthscale was the first proposal; it loses whenever
  its start is wrong, and nothing is lost when it is right (appendix B): on raw inputs in
  eight dims, NLL 0.89 trained against 1.11 fixed, and the trained value reaches 1.8 from
  both 3.9 and 1.5 (the data has 1.5); behind a backbone −0.70 against −0.69. With 100
  rows the trained value stays sensible (2.5). `lengthscale_rho.requires_grad_(False)`
  fixes it.
- **D6 — `estimate_lengthscale_(features, generator=None)`.** Sets the lengthscale to the
  mean pairwise distance of at most 1000 rows, in float64: the rule of `init_inducing_`
  (design 0006, D6), so that both distance-aware options start alike. It also sets
  `input_loc` to the mean of the features (D7). The pattern of `estimate_bins_` and
  `init_inducing_`: the values live in the `state_dict`, and a fresh layer loads them.
- **D7 — Centred phase.** `input_loc` is subtracted before the projection. The kernel
  depends on differences only, so the centre changes no inner product; it keeps the phases
  small. In float32, for inputs centred 250 spreads from 0, the largest error of an output
  is 1.3e-6 centred and 1.5e-5 not, for outputs of size 0.06 (appendix A). The phase, its
  cosine and its sine are computed in at least float32 with autocast off (§8), as for
  `PeriodicEmbeddings`.
- **D8 — No default lengthscale.** `lengthscale=None` means that `forward` raises until
  `estimate_lengthscale_` runs or a `state_dict` is loaded. A default of 1 is wrong for
  most inputs and fails silently: 64 features of order 1 are about 11 apart, so a
  lengthscale of 1 gives a kernel near 0 between every pair of rows, a model that only
  memorises.
- **D9 — No standardisation of each input dim.** The kernel has one lengthscale; raw
  columns in different units must be standardised first, as for any network. The layer
  does not do it, because its usual input is the output of a backbone: dividing each dim
  by its standard deviation would enlarge the nearly constant ones and undo the distances
  that spectral layers keep. A lengthscale per dim (ARD) was rejected for the sparse GP
  heads for the same reason (design 0006, D2).

## Not adopted (measured)

- **A fixed lengthscale** (D5) and **features of order 1** (D3).
- **One cosine with a random phase** (D2).
- **A head of its own** ("Bayesian random Fourier features"). The `Variational*` heads
  already are the Bayesian linear layer; a second implementation would duplicate their
  bound, their KL divergence and their exports.
- **A posterior over the frequencies** [5]: it addresses the overfitting of learned
  frequencies, which fixed frequencies do not have.

## What the measurements say about its use

- **Behind a trained backbone it is the best of the three last layers measured** (B3, the
  toy task of DUE behind spectral layers, 3000 steps): NLL −0.70 with 128 outputs, against
  −0.44 for `SparseGPRegressionNormal` with 20 inducing points and −0.04 for the
  variational head on the plain features. Its epistemic spread in the gap is 8 times its
  value on the data (3 times for the plain head, 6.5 for the sparse GP).
- **On raw inputs in eight dims it matches a sparse GP of 50 inducing points** (B2: 0.89
  against 0.92) and loses to one of 200 (0.75).
- **On raw inputs in one dim with two clusters it loses badly** (B1: −0.6 with 64 outputs
  and −0.2 with 512, against −1.50 for the sparse GP). Two causes, both measured. The mean
  pairwise distance is the distance between the clusters, four times too long, and
  training shortens it slowly. And the variational head, trained by Adam, converges
  slowly on fixed features whose Gram matrix is nearly singular: the exact posterior on
  the same features reaches −1.58 (appendix D, L2). More outputs make it slower, not
  better (512 outputs: −0.22; 64: −0.58 to −0.82).
- **Far from the data its spread does not return to the prior** once the rows have filled
  its directions (appendix D), where the sparse GP heads do.

So the documentation recommends it behind a backbone, with a few hundred outputs, and
points to the sparse GP heads for raw low-dimensional inputs and for out-of-distribution
scores.

## Verification

- **Explicit references** (float64, `rtol=1e-6`): the map; the norm of every output; the
  gradient of the lengthscale against finite differences; `estimate_lengthscale_` against
  `torch.pdist`.
- **Statistics**: over 400 draws of the frequencies the kernel estimate is unbiased within
  4 standard errors and its standard deviation matches the formula of [2] within 15 %; the
  Gram matrix of 8192 outputs is within `6/√R` of the kernel; the exact posterior mean of
  Bayesian linear regression on 32 768 outputs is within 0.05 of the Gaussian process.
- **Numerics**: float32 error far from 0, centred against not; float32 under bfloat16
  autocast; output dtypes.
- **Contract**: only `lengthscale_rho` is a parameter; a `state_dict` loads into a fresh
  layer; `forward` and the exporters refuse a layer without a lengthscale;
  `torch.compile(fullgraph=True)`; every error.
- **With a head**: `prior_scale=1.0` gives no warning and a prior spread of 1; the default
  warns and suggests 1.
- **Export**: ONNX and `.pt2` round trips behind `VariationalRegressionNormal`, batch 14
  against an example of 4, raw inputs ±40, summaries `mean` and `epistemic_stddev`. Ops:
  `Sub`, `MatMul`, `Cos`, `Sin`, `Concat`, `Mul`; no random op.

## Out of scope (later designs)

Other kernels (Laplacian, Matérn, arc-cosine), orthogonal or quasi-random frequencies, a
closed-form posterior of the last layer for fixed features (which would remove the slow
convergence measured in appendix C), a Laplace approximation of the last layer as in
SNGP [7].

## Questions

- **Q1 — Add the layer?** Decided by the user on 2026-12-08: yes, as a feature layer for
  the existing heads, not as a new head.
- **Q2 — Does the input need scaling, and should the layer do it?** Asked by the user.
  Yes for the lengthscale and the centre (D6, D7), which are specific to the layer; no
  for a standardisation of each dim (D9).

## As implemented

`kleros.layers.RandomFourierFeatures(in_features=, out_features=, lengthscale=None)`.

| Member | Kind | Content |
|---|---|---|
| `frequencies` | buffer `[out_features // 2, in_features]` | standard normal, fixed |
| `input_loc` | buffer `[in_features]` | 0, or the mean of the features |
| `lengthscale_rho` | parameter `[]` | `ℓ = softplus(ρ) + 1e-6` |
| `lengthscale_initialised` | buffer, bool | whether `ℓ` was passed, estimated or loaded |
| `lengthscale` | property | `ℓ` |
| `estimate_lengthscale_(features, generator=None)` | method | D6 |
| `reset_parameters()` | method | new frequencies; `ℓ` and `input_loc` kept |

Tests in `tests/layers/random_features/`. User guide `docs/user_guide/random_features.rst`,
gallery `examples/plot_random_fourier_features.py`.

## References

1. A. Rahimi, B. Recht. Random features for large-scale kernel machines. NeurIPS 2007.
2. D. J. Sutherland, J. Schneider. On the error of random Fourier features. UAI 2015.
   arXiv:1506.02785
3. M. Belkin, D. Hsu, S. Ma, S. Mandal. Reconciling modern machine-learning practice and
   the classical bias–variance trade-off. PNAS 116(32), 2019.
   doi:10.1073/pnas.1903070116
4. M. Lázaro-Gredilla, J. Quiñonero-Candela, C. E. Rasmussen, A. R. Figueiras-Vidal.
   Sparse spectrum Gaussian process regression. JMLR 11, 2010.
5. Y. Gal, R. Turner. Improving the Gaussian process sparse spectrum approximation by
   representing uncertainty in frequency inputs. ICML 2015. arXiv:1503.02424
6. Z. Wang, C. Gehring, P. Kohli, S. Jegelka. Batched large-scale Bayesian optimization in
   high-dimensional spaces. AISTATS 2018. arXiv:1706.01445
7. J. Z. Liu et al. Simple and principled uncertainty estimation with deterministic deep
   learning via distance awareness. NeurIPS 2020. arXiv:2006.10108

## Appendix A — Accuracy (`0012/accuracy.py`)

**A1 — error of the kernel estimate.** RMS error of `φ(x)ᵀφ(x')` over 200 draws of the
frequencies, 256 outputs, eight input dims, by the distance in lengthscales.

| Distance | 0 | 0.5 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| cosine and sine (chosen) | 0 | 0.015 | 0.042 | 0.065 | 0.063 |
| cosine with a random phase | 0.044 | 0.043 | 0.049 | 0.063 | 0.063 |

The errors scale as `1/√R` (64 and 1024 outputs: twice and half these values).

**A2 — float32 error of an output.** Largest absolute error against float64, 64 input
dims of spread 1 centred at `offset`, 512 outputs, each of size `√(2/512)` = 0.06.

| Offset | 0 | 10 | 250 | 10 000 |
|---|---|---|---|---|
| not centred | 6.8e-8 | 8.3e-7 | 1.5e-5 | 8.2e-4 |
| centred (chosen) | 7.5e-8 | 9.9e-8 | 1.3e-6 | 7.9e-5 |

## Appendix B — Fits (`0012/fit.py`)

A `VariationalRegressionNormal` head on the features, against
`SparseGPRegressionNormal` on the same inputs. Adam, 3000 steps, batches of 128, three
seeds, mean. "norm 1" is the chosen scaling with `prior_scale=1`; "order 1" the
alternative of D3. `h` is the mean pairwise distance. Standard deviations are the median
epistemic one, in the units of the target.

**B1 — raw inputs, one dim, two clusters** (the toy task of DUE: 1000 rows, noise 0.05,
`sd(y) = 2.67`, `h = 5.5`). Learning rate 1e-2.

| Model | Test NLL | RMSE | Learned noise | Std on data / gap / beyond | Final `ℓ` | Seconds |
|---|---|---|---|---|---|---|
| order 1, 512, `ℓ` fixed at `h/4` | 0.94 | 0.37 | 0.54 | 0.10 / 1.91 / 2.84 | 1.38 | 29 |
| order 1, 512, `ℓ` fixed at `h/2` | 0.69 | 0.46 | 0.56 | 0.09 / 0.46 / 2.50 | 2.76 | 29 |
| order 1, 512, `ℓ` fixed at `h` | 1.91 | 1.60 | 1.47 | 0.13 / 0.27 / 1.56 | 5.52 | 30 |
| order 1, 512, `ℓ` fixed at `2h` | 2.10 | 1.97 | 1.84 | 0.17 / 0.21 / 0.78 | 11.0 | 30 |
| order 1, 512, `ℓ` trained from `h/4` | 0.22 | 0.11 | 0.45 | 0.15 / 2.35 / 2.82 | 1.10 | 30 |
| order 1, 512, `ℓ` trained from `h` | 0.94 | 0.59 | 0.51 | 0.16 / 0.88 / 2.82 | 2.10 | 29 |
| order 1, 512, `ℓ` trained from `4h` | 2.17 | 2.12 | 1.97 | 0.16 / 0.18 / 0.62 | 15.6 | 29 |
| order 1, 64, `ℓ` trained from `h/4` | −0.82 | 0.11 | 0.12 | 0.02 / 0.80 / 2.21 | 1.32 | 2 |
| norm 1, 512, `ℓ` fixed at `h/4` | −0.01 | 0.13 | 0.25 | 0.23 / 1.73 / 2.79 | 1.38 | 28 |
| norm 1, 512, `ℓ` fixed at `h` | 1.74 | 1.39 | 1.34 | 0.24 / 0.30 / 1.53 | 5.52 | 28 |
| norm 1, 512, `ℓ` trained from `h/4` | −0.22 | 0.07 | 0.24 | 0.20 / 2.07 / 2.77 | 1.18 | 29 |
| norm 1, 512, `ℓ` trained from `h` | 0.46 | 0.34 | 0.36 | 0.24 / 0.43 / 2.64 | 2.50 | 29 |
| norm 1, 64, `ℓ` trained from `h/4` | −0.58 | 0.15 | 0.14 | 0.03 / 0.86 / 2.22 | 1.33 | 2 |
| sparse GP, 50 inducing points | **−1.50** | 0.05 | 0.05 | 0.01 / 1.51 / 2.19 | 1.30 | 3 |
| sparse GP, 200 inducing points | −1.48 | 0.06 | 0.05 | 0.01 / 1.69 / 2.26 | 1.25 | 11 |

No random-feature model has converged: the learned noise is 0.12 to 0.5 where the data
has 0.05 (appendix C, and L2 of appendix D for what the features allow).

**B2 — raw inputs, eight dims** (standard normal inputs, the target a draw of a Gaussian
process of lengthscale 1.5, noise 0.1, `sd(y) = 0.97`, `h = 3.9`). 2000 rows, then 100.
"Beyond" is a distance of 6 from the centre.

| Rows | Model | Test NLL | RMSE | Std on data / beyond | Final `ℓ` | Seconds |
|---|---|---|---|---|---|---|
| 2000 | norm 1, 512, `ℓ` fixed at `h` | 1.11 | 0.74 | 0.15 / 0.52 | 3.88 | 28 |
| 2000 | norm 1, 512, `ℓ` trained from `h` | 0.89 | 0.61 | 0.24 / 0.63 | 1.81 | 29 |
| 2000 | norm 1, 512, `ℓ` trained from 1.5 | 0.89 | 0.61 | 0.25 / 0.63 | 1.77 | 29 |
| 2000 | norm 1, 128, `ℓ` trained from `h` | 1.09 | 0.72 | 0.16 / 0.42 | 2.11 | 3 |
| 2000 | sparse GP, 50 inducing points | 0.92 | 0.61 | 0.29 / 0.48 | 1.97 | 3 |
| 2000 | sparse GP, 200 inducing points | **0.75** | 0.52 | 0.27 / 0.64 | 1.94 | 11 |
| 100 | norm 1, 128, `ℓ` trained from `h` | 1.24 | 0.84 | 0.44 / 0.82 | 2.46 | 3 |
| 100 | sparse GP, 50 inducing points | 1.26 | 0.84 | 0.39 / 0.54 | 1.87 | 3 |

**B3 — behind a backbone** (the task of B1 behind `SpectralLinear(1, 128)` and four
residual blocks, trained jointly, learning rate 1e-3; `h = 6.1` on the initial features).

| Last layer | Test NLL | RMSE | Std on data / gap / beyond | Final `ℓ` | Seconds |
|---|---|---|---|---|---|
| variational head on the plain features | −0.04 | 0.21 | 0.03 / 0.11 / 0.44 | – | 4 |
| norm 1, 128, `ℓ` fixed at `h` | −0.69 | 0.07 | 0.04 / 0.34 / 1.79 | 6.10 | 4 |
| norm 1, 128, `ℓ` trained (chosen) | **−0.70** | 0.06 | 0.04 / 0.32 / 1.84 | 5.85 | 4 |
| norm 1, 512, `ℓ` trained | −0.70 | 0.06 | 0.05 / 0.37 / 2.12 | 5.82 | 31 |
| order 1, 128, `ℓ` trained | −0.65 | 0.07 | 0.04 / 0.32 / 1.89 | 6.02 | 4 |
| sparse GP, 20 inducing points | −0.44 | 0.12 | 0.08 / 0.49 / 2.95 | 5.63 | 4 |

The backbone adapts its features to the lengthscale, so its start matters little here.
Beyond the data the sparse GP reaches its prior (2.95); the random features stop at 1.8
to 2.1.

## Appendix C — Convergence on fixed features (`0012/convergence.py`)

Task B1, raw inputs, one seed, `ℓ` fixed at 1.3. Test NLL (the exact posterior on these
features reaches −1.58).

| Outputs | Learning rate | Steps | Batch | Covariance | Order 1 | Norm 1 |
|---|---|---|---|---|---|---|
| 64 | 1e-2 | 3000 | 128 | dense | −1.08 | **−1.26** |
| 64 | 1e-2 | 20 000 | 128 | dense | −1.20 | **−1.39** |
| 64 | 1e-3 | 20 000 | 128 | dense | **−1.43** | −1.40 |
| 64 | 1e-2 | 3000 | all | dense | −1.43 | **−1.46** |
| 64 | 1e-2 | 3000 | 128 | diagonal | −1.16 | **−1.36** |
| 128 | 1e-2 | 3000 | 128 | dense | −1.19 | **−1.23** |
| 128 | 1e-2 | 20 000 | 128 | dense | −1.11 | **−1.35** |
| 128 | 1e-3 | 20 000 | 128 | dense | **−1.52** | −1.49 |
| 128 | 1e-2 | 3000 | all | dense | −0.58 | **−1.44** |
| 128 | 1e-2 | 3000 | 128 | diagonal | −1.15 | **−1.43** |

On fixed features a learning rate of 1e-3 and more steps, or full batches, come closest
to the exact posterior. Behind a trained backbone (B3) the usual 3000 steps are enough.

## Appendix D — Limits (`0012/limits.py`)

**L1 — what the prior fixes, and what it does not.** Fixed features of lengthscale 1.5,
eight input dims, the target a draw of the same Gaussian process, noise 0.1 and known.
The exact posterior of a Bayesian linear layer with weights `N(0, I)`, against least
squares of minimum norm. The spread is the epistemic standard deviation four lengthscales
from the centre of the data; the prior's is 1.

| Rows | Outputs | RMSE, least squares | RMSE, posterior | Test NLL, posterior | Spread beyond the data |
|---|---|---|---|---|---|
| 200 | 50 | 0.96 | 0.96 | 32.4 | 0.08 |
| 200 | 100 | 1.10 | 1.07 | 25.5 | 0.15 |
| 200 | 200 | **30.6** | 1.17 | 9.1 | 0.42 |
| 200 | 400 | 1.01 | 0.92 | 2.2 | 0.72 |
| 200 | 1600 | 0.71 | 0.70 | 1.03 | 0.94 |
| 200 | exact process | – | 0.66 | 0.93 | 1.00 |
| 4000 | 128 | 0.75 | 0.75 | 25.6 | 0.03 |
| 4000 | 512 | 0.57 | 0.57 | 11.8 | 0.11 |
| 4000 | 2048 | 0.66 | 0.47 | 3.1 | 0.45 |
| 4000 | exact process | – | 0.30 | −0.04 | 0.98 |

The NLL of this table is a worst case: the noise is fixed at its true value, so nothing
absorbs the error of too few features. A head learns its noise and inflates it instead
(appendix B2: 0.56 learned where the data has 0.1). The spread beyond the data is not
helped by that.

**L2 — the features are not what limits B1.** Test NLL of the exact posterior on the
features of B1, seed 0, the noise chosen on a grid.

| Outputs | `ℓ` = 0.7 | 1.1 | 2.0 | 5.5 (= `h`) |
|---|---|---|---|---|
| 64 | −1.58 | −1.57 | −0.88 | 1.55 |
| 128 | −1.58 | −1.58 | −1.14 | 1.57 |
| 512 | −1.58 | −1.58 | −1.06 | 1.64 |

With a lengthscale near 1, 64 outputs are enough to beat the sparse GP (−1.50). The
trained heads of B1 are far from this, which is a limit of training a Bayesian linear
layer by gradient descent on fixed, nearly collinear features, and of a lengthscale that
starts four times too long.
