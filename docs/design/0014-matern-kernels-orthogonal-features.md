# 0014 — Matérn kernels and orthogonal random features

- **Status**: accepted
- **Prototypes**: measured (appendices A to D, code in `0014/`); the library in
  "As implemented"
- **Date**: proposed and accepted 2026-12-10
- **Source**: the Matérn kernels and their spectral densities from Rasmussen and Williams
  [1], §4.2.1; orthogonal random features from Yu et al. [2]. No code is taken from another
  library
- **Amends**: design 0006 (§1 scope: "Matérn kernels" leaves "Not in scope"; D2 keeps the
  isotropic lengthscale), design 0012 (D4: the frequencies are drawn orthogonal);
  `SPEC.md` §13 (sparse GP heads, `RandomFourierFeatures`)

The sparse GP heads (design 0006) and `RandomFourierFeatures` (design 0012) offer one
kernel, the RBF. Its functions are infinitely differentiable, which is a strong assumption
for a target with kinks or a jump, and its covariance matrix `K_ZZ` is notoriously badly
conditioned. The Matérn kernels with `ν = 3/2` and `5/2` [1] give once and twice
differentiable functions and cost the same: a square root, a polynomial and an exponential.

`RandomFourierFeatures` draws its frequencies independently. Yu et al. [2] draw them as
the rows of random orthogonal matrices, with lengths drawn independently: every frequency
keeps its distribution, so the estimate stays unbiased, and its variance falls. The draw
happens once, at construction; the forward pass and the exported graph are unchanged.

Both were listed as later work in designs 0006 and 0012, never rejected. The user proposed
them on 2026-12-10 and agreed to the review below.

## The kernels

With `r = ‖x − x'‖ / ℓ`:

| `kernel=` | `ρ(r)` | Functions | Spectral density at `ℓ = 1` |
|---|---|---|---|
| `"rbf"` | `exp(−r²/2)` | infinitely differentiable | `N(0, I)` |
| `"matern52"` | `(1 + √5 r + 5r²/3) exp(−√5 r)` | twice differentiable | standard multivariate t, 5 degrees of freedom |
| `"matern32"` | `(1 + √3 r) exp(−√3 r)` | once differentiable | standard multivariate t, 3 degrees of freedom |

A frequency of the Matérn-`ν` density is `g · √(2ν / u)` with `g ~ N(0, I)` and
`u ~ χ²(2ν)`: a direction, uniform on the sphere, times a length. Appendix A checks the
estimate against the closed form: its bias is within the Monte Carlo noise for every kernel,
dim and distance.

## Decisions

- **D1 — One argument, `kernel: {"rbf", "matern32", "matern52"}, default="rbf"`**, on
  `SparseGPRegressionNormal`, `SparseGPClassificationCategorical` and
  `RandomFourierFeatures` (Q1). A string, not `nu=`: there are three supported values,
  and a float invites `nu=0.5`, whose spectral density (a Cauchy) has no mean and whose
  functions are not differentiable. The default stays the RBF: the kernel is not in the
  `state_dict`, so a new default would silently change what an old `state_dict` means.
  The heads put `kernel` in their `repr` when it is not the default, and in the export
  metadata (`_constructor_kwargs`).
- **D2 — Numerics of the Matérn kernels.** `a = √(2ν · max(d², 1e-30))`. At `d² = 0`, which
  is the diagonal of `K_ZZ` and every feature on an inducing point (`init_inducing_` puts
  them on training rows), the slope of `√` is infinite and that of the kernel in `r` is 0;
  autograd multiplies them into NaN, which reaches the lengthscale through `d²/ℓ²`
  (appendix N1; `tests/layers/last_layer/test_sparse_gp_regression.py` fails without the
  floor). Below the floor the clamp passes no gradient, which is exact: every gradient
  through `d²` is 0 where `d² = 0`. The kernel is a function of `r²` to second order
  (`1 − 3r²/2 + …` for `ν = 3/2`), so the rounding of the centred expanded distances
  (design 0006, D4) costs no more than for the RBF: float32 errors equal those of the RBF
  with an offset of 1000 (N2). `K_ZZ` keeps its fixed jitter; it is 10³ to 10⁶ times
  better conditioned than the RBF's in two dims and 10 to 100 times in eight (N3).
- **D3 — Matérn frequencies** are drawn as direction times length, the length a χ with
  `in_features` degrees of freedom times `√(2ν / u)`, `u ~ χ²(2ν)` from
  `torch.distributions.Gamma`. The buffer keeps its meaning: frequencies at lengthscale 1.
- **D4 — Orthogonal frequencies, always** (Q2; amends design 0012, D4). Each block of
  `in_features` frequencies takes its directions from the reduced QR decomposition of a
  standard normal `in_features × m` matrix, the signs of `R`'s diagonal moved into `Q` so
  that the directions are uniform [2]; the last block is cut to size (`m < in_features`);
  lengths are independent. Drawn in float64 from the global generator, then copied into
  the buffer. No argument: the orthogonal draw is never worse beyond the noise (appendices
  A and B) and costs nothing at inference. Models saved before keep their frequencies,
  which are a buffer; only a new draw under a given seed differs.
- **D5 — Starts unchanged.** `init_inducing_` and `estimate_lengthscale_` set `ℓ` to the
  mean pairwise distance for every kernel. Training moves a Matérn lengthscale to about
  twice the RBF's on raw inputs (appendix B: 4.3 against 2.0 on B2), and to the same value
  behind a backbone (6.2 to 6.4 against 6.0 on B6), from the same start. The export
  warning "lengthscale exceeds the largest distance between inducing points" keeps its
  threshold: at `r = 1` the three kernels are 0.61, 0.52 and 0.48.

## Not adopted

- **Matérn-1/2** (the exponential kernel): Cauchy frequencies, so a kernel estimate with
  heavy-tailed error, and functions that are nowhere differentiable. Not requested.
- **`nu=` as a float**, see D1. **A default other than the RBF**, see D1.
- **An argument to switch the orthogonal draw off** (Q2).
- **Structured orthogonal matrices** (`HD₁HD₂HD₃`, also in [2]) for an `O(R log D)`
  forward pass: the layer's matrix product is not its cost, and they change the graph.

## What the measurements say

- **Sparse GP heads.** Behind a spectral backbone, the use the heads are built for,
  `"matern52"` gave a test NLL of −0.47 against −0.28 for the RBF over ten seeds, better
  on seven of them, and an RMSE of 0.107 against 0.156; `"matern32"` −0.36 with the
  smallest spread between seeds (−0.45 to −0.27, against −0.58 to 0.06 for the RBF), and
  twice the RBF's spread in the gap between the clusters (B6). On raw inputs the RBF fits
  smooth targets best (B2: 0.95 against 0.99 and 1.02, on every seed), the Matérn kernels a
  target with kinks (B4: 0.31 against 0.34, on every seed); on IHDP (B5) and the
  one-dimensional toy task (B1) the three agree within the noise. On a Matérn-3/2 draw the
  RBF still wins on raw inputs (B3): with 50 inducing points in eight dims the head cannot
  resolve the roughness that the kernel would describe.
- **Out-of-distribution scores.** On raw two-dimensional inputs, the Matérn kernels raise
  the AUROC of `ood_score` for the hole between three classes from 0.82 to 0.92 (ten seeds),
  and lower that of the entropy outside the data (0.98 to 0.88 and 0.93). Behind a backbone
  `ood_score` agrees within 0.001, and the Matérn kernels raise the AUROC of the entropy
  outside overlapping classes from 0.59 to 0.67 and 0.72 (appendix C).
- **Random Fourier features.** The orthogonal draw lowers the test NLL on the
  eight-dimensional target with kinks (B4) by 0.05 to 0.12, for every kernel and number of
  outputs, on every seed; by 0.01 to 0.02 on the smooth draw (B2); and by at most 0.02,
  within the noise, on the Matérn draw (B3) and on IHDP (B5). In one dim (B1) the two draws
  have the same distribution and the differences are noise. The Matérn kernels need about
  twice as many outputs for the same kernel error (A2), and fitted better only on the
  one-dimensional toy task (B1: 0.11 against 0.39 for the RBF with 512 outputs); behind a
  backbone the three are within 0.03 (B6). The user guide therefore keeps the RBF as the
  choice for the layer.

## Verification

- **Formulas**: `correlation` against the general Matérn formula with scipy's modified
  Bessel function, float64, `rtol=1e-6`; the predictive of each kernel against the
  unwhitened SVGP; the gradient at a feature on an inducing point by `gradcheck`.
- **Frequencies**: the estimate unbiased for every kernel; its variance equal to that of
  independent frequencies in one dim and lower than it in eight (0.7 of its standard
  deviation for the RBF); orthogonal directions within each block, including a cut last
  block; the mean squared length of the Matérn-5/2 frequencies.
- **Contract and export**: a Matérn case of each head in `tests/layers/heads/cases.py`
  (contract, ONNX, `.pt2`), and the ONNX round trip of a trained regression head for each
  kernel.

## Questions

- **Q1 — The argument.** Decided by the user on 2026-12-10: `kernel=` with the three
  strings, default `"rbf"`.
- **Q2 — Orthogonal frequencies by default or behind an argument?** Decided by the user on
  2026-12-10: always, with no argument; the changed draws are noted in `CHANGELOG.md`.
- **Q3 — Order of commits.** Decided by the user on 2026-12-10: the pending work of design
  0013 is committed first.

## As implemented

| Member | Change |
|---|---|
| `SparseGPRegressionNormal(..., kernel="rbf")`, `SparseGPClassificationCategorical(..., kernel="rbf")` | `kernel` attribute; `repr` and export metadata |
| `kleros.layers.last_layer._gp.correlation(d2, kernel)` | the three kernels of D2 |
| `RandomFourierFeatures(..., kernel="rbf", lengthscale=None)` | `kernel` attribute; `repr` |
| `RandomFourierFeatures.reset_parameters()` | D3 and D4 |

Tests in `tests/layers/last_layer/` and `tests/layers/random_features/`; user guides
`docs/user_guide/sparse_gp.rst` and `random_features.rst`.

## References

1. C. E. Rasmussen, C. K. I. Williams. Gaussian Processes for Machine Learning. MIT Press,
   2006, §4.2.1. doi:10.7551/mitpress/3206.001.0001
2. F. X. Yu, A. T. Suresh, K. Choromanski, D. Holtmann-Rice, S. Kumar. Orthogonal random
   features. NeurIPS 2016. arXiv:1610.09072
3. D. J. Sutherland, J. Schneider. On the error of random Fourier features. UAI 2015.
   arXiv:1506.02785

## Appendix A — Kernel estimates (`0014/accuracy.py`)

**A1 — mean squared error, orthogonal over independent frequencies.** 512 outputs, 300
draws per cell, distance in lengthscales. A ratio below 1 favours the orthogonal draw; the
noise of one ratio is about ±0.15. The bias of every cell is within its Monte Carlo noise.

| `in_features` | RBF, 0.5 | RBF, 1 | RBF, 4 | Matérn-3/2, 0.5 | Matérn-3/2, 1 | Matérn-5/2, 0.5 | Matérn-5/2, 1 |
|---|---|---|---|---|---|---|---|
| 1 | 1.19 | 1.21 | 0.89 | 0.96 | 0.98 | 1.01 | 1.06 |
| 2 | 0.87 | 0.76 | 0.98 | 0.72 | 0.60 | 0.72 | 0.59 |
| 4 | 0.50 | 0.45 | 1.10 | 0.67 | 0.67 | 0.66 | 0.67 |
| 8 | 0.21 | 0.22 | 0.79 | 0.81 | 0.63 | 0.57 | 0.51 |
| 16 | 0.16 | 0.16 | 1.00 | 0.61 | 0.51 | 0.46 | 0.45 |
| 64 | 0.05 | 0.10 | 0.92 | 0.81 | 0.72 | 0.52 | 0.54 |
| 256 | 0.01 | 0.07 | 1.06 | 0.45 | 0.55 | 0.47 | 0.39 |

The same ratios hold for 128 and 2048 outputs, except where a block is cut: with 128
outputs and 256 dims the 64 frequencies form one partial block, and the RBF ratio is 0.68.

**A2 — outputs for a given error.** Mean squared error over the distances 0.25 to 2,
eight dims.

| Outputs | RBF, independent | RBF, orthogonal | Matérn-3/2, orthogonal | Matérn-5/2, orthogonal |
|---|---|---|---|---|
| 512 | 6.9e-4 | 3.7e-4 | 7.0e-4 | 5.4e-4 |
| 1024 | 3.6e-4 | 1.7e-4 | 3.3e-4 | 2.8e-4 |
| 2048 | 1.9e-4 | 8.6e-5 | 1.7e-4 | 1.4e-4 |

## Appendix N — Numerics (`0014/numerics.py`)

**N1** — gradients of the loss of a head whose inducing points are 16 of its 64 training
rows, by direct differences: finite for the RBF; NaN for both Matérn kernels without the
floor of D2, finite with it.

**N2** — largest float32 error against float64, 2000 rows in eight dims, 50 inducing
points: `loc` 1.2e-5, 4.3e-6, 6.9e-6 (RBF, 3/2, 5/2) without an offset and 2.4e-5,
2.5e-5, 2.7e-5 with an offset of 1000; `epistemic_scale` 2.7e-8 for all.

**N3** — condition number of `K_ZZ` at the start (`ℓ` = mean distance) and at four times
it; every float32 Cholesky with the float32 jitter succeeded.

| Dims, `M` | RBF | Matérn-3/2 | Matérn-5/2 |
|---|---|---|---|
| 2, 50 | 9.0e14 / 3.0e19 | 9.6e5 / 9.7e7 | 1.7e7 / 2.3e10 |
| 2, 200 | 9.8e18 / 6.8e19 | 1.0e7 / 1.1e9 | 1.3e9 / 2.2e12 |
| 8, 50 | 1.6e4 / 5.1e7 | 6.1e2 / 5.3e4 | 1.7e3 / 8.6e5 |
| 8, 200 | 2.1e6 / 1.6e11 | 5.9e3 / 6.0e5 | 2.8e4 / 2.9e7 |
| 64, 200 | 3.1e3 / 1.0e6 | 6.0e2 / 3.5e4 | 1.0e3 / 1.7e5 |

## Appendix B — Fits (`0014/fit.py`)

Test NLL, mean of three seeds (ten for B6), Adam for 3000 steps, batches of
128; learning rate 1e-2 on raw inputs and 1e-3 behind the backbone. GP: the sparse GP head
with 50 inducing points (20 behind the backbone). RFF: the layer under
`VariationalRegressionNormal(prior_scale=1.0)`, `ℓ` trained from the mean distance,
independent (iid) or orthogonal (orth) frequencies.

| Task | Model | RBF | Matérn-5/2 | Matérn-3/2 |
|---|---|---|---|---|
| B1 toy, raw, 1 dim | GP | −1.51 | −1.51 | −1.48 |
| | RFF 512 iid / orth | 0.36 / 0.39 | 0.32 / 0.32 | 0.16 / 0.11 |
| B2 RBF draw, raw, 8 dims | GP | **0.95** | 0.99 | 1.02 |
| | RFF 512 iid / orth | 0.91 / **0.88** | 0.97 / 0.95 | 0.99 / 0.97 |
| | RFF 128 iid / orth | 1.12 / 1.11 | 1.13 / 1.12 | 1.15 / 1.13 |
| B3 Matérn-3/2 draw, raw, 8 dims | GP | 1.13 | 1.15 | 1.16 |
| | RFF 512 iid / orth | 1.12 / **1.11** | 1.14 / 1.14 | 1.15 / 1.14 |
| | RFF 128 iid / orth | 1.19 / 1.18 | 1.20 / 1.19 | 1.20 / 1.20 |
| B4 kinks and a jump, raw, 8 dims | GP | 0.34 | 0.31 | 0.31 |
| | RFF 512 iid / orth | 0.30 / **0.26** | 0.34 / 0.27 | 0.35 / 0.29 |
| | RFF 128 iid / orth | 0.53 / 0.45 | 0.57 / 0.48 | 0.62 / 0.51 |
| B5 IHDP, raw, 26 dims | GP | 1.59 | 1.59 | 1.60 |
| | RFF 512 iid / orth | 1.59 / 1.59 | 1.60 / 1.61 | 1.63 / 1.62 |
| B6 toy, spectral backbone | GP (10 seeds) | −0.28 | **−0.47** | −0.36 |
| | RFF 128 orth (10 seeds) | **−0.67** | −0.64 | −0.66 |

Per seed (B6, GP, ten seeds): RBF from
−0.58 to 0.06, Matérn-5/2 from −0.59 to −0.15, Matérn-3/2 from −0.45 to −0.27. RMSE on
B6: 0.156, 0.107, 0.128. The B4 target is `|x₁| + max(x₂, x₃) − relu(x₄ + x₅) +
0.5·[x₆ > 0] + 0.3 x₇x₈` plus noise 0.1.

## Appendix C — Out-of-distribution detection (`0014/ood.py`)

`SparseGPClassificationCategorical` with 20 inducing points on the blobs of design 0006,
G2; ten seeds; AUROC of `ood_score`, and of the entropy, against test data.

| Setting | RBF | Matérn-5/2 | Matérn-3/2 |
|---|---|---|---|
| raw, separated, hole: `ood_score` | 0.82 | 0.92 | 0.92 |
| raw, separated, ring: entropy | 0.98 | 0.93 | 0.88 |
| raw, overlapping, ring: entropy | 0.76 | 0.62 | 0.57 |
| backbone, separated, hole: `ood_score` | 0.994 | 0.995 | 0.995 |
| backbone, overlapping, ring: entropy | 0.59 | 0.67 | 0.72 |

`ood_score` separates the ring outside the data perfectly (1.000) in every setting.
Accuracy is the same for the three kernels (0.999 separated, 0.87 overlapping).
