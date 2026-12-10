# 0016 — Closed-form posterior of the Gaussian last layers

- **Status**: accepted
- **Prototypes**: measured (appendices A, B and N, code in `0016/`); the library in
  "As implemented"
- **Date**: proposed and accepted 2026-12-10
- **Source**: the posterior of Bayesian linear regression (Bishop [1], §3.3) and the optimal
  `q(u)` of the sparse variational GP (Titsias [2]; whitened as Hensman et al. [3]); the
  natural-gradient view, in which one step of size 1 reaches this optimum, from Salimbeni
  et al. [4]. No code is taken from another library
- **Amends**: `SPEC.md` §11 (a method of `VariationalRegressionNormal` and
  `SparseGPRegressionNormal`); design 0012 (the slow training of a head on fixed features
  now has a remedy for regression)

`VariationalRegressionNormal` and `SparseGPRegressionNormal` have a Gaussian likelihood and
a Gaussian posterior over their last layer. For fixed features and a fixed noise level the
bound that `ELBOLoss` maximises is then a quadratic in the posterior mean and a convex
function of its covariance: its maximiser is closed form, the posterior of Bayesian linear
regression (or the optimal `q(u)` of the sparse GP), with the prior scaled by `kl_weight`.
Adam reaches it slowly, because the covariance factor is a poorly scaled parameter, and the
user guide of design 0012 lists that slowness as a limit of `RandomFourierFeatures`.

The user asked on 2026-12-10 which optimizers suit kleros; of the three proposed (IVON,
SAM, natural gradients), I recommended natural gradients for the variational parameters,
starting from this closed form, and the user agreed to try it.

## The closed form

In whitened coordinates (the head's weights of output `j` are `w_j = D_s v_j`, the prior is
`v_j ~ N(0, I)`, the features enter as `u = D_s φ` with the bias column) and with the
sufficient statistics of the observed rows of output `j`,

```
G_j = Σ_n u_n u_nᵀ,   b_j = Σ_n u_n ỹ_nj,   A_j = G_j / (β σ_j²) + I,   β = kl_weight,
```

scaled by `num_train / rows` when the batches are a sample of the training set, the
maximiser of `Σ_n E_q[−log p(ỹ_n | v)] + β KL(q ‖ p)` is

| Head, covariance | Mean | Covariance |
|---|---|---|
| `VariationalRegressionNormal`, per output | `μ_j = A_j⁻¹ b_j / (β σ_j²)` | `S_j = A_j⁻¹` (dense) or `1 / diag A_j` (diagonal) |
| `VariationalRegressionNormal`, shared (`c_j S`) | as above | `S = (Σ_j c_j A_j / E)⁻¹`, `c_j = n / tr(S A_j)`: a fixed point, 50 rounds, then `c` normalised to geometric mean 1 |
| `SparseGPRegressionNormal` (`a = L⁻¹ k(Z, φ)` in place of `u`; the constant without prior) | `μ_j` from the same normal equations, with the constant appended | `S = (I + Σ_j G_j / (β J σ_j²))⁻¹`, shared by the `J` outputs |

The shared rows are the optimum *within* the head's family; they equal the exact posterior
when the noise levels are equal (`test_shared_covariance_is_exact_for_equal_noise`).
`proto.py` checks every row: after the fit, the gradient of the bound with respect to every
posterior parameter is below 1.3e-7 in 14 configurations (dense and diagonal, shared and per
output, `kl_weight` 1 and 0.1, 30 % masked targets, both kernels, one and two outputs with
distinct noise levels). With `noise_steps`, the fit alternates with the closed-form noise
`σ_j² = E_q[Σ_n (ỹ_nj − f_j(φ_n))²] / n_j` (EM), and the gradient of the noise vanishes too
(1.1e-7).

## Proposal

- **D1. One method on both heads,** `head.fit_posterior_(batches, *, num_train=None,
  kl_weight=1.0)`. `batches` yields `(features, y)` or `(features, y, mask)` as the loss
  takes them, `y` in original units; it accumulates the statistics over all batches, then
  writes the posterior (`weight_loc`, `bias_loc`, `scale_tril_raw`, `cov_log_scale`, or
  `inducing_loc`, `constant`, `scale_tril_raw`) and returns the head. `num_train` and
  `kl_weight` are those of `ELBOLoss`; `num_train=None` means the rows of `batches`. The
  noise, the hyper-parameters, the inducing points and the layers below are unchanged.
- **D2. When to call it**: after training, on the training features, as
  `estimate_feature_density_` is called (appendix B: the test NLL improves in 39 of 40
  runs); and in place of training the head when the features are fixed (random Fourier
  features with a set lengthscale, a frozen backbone; appendix A: the optimum in 0.03 s,
  which Adam does not reach in 16 000 steps). Not during training: a refit every epoch is
  worse than Adam alone in all four configurations after 500 steps and better in three
  of four after 2000 (appendix B, B3).
- **D3. The noise is not refitted by default.** EM on the noise helps a lot when the noise
  has not converged (B2: test NLL −0.30 after 500 steps on the 1-D task), but on the
  training features of a converged backbone it shrinks the noise below its true value
  (0.289 against 0.30, coverage 0.867 against 0.876) and wins only 2 of 5 seeds. Whether to
  offer it, as `fit_noise=False`, is Q2.
- **D4. Numerics** (appendix N): statistics in float64, batch by batch (memory `E n²`
  doubles, `n = in_features + 1`); the mean by a Cholesky solve; the covariance factor from
  the Cholesky factor of the precision, reversed (`L = P R⁻ᵀ P` with `R Rᵀ = P A P`), never
  from an inverse, which failed on near-duplicate features. On MPS, which has no float64,
  the statistics and the solve run on the CPU: in float32 the Cholesky failed in 6 of 36
  configurations. The method raises if the posterior is narrower than the head can store
  (a diagonal of the factor below `TRIL_FLOOR = 1e-6` in whitened units); appendix N never
  came closer than 2.3e-5.
- **D5. Scope**: the two Gaussian regression heads only. `VariationalRegressionStudentT`
  and the classification heads are not conjugate; a natural-gradient step for them is a
  later design if this one proves useful. Per-row statistics passed to `forward` are not
  supported: the method standardises with the head's buffers, as the loss checks do (Q3).

## Not adopted

- **A refit inside the training loop** (an NGD step of size 1 every epoch): measured, D2.
- **An optimizer class** (`kleros.optim.NaturalGradient`): the closed form needs the
  features of the whole training set, which an optimizer step does not see; a new
  namespace for one method is not worth it.
- **Refitting the hyper-parameters** (lengthscale, inducing points) in closed form: there
  is none; they stay with Adam.

## What the measurements say

1. **Fixed features: the closed form is better than any Adam run, in a fraction of a second**
   (appendix A). On random Fourier features (256 outputs, 4000 rows) its bound beats the
   best Adam run in 5 of 5 seeds, and Adam after 16 000 steps (58 s) still has a worse test
   NLL in 5 of 5 (median 0.360 against 0.337); the fit takes 0.04 s. On the sparse GP with
   fixed hyper-parameters Adam needs 16 000 steps (13 s) to come within 0.01 nats of its
   test NLL; the fit takes 0.03 s.
2. **After joint training, a refit always helps a little** (appendix B): test NLL lower in
   39 of 40 runs, by 0.003 to 0.06 nats (median 0.02); most after short training, least
   for `VariationalRegressionNormal` on the 8-D task after 2000 steps (0.003, 4 of 5).
   Coverage and the epistemic spread far from the data barely move.
3. **Refitting the noise is a large gain early and a small risk late** (D3).
4. **Refitting every epoch does not help** (D2).
5. **float64 statistics are needed; float32 features are fine** (appendix N): from float32
   features the epistemic scale is within 1e-7 of the all-float64 fit up to 10⁶ rows and
   a precision condition number of 1.7e8; accumulating and solving in float32 is within
   1.5e-4 while it works, and its Cholesky fails at ten times the condition number of 1.7e8 that it still handles.

## Questions

Decided by the user on 2026-12-10 ("Mình đồng ý implement theo những gì bạn đề xuất"), as
proposed.

| # | Question | Decision |
|---|---|---|
| Q1 | Add `fit_posterior_` to `VariationalRegressionNormal` and `SparseGPRegressionNormal` (D1, D2)? | yes |
| Q2 | Offer the noise refit, `fit_noise=False` (D3)? | yes, off by default, documented for fixed features |
| Q3 | Per-row statistics and per-sample weights in `batches`? | not now; raise if `batches` carries more than three items |
| Q4 | User guide: a section on each head's page, and the RFF page recommends the fit in place of training the head on fixed features? | yes |

## As implemented

- `src/kleros/layers/last_layer/_fit.py`: the statistics (one Gram matrix for the rows with
  every output observed, a per-output correction allocated only for partly observed rows),
  the reversed-Cholesky factor, the shared fixed point (until `log c` moves less than
  1e-12, at most 500 rounds), EM (until no noise moves by more than 1e-9 relative, at most
  200 rounds), and the floor check (`2 * TRIL_FLOOR`).
- `VariationalRegressionNormal.fit_posterior_` and `SparseGPRegressionNormal.fit_posterior_`
  in `regression.py`; `_SparseGP._basis` factored out of `_gp`, unchanged in value.
- Arguments: `batches` of pairs or triples (Q3: anything else raises, naming per-row
  statistics and weights); `num_train=None`, `kl_weight=1.0`, `fit_noise=False` (Q2).
- Tests: `tests/layers/last_layer/test_fit_posterior.py` (the bound stationary in 16
  configurations of the linear head and 4 of the GP head, the exact posterior, masks per
  element and per sample, chunks, batch dims and `num_train`, the state dict, float32 and
  MPS heads, nearly collinear features, every error); two rows of the Agent Skill's
  `errors.md`.
- Docs (Q4): sections `last-layer-fit` and `sparse-gp-fit` of the user guide, the limit
  "Fixed features train slowly" of the random features page, the Agent Skill, `SPEC.md`
  §11, `TECHNIQUES.md`, `README.md`.

## References

1. C. M. Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006, §3.3.
2. M. Titsias. Variational learning of inducing variables in sparse Gaussian processes.
   AISTATS 2009.
3. J. Hensman, N. Fusi, N. D. Lawrence. Gaussian processes for big data. UAI 2013.
4. H. Salimbeni, S. Eleftheriadis, J. Hensman. Natural gradients in practice: non-conjugate
   variational inference in Gaussian process models. AISTATS 2018.

## Appendix A — Fixed features (`0016/experiments.py fixed`)

1-D data, `x` in `[−3, −1] ∪ [1, 3]`, `y = sin(2x) + 0.1 ε`, 4000 training and 2000 test
rows, 5 seeds, medians. RFF: `RandomFourierFeatures(in_features=1, out_features=256)` with
`estimate_lengthscale_`, then `VariationalRegressionNormal(in_features=256,
prior_scale=1.0)`. GP: `SparseGPRegressionNormal(in_features=1, num_inducing=30)` after
`init_inducing_`, hyper-parameters frozen. Adam trains the posterior and the noise, batch
256; the closed form fits the posterior and the noise (EM, 30 rounds). "Gap error": median
relative error of the epistemic scale inside the gap `[−0.8, 0.8]`, against the closed form.

| Features | Method | Steps | Time | Bound per row | Test NLL | 90 % coverage | Gap error |
|---|---|---|---|---|---|---|---|
| RFF | closed form | — | 0.04 s | **0.483** | **0.337** | 0.924 | — |
| RFF | Adam 1e-2 | 1000 | 3.4 s | 0.578 | 0.584 | 0.929 | 0.56 |
| RFF | Adam 1e-2 | 4000 | 14 s | 0.510 | 0.473 | 0.924 | 0.34 |
| RFF | Adam 1e-2 | 16 000 | 58 s | 0.488 | 0.360 | 0.928 | 0.39 |
| RFF | Adam 3e-2 | 16 000 | 58 s | 0.507 | 0.368 | 0.938 | 1.68 |
| GP | closed form | — | 0.03 s | **−0.078** | **−0.625** | 0.904 | — |
| GP | Adam 1e-2 | 1000 | 0.8 s | 0.443 | 0.389 | 0.926 | 4.56 |
| GP | Adam 1e-2 | 4000 | 3.3 s | 0.053 | −0.394 | 0.916 | 0.49 |
| GP | Adam 3e-2 | 4000 | 3.3 s | −0.023 | −0.584 | 0.910 | 0.06 |
| GP | Adam 3e-2 | 16 000 | 13 s | −0.072 | −0.616 | 0.900 | 0.03 |

The RFF seeds differ widely (closed-form test NLL from −0.58 to 0.43) because the
lengthscale stays at its estimated start; the comparison holds per seed.

## Appendix B — Joint training, then a refit (`0016/experiments.py joint`)

A 2 × 64 ReLU MLP (spectral, `coeff=0.95`, for the GP) and the head, trained together by
Adam (`lr=3e-3`, batch 256) with `ELBOLoss`, 500 or 2000 steps, 5 seeds. Tasks: the 1-D gap
data of appendix A and Friedman #1 on 8 inputs (noise 0.3, 4000 rows). Then: B1 the
posterior refitted on the training features; B2 the same with the noise (EM, 30 rounds);
B3 a refit every 16 steps during training (an epoch) instead. Test NLL: median and paired
wins against Adam alone.

| Task | Head | Steps | Adam | B1 refit | B2 refit + noise | B3 every epoch |
|---|---|---|---|---|---|---|
| gap | VLL | 500 | −0.572 | −0.591 (5/5) | **−0.856** (5/5) | −0.537 (0/5) |
| gap | VLL | 2000 | −0.850 | −0.864 (5/5) | −0.864 (5/5) | −0.864 (5/5) |
| gap | GP | 500 | −0.483 | −0.514 (5/5) | **−0.857** (5/5) | −0.291 (0/5) |
| gap | GP | 2000 | −0.841 | −0.864 (5/5) | −0.866 (5/5) | −0.859 (5/5) |
| Friedman | VLL | 500 | 0.303 | 0.290 (5/5) | 0.279 (5/5) | 0.311 (2/5) |
| Friedman | VLL | 2000 | 0.277 | 0.275 (4/5) | 0.278 (2/5) | 0.282 (2/5) |
| Friedman | GP | 500 | 0.436 | 0.356 (5/5) | **0.318** (5/5) | 0.451 (2/5) |
| Friedman | GP | 2000 | 0.290 | 0.271 (5/5) | 0.273 (5/5) | 0.271 (4/5) |

Noise (true 0.1 and 0.3) and 90 % coverage of B2: 0.101 / 0.898 and 0.307 / 0.884 after
500 steps, 0.100 / 0.891 and 0.289 / 0.867 after 2000 steps for the VLL (Adam alone:
0.103 / 0.900 and 0.301 / 0.876). The refit of B1 and B2 takes 0.03 to 0.16 s for 4000
rows.

## Appendix N — Numerics (`0016/experiments.py numerics`)

`VariationalRegressionNormal(in_features=64)`, 3 seeds. Features Gaussian, or ReLU of an
offset Gaussian with 8 dead units and 8 near duplicates (relative difference 1e-7); 10⁴,
10⁵ and 10⁶ rows; `kl_weight` 1 and 1e-3; noise refitted (EM, 5 rounds).

| Features | `kl_weight` | Condition number of the precision | float32 features: max relative error of the epistemic scale | float32 statistics and solve |
|---|---|---|---|---|
| Gaussian | 1, 1e-3 | 65 to 75 | 1.9e-8 | 4e-6 |
| dead + duplicate | 1 | 1.7e5 to 1.7e7 | 5e-8 to 4e-7 | 5e-5 to 1.5e-4 |
| dead + duplicate | 1e-3 | 1.7e8 (10⁴ rows), ~1e9 and above | 5e-8 to 1e-7 | 7e-5 at 10⁴ rows; **Cholesky fails** at 10⁵ and 10⁶ |

The smallest diagonal entry of the fitted factor was 2.3e-5 (10⁶ rows, `kl_weight=1e-3`),
above `TRIL_FLOOR = 1e-6`. Before D4's reversed Cholesky, the prototype inverted the
precision and factored the inverse; that failed on the near duplicates at 10⁶ rows.
