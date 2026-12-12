# 0020 — EM-family fits of the remaining last-layer heads

- **Status**: accepted
- **Prototypes**: measured (appendices A, B and E, code in `0020/`)
- **Date**: proposed and accepted 2026-12-12
- **Source**: variational EM and coordinate ascent (Bishop [7], §10.1); generalized EM
  (Dempster et al. [1]; Neal and Hinton [2]); majorize-minimize with Böhning's bound on
  the Hessian of the multinomial cross-entropy (Böhning [3]; Krishnapuram et al. [4];
  Hunter and Lange [5]); SQUAREM extrapolation (Varadhan and Roland [6]); the evidence
  approximation for the prior scale (MacKay [8]; Bishop [7], §3.5). No code is taken
  from another library
- **Amends**: `SPEC.md` §11.7 (three more heads get `fit_posterior_`); `CATALOG.md`,
  "Last-layer heads"; design 0016, D5 (which deferred these heads)

Design 0016 gave the two Gaussian last-layer heads a closed-form `fit_posterior_`. On
2026-12-12 the user asked whether generalized EM and variational (amortized) EM belong
in kleros as an alternative to Adam, not a replacement. EM on the network weights and
amortized EM are not adopted ("Not adopted"). What remains is the part of the EM family
that fits a posterior the head already has, for fixed features. Three of the four
remaining last-layer heads admit such a fit; the fourth does not (D5). The user agreed
to this scope on the same day ("Mình đồng ý").

## The fits

All three work in the whitened coordinates of design 0016, with float64 statistics on
the CPU. Each sets the posterior to the minimiser of the bound that
`ELBOLoss(head, model, num_train, kl_weight)` minimises, everything else held fixed.
`β = kl_weight` and `k = num_train / rows`. `proto.py` checks every case: after the fit,
the gradient of that loss with respect to every fitted parameter is below 1e-5 (dense
and diagonal factors, shared and separate covariances, `kl_weight` 1 and 0.1, two
outputs with 30 % of the labels masked, two kernels).

**`VariationalRegressionStudentT`: variational EM, exact.** The noise precision `τ_j`
of the head has the posterior `Gamma(α, α σ_j²)`, where `α = a0 + num_train / (2β)` is
fixed by the constructor. For a fixed noise, the bound in the weights is that of
`VariationalRegressionNormal` plus a constant, so the fit of design 0016 applies
unchanged. With the noise, the two blocks alternate (coordinate ascent):

```
q(w) from 0016 given σ²,   σ_j² = (R_j + 2β b0) / (n_j + 2β a0),
R_j = E_q Σ_n (ỹ_nj − w_jᵀ u_n)² (scaled by k),   n_j = observed rows (scaled by k).
```

The rate `α σ_j²` that the head can store is the exact coordinate-ascent rate
`b0 + R_j / (2β)`, because `α` is the shape that coordinate ascent gives. The head's
family therefore loses nothing. The fit converged in 5 to 8 noise rounds in every
measurement.

**`VariationalDiscriminativeClassificationCategorical`: generalized EM.** The head
minimises the Jensen bound `CE(m, y) + v / 2`. All `E·K` weight rows share one
covariance `C`, and the variance is `v = uᵀ C u`. The bound separates into two parts:

- **The covariance**, closed form: `C⁻¹ = I + G / (β E K)`, with `G = Σ_n o_n u_n u_nᵀ`
  over the observed elements and scaled by `k`. `u = s ⊙ (φ, 1)` are the whitened
  features that enter the head (the last layer of the backbone, not the raw inputs), so
  `G` is `n × n` with `n = in_features + 1`, whatever the number of rows. With a diagonal factor, `C` is the
  inverse of the diagonal of that precision. The covariance depends on neither the
  labels nor the means.
- **The means** minimise a convex, L2-penalised multinomial logistic loss. This has no
  closed form, so the fit runs majorize-minimize steps. Böhning's bound on the Hessian
  of the cross-entropy, `∇² CE ⪯ ½ (I − 11ᵀ/K) ⊗ u uᵀ`, makes each step the exact
  minimiser of a quadratic surrogate, so the bound never rises. The surrogate's matrix,
  `½ G + β I`, is fixed, so its Cholesky factor is computed once. A step is one pass
  over the features plus two triangular solves. The direction `1/√K` (the same constant
  added to every logit) leaves the cross-entropy unchanged; in a Helmert basis the
  penalty alone sets it.

  Plain steps need 200 to 800 iterations. SQUAREM extrapolation [6] needs 15 to 40 and
  keeps the steps monotone, because an extrapolation is kept only when it lowers the
  bound. The bound is convex in the means, so the steps reach the head's own optimum
  whatever the start; the fit warm-starts from the current means.

**`SparseGPClassificationCategorical` (`expected_nll="jensen"`): the same.** The basis is
`a = L⁻¹ k(Z, φ)`. The head has one whitened `q(u)` covariance `S` for its `K` latent
functions, and the fit sets `S⁻¹ = I + G_a / (β K)`. The `constant` has no prior, so it
gets no penalty; the variance term `σ0² − ‖a‖²` does not depend on `q(u)`. The
inducing points, lengthscale and output scale are not changed. `"delta"` is a
second-order approximation and not a bound. Its variance term depends on the means
through `p(1 − p)`, so the two blocks no longer separate and the steps are not
guaranteed to be monotone. The fit raises for it (Q3).

## Proposal

- **D1. `fit_posterior_` on three more heads.**
  - `VariationalRegressionStudentT.fit_posterior_(batches, *, fit_noise=False)`. It
    uses the head's own `num_train` and `kl_weight`, which are constructor arguments of
    this head; `ELBOLoss` already checks that they match.
  - `VariationalDiscriminativeClassificationCategorical.fit_posterior_(batches, *,
    num_train=None, kl_weight=1.0, max_iter=1000, tol=1e-9)`.
  - The same signature on `SparseGPClassificationCategorical`.

  `batches` is as in design 0016. Each method writes the posterior, leaves everything
  else as it is, and returns the head.
- **D2. When to call it.** The same two cases as design 0016:
  - **After training**, on the training features. The test NLL falls in 36 of 40 runs
    for the classification heads (appendix B), by up to 0.05 nats, and most after short
    training.
  - **In place of training the head on fixed features.** The fit reaches a lower bound
    than Adam after 16 000 steps in 30 of 30 pairs, in 0.01 to 0.1 s against 20 to 72 s
    (appendix A).

  For classification the gain on fixed features is time and reproducibility, not
  quality. Unlike the Gaussian heads of design 0016, Adam comes within 0.005 nats of the
  optimum after 4000 steps, and the test NLL of the two differs by at most 0.025 nats.
- **D3. One pass over `batches`, as every other fit.** The call is the same for the five
  heads with `fit_posterior_` and for `estimate_feature_density_`: one pass over pairs
  `(features, y)` or triples `(features, y, mask)`, a generator included. The MM steps
  need the features at every step, so the classification fits keep the last-layer
  features of that pass inside the call, on the CPU at their own precision (float32 for
  float32 features; `N × in_features` floats, freed on return: 2.5 MB for 10 000 rows of
  64 features), and compute each step in float64 chunk by chunk. If `max_iter` is reached before the relative change
  of the bound falls below `tol`, the fit warns and keeps the last iterate, which is
  never worse than the start. SQUAREM is always on; it is not an option. A re-iterable
  `batches`, passed over once per step, was proposed first and rejected: the same
  argument would then accept a generator for one head and not for another.
- **D4. The noise of the Student-t is not refitted by default, as in design 0016, D3.**
  The measurements repeat that design's pattern (appendix B):
  - When the noise has not converged, refitting it is a large gain: test NLL −0.25
    after 500 steps on the 1-D task.
  - On the training features of a backbone that fits them closely, refitting it
    shrinks the noise and loses 10 of 10 runs on the 8-D task.

  On fixed features, `fit_noise=True` is needed. With the noise left at its initial
  value, the fit is worse than every Adam run (appendix A).
- **D5. Scope.** `VariationalGenerativeClassificationCategorical` gets no fit.
  - Its training bound is conditional, `−log p(y | φ)`. The `logsumexp` of quadratics
    in the class means admits neither a closed form nor a fixed-curvature bound.
  - The joint bound of `log p(φ, y)` does have a variational EM in closed form: `q(μ_k)`
    and the diagonal `Σ` alternate. Measured as a refit, it loses 20 of 20 runs, by 1 to
    6 nats of test NLL (appendix B). A diagonal `Σ` fitted to the features' likelihood
    treats 64 correlated features as independent, so the classifier is overconfident, as
    naive Bayes is. The head's conditional training avoids exactly this.

## Not adopted

- **Generalized EM on the network weights, or on a mixture head.** For a latent-variable
  model, the gradient of the log likelihood equals the gradient of the EM function `Q`
  at the current point (Fisher's identity). One gradient step on `Q` is therefore one
  gradient step on the NLL: what kleros already trains with Adam. A full M-step on
  network weights has no closed form.
- **Amortized variational EM** (an encoder that outputs `q(z | x)`, as in a VAE;
  refinements such as semi-amortized inference [9] or aggressive encoder updates
  [10]). These are training-loop schedules over a model the user writes. kleros owns no
  training loop, and `ELBOLoss` already gives the bound such a loop needs.
- **A joint-bound fit of the generative head**: measured, D5.
- **An optimizer class or namespace**: as in design 0016, the fit needs every feature,
  which an optimizer step does not see.
- **Refitting the prior scale with the posterior** (empirical Bayes): measured, it is the
  largest gain of this design (appendix E), but `prior_scale` is a constructor argument
  stored as a Python float, not in the state dict. Q4.

## What the measurements say

1. **Fixed features: the optimum of the bound in a tenth of a second** (appendix A). The
   accelerated fit takes 14 to 15 steps and 0.01 to 0.1 s. Adam after 16 000 steps
   (20 to 72 s) is above it in 30 of 30 pairs, but by only 0.0002 to 0.04 nats per row;
   the test NLL is lower in 21 of 30 pairs. For the Student-t, the gain needs
   `fit_noise=True` (D4).
2. **After joint training, a refit helps the classification heads** (appendix B). Test NLL
   is lower in 36 of 40 runs, by up to 0.05 nats (median 0.006). The gains are largest
   for the sparse GP after 500 steps, and the accuracy does not fall. The fit takes 0.04
   to 0.6 s on 10 000 rows.
3. **After joint training, a refit of the Student-t helps when the backbone has not
   overfitted**: 20 of 20 runs on the 1-D task, and 5 of 5 after 500 steps on the 8-D
   task without the noise. After
   2000 steps on 300 rows, the 8-D backbone has memorised its training set: coverage 0.35
   at the 90 % level, test NLL 5. There the refit loses 4 of 5 runs, and refitting the
   noise makes it worse. Nothing on the training features can repair that regime.
4. **The joint EM of the generative head is harmful** (D5).
5. **Empirical Bayes for `prior_scale` beats the default and `1.0` in 20 of 20 runs**
   (appendix E), on random Fourier features with 200 and 4000 rows: test NLL −0.86
   against +0.34 (regression) and 0.09 against 0.43 (spirals). It moves the prior scale
   to 8 to 700. The usual risk of empirical Bayes, overfitting with few rows, did not
   appear at 200 rows. The regime measured is narrow: 2-D inputs, a lengthscale from
   the median heuristic, smooth targets. Part of the gain may make up for a lengthscale
   that is too long. The EM update of the prior needs 300 to 800 rounds of the fit;
   MacKay's fixed-point update [8] reaches the same value in 10 to 260.

## Questions

Decided by the user on 2026-12-12 ("Mình đồng ý"), as proposed except Q3, where the
first proposal changed how `batches` is passed (D3).

| # | Question | Decision |
|---|---|---|
| Q1 | Add `fit_posterior_` to `VariationalRegressionStudentT`, `VariationalDiscriminativeClassificationCategorical` and `SparseGPClassificationCategorical`, and none to the generative head (D1, D5)? | yes |
| Q2 | Student-t: no `num_train` or `kl_weight` arguments, `fit_noise=False` (D1, D4)? | yes |
| Q3 | Classification: `max_iter=1000`, `tol=1e-9`, SQUAREM always on, a warning when not converged, and an error for `expected_nll="delta"` (D3)? | yes, with one pass over `batches` and the features kept inside the call (D3), not a re-iterable `batches` |
| Q4 | Empirical Bayes for `prior_scale` (appendix E)? | not in this design. It needs `prior_scale` in the state dict (a buffer, so a state-dict change for 5 heads), and it was measured in one regime. A later design, if wanted, measures it on trained backbones and in more dimensions |

## As implemented

Implemented on 2026-12-12 as planned:

- `_fit.py` holds the noise update with the Gamma prior (`em(..., noise_prior)`, which
  `fit_regression` passes for the Student-t head), the batch parsing shared by all fits
  (`batch_rows`), and the classification fits: `class_rows` reads `batches` once,
  `_Multinomial` holds the problem (Helmert basis, the Cholesky factors of
  `G_e / 2 + β diag(prior)`, value and gradient in float64 chunks of 16 384 rows) and its
  SQUAREM-accelerated MM steps.
- The methods are on the three heads (D1); the generative head has none (D5).
- `tol=1e-9` stops within about 1e-5 of the optimal probabilities (a bound gradient of
  1e-4 on 400 rows); the tests use `tol=1e-14` to check the gradient of the bound.
- Tests: `tests/layers/last_layer/test_fit_posterior.py` (Student-t: stationarity of the
  weights and the noise, equality with the Normal head for a fixed noise, the prior's
  weight with few rows) and `test_fit_posterior_classification.py` (stationarity for
  dense and diagonal covariances, with and without bias, two `kl_weight`, two outputs
  with masks, two kernels; the same optimum from two starts; a bound that never rises;
  generators, chunks, batch dims and `num_train`; the state dict; float32; the
  warning; the errors).
- Documentation: SPEC §11.7, `CATALOG.md` ("Posterior fit"), the docstrings, the user
  guides of the last-layer heads, the sparse GP heads and random features, the skill
  (`training.md`, `errors.md`), `README.md` and three rows of `TECHNIQUES.md`.

## References

1. Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). Maximum likelihood from
   incomplete data via the EM algorithm. *JRSS B* 39(1), 1–38.
   doi:10.1111/j.2517-6161.1977.tb01600.x
2. Neal, R. M. and Hinton, G. E. (1998). A view of the EM algorithm that justifies
   incremental, sparse, and other variants. In *Learning in Graphical Models*, 355–368.
   doi:10.1007/978-94-011-5014-9_12
3. Böhning, D. (1992). Multinomial logistic regression algorithm. *Annals of the
   Institute of Statistical Mathematics* 44(1), 197–200. doi:10.1007/BF00048682
4. Krishnapuram, B., Carin, L., Figueiredo, M. A. T. and Hartemink, A. J. (2005).
   Sparse multinomial logistic regression: fast algorithms and generalization bounds.
   *IEEE TPAMI* 27(6), 957–968. doi:10.1109/TPAMI.2005.127
5. Hunter, D. R. and Lange, K. (2004). A tutorial on MM algorithms. *The American
   Statistician* 58(1), 30–37. doi:10.1198/0003130042836
6. Varadhan, R. and Roland, C. (2008). Simple and globally convergent methods for
   accelerating the convergence of any EM algorithm. *Scandinavian Journal of
   Statistics* 35(2), 335–353. doi:10.1111/j.1467-9469.2007.00585.x
7. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. §3.5,
   §10.1.
8. MacKay, D. J. C. (1992). Bayesian interpolation. *Neural Computation* 4(3), 415–447.
   doi:10.1162/neco.1992.4.3.415
9. Kim, Y., Wiseman, S., Miller, A. C., Sontag, D. and Rush, A. M. (2018).
   Semi-amortized variational autoencoders. arXiv:1802.02550
10. He, J., Spokoyny, D., Neubig, G. and Berg-Kirkpatrick, T. (2019). Lagging inference
    networks and posterior collapse in variational autoencoders. arXiv:1901.05534

## Appendix A — Fixed features (`0020/experiments.py fixed`)

Each task was run with 5 seeds. Adam trains the posterior only, with batch 256 and two
learning rates. All values are medians. `bound` is the per-row loss of `ELBOLoss` on
the training rows (lower is better). The test set has 2000 rows.

- **`rff_class`**: three noisy spirals (4000 rows), 256 random Fourier features,
  `VariationalDiscriminativeClassificationCategorical(prior_scale=1.0)`.
- **`gp_class`**: the same spirals on the raw inputs, `SparseGPClassificationCategorical`
  with 30 inducing points and the hyper-parameters frozen.
- **`rff_t`**: the 1-D gap task with 200 rows (noise 0.1), 256 features,
  `VariationalRegressionStudentT(prior_scale=1.0)`.

| Task | Method | Steps | Time (s) | Bound | Test NLL | Acc. / 90 % cover |
|---|---|---|---|---|---|---|
| rff_class | fit | 121 | 0.24 | 0.5577 | 0.426 | 0.862 |
| rff_class | fit, SQUAREM | 15 | 0.10 | 0.5577 | 0.426 | 0.862 |
| rff_class | Adam 1e-2 | 4000 | 18.0 | 0.5627 | 0.425 | 0.864 |
| rff_class | Adam 1e-2 | 16000 | 72.3 | 0.5591 | 0.424 | 0.868 |
| rff_class | Adam 3e-2 | 16000 | 72.1 | 0.5671 | 0.426 | 0.857 |
| gp_class | fit | 113 | 0.03 | 0.5121 | 0.370 | 0.889 |
| gp_class | fit, SQUAREM | 14 | 0.01 | 0.5121 | 0.370 | 0.889 |
| gp_class | Adam 1e-2 | 4000 | 4.8 | 0.5124 | 0.371 | 0.890 |
| gp_class | Adam 1e-2 | 16000 | 19.6 | 0.5125 | 0.370 | 0.889 |
| gp_class | Adam 3e-2 | 16000 | 20.3 | 0.5133 | 0.372 | 0.886 |
| rff_t | fit, noise fixed | – | 0.00 | 0.8585 | 0.783 | 0.999 |
| rff_t | fit, `fit_noise=True` | 8 rounds | 0.01 | 0.6748 | 0.626 | 0.917 |
| rff_t | Adam 1e-2 | 4000 | 18.0 | 0.6802 | 0.627 | 0.923 |
| rff_t | Adam 1e-2 | 16000 | 71.6 | 0.6802 | 0.625 | 0.920 |
| rff_t | Adam 3e-2 | 16000 | 72.8 | 0.7577 | 0.625 | 0.923 |

Paired against each Adam run after 16 000 steps (2 learning rates × 5 seeds per task):

- the fit's bound is lower in 30 of 30 pairs, by 0.0002 to 0.17;
- its test NLL is lower in 21 of 30, by −0.025 to +0.006.

Adam at 3e-2 does not settle. Its bound is worse after 16 000 steps than after 1000 in
two of the three tasks.

## Appendix B — Joint training, then a refit (`0020/experiments.py joint`)

The backbone is a 2 × 64 ReLU network (spectral normalisation, `coeff=0.95`, for the
sparse GP), trained jointly with the head by Adam (3e-3, batch 256) for 500 or 2000
steps. The posterior is then refitted on the training features. Each configuration has 5
seeds; values are medians, and "wins" counts the seeds where the test NLL falls.

- **spirals**: 4000 rows, 3 classes.
- **MNIST**: the first 10 000 training images, the full test set, 10 classes.
- **gap** (1-D) and **Friedman** (8-D): 300 rows, `VariationalRegressionStudentT`.

Heads: `disc` = `VariationalDiscriminativeClassificationCategorical`;
`gp` = `SparseGPClassificationCategorical` with 50 inducing points; `gen` =
`VariationalGenerativeClassificationCategorical` refitted by the joint EM (D5).

| Task | Head | Steps | Variant | NLL Adam | NLL refit | Δ median | Wins | Acc. / cover | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|
| spirals | disc | 500 | refit | 0.094 | 0.093 | −0.000 | 3/5 | 0.967 → 0.969 | 0.05 |
| spirals | disc | 2000 | refit | 0.085 | 0.085 | −0.002 | 4/5 | 0.969 → 0.970 | 0.05 |
| spirals | gp | 500 | refit | 0.116 | 0.094 | −0.023 | 5/5 | 0.963 → 0.967 | 0.04 |
| spirals | gp | 2000 | refit | 0.096 | 0.085 | −0.006 | 5/5 | 0.966 → 0.969 | 0.04 |
| MNIST | disc | 500 | refit | 0.208 | 0.199 | −0.007 | 5/5 | 0.939 → 0.942 | 0.39 |
| MNIST | disc | 2000 | refit | 0.196 | 0.189 | −0.011 | 5/5 | 0.948 → 0.950 | 0.62 |
| MNIST | gp | 500 | refit | 0.257 | 0.205 | −0.047 | 5/5 | 0.939 → 0.941 | 0.23 |
| MNIST | gp | 2000 | refit | 0.195 | 0.195 | −0.001 | 4/5 | 0.945 → 0.944 | 0.24 |
| spirals | gen | 500 | joint EM | 0.089 | 1.083 | +0.998 | 0/5 | 0.968 → 0.953 | 0.00 |
| spirals | gen | 2000 | joint EM | 0.085 | 1.574 | +1.490 | 0/5 | 0.968 → 0.959 | 0.00 |
| MNIST | gen | 500 | joint EM | 0.164 | 2.934 | +2.767 | 0/5 | 0.951 → 0.950 | 0.00 |
| MNIST | gen | 2000 | joint EM | 0.181 | 6.387 | +6.205 | 0/5 | 0.953 → 0.950 | 0.00 |
| gap | t | 500 | refit | −0.560 | −0.572 | −0.016 | 5/5 | 0.993 → 0.996 | 0.00 |
| gap | t | 500 | refit + noise | −0.560 | −0.808 | −0.248 | 5/5 | 0.993 → 0.888 | 0.00 |
| gap | t | 2000 | refit | −0.813 | −0.828 | −0.025 | 5/5 | 0.885 → 0.891 | 0.00 |
| gap | t | 2000 | refit + noise | −0.813 | −0.828 | −0.019 | 5/5 | 0.885 → 0.882 | 0.00 |
| Friedman | t | 500 | refit | 0.595 | 0.580 | −0.016 | 5/5 | 0.808 → 0.816 | 0.00 |
| Friedman | t | 500 | refit + noise | 0.595 | 0.891 | +0.252 | 0/5 | 0.808 → 0.686 | 0.00 |
| Friedman | t | 2000 | refit | 4.967 | 4.979 | +0.033 | 1/5 | 0.352 → 0.364 | 0.00 |
| Friedman | t | 2000 | refit + noise | 4.967 | 5.937 | +0.970 | 0/5 | 0.352 → 0.335 | 0.00 |

The bound on the training features falls in every refit of the three proposed heads,
as it must. With 300 rows, the Student-t head has `df = 2α ≈ 300`, so these runs test
the fit, not the heavy tails.

## Appendix E — Empirical Bayes for `prior_scale` (`0020/experiments.py eb`)

The task is the fixed-feature setup of appendix A with 256 random Fourier features. The
regression head is `VariationalRegressionNormal`, fitted by design 0016 with the noise.
The classification head is the discriminative one, fitted by MM.

- `1.0` is the scale the user guide recommends for these features.
- `default` is `1/√256`.
- `eb` alternates the fit with `s² = E_q‖w‖² / count` from `1.0` (the bias keeps its
  prior), until the relative change is below 1e-8 or after 2000 rounds.

Each case has 5 seeds; values are medians.

| Task | Rows | Prior | `prior_scale` | Rounds | Time (s) | Bound | Test NLL | Cover / acc. |
|---|---|---|---|---|---|---|---|---|
| gap | 4000 | 1.0 | 1.00 | – | 0.02 | 0.483 | 0.337 | 0.925 |
| gap | 4000 | default | 0.06 | – | 0.01 | 0.848 | 0.776 | 0.905 |
| gap | 4000 | eb | 695 | 508 | 2.2 | −0.868 | −0.864 | 0.895 |
| gap | 200 | 1.0 | 1.00 | – | 0.01 | 0.649 | 0.625 | 0.917 |
| gap | 200 | eb | 617 | 660 | 2.5 | −0.583 | −0.855 | 0.911 |
| spirals | 4000 | 1.0 | 1.00 | – | 0.02 | 0.558 | 0.426 | 0.862 |
| spirals | 4000 | default | 0.06 | – | 0.01 | 1.026 | 0.974 | 0.496 |
| spirals | 4000 | eb | 68.9 | 2000 | 29.9 | 0.167 | 0.088 | 0.969 |
| spirals | 200 | 1.0 | 1.00 | – | 0.00 | 0.945 | 0.773 | 0.646 |
| spirals | 200 | eb | 8.4 | 1103 | 2.8 | 0.767 | 0.309 | 0.899 |

The `eb` prior lowers the test NLL in 20 of 20 pairs against `1.0`.

The stop rule of 1e-8 is tighter than the inner fit's tolerance, so the spirals case
with 4000 rows runs to 2000 rounds after its value has settled. With a stop at 1e-6
(2 seeds), the EM update needs 324 to 798 rounds (1.5 to 22 s) and MacKay's update 10
to 261 (0.1 to 6.4 s). Both reach the same `prior_scale` to four digits and the same
test NLL.
