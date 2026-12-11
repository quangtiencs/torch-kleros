# 0018 — The mixture of ensemble members

- **Status**: proposed
- **Prototypes**: measured (appendix A, code in `0018/mixture.py`, results in
  `0018/results/`)
- **Date**: proposed 2026-12-11
- **Source**: the prediction rule of deep ensembles, Lakshminarayanan et al. [1]: the
  uniform mixture of the members, with the mean and variance of the mixture; the
  "phase B" deferred by design 0008
- **Amends**: would add a head (`SPEC.md` §13), an exception to the raw shape of §4/§6
  (the member dim), `select_members_` (design 0008 D9), and rows in the README, the
  Agent Skill, `TECHNIQUES.md` and the head evaluation

An ensemble of `k` members, such as TabM (design 0008), returns `k` predictive
distributions, params `[B..., k, ...]`. Its prediction is their mixture

    p(y | x) = (1/k) Σ_i p_i(y | x),

whose spread is the members' noise plus their disagreement: the disagreement grows where
the training data was sparse (epistemic uncertainty). Today every summary of an exported
model is per member, and `docs/user_guide/tabm.rst` leaves the mixture to the caller: its
mean and standard deviation by a formula, its quantiles by a root finding on the mean cdf
that the caller has to write.

Training is unchanged and must stay so: each member is trained on its own loss, the mean
of the member losses; the loss of the mixture makes the members disagree in the wrong
places (design 0008 D8, `tabm.rst`). The mixture is for evaluation, early stopping and
serving.

## Scope, decided by the user (2026-12-11)

"Mình thì muốn làm 1 và 3 … MultivariateNormal*, MultivariateStudentT*, các phân bố khác
trong 3 tạm hoãn cũng được. Còn các phân bố còn lại có thể tạm hoãn."

| Group | Members | Mixture | Now |
|---|---|---|---|
| 1 | `IndependentCategorical`, `IndependentBernoulli` | the mean of `probs`: a categorical (Bernoulli) again | yes |
| 1 | `IndependentOrdinalLogistic` | the mean of `probs` over ordered classes; cdf a cumulative sum | yes |
| 1 | `IndependentHistogram` | the mean of the bin probabilities: a histogram on the same bins | yes |
| 1 | `IndependentNormal`, `IndependentLaplace`, `IndependentLogistic`, `IndependentLogNormal`, `IndependentStudentT(df)` | `IndependentMixture*` of the same family, `k` equal weights | yes |
| 1 | `IndependentMixture*`, `MixtureMultivariateNormalDiag` with `K` components | the same head with `k K` components | yes |
| 3 | `MultivariateNormalTriL`, `MultivariateNormalLowRank` | joint density by `logsumexp`; marginals: `IndependentMixtureNormal` of the marginal normals | yes |
| 3 | `MultivariateStudentTTriL`, `MultivariateStudentTLowRank` | as above with `IndependentMixtureStudentT(df)` marginals | yes |
| 3 | copulas, `Dirichlet`, `IndependentVonMises`, directions, Wishart | — | deferred |
| 2 | every other head (gamma, Weibull, beta, counts, …): mean and stddev from the members, quantiles by bisection on `k` member cdfs | — | deferred |
| — | `Variational*`, `SparseGP*` | own the last linear layer; not behind `LinearEnsemble` | no |

Every mixture of the scope is an existing head of kleros, or reduces to one for its
marginals: the mixture adds no new formula, only the conversion of the member params,
and its accuracy, quantile tiers and ONNX safety are those of that head.

## Proposal

- **D1. A head that wraps the member head.**
  `kleros.layers.EnsembleMixture(*, member, ensemble_size)` takes the place of the member
  head, as the copula heads wrap their marginal head:

  ```python
  member = kleros.layers.MultivariateNormalTriL(event_shape=3)
  head = kleros.layers.EnsembleMixture(member=member, ensemble_size=32)
  proj = kleros.layers.LinearEnsemble(
      in_features=backbone.hidden_size, out_features=head.input_size, ensemble_size=32
  )
  model = nn.Sequential(backbone, proj, head)   # params [B, 32, ...], summaries [B, ...]
  ```

  `serving.find_head` returns the outermost head, so `export_onnx` and `export_pt2` serve
  the mixture with no change to `kleros.serving`.
- **D2. The member dim in the raw input.** `forward` takes `[B..., k, member.input_size]`,
  the output of `LinearEnsemble`, and `input_size` is the member's; the params are the
  member's, `[B..., k, ...]`, so `include_params=True` serves every member. This is the
  one head whose raw input has a dim before the features (Q2).
- **D3. The mixture.** Each method converts the member params into the params of the head
  of the table above (the *view*) and calls it: the mean of `probs` as logits
  (`logsumexp` of the members' log-probabilities minus `log k`, which keeps rare classes
  accurate), or the member locations and scales moved to a component dim with zero
  logits. For the joint heads, `log_prob` is `logsumexp` of the members' joint
  `log_prob` minus `log k`; the marginal summaries and quantiles are those of the view of
  the marginals, `IndependentMixtureNormal` with the members' marginal locations and
  standard deviations (`IndependentMixtureStudentT(df)` for Student's t members).
  Samples draw one member per row with one uniform, then the member's sample: a whole
  vector from one member for the joint heads. No `rsample`. `crps` and `kl_divergence`
  exist where the view has them in closed form.
- **D4. Summaries.** Those of the view, plus `noise_stddev`, the root of the mean member
  variance, and `epistemic_stddev`, the standard deviation of the member means, where the
  members have a mean and a standard deviation. Their squares add up to the variance of
  the mixture. The names are those of the last-layer heads, which split the same two
  parts.
- **D5. Training stays per member.** `train_nll(p, y)` is the mean over members of the
  member's `train_nll`; `y` is `[B..., *E]` (every member sees the same target) or
  `[B..., k, *E]` (`per_member_batches=True`). `NLLLoss(head)` therefore trains as today,
  without the `expand` of `tabm.rst`, while `log_prob`, `nll`, the summaries and the
  served graph are those of the mixture: early stopping reads
  `head.nll(params, y).mean()`. SPEC §10 allows the override; §13 documents it.
- **D6. The member owns the rest.** Standardisation buffers, `estimate_target_stats_` and
  `init_bias_` (on a `LinearEnsemble`, design 0008 D10) go to the member.
  `select_members_` sets `ensemble_size` of every `EnsembleMixture` of the model too.
- **D7. Errors.** A member outside the scope raises `TypeError` naming the supported
  heads; params with another member count raise with the expected and received shapes.

## Questions

| # | Question | Proposed answer |
|---|---|---|
| Q1 | Name? | `EnsembleMixture` |
| Q2 | Raw input of the head? | `[B..., k, member.input_size]` (D2); the alternative, a flat `[B..., k * n]` behind `nn.Flatten(-2)`, keeps the rule of §6 but makes `LinearEnsemble(out_features=head.input_size)` wrong by a factor `k` |
| Q3 | Training loss? | the mean of the member losses inside `train_nll` (D5); the alternative is `NLLLoss` refusing the head and the member trained as today |
| Q4 | Extra summaries? | `noise_stddev`, `epistemic_stddev` for the families with moments (D4); none for the labels now (the spread of the members' probabilities, or the mutual information, is a later question) |
| Q5 | Separately trained models (the deep ensemble of [1])? | later: a module that stacks the raw outputs of `M` models into `[B, M, n]` would feed the same head |
| Q6 | Quantiles of Student's t mixtures (`IndependentStudentT` and `MultivariateStudentT*` members)? | served as they are, with their cost in the user guide; a cheaper `_bisection_cdf` for Student's t, which `IndependentMixtureStudentT` would share, is a separate `perf` record. See "What the measurements say" |

## What the measurements say

Appendix A has the tables. The value runs train `TabMBackbone` (2 layers, 128 units,
no dropout), `LinearEnsemble` and `MultivariateNormalTriL(event_shape=2)` on the mean of
the member losses, the training of D5, for 3000 steps, with 5 seeds for each `k`. The
targets are two correlated curves with noise whose scale grows with `x`. The training
set leaves out the interval `x ∈ (-0.5, 1)`, the *gap*. The test set covers `[-3, 3]`.
The cost runs export the marginal views `IndependentMixtureNormal` and
`IndependentMixtureStudentT(df=4)` with `k` components, serving `mean`, `stddev` and three
quantiles, at batch 1024 on 4 threads.

- **The mixture is the better prediction, and most so where data is missing.** In the
  gap its NLL is lower than the mean member NLL by 0.055 (k = 8) and 0.043 (k = 32), and
  lower in every one of the 10 runs (smallest gain 0.024). Where training data is dense
  the gain is small, 0.006, but also present in every run. This is the result of [1],
  reproduced in kleros on TabM, whose members share most weights.
- **The split of D4 finds the gap.** The ratio of `epistemic_stddev` to `noise_stddev`
  is 0.05–0.06 in the dense region and 0.14–0.16 in the gap, about 2.7 times larger.
  It is usable as a score of how far a row is from the training data, without a second
  model.
- **The mixture does not fix calibration in the gap.** The 90 % intervals of the
  mixture cover 0.88 (k = 8) and 0.90 (k = 32) of the gap targets, against 0.85 and 0.89
  for one member. TabM members disagree less than separately trained models (design
  0008), so the mixture widens the intervals in the gap, but not always enough. The
  user guide says so; it is a property of the ensemble, not of the head.
- **Normal mixtures cost little.** The graph has 457 nodes whatever `k` and `E`, since
  `k` is a tensor dimension, not an unrolled loop. ONNX latency per batch of 1024 grows
  from 8 ms (k = 2) to 12 ms (k = 32) with one target, and from 25 ms to 72 ms with
  eight. This covers every member of the scope whose view is a mixture of normals,
  `MultivariateNormalTriL` and `MultivariateNormalLowRank` included.
- **Student's t mixture quantiles are too slow at large `k`.** The graph has 18 578
  nodes and takes 130–140 s to export, whatever `k`. ONNX latency per batch of 1024 is
  0.38 s at k = 2 and 4.5 s at k = 32 with one target, and 36 s at k = 32 with eight.
  The cause is in the existing `IndependentMixtureStudentT`, not in the mixture: each of
  the 30 bisection steps evaluates the Student's t cdf, a series of the incomplete beta
  function, for each of the `k` components (the head evaluation lists 18 571 nodes and
  0.25 s at k = 2). `mean`, `stddev`, `log_prob` and samples do not bisect and stay
  cheap. The members `MultivariateStudentTTriL` and `MultivariateStudentTLowRank` are
  affected through their marginals (Q6).
- Training time is that of TabM: the head adds nothing to it, since the loss is the
  members' (4.4 s for 3000 steps at k = 8, 18 s at k = 32).

## References

1. B. Lakshminarayanan, A. Pritzel, C. Blundell. Simple and scalable predictive
   uncertainty estimation using deep ensembles. NeurIPS 2017. arXiv:1612.01474.
2. Y. Gorishniy, A. Kotelnikov, A. Babenko. TabM: Advancing tabular deep learning with
   parameter-efficient ensembling. ICLR 2025. arXiv:2410.24210. Design 0008.

## Appendix A — measurements

Value: mean over 5 seeds (± standard error). NLL of the 2-dimensional joint density;
coverage of the 90 % marginal intervals. "Mean member" is the mean of the member NLLs,
the quantity training minimises.

| k | Region | NLL mixture | NLL mean member | NLL member 0 | Cover 90 % mixture | Cover 90 % member 0 | epistemic / noise |
|---|---|---|---|---|---|---|---|
| 8 | dense | −1.202 ± 0.008 | −1.196 ± 0.008 | −1.201 ± 0.008 | 0.903 | 0.902 | 0.059 |
| 8 | gap | −0.986 ± 0.029 | −0.931 ± 0.022 | −0.903 ± 0.039 | 0.881 | 0.853 | 0.158 |
| 32 | dense | −1.204 ± 0.007 | −1.199 ± 0.008 | −1.194 ± 0.008 | 0.904 | 0.902 | 0.053 |
| 32 | gap | −1.043 ± 0.019 | −1.000 ± 0.020 | −1.002 ± 0.044 | 0.896 | 0.891 | 0.137 |

Gain of the mixture over the mean member NLL, per run: gap 0.024–0.097 (k = 8) and
0.029–0.077 (k = 32); dense 0.004–0.009 and 0.002–0.009.

Cost: the marginal views served with `mean`, `stddev` and quantiles (0.05, 0.5, 0.95),
batch 1024, 4 threads.

| View | E | k | ONNX nodes | Export (s) | ONNX (ms) | Eager (ms) |
|---|---|---|---|---|---|---|
| `IndependentMixtureNormal` | 1 | 2 | 457 | 2.4 | 8.1 | 2.8 |
| | 1 | 8 | 457 | 1.3 | 8.9 | 3.4 |
| | 1 | 32 | 457 | 1.4 | 12.3 | 6.1 |
| | 8 | 2 | 457 | 1.4 | 25.1 | 9.9 |
| | 8 | 8 | 457 | 1.3 | 26.7 | 10.3 |
| | 8 | 32 | 457 | 1.4 | 71.6 | 25.6 |
| `IndependentMixtureStudentT(df=4)` | 1 | 2 | 18 578 | 139.5 | 378 | 138 |
| | 1 | 8 | 18 578 | 135.1 | 1 356 | 570 |
| | 1 | 32 | 18 578 | 130.4 | 4 499 | 2 495 |
| | 8 | 2 | 18 578 | 138.7 | 2 443 | 1 275 |
| | 8 | 8 | 18 578 | 132.3 | 8 908 | 4 658 |
| | 8 | 32 | 18 578 | 137.9 | 35 682 | 28 806 |
