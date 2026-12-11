# 0018 — The average distribution of ensemble members

- **Status**: accepted
- **Prototypes**: measured (appendix A, code in `0018/mixture.py`, results in
  `0018/results/`); the library in "As implemented"
- **Date**: proposed and accepted 2026-12-11
- **Source**: the prediction rule of deep ensembles, Lakshminarayanan et al. [1]: the
  uniform mixture of the members, with the mean and variance of the mixture; the
  "phase B" deferred by design 0008
- **Amends**: adds a head (`SPEC.md` §13), a rule to the "Ensembles" paragraph of
  §6 (a head that reduces the member dim), `select_members_` (design 0008 D9), and rows
  in the README, the Agent Skill, `TECHNIQUES.md` and the head evaluation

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
| 1 | `IndependentOrdinalLogistic` | the mean of `probs`: an `IndependentCategorical` over the ordered classes | yes |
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
  `kleros.layers.EnsembleAverageDistribution(*, member, ensemble_size)` (Q1) replaces
  the member head at the end of the model, the way the copula heads wrap their marginal
  head:

  ```python
  member = kleros.layers.MultivariateNormalTriL(event_shape=3)
  member.estimate_target_stats_(y_train)
  head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=32)
  backbone = kleros.layers.TabMBackbone(in_features=8, ensemble_size=32)
  proj = kleros.layers.LinearEnsemble(
      in_features=backbone.hidden_size, out_features=head.input_size, ensemble_size=32
  )
  model = nn.Sequential(backbone, proj, head)
  loss_fn = kleros.losses.NLLLoss(head.member)   # each member on its own loss (D5)
  loss = loss_fn(model(x), head.member_target(y))  # y [B, *E] -> [B, 32, *E]
  ```

  `serving.find_head` returns the outermost head, so `export_onnx` and `export_pt2` serve
  the mixture with no change to `kleros.serving`.
- **D2. Shapes.** `SPEC.md` §6 ("Ensembles") already puts the member dim before the
  features; a head after `LinearEnsemble` treats it as one more batch dim. This head
  takes the same raw input, `[B..., k, member.input_size]`, with `input_size` the
  member's, and reduces the member dim:

  | Tensor | Shape |
  |---|---|
  | raw | `[B..., k, member.input_size]` |
  | params (the member's; `include_params=True` serves every member) | `[B..., k, ...]` |
  | `y` of `log_prob`, `nll`, `cdf`, `crps` | `[B..., *E]` |
  | `member_target(y)` | `[B..., *E]` → `[B..., k, *E]` (D5) |
  | `log_prob`, `cdf`, summaries, quantiles | the shapes of §6 without `k` |
  | samples | `[*sample_shape, B..., *E]` |

  §6 gains one rule, a head that reduces the member dim. `y` keeps one exact shape for
  each method; any other raises `ValueError` with both shapes. The losses see the
  member and its target `[B..., k, *E]`, the rule of §6 "Ensembles" as it stands.
- **D3. The mixture is an existing head.** Each method converts the member params into
  the params of the head of the scope table (the *view*) and calls that head, so the
  formulas, accuracy, quantile tier and ONNX safety are the view's:

  - labels (`IndependentCategorical`, `IndependentBernoulli`, `IndependentOrdinalLogistic`)
    and `IndependentHistogram`: the mean of the members' probabilities, as logits
    `logsumexp_i log p_i − log k`, which keeps rare classes accurate. The view of
    ordinal members is `IndependentCategorical` over the ordered classes, whose cdf and
    quantiles exist;
  - location-scale members: their locations and scales moved to a component dim with
    zero logits, in `IndependentMixture*` of the same family (`df` kept for Student's t);
  - `IndependentMixture*` and `MixtureMultivariateNormalDiag` members with `K` components:
    the same head with `k K` components, logits `log_softmax` of each member minus
    `log k`;
  - joint members (`MultivariateNormal*`, `MultivariateStudentT*`): `log_prob` is
    `logsumexp` of the members' joint `log_prob` minus `log k`. `cdf`, summaries and
    quantiles are marginal (§6 "Joint heads") and come from `IndependentMixtureNormal`
    (`IndependentMixtureStudentT(df)`) with the members' marginal locations and scales:
    for `TriL` the row norms of the scale factor, for `LowRank` the root of the diagonal
    of `W Wᵀ + D`.

  Samples draw one member per row with one uniform, then that member's sample: a whole
  vector from one member for the joint heads. There is no `rsample`. `crps` and
  `kl_divergence` exist where the view has them in closed form.
- **D4. Two extra summaries.** Where the members have a mean and a standard deviation:
  `noise_stddev`, the root of the mean member variance (the noise each member predicts),
  and `epistemic_stddev`, the standard deviation of the member means (their
  disagreement). Their squares add up to the variance of the mixture, `stddev²`. The
  names are those of the last-layer heads, which split the same two parts. Label and
  histogram members have none now.
- **D5. Training goes through the member.** The params of the head are the member's,
  `[B..., k, ...]`, so every loss takes `head.member`: `NLLLoss(head.member)`,
  `CRPSLoss(head.member)`, and any later loss, with no hook of its own. Each member is
  then trained on its own loss, as in [1], never on the loss of the average
  distribution (design 0008 D8), and the training loss keeps its meaning: the mean
  member loss, which by Jensen's inequality is never below the NLL of the average.
  `head.member_target(y)` turns `y` of shape `[B..., *E]` into `[B..., k, *E]`, the
  same target for every member, a view that copies nothing; it checks the shape and
  raises `ValueError` with the expected and received shapes. With
  `per_member_batches=True`, `y` is already `[B..., k, *E]` and goes to the loss as it
  is. `log_prob`, `nll`, the summaries and the served graph are those of the average
  distribution, so early stopping reads `head.nll(params, y).mean()`.
- **D6. The member owns its state.** Standardisation buffers, `estimate_target_stats_`
  and `init_bias_` (applied to a `LinearEnsemble`, design 0008 D10) are the member's;
  the head forwards to it. `select_members_` also sets `ensemble_size` of every
  `EnsembleAverageDistribution` in the model.
- **D7. Errors and one warning.**
  - A member outside the scope raises `TypeError` that names the supported heads.
  - `NLLLoss(head)`, `CRPSLoss(head)` and every loss of `kleros.losses` given this head
    raise `TypeError`: "EnsembleAverageDistribution is for evaluation and serving: train
    the members with NLLLoss(head.member) and the target head.member_target(y)".
  - Raw or params with another member count, and `y` of any shape but those of D2,
    raise `ValueError` with the expected and received shapes.
  - `log_prob` and `nll` warn once when gradients are enabled and the head is in
    training mode, which catches a loss written by hand on the average density (Q7).
    Evaluation under `model.eval()` or `torch.no_grad()` does not warn.
- **D8. Usage notes.** The class docstring (Notes), the user guide section and the Agent
  Skill state these rules, each with a short example, so that the head is not misused:

  1. *Train with `NLLLoss(head.member)` and `head.member_target(y)`*, never with a loss
     built on `head.nll` or `head.log_prob`. Those are the density of the average
     distribution. Trained on it, the members split
     the data between them like the components of one mixture, and their disagreement
     stops measuring what the model does not know.
  2. *An `IndependentMixture*` head behind `LinearEnsemble` is not an ensemble*: its
     components share one raw vector and one mixture loss. Use
     `EnsembleAverageDistribution` with the single-component member.
  3. *Separately trained models* (the deep ensemble of [1]): train each model with the
     member head alone, on its own loss, initialisation and data order. Combine them
     only to evaluate and serve, stacking their raw outputs into `[B..., k, n]` before
     `EnsembleAverageDistribution` (Q5). Every model must have the same member
     configuration and the same standardisation statistics, estimated once on the
     training targets, because `EnsembleAverageDistribution` maps the `k` raw outputs
     with the buffers of its one member.
  4. *Targets*: the loss takes `head.member_target(y)`, the same `y` for every member,
     or, with `per_member_batches=True`, the `[B..., k, *E]` rows of each member.
  5. *What the spread means*: `epistemic_stddev` grows where training data is sparse,
     but TabM members share most weights and disagree less than separate models. Check
     the coverage of the intervals on held-out data before reading them as calibrated
     (measured: 0.88–0.90 of the targets inside nominal 90 % intervals where training
     data was missing).
  6. *Not for* `Variational*` and `SparseGP*` heads, which own their last layer and have
     their own `epistemic_stddev`, nor for Monte Carlo dropout, which a deterministic
     served graph cannot repeat.
  7. *Cost*: `mean`, `stddev`, `log_prob` and samples are cheap for every member;
     quantiles of Student's t members bisect `k` costly cdfs (Q6).

## Questions

| # | Question | Proposed answer | Alternative |
|---|---|---|---|
| Q1 | Name? | **decided**: `EnsembleAverageDistribution`. "Mixture" names the `IndependentMixture*` heads, whose components train on one loss together, the reading to avoid; "Average" says the members are combined after training, and "Distribution", spelled out as in every public name, that the distributions are averaged, not the params | `EnsembleMixture`, `EnsembleAverage`, `EnsembleAverageDist` |
| Q2 | Shapes? | raw `[B..., k, member.input_size]`, the member dim of §6 "Ensembles", reduced by the head (D2) | a flat raw `[B..., k n]` behind `nn.Flatten(-2)`: no new rule in §6, but `head.input_size` becomes `k n` and `LinearEnsemble(out_features=head.input_size)` is wrong by a factor `k` |
| Q3 | Training loss? | **decided** (option B'): every loss takes `head.member` and `head.member_target(y)`; the losses refuse the head itself (D5, D7) | the head overrides `train_nll` with the mean member loss, so that `NLLLoss(head)` works: shorter, but `CRPSLoss(head)` and later losses would train the average distribution unless each gets its own hook, `NLLLoss(head)` would differ from `head.nll` on the same data, and §6 would accept two shapes of `y` |
| Q4 | Extra summaries? | `noise_stddev` and `epistemic_stddev` for members with moments (D4) | none; for labels, the spread of the members' probabilities or the mutual information, later |
| Q5 | Separately trained models? | later: the user guide shows the `torch.stack` of D8 rule 3 | now: a module that stacks the raw outputs of `k` models and shares one set of standardisation statistics, with a measurement of TabM against `k` separate models |
| Q6 | Quantiles of Student's t members, slow at large `k`? | served as they are, the cost stated in the user guide; a cheaper Student's t cdf inside the bisection, shared with `IndependentMixtureStudentT`, is a separate `perf` record. Before or after this record is the user's choice | Student's t members serve `mean` and `stddev` only |
| Q7 | Guard against training on the mixture density? | a one-time `UserWarning` from `log_prob` and `nll` with gradients enabled in training mode (D7) | documentation only (D8 rule 1) |

## Decision

Accepted on 2026-12-11. The user chose the scope above, then decided each question:

- Q1: the name `EnsembleAverageDistribution`, after asking whether `EnsembleMixture` would
  read as one loss rather than `k` (the user proposed "Dist", spelled out here as in every
  public name);
- Q3: option B', "Mình đồng ý phương án B'": the losses take `head.member` and
  `head.member_target(y)`, and refuse the head itself;
- Q2, Q4, Q5, Q6 and Q7 as proposed: "Các Q còn lại mình đồng ý theo đề xuất".

The user asked for careful usage notes so that the head is not misused (D8), and kept the
name `member_target`. For Q6 the user chose to implement this record first and the
cheaper Student's t cdf inside the bisection later, in a separate `perf` record, with no
further measurement until then.

## As implemented

- `src/kleros/layers/heads/ensemble_average.py`: `EnsembleAverageDistribution`. The member
  is a submodule; `param_specs()` is the member's without roles, so the head owns no
  buffers and its `input_size` is the member's. `forward` checks raw
  `[B..., k, input_size]`; per-row statistics and known values `[B..., ...]` are repeated
  for every member. `_check_params` takes the member's batch shape and drops its last
  dim, `k`, so the base class's public methods run unchanged on the hooks below.
- D3 as proposed, with three choices made while writing it:
  - `log_prob` (the `logsumexp`), `cdf` (the mean) and the moments come from the
    member's own methods for every family; the views serve only quantiles, `crps` and
    `kl_divergence`. Ordinal members have no view: the head counts the classes whose
    averaged cumulative probability stays below `q`, and the KL is that of the averaged
    class probabilities, because `IndependentCategorical` refuses a cdf and quantiles.
  - Like its member, the head is independent across elements: samples choose a member
    per element (per vector for joint members), which keeps them consistent with
    `log_prob`, the product over elements of the average densities.
  - `log_prob` and `nll` warn only when the params require gradients (D7 says "when
    gradients are enabled"): evaluation with detached params, as in the doctests, does
    not warn.
- D4: `noise_stddev` and `epistemic_stddev` exist for every member with `mean` and
  `stddev`, including Bernoulli and histogram members: the split of the variance holds
  for any member. D4 had excluded them; labels without a metric (categorical, ordinal)
  serve `probs` and `mode` instead.
- D7: the base class gains `_loss_error`; `_HeadLoss` and `ELBOLoss` raise `TypeError`
  with it before any other check. `select_members_` also checks that the heads have the
  `ensemble_size` of the ensemble modules.
- `has_kl` and `has_crps` are set per instance from the member: KL for label and
  histogram members, CRPS for `IndependentNormal`, `IndependentMixtureNormal` and
  `IndependentHistogram` members (the views with a closed form). `to_torch` is a
  `MixtureSameFamily` with equal weights.
- Tests: `tests/layers/heads/test_ensemble_average.py` (19 members against the log of the
  mean density, the mean cdf, `F(Q(q)) = q`, the moments, sample statistics, the CRPS
  against its integral, the KL of the averaged probabilities, every error, the warning,
  the member's state, `select_members_`, ONNX for six members and `.pt2`); rows in the
  Agent Skill's catalog, target table and `errors.md`.
- Evaluation: stable and fast with four `IndependentNormal` members (`benchmarks/`).
- Docs: the section `ensemble-average` of the TabM page with the usage rules of D8, the
  gallery `plot_tabm.py` rewritten with the head (same numbers), `SPEC.md` §6, §10 and
  §13, `TECHNIQUES.md`, `README.md`, the Agent Skill.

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
