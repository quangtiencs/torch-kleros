# 0008 — TabM: a parameter-efficient ensemble backbone

- **Status**: accepted
- **Date**: proposed and accepted 2026-12-05
- **Source**: `tabm` 0.0.3 (yandex-research/tabm, commit `b53fd7c`), Apache License 2.0,
  Copyright 2024 Yandex LLC
- **Amends**: `SPEC.md` §1 (scope), §2 (terms), §4.0 (namespaces), §6 (shapes), §10
  (training), §11 (initialisation), §13 (catalog), §15 (persistence)

A deep ensemble of `k` networks gives an epistemic uncertainty that no single network gives:
the members agree where the data was dense and disagree elsewhere. It costs `k` trainings and
`k` models to serve. TabM [1] packs the `k` MLPs of a tabular ensemble into one MLP-like model
that trains them in parallel and shares most of their weights; on tabular benchmarks it is
more accurate than the MLP, the plain deep ensemble and most attention-based models, and the
sharing acts as a regulariser. With a distribution head on each member, Kleros gets an
ensemble of `k` predictive distributions from one forward pass.

Goal: the TabM backbone in `kleros.layers`, with the same numbers as `tabm`, exportable to
ONNX and `.pt2`, and the output layer per member that feeds a distribution head. Only the
variants that the authors recommend or that measurably help are kept.

## Decisions

- **D1 — Placement.** Files in `src/kleros/layers/ensemble/`, names re-exported flat from
  `kleros.layers` (§4.0); commit scope `ensemble`. Public names: `TabMBackbone`,
  `LinearEnsemble`, `select_members_`.
- **D2 — Shapes: the member dim.** The backbone maps `[B..., in_features]` to
  `[B..., ensemble_size, hidden_size]`; `LinearEnsemble` maps `[B..., k, in]` to
  `[B..., k, out]` with the weights of member `i` at position `i` of dim −2. A head on top
  sees the member dim as one more batch dim, so its params are `[B..., k, ...]`: every head
  works unchanged, and so do `NLLLoss`, `export_onnx` and `export_pt2`.
- **D3 — Variants.** `sharing="batch"` (TabM, BatchEnsemble [2] layers: a shared weight `W`
  and per-member scalings `r`, `s` and bias) and `sharing="mini"` (TabM-mini: one
  per-member scaling of the input, then a fully shared MLP). Dropped: `tabm-packed` (the
  authors keep it "for completeness": slower, heavier and weaker), `tabm_init=False`, the
  generic ensemble layers (`BatchNorm1dEnsemble`, `LayerNormEnsemble`,
  `ensemble_*_layers_`), and the one-hot encoding of categorical columns (Kleros has no
  categorical inputs yet).
- **D4 — Defaults** are those of `TabM.make`: `ensemble_size=32`, `num_layers=3`,
  `hidden_size=512`, `dropout=0.1`, `activation="relu"`, `sharing="batch"`.
  `scaling_init="auto"` draws the first scaling from `"normal"` when the input comes from
  embeddings (some `feature_sizes > 1`) and `"random-signs"` otherwise, as `TabM.make`
  does; for one-hot columns without embeddings, `tabm` would use `"random-signs"`.
  `TabM.make` uses 2 layers behind embeddings; Kleros keeps 3, inside the range the
  authors tuned (1–4).
- **D5 — Activation.** `{"relu", "leaky_relu", "gelu", "silu"}`, default `"relu"`, the only
  one the paper used (no tuning config of the paper sets it). The others are for
  experiments; `leaky_relu` has the slope 0.01 of PyTorch. A closed set instead of any
  `torch.nn` name: every choice exports to ONNX and is tested.
- **D6 — Initialisation**, as `tabm` with `tabm_init=True`: the members differ only in the
  first scaling at the start. `feature_sizes` (an int, or one int per feature) splits the
  input into per-feature blocks that share one random scale per member, as the "chunks" of
  `tabm`; the draws follow the order of `tabm`, so a seed gives the same weights.
- **D7 — Training batches.** Shared by default: every member sees the same rows, the input
  is `[B..., in_features]` and the target is expanded to `[B..., k, ...]`. With
  `per_member_batches=True` (the setting of the main results of the paper), the backbone
  expects `[B..., k, in_features]` in training mode, one batch per member, and
  `[B..., in_features]` in eval mode: a constructor flag tied to the training mode, because
  a `forward` keyword cannot pass through `nn.Sequential` and the served model takes one
  row per prediction. No data loader: `perm = torch.stack([torch.randperm(N) for _ in
  range(k)], 1)` and `x[perm[i:i + B]]` make the batches.
- **D8 — The mean of the losses.** Each member is trained on its own loss and the loss is
  their mean, never the loss of the averaged prediction: the latter couples the members,
  which then specialise instead of each fitting the data, and the ensemble loses the
  disagreement that measures epistemic uncertainty. `NLLLoss(reduction="mean")` on params
  `[B, k]` is already this mean. The docs say so in the docstring, the user guide and the
  skill; the ensemble (mixture) is what is evaluated and early-stopped.
- **D9 — `select_members_(model, indices)`.** After training, keep a subset of the members
  in every ensemble module of `model` at once, with the same indices, so that the backbone
  and the output layer cannot be pruned differently. Optional: a model that is not pruned
  is the full ensemble. The indices are chosen on held-out validation data (training data
  favours the members that overfit and hides their disagreement). The `state_dict` then
  has the shapes of the smaller ensemble and loads into a model built with that
  `ensemble_size`.
- **D10 — `init_bias_` accepts a `LinearEnsemble`** and sets the same bias in every member
  (§11).

## Verification

- **Parity with `tabm`** (float64, `tabm` and `rtdl_num_embeddings` importable): the same
  seed gives the same weights; outputs of both variants with and without per-feature
  blocks equal `tabm`'s backbone and `LinearEnsemble`; the parameter names are those of
  `tabm`, so its backbone weights load.
- **Explicit references** (always run): member `i` of the backbone equals an explicit MLP
  with the weights `W ∘ (s_i r_iᵀ)` and bias `b_i`; per-member batches send row `i` of dim
  −2 to member `i`; `select_members_` equals slicing the outputs of the full model;
  `NLLLoss` on `[B, k]` equals the mean of the member losses; initialisation; errors.
- **Export**: ONNX and `.pt2` round trips of both variants and every activation behind a
  `LinearEnsemble` and an `IndependentNormal` head, before and after `select_members_`.

## Out of scope (later designs)

- Summaries of the whole ensemble in the exported graph (the mixture's mean, stddev split
  into aleatoric and epistemic parts, quantiles by bisection on the mean CDF).
- A last-layer head shared by the members, and stacking the member outputs into a
  last-layer head.
- Sparse GP heads on TabM, which would need a spectrally normalised TabM.

## References

1. Y. Gorishniy, A. Kotelnikov, A. Babenko. TabM: Advancing tabular deep learning with
   parameter-efficient ensembling. ICLR 2025. arXiv:2410.24210
2. Y. Wen, D. Tran, J. Ba. BatchEnsemble: an alternative approach to efficient ensemble and
   lifelong learning. ICLR 2020. arXiv:2002.06715
