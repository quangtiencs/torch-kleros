# 0007 — Numerical feature embeddings (rtdl_num_embeddings)

- **Status**: accepted
- **Date**: proposed and accepted 2026-12-03
- **Source**: `rtdl_num_embeddings` 0.0.12 (yandex-research/rtdl-num-embeddings, `package/`,
  commit `a8fc250`), Apache License 2.0, Copyright 2023 Yandex LLC
- **Amends**: `SPEC.md` §1 (scope), §2 (terms), §4.0 (namespaces), §8 (ONNX-safe ops),
  §11 (initialisation), §13 (catalog)

Tabular models feed each numerical column to the first layer of an MLP as one scalar. Such
an MLP fits smooth functions of a column well and fits poorly what changes quickly or
abruptly with it (a periodic pattern, a threshold, a skewed column). Gorishniy et al. [1]
map each column to its own vector first, with periodic functions of learned frequencies
(PLR) or piecewise-linear encodings of quantile bins (PLE). TabR [2] added the light
variant of PLR, TabM [3] the version "B" of PLE, now the defaults of the authors. A
distribution head on top is unchanged; it gets a better backbone.

Goal: the five public modules of `rtdl_num_embeddings` in `kleros.layers`, with the same
numbers, exportable to ONNX and `.pt2`, and following the Kleros rules (keyword-only
arguments, exact shapes, errors that name the fix, `state_dict` persistence, §8 numerics).

## Decisions

- **D1 — Placement.** Files in `src/kleros/layers/embeddings/`, names re-exported flat from
  `kleros.layers` (§4.0: one import path per name, as for spectral layers); commit scope
  `embeddings`. Rejected: a public `kleros.layers.embeddings.*` path (a first exception to
  §4.0); a `preprocessing` group (four of the five modules have trained weights, and §7
  already keeps standardisation inside the heads); a new top-level namespace (§4.0 reserves
  those for new kinds of components; these are layers).
- **D2 — Names.** The classes keep their names. Arguments follow Kleros: `num_features`,
  `embedding_dim` (as `nn.Embedding`), `num_frequencies`, `num_bins`;
  `frequency_init_scale`, `lite`, `activation`, `version` unchanged. `get_output_shape()`
  becomes the attribute `output_shape`. Parameter names are those of upstream
  (`weight`, `periodic.weight`, `linear.weight`, `linear0.bias`, ...), so its weights load.
- **D3 — Bins in buffers.** Upstream passes `bins` to the constructor, so buffer shapes and
  even `state_dict` keys (`single_bin_mask` may be `None`) depend on the data: a trained
  model cannot be rebuilt without its bins. Here the constructor fixes `num_bins` and
  `estimate_bins_(x_train)` writes `bin_edges` `[F, num_bins + 1]`, `bin_counts` `[F]` and
  `bins_estimated` into persistent buffers; the affine map and clamp bounds are derived,
  non-persistent, and rebuilt in `_load_from_state_dict`. A fresh layer loads a trained one
  (§15). Same pattern as `estimate_target_stats_` and `init_inducing_`.
- **D4 — Quantile bins only.** The default of upstream and the only kind TabM uses (0 of
  12,960 experiment configs set `tree_kwargs`). No scikit-learn dependency, now or later:
  if target-aware bins are ever added, the layer will accept edges computed by another
  library, not fit trees itself.
- **D5 — Quantiles.** Sort in float64 and interpolate linearly between order statistics with
  `torch.lerp`: the values of `torch.quantile`, without its limit of 2²⁴ elements (upstream
  warns and asks the user to subsample). Levels in float64 (upstream: float32 `linspace`).
  Cast to the buffer dtype, then merge equal edges, so no zero-width bin appears after the
  cast.
- **D6 — Encoding.** Centred offset `(x − b_{t−1}) · (1 / w_t)` instead of upstream's
  `x · (1/w) − b/w`, which cancels the digits of `x` when `|b|/w` is large (§8: edges near
  2.5e5 and bins 0.3 wide lose 1/16 of a bin in float32). Clamps by `max`/`min` with
  per-component bounds `[−∞ or 0, 1 or +∞]`, one graph for every feature, including
  single-bin features. Padding components are kept in `PiecewiseLinearEncoding`'s output,
  `[B..., F · num_bins]`, so that its size is fixed (upstream drops them with a boolean
  mask, which also limits it to 2-D inputs and exports as `NonZero`).
- **D7 — Precision.** Periodic phases, cosines and sines, and piecewise-linear offsets in
  `promote_types(x, weights or buffers, float32)` with autocast off (bfloat16 rounds a phase
  near 100 to a multiple of 0.5); the result is cast to the dtype of the next weights.
- **D8 — Shapes.** Any batch shape `[B..., F]`; the per-feature linear layer is one broadcast
  `matmul` (upstream: exactly one batch dim). The last dim must equal `num_features`.
- **D9 — Defaults.** `PiecewiseLinearEmbeddings(version="B", activation=False)`: the authors'
  recommendation and TabM's defaults. Upstream defaults to `"A"` with a warning only for
  backward compatibility, which Kleros does not need before its first release.
- **D10 — Missing bins.** `forward` raises `ValueError` until bins are estimated or loaded,
  through a Python mirror of `bins_estimated` (no tensor read, so `torch.compile` and
  `torch.export` are unaffected); exports fail the same way. A single-bin feature warns, as
  upstream does.

## Verification

- **Parity with upstream** (float64, weights copied through the shared names; 4 features
  with a 2.5e5 offset, 5 values, a skewed and a single-bin column; 2, 7 and 48 bins):
  `LinearEmbeddings`, `LinearReLUEmbeddings` and the three `PeriodicEmbeddings` variants are
  bitwise equal; bin counts and edges are equal; the encoding and both versions of the
  embeddings agree to 1e-14 relative (the centred offset). `tests/layers/embeddings/
  test_embeddings_upstream.py` repeats this when `rtdl_num_embeddings` is installed.
- **Explicit references** (always run): equation 1 of the paper per feature, the periodic
  map per feature, `torch.quantile` bins, the float32 cancellation case, `state_dict` into a
  fresh layer, `torch.compile(fullgraph=True)`, gradients, every error.
- **Export**: ONNX and `.pt2` round trips of all seven variants behind an
  `IndependentNormal` head, batch 14 against an example of 4, raw inputs ±40: ONNX within
  5e-7, `.pt2` exact. Ops: `Sub`, `Mul`, `Max`, `Min`, `MatMul`, `Cos`, `Sin`, `Concat`.
- **Gallery** (`plot_numerical_embeddings.py`, seed 0, early stopping on validation NLL):
  test NLL 0.96 (plain MLP), 0.29 (`LinearReLUEmbeddings`), 0.35 (`PeriodicEmbeddings`,
  lite), 0.23 (`PiecewiseLinearEmbeddings`); oracle 0.13. Over three seeds PLE was best and
  most stable (0.24–0.26) and stopped earliest.

## Out of scope

Tree-based bins (D4), TabM and BatchEnsemble, embeddings of categorical columns, the
noisy-quantile preprocessing of the TabM experiments (a data pipeline step).

## References

1. Y. Gorishniy, I. Rubachev, A. Babenko. On embeddings for numerical features in tabular
   deep learning. NeurIPS 2022. arXiv:2203.05556
2. Y. Gorishniy et al. TabR: Tabular deep learning meets nearest neighbors. ICLR 2024.
   arXiv:2307.14338
3. Y. Gorishniy, A. Kotelnikov, A. Babenko. TabM: Advancing tabular deep learning with
   parameter-efficient ensembling. ICLR 2025. arXiv:2410.24210
