# 0017 — A histogram head

- **Status**: accepted; amended by design 0032 (quantile edges, tails, the buffer `edges`)
- **Prototypes**: measured (appendix A, code in `0017/histogram.py`, results in
  `0017/results/histogram.csv`); the library in "As implemented"; the follow-up on moving targets in `0017/moving_targets.py`,
  results in `0017/results/moving_targets.csv`
- **Date**: proposed 2026-12-10, accepted 2026-12-11
- **Source**: Imani and White [1] (the histogram loss), Farebrother et al. [2] (HL-Gauss
  and two-hot targets at scale)
- **Amends**: adds a head (`SPEC.md` §13) and its rows in the README, the Agent Skill,
  `TECHNIQUES.md` and the head evaluation

A network can learn a scalar by classification: split a fixed range into bins, predict a
softmax over them, and train with the cross-entropy. The prediction is a histogram, a
density that is constant within each bin. The cross-entropy has bounded gradients, and the
softmax represents several modes and any skew without a choice of family. [2] reports
that it trains more stably than the squared error when the targets are noisy and move
during training, for example targets that the model computes from its own predictions, and
that it scales better with the size of the network.

The user asked for the head on 2026-12-10, for targets of that kind, after the
measurements below showed that on ordinary supervised regression it does not beat
`IndependentMixtureNormal` or `IndependentSplineQuantile`.

## Training targets

The head's density is exact; only the target of the cross-entropy differs.

| Target | Mass on the bins | Minimiser |
|---|---|---|
| `"none"` | the bin that contains `y` | the histogram of `p(y \| x)`: proper |
| `"two_hot"` [2] | the two bins whose centres surround `y`, so that the target's mean is `y` | `p(y \| x)` smoothed by a triangle one bin wide |
| `"gaussian"` [1, 2] (HL-Gauss) | the mass of `N(y, sigma^2)` in each bin, `sigma` a multiple of the bin width | `p(y \| x)` smoothed by `N(0, sigma^2)`: wider by about `sigma^2` in variance |

The smoothed targets are not proper: the predicted distribution is too wide by about the
smoothing. Near the ends of the range a smoothed target loses mass outside it and its mean
moves inwards.

## What the measurements say

Six synthetic tasks, one input, 4000 training rows, a 3 × 128 SiLU MLP, Adam, 5 seeds,
early stopping on the validation NLL (appendix A).

1. **Against the heads of kleros it brings nothing on supervised regression.** Its CRPS
   equals that of `IndependentSplineQuantile` within 0.002 on four tasks, and
   `IndependentMixtureNormal` has the best NLL on four tasks of six, the one with 5 %
   corrupted targets included. The error of its mean is larger on every task.
2. **Its resolution has a floor.** With noise far below the bin width (`sharp`), its CRPS
   is 50 % above that of `IndependentNormal`.
3. **Smoothing helps the NLL, as a regulariser.** With the exact target the head overfits
   early (best validation at 1000 to 2500 steps). The Gaussian target at 0.75 bin widths
   lowers the test NLL on four tasks (for example 0.296 to 0.250 on `bimodal`, 0.325 to
   0.260 on `skewed`) at an equal CRPS. 0.5 bin widths does a little less; two-hot lies
   between the exact and the Gaussian target.
4. **Smoothing costs calibration where the data are sharp.** With 5 % corrupted targets
   or tiny noise, the 90 % intervals of the Gaussian target cover 99.7 to 100 % of the test
   rows, and the CRPS of `outliers` rises by 4 to 11 %. With 32 bins the intervals are too
   wide on every task (93 to 95 %).
5. **More bins overfit sooner.** 128 bins with the exact target stops at 1000 to 1500
   steps on 4000 rows; with the Gaussian target it trains as long as 64 bins.

## Proposal

- **D1.** `kleros.layers.IndependentHistogram(*, bounds=None, num_bins=64, event_shape=(),
  target_smoothing="gaussian", smoothing_width=0.75)`. `bounds` is `(low, high)`, floats
  or tensors of shape `event_shape`, or `"auto"` (Q4); `None` raises and names both. The
  bins are uniform. (Proposed as two arguments `low`, `high`; merged at acceptance.) Its distribution parameter is
  `logits`, of shape `(*batch_shape, *event_shape, num_bins)`, with `probs=` accepted by
  `init_bias_` as for `IndependentCategorical`. No standardisation: the range fixes the
  units.
- **D2.** Summaries in closed form: `mean`, `stddev`, `cdf`, `quantiles` (piecewise linear
  inverse, ONNX-safe through a cumulative sum and comparisons), `crps` (the integral of
  the squared CDF difference, bin by bin). `sample` draws a bin, then a uniform point in
  it; no `rsample`.
- **D3.** `log_prob` is exact: `log p_k - log w_k` inside the range, `-inf` outside.
  `train_nll`, which `NLLLoss` calls, is the cross-entropy with the target of
  `target_smoothing`, plus `log w_k`, so that with `"none"` it equals `-log_prob`.
- **D4.** Targets outside `[low, high]` are clamped into it by `train_nll`, as in [2], and
  the loss warns once (SPEC §10) with the share of such targets; `log_prob` stays exact.
- **D5.** Default `target_smoothing="gaussian"`, `smoothing_width=0.75`: the best test NLL
  in four tasks of six (finding 3) and the default of [2]. The Notes state the cost
  (finding 4) and that `"none"` is the proper choice for calibrated intervals.
- **D6.** Docs state the general problem: targets that are noisy, or that move during
  training. A user guide section with findings 1 to 5 and the limits (a fixed range, the
  resolution floor, the size of `proj` growing with `num_bins`).

## Questions

| # | Question | Proposed answer |
|---|---|---|
| Q1 | Name and arguments of D1? | as D1 |
| Q2 | Default target? | `"gaussian"` at 0.75 bin widths (D5) |
| Q3 | Targets outside the range? | clamped in training, a one-time warning; `-inf` in `log_prob` (D4) |
| Q4 | A helper that sets `low` and `high` from the data? | no; the caller knows the range of its targets. **Changed at acceptance**: `bounds="auto"` and `estimate_target_stats_` |

## Decision

Accepted on 2026-12-11, Q1 to Q3 as proposed: "Mình đồng ý." The user changed Q4 and D1:
`low` and `high` become one argument, `bounds`; `"auto"` computes it from the data, and
`None` raises so that the caller must choose `"auto"` or pass `(low, high)`.

## As implemented

- `src/kleros/layers/heads/histogram.py`. `low` and `high` are float32 buffers of shape
  `event_shape`, saved in the `state_dict` and in the exports. `bounds="auto"` leaves them
  at NaN; `estimate_target_stats_(y, mask)` sets them to the range of the observed targets
  widened by 5 % of it on each side (so that a target slightly beyond the training range
  keeps a finite density), ignoring NaNs and masked entries. Before that, `forward` and
  every method raise `RuntimeError` naming the fix; the check is a Python flag, so
  `torch.compile(fullgraph=True)` traces the head, and a `load_state_dict` post-hook sets
  the flag when the loaded bounds are finite. With fixed bounds `estimate_target_stats_`
  raises `TypeError`, as for every head without a role.
- `train_nll` clamps `y` into `[low, high]`, then computes the cross-entropy with the
  chosen target plus `log w`: `"none"` equals `-log_prob` (the contract tests run with
  it), `"two_hot"` splits between the centres, `"gaussian"` takes differences of `ndtr`
  at the edges in bin units, normalised. The first-batch warning (SPEC §10) counts the
  observed targets outside the bounds.
- Closed forms in bin units `u = (y − low)/w`: cdf, quantiles (the first bin whose
  cumulative mass reaches the level, by a comparison and a sum, then linear; samples use
  the same inverse), mean, the variance around the mean, the CRPS as a sum of
  non-negative terms per bin with the survival function from a reversed cumulative sum,
  and the categorical KL. They match a float64 reference written bin by bin
  (`tests/layers/heads/cases.py`) and the integral definition of the CRPS
  (`test_crps.py`).
- Head evaluation (`IndependentHistogram`, 32 bins on `[-3, 3]`, `target_smoothing="none"`
  so that the excess NLL can reach 0): **stable**, finite losses and gradients at raw
  ×30, float32 errors of `log_prob` 2e-7 and of the quantiles 2e-6. Convergence
  **slow**: two seeds of three remove 90 % of the excess within 125 steps; about
  0.05 nats remain, the estimation error of 32 probabilities per input, and the excess
  grows again after 500 steps (overfitting, finding 5); the third seed stays at 0.054
  against a threshold of 0.042. ONNX graph: 58 nodes.

## Follow-up: targets that move during training (2026-12-12)

The measurements above use fixed targets. The claim of [2] is about targets that move:
targets computed from the model's own predictions. `0017/moving_targets.py` learns the
solution of the fixed-point equation `V(x) = E[r(x) + γ V(x')]` on a circle, from noisy
samples `y = r + γ · mean(x')`, where `mean(x')` is the prediction of a copy of the model
refreshed every 50 steps. The exact `V` comes from the same equation solved on a grid.
Settings: γ ∈ {0.9, 0.97}, noise of `r` Gaussian (`0.5 ε`) or heavy-tailed (`0.3 t₃`),
Adam at 1e-3 and 3e-3, 5 seeds, 4000 steps of 256 rows, an MLP of two layers of 64
units. The heads are `IndependentNormal` and `IndependentHistogram` (64 bins) with each
training target, all trained with `NLLLoss`; both get their statistics from the same
4000 targets computed with the exact `V`. The metric is the RMSE of the predicted mean
against `V` on the grid. The table gives the median, over the 20 runs of each noise, of
the RMSE of the histogram divided by that of the normal head in the same run, and in
parentheses the runs where the histogram is more accurate.

| Noise | Step | `"gaussian"` | `"two_hot"` | `"none"` | `"gaussian"`, bounds at the 0.5 % and 99.5 % quantiles |
|---|---|---|---|---|---|
| Gaussian | 250 | 0.80 (20/20) | 0.78 (20/20) | 0.78 (20/20) | 0.63 (20/20) |
| Gaussian | 1000 | 0.71 (15/20) | 0.72 (17/20) | 0.73 (17/20) | 0.49 (20/20) |
| Gaussian | 4000 | 0.73 (19/20) | 0.68 (19/20) | 0.69 (19/20) | 0.69 (20/20) |
| heavy-tailed | 250 | 1.33 (2/20) | 1.29 (2/20) | 1.27 (2/20) | 0.74 (20/20) |
| heavy-tailed | 1000 | 1.54 (3/20) | 1.55 (3/20) | 1.48 (2/20) | 0.62 (18/20) |
| heavy-tailed | 4000 | 0.70 (13/20) | 0.66 (14/20) | 0.68 (14/20) | 0.54 (19/20) |

1. **No run diverged**, with either head. With standardisation and Adam the normal head
   is stable in this regime; what differs is accuracy, not stability.
2. **The histogram learns the moving target more accurately**: 20 to 30 % lower RMSE
   with Gaussian noise, at every checkpoint, in 15 to 20 runs of 20.
3. **`bounds="auto"` is the weak point under heavy tails.** The range of 4000
   heavy-tailed targets is 1.5 to 6 times that of the Gaussian ones (bins of 0.16 to
   0.58 against 0.10), so most bins hold rare values and the histogram is 30 to 50 %
   *less* accurate than the normal head for the first 1000 steps; it catches up by 4000.
   Bounds at the 0.5 % and 99.5 % quantiles of the same targets make it the most
   accurate configuration everywhere (0.49 to 0.74), at the price of the 1 % of targets
   clamped in training and of `log_prob = -inf` for test targets beyond the bounds.
4. **The training target barely matters here**: `"none"`, `"two_hot"` and `"gaussian"`
   are within a few percent of each other. The default stays `"gaussian"` (decided on
   the supervised tasks above, finding 3); this setting gives no reason to change it.

Decided on 2026-12-12: `estimate_target_stats_(y, robust=True)` sets `bounds="auto"` at
the 0.5 % and 99.5 % quantiles, with no margin, the configuration measured here; the
default stays the range widened by 5 %. It raised `TypeError` before.

The regime is small: one input dimension, a few thousand steps, no target network
beyond the copy. It shows the mechanism (bounded gradients, a mean that does not chase
the noise), not the size of the gain at scale.

## References

1. E. Imani, M. White. Improving regression performance with distributional losses. ICML
   2018. arXiv:1806.04613
2. J. Farebrother et al. Stop regressing: training value functions via classification for
   scalable deep RL. ICML 2024. arXiv:2403.03950

## Appendix A — Measurements (`0017/histogram.py`)

The script's docstring defines the tasks. Bins span the range of the training targets,
widened by 5 % on each side. Medians over 5 seeds at the step with the best validation
score; CRPS on all test rows, NLL (in parentheses) on the test rows inside the training
range, the same rows for every model.

| Task | Normal | Mixture (5) | Spline | Hist 64, none | Hist 64, two-hot | Hist 64, Gauss 0.5 | Hist 64, Gauss 0.75 |
|---|---|---|---|---|---|---|---|
| `hetero` | .1697 (.130) | .1701 (.135) | .1697 (.173) | .1710 (.201) | .1711 (.178) | .1707 (.167) | .1706 (.161) |
| `heavy` | .2566 (.714) | .2501 (.583) | .2503 (.604) | .2510 (.658) | .2507 (.639) | .2506 (.627) | .2507 (.617) |
| `bimodal` | .6089 (1.366) | .5443 (.227) | .5443 (.384) | .5463 (.296) | .5469 (.275) | .5466 (.259) | .5457 (.250) |
| `skewed` | .1933 (.392) | .1896 (.231) | .1901 (.235) | .1913 (.325) | .1911 (.293) | .1901 (.269) | .1901 (.260) |
| `outliers` | .1822 (.622) | .0590 (−.824) | .0612 (−.583) | .0633 (−.653) | .0635 (−.663) | .0656 (−.610) | .0704 (−.502) |
| `sharp` | .0059 (−3.13) | .0060 (−3.11) | .0060 (−3.03) | .0088 (−2.54) | .0082 (−2.60) | .0086 (−2.55) | .0094 (−2.41) |

90 % coverage of the Gaussian target at 0.75 bin widths: 0.91, 0.91, 0.91, 0.92, 1.00,
1.00 in the order of the table; of the exact target: 0.91, 0.90, 0.90, 0.91, 0.98, 0.98.
With 32 bins and the Gaussian target: 0.93, 0.94, 0.95, 0.94, 1.00, 1.00.
