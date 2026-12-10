# 0015 — Which optimizer to recommend

- **Status**: accepted
- **Prototypes**: measured (appendices A to C, code in `0015/`)
- **Date**: proposed and accepted 2026-12-10
- **Source**: AdamW, Loshchilov and Hutter [1]; Lion, Chen et al. [2]; Schedule-Free
  AdamW, Defazio et al. [3]; Muon as in `torch.optim.Muon` [4]. Lion and Schedule-Free
  AdamW are written out in `0015/optimizers.py` from their papers; no code is taken from
  another library
- **Amends**: the user guide's training page and the Agent Skill (a section on weight
  decay); no code, no example and no benchmark changes

kleros ships no optimizer, but every text that trains a model picks one: the README, the
user guide, 28 of the 31 gallery scripts, the Agent Skill and the head benchmark use
`torch.optim.Adam`; three gallery scripts use `AdamW`. The user proposed on 2026-12-10 to
make `AdamW` the default and to try Muon, Lion and other optimizers worth trying.

Weight decay is the part that concerns kleros. `AdamW(model.parameters())` decays every
parameter by `lr * weight_decay` per step, `weight_decay=0.01` by default, and kleros
layers own parameters whose value 0 is not neutral: the posterior of the Bayesian modules
and of the last-layer heads (`weight_rho`, `scale_tril_raw`, `noise_rho`), the inducing
points and lengthscale of the sparse GP heads and of `RandomFourierFeatures`, the
`cutpoints_raw` of `IndependentOrdinalLogistic` and the `df_raw` of
`IndependentStudentTLearnedDf`. For a posterior, decay also adds to the KL term that the
ELBO already contains.

## Configurations

All use the learning rate their sweep chose (appendix A).

| Name | Optimizer |
|---|---|
| `adam` | `Adam(model.parameters(), lr=3e-3)`, what the texts use today |
| `adamw_all` | `AdamW(model.parameters(), lr=3e-3)`, default `weight_decay=0.01` |
| `adamw_all_0.1` | the same with `weight_decay=0.1` |
| `adamw_groups` | `AdamW`, `weight_decay=0.1` on the weight matrices of plain `nn.Linear` layers only |
| `muon` | `torch.optim.Muon` (`adjust_lr_fn="match_rms_adamw"`) on the hidden matrices, `adamw_groups` on the rest |
| `lion` | Lion, `lr=1e-3`, `weight_decay=1.0` on plain matrices only |
| `sf_adamw` | Schedule-Free AdamW, `lr=1e-2`, 100 warm-up steps, groups as `adamw_groups`, evaluated at its averaged iterate |

## What the measurements say

1. **`AdamW` with its default decay is `Adam` on these tasks.** Over the 56 heads the
   median ratio of the excess loss to `adam`'s is 1.01 after 2000 steps, and nothing a
   kleros layer owns moves measurably in 5000 steps: the learned `df`, the cutpoint gaps,
   the posterior noise and the sparse GP's out-of-range AUROC match `adam` (appendix C).
   This holds in the regime measured, not in general: the decay shrinks a parameter by
   about `lr * weight_decay * steps`, 0.15 here (5000 steps at `3e-3`, 4000 to 8000
   rows). A longer run or a smaller dataset, where the data pull less against the decay,
   lies further along the scale that finding 2 shows the end of.
2. **A larger decay on everything harms Bayesian networks.** With `weight_decay=0.1` on
   every parameter, a network of `BayesianLinear` layers reaches a test NLL of −0.006
   instead of −0.149: decay pulls `weight_rho` and the posterior means towards 0. The same
   decay restricted to plain `nn.Linear` matrices leaves the Bayesian network as `adam`
   trains it. A text that raises `weight_decay` therefore needs parameter groups.
3. **Decaying the backbone costs on these tasks.** `weight_decay=0.1`, on everything or on
   the plain matrices only, raises the median excess loss by 14 % and is worse than
   `adam` on 23 to 25 heads. The tasks have 8000 rows and no overfitting to prevent.
4. **Schedule-Free AdamW trains best and most steadily.** At `lr=1e-2` its median excess
   loss is 0.79 times `adam`'s (0.82 after 500 steps), better on 30 heads and worse on 3
   (the Weibull pair and `InverseWishart`, by 0.01 to 0.03 nats). Its test loss almost
   never rises during training: no run in 168 rose above its running minimum by more than
   10 % of the initial excess, against 14 for `adam` (appendix B). At `lr=3e-2` it is
   faster still (0.72) but 3 runs rise. It also gives the best NLL of the variational last
   layer, of the Bayesian network and of the learned-`df` Student's t.
5. **Muon helps a little, where it applies.** 0.88 times `adam`'s excess, better on 16
   heads, worse on 2, with fewer rises (5 runs). Muon acts only on hidden matrices: one
   64 × 64 matrix in the benchmark's network, none in a fully Bayesian network.
6. **Lion brings nothing here.** Median ratio 0.99, worse than `adam` on 12 heads and
   slower over the first 500 steps (1.11).
7. **The epistemic spread of a variational last layer far from the data depends on the
   optimizer.** At `x = 4`, two units outside the training range, `epistemic_stddev` is
   0.66 after `adam`, 0.51 after `adamw_all`, 0.32 after `muon`, 0.16 after `sf_adamw`.
   The head's posterior is the same kind in all; the backbone's features extrapolate
   differently. This is the known limit of last-layer uncertainty on an unconstrained
   backbone (designs 0002, 0006), not a property of the optimizer to optimise.

## Decision

The first proposal made `AdamW` the default of every text, on finding 1. The user
objected that finding 1 depends on the data measured, and that the structural argument
(decay pulls parameters towards a 0 that is not neutral for them) still stands. A
mechanism outranks one synthetic benchmark: the texts keep `Adam`, which is safe in every
regime, and the user guide states the hazard.

- **D1.** The README, the user guide, the gallery, the Agent Skill and the benchmark keep
  `torch.optim.Adam`. The three gallery scripts that use `AdamW` (numerical embeddings,
  spectral layers, TabM) keep it: they decay feature layers, which own no posterior and
  no distribution parameter, lightly (`lr * weight_decay * steps` at most 0.06).
- **D2.** The user guide's training page (`training-weight-decay`) and the Agent Skill say,
  with the numbers of findings 1 and 2, that weight decay must leave out the parameters
  of kleros layers: posteriors, inducing points and lengthscales, cutpoints, a learned
  `df`. They show the parameter groups: decay the weight matrices of plain torch layers,
  nothing else.
- **D3.** Schedule-Free AdamW [3] is mentioned in this record only. It trained best
  (finding 4), but it decays as well, it narrowed the epistemic spread far from the data
  the most (finding 7), it needs a package, and a model saved or exported without
  `optimizer.eval()` serves the interpolation `y` instead of the average `x`, silently.
- **D4.** Muon and Lion are mentioned in this record only.
- **D5.** No helper that builds the parameter groups (AGENTS.md "Scope"); a later design
  if users ask. No benchmark rerun.

## Questions

Decided by the user on 2026-12-10 ("Mình đồng ý Q1-Q4").

| # | Question | Decision |
|---|---|---|
| Q1 | `AdamW` as the default of every text? | no, `Adam` stays (D1) |
| Q2 | Recommend Schedule-Free AdamW in the user guide? | no, this record only (D3) |
| Q3 | A helper that builds the parameter groups? | no, the recipe in the user guide (D2, D5) |
| Q4 | Rerun the benchmark with `AdamW`? | no (D5) |

## References

1. I. Loshchilov, F. Hutter. Decoupled weight decay regularization. ICLR 2019.
   arXiv:1711.05101
2. X. Chen, C. Liang, D. Huang, E. Real, K. Wang, Y. Liu, H. Pham, X. Dong, T. Luong,
   C.-J. Hsieh, Y. Lu, Q. V. Le. Symbolic discovery of optimization algorithms. NeurIPS
   2023. arXiv:2302.06675
3. A. Defazio, X. Yang, H. Mehta, K. Mishchenko, A. Khaled, A. Cutkosky. The road less
   scheduled. NeurIPS 2024. arXiv:2405.15682
4. J. Liu et al. Muon is scalable for LLM training. 2025. arXiv:2502.16982; the
   `match_rms_adamw` scaling of `torch.optim.Muon` comes from it

## Appendix A — Learning-rate sweep (`0015/optimizers.py sweep`)

The task of `benchmarks/evaluate_heads.py` (`convergence`): a student network
(4 → 64 → 64 → head) learns the conditional distribution of a teacher of the same family,
8000 training rows, batch 256, 2000 steps, 3 seeds; the excess test loss over the
teacher's, NLL or CRPS per target element. `adam` at `3e-3` reproduces the benchmark's
curves exactly. 15 heads: Normal, StudentTLearnedDf, Gamma, Beta, MixtureNormal,
NegativeBinomial, OrdinalLogistic, SplineQuantile, MultivariateNormalTriL, Dirichlet,
VonMisesFisher, Wishart, VariationalRegressionNormal, the discriminative variational
classifier and SparseGPRegressionNormal. The rate with the best mean rank wins:

| Configuration | Grid | Chosen |
|---|---|---|
| `adam`, `adamw_*`, `muon` | 1e-3, 3e-3, 1e-2 | 3e-3 |
| `lion` | 1e-4, 3e-4, 1e-3, 3e-3 | 1e-3 |
| `sf_adamw` | 1e-3, 3e-3, 1e-2, 3e-2 | 3e-2 by rank, 1e-2 within noise of it |

## Appendix B — Every head (`0015/optimizers.py full`)

The same task on all 56 heads, 3 seeds. Ratio: median over heads of the median excess
loss over `adam`'s (heads with an `adam` excess above 0.002). Better or worse: by more
than 0.003. Rises: runs whose test loss rose above its running minimum by more than 10 %
of the initial excess. No run failed.

| Configuration | Ratio at 2000 | Ratio at 500 | Better | Worse | Rises (of 168) |
|---|---|---|---|---|---|
| `adam` | 1.00 | 1.00 | — | — | 14 |
| `adamw_all` | 1.01 | 1.01 | 2 | 2 | 11 |
| `adamw_all_0.1` | 1.14 | 1.10 | 1 | 23 | 10 |
| `adamw_groups` | 1.14 | 1.09 | 1 | 25 | 10 |
| `muon` | 0.88 | 0.94 | 16 | 2 | 5 |
| `lion` | 0.99 | 1.11 | 5 | 12 | 9 |
| `sf_adamw`, 1e-2 | 0.79 | 0.82 | 30 | 3 | 0 |
| `sf_adamw`, 3e-2 | 0.72 | 0.55 | 33 | 4 | 3 |

`IndependentJohnsonSU` (an excess of 8 to 25 nats for every optimizer) and seed 0 of
`IndependentWeibull` (1.81 for every optimizer) are hard for all of them; the differences
there are noise.

## Appendix C — What kleros layers own (`0015/special.py`)

5000 steps, batch 256, 4000 training rows, 5 seeds, medians. Data: `y = sin(3x) + noise`,
`x` uniform in `[−2, 2]`; the probe `x = 4` lies outside it.

| Configuration | VLL NLL | VLL noise (0.2) | VLL epistemic at 4 | BNN NLL | GP noise (0.2) | `df` (5) | Gap error |
|---|---|---|---|---|---|---|---|
| `adam` | −0.162 | 0.200 | 0.66 | −0.149 | 0.202 | 4.87 | 0.037 |
| `adamw_all` | −0.161 | 0.201 | 0.51 | −0.148 | 0.202 | 4.85 | 0.034 |
| `adamw_all_0.1` | −0.165 | 0.203 | 0.28 | **−0.006** | 0.206 | 4.73 | 0.048 |
| `adamw_groups` | −0.169 | 0.202 | 0.34 | −0.149 | 0.204 | 4.91 | 0.034 |
| `muon` | −0.172 | 0.201 | 0.32 | −0.149 | 0.201 | 4.91 | 0.029 |
| `lion` | −0.156 | 0.204 | 0.22 | −0.150 | 0.204 | 4.99 | 0.029 |
| `sf_adamw`, 1e-2 | −0.177 | 0.202 | 0.16 | −0.158 | 0.203 | 4.92 | 0.031 |
| `sf_adamw`, 3e-2 | −0.172 | 0.207 | 0.24 | −0.159 | 0.209 | 4.95 | 0.024 |

VLL: `VariationalRegressionNormal` behind a 1 → 64 → 64 MLP. BNN: three `BayesianLinear`
layers and `IndependentNormal`, NLL of the Monte Carlo predictive (64 draws); with no
plain `nn.Linear`, `adamw_groups` and `muon` decay nothing and equal `adam`. GP:
`SparseGPRegressionNormal`; the AUROC of `ood_score` between `[−2, 2]` and `|x| ∈ [3, 6]`
is 1.0 for every configuration, so the task does not separate them. `df`:
`IndependentStudentTLearnedDf` on Student's t noise with 5 degrees of freedom. Gap error:
largest error of the gaps between the cutpoints of `IndependentOrdinalLogistic`.
