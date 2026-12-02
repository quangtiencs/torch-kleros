# Prototypes of design 0006

Code written to measure design 0006 (appendix A), not library code. Pure torch for the GP
head (`sgp.py`); `kleros` 0.5.0 only for the baselines. Run from this folder with the
repository's environment, for example `../../../.venv/bin/python g1.py results/g1.json`.

| Script | Measures | Output |
|---|---|---|
| `sgp.py` | sparse GP head, soft spectral norm, FC-ResNet, losses (Jensen, delta, Monte Carlo), AUROC, ECE | — |
| `g1.py` | G1, DUE toy regression | `results/g1.json` |
| `g2.py` | G2, 2-D blobs, OOD outside and between classes | `results/g2.json` |
| `g3.py` | G3, MNIST against FashionMNIST; `g3.py out.json threads kinds [sn_only]` runs the ablations | `results/g3.json`, `results/g3_ablation.jsonl`, `results/g3_round2.jsonl` |
| `gda_on_gp.py` | post-hoc GDA on the GP head's features | printed (in appendix A) |
| `g4.py` | G4, IHDP under covariate shift | `results/g4.json` |
| `g5.py` | G5, `M` × initialisation; `g5.py out.json threads {g2,g3}` | `results/g5_g2.json`, `results/g5_g3.json` |
| `p.py`, `p1b.py` | P1–P4: float32 accuracy, MPS, cost, mean-field error; distance forms | `results/p.json`, printed |

Data are read from `~/.cache/kleros`: `MNIST/raw` and `FashionMNIST/raw` (IDX files) and
`IHDP/ihdp_npci_{1..5}.csv` (CEVAE replications: treatment, factual and counterfactual
outcomes, `mu0`, `mu1`, then 25 covariates).
