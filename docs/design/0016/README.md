# Prototypes of design 0016

Code written to measure design 0016, not library code. `proto.py` holds the closed-form
posterior of `VariationalRegressionNormal` (`fit_vll`) and of `SparseGPRegressionNormal`
(`fit_gp`), written against the library's heads, and checks that the gradient of the
bound with respect to every posterior parameter vanishes after the fit. `experiments.py`
imports the installed `kleros`. Run from this folder with the repository's environment.

| Script | Measures | Output |
|---|---|---|
| `proto.py` | the optimum: 14 configurations (dense and diagonal, shared and per output, `kl_weight`, masked targets, EM for the noise, both kernels) | — |
| `experiments.py fixed` | A: fixed features (random Fourier features, a sparse GP on raw inputs); Adam on the head against the closed form, by steps and learning rate | `results/fixed.json` |
| `experiments.py joint` | B: a backbone trained with the head by Adam, then refitted, refitted with the noise, or refitted every epoch | `results/joint.json` |
| `experiments.py numerics` | N: float32 features, up to 10⁶ rows, `kl_weight=1e-3`, dead and nearly duplicate features; float32 statistics and solve | `results/numerics.json` |

```bash
../../../.venv/bin/python proto.py
../../../.venv/bin/python -W ignore experiments.py fixed --seeds 5     # about 15 minutes
../../../.venv/bin/python -W ignore experiments.py joint --seeds 5     # about 3 minutes
../../../.venv/bin/python -W ignore experiments.py numerics --seeds 3  # about 5 minutes
```
