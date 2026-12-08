# Prototypes of design 0012

Code written to measure design 0012 (appendices A to D), not library code. `proto.py` holds
the candidate maps that the design compares. Run from this folder with the repository's
environment.

| Script | Measures | Output |
|---|---|---|
| `proto.py` | the candidate maps: a cosine and a sine per frequency or one cosine with a random phase, outputs of norm 1 or of order 1 each, a fixed or a trained lengthscale, with or without a centre | — |
| `accuracy.py` | A1: the error of the kernel estimate of both forms. A2: the float32 error of an output far from 0, centred or not | `results/accuracy.json` |
| `fit.py` | B1–B3: a variational head on the features against a sparse GP head, on raw inputs in one and eight dims and behind a spectral backbone | `results/fit.json` |
| `convergence.py` | C: learning rate, steps, batch and covariance of the head on fixed features, for both scalings | `results/convergence.json` |
| `limits.py` | L1: least squares against the exact posterior, and its spread beyond the data, by the number of outputs and of rows. L2: the exact posterior on the features of B1 | `results/limits.json` |

```bash
../../../.venv/bin/python accuracy.py results/accuracy.json
../../../.venv/bin/python fit.py results/fit.json            # about 25 minutes
../../../.venv/bin/python fit.py results/fit.json B3         # one task; delete an entry to redo it
../../../.venv/bin/python convergence.py results/convergence.json
../../../.venv/bin/python limits.py results/limits.json
```

`fit.py` and `convergence.py` import the installed `kleros` for the heads.
