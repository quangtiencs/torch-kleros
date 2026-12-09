# Prototypes of design 0014

Code written to measure design 0014 (appendices A, N, B and C), not library code.
`proto.py` holds the candidate kernels, the independent and orthogonal frequency draws,
and the library's sparse GP heads with the kernel swapped. Run from this folder with the
repository's environment; `fit.py` and `ood.py` import the installed `kleros` for the
heads and the layers.

| Script | Measures | Output |
|---|---|---|
| `proto.py` | the three kernels, the frequency draws, `GPReg` and `GPCls` | — |
| `accuracy.py` | A1: error of the kernel estimate, independent against orthogonal frequencies, by kernel, input dims, outputs and distance. A2: outputs needed for a given error | `results/accuracy.json` |
| `numerics.py` | N1: gradients on an inducing point, with and without the floor. N2: float32 against float64. N3: condition number of `K_ZZ` | `results/numerics.json` |
| `fit.py` | B1–B6: sparse GP heads and random features of each kernel on raw inputs and behind a spectral backbone; `SEEDS=10` for more seeds | `results/fit_B*.json` |
| `ood.py` | C: AUROC of `ood_score` and of the entropy of the classification head on the 2-D blobs of design 0006, G2 | `results/ood.json`, `results/ood_10seeds.json` |

```bash
../../../.venv/bin/python accuracy.py results/accuracy.json            # about 5 minutes
../../../.venv/bin/python numerics.py results/numerics.json
../../../.venv/bin/python fit.py results/fit_B4.json 1 B4             # one task per process
SEEDS=10 ../../../.venv/bin/python fit.py results/fit_B6_10seeds.json 3 "B6 toy backbone"
SEEDS=10 ../../../.venv/bin/python ood.py results/ood_10seeds.json
```

B5 reads the IHDP replications from `~/.cache/kleros/IHDP/ihdp_npci_{1,2,3}.csv`, as
design 0006, G4.
