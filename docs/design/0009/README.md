# Prototypes of design 0009

Code written to measure design 0009 (appendices A, B and C), not library code. `proto.py` holds
the candidate methods next to the methods of kleros 0.6.0, which it calls unchanged. Run from
this folder with the repository's environment.

| Script | Measures | Output |
|---|---|---|
| `proto.py` | candidates: block sums of the series, continued fraction for `betainc`, split `gammainc`, safeguarded Newton with starts and implicit gradients | — |
| `accuracy.py` | A1–A5: `betainc`, `gammainc`, `log_gammainc_pair`, beta and gamma quantiles, gradients, against scipy | `results/accuracy.json` |
| `cost.py` | B: latency (eager, `.pt2`, onnxruntime) at N = 1, 256, 16384, peak memory per element, exported graph size; one thread, one process per measurement | `results/cost.json` (candidates, on 0.6.0), `results/cost-library.json` (block sizes), `results/cost-library-final.json` |
| `library.py` | C: appendix A on the library code against kleros 0.6.0, in one process | `results/library.json` |
| `halley.py` | A6, B6 (D8): the library's Halley steps against Newton prototypes, accuracy on two grids and eager latency | `results/halley.json` |

`proto.py` and `accuracy.py` compare candidates with kleros 0.6.0, so they run on its
sources; `library.py` loads them itself under the name `kleros_060`:

```bash
git archive v0.6.0 src | tar -x -C /tmp/kleros-0.6.0       # once
PYTHONPATH=/tmp/kleros-0.6.0/src ../../../.venv/bin/python accuracy.py results/accuracy.json 10 6
PYTHONPATH=/tmp/kleros-0.6.0/src ../../../.venv/bin/python cost.py results/cost.json  # idle machine
../../../.venv/bin/python cost.py results/cost-library.json library library-b128 library-b256
../../../.venv/bin/python cost.py results/cost-library-final.json library
../../../.venv/bin/python library.py results/library.json /tmp/kleros-0.6.0/src
../../../.venv/bin/python halley.py results/halley.json
```

`results/cost-library.json` (the block sizes of B2) was measured with ten Newton steps for
the beta quantile, before D8; rerunning its command now measures the Halley steps.
