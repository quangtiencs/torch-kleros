"""G5 — M x init sweep for the design GP (Jensen, shared), with soft spectral norm."""
import json, sys
import torch
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
import g2, g3

out = []
which = sys.argv[3] if len(sys.argv) > 3 else "g2"
data = g3.load() if which == "g3" else None
for M in (10, 50, 200):
    for init in ("random", "kmeans"):
        for seed in range(3 if which == "g2" else 2):
            if which == "g2":
                r = g2.run("gp_design", 0.8, True, seed, M=M, init=init)
            else:
                r = g3.run("gp_design", True, seed, M=M, init=init, epochs=15, data=data)
            r["task"] = which
            print(json.dumps(r), flush=True)
            out.append(r)
json.dump(out, open(sys.argv[1], "w"), indent=1)
