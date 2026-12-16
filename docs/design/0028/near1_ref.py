import json, itertools, mpmath as mp, ref, sys
mp.mp.dps = 40
out = []
for e in [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6]:
    for b in [0.0, 1e-4, 1e-3, 1e-2, 3e-2]:
        for se, sb in itertools.product([-1, 1], [-1, 1]):
            if b == 0 and sb < 0: continue
            for x in [0.0, 0.4, -1.3, 3.0, -9.0, 40.0, -300.0]:
                a, bb = 1 + se * e, sb * b
                lp = float(mp.log(ref.pdf(a, bb, x)))
                F = ref.cdf(a, bb, x)
                out.append(dict(a=a, b=bb, x=x, lp=lp, cdf=float(F), sf=float(1 - F)))
    print(e, len(out), file=sys.stderr, flush=True)
json.dump(out, open('near1_ref.json', 'w'))
