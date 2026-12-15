"""Check the library port of option B against proto.py, and rerun R, K1, P, G, C with it.

Run: python port_check.py [D] [R] [K1] [P] [G] [C]

D: the port (head.crps, pairs i <= j) against the prototype (pairs i, j), float64 and
float32, on every regime of P. The other parts are those of proto.py with "grouped
(option B)" replaced by the port; "proto B" keeps the prototype for comparison.
"""

import sys

import torch

import kleros
import proto

F32, F64 = torch.float32, torch.float64
PROTO_B = {f: proto.FORMS[f]["grouped (option B)"] for f in ("laplace", "lognormal")}


def port(family: str):
    heads = {}

    def fn(lg, loc, sc, y):
        key = (loc.shape[-1], loc.dtype)
        if key not in heads:
            make = getattr(kleros.layers, proto.HEAD[family])
            heads[key] = make(num_components=key[0]).to(key[1])
        return heads[key].crps({"logits": lg, "loc": loc, "scale": sc}, y)

    return fn


for fam in ("laplace", "lognormal"):
    proto.FORMS[fam] = {
        "centred": proto.FORMS[fam]["centred"],
        "grouped (option B)": port(fam),
        "proto B": PROTO_B[fam],
        "naive": proto.FORMS[fam]["naive"],
    }


def part_d() -> None:
    print("\n## D: the port (head.crps, pairs i <= j) against the prototype (pairs i, j)")
    print("per regime: largest |port - proto| / max(proto, 1e-3 * spread), float64 / float32;")
    print("rows with a component mean beyond float32 left out of float32; bitwise-equal rows")
    for family in ("laplace", "lognormal"):
        print(f"### {family}")
        for name, (lg, loc, sc, y) in proto.REGIMES[family]().items():
            cells = []
            for dt in (F64, F32):
                args = [v.to(dt) for v in (lg, loc, sc, y)]
                a = proto.FORMS[family]["grouped (option B)"](*args)
                b = PROTO_B[family](*args)
                ok = torch.isfinite(b)
                if family == "lognormal" and dt == F32:
                    ok &= (args[1] + 0.5 * args[2] ** 2).amax(-1) < 88.0
                floor = 1e-3 * proto.spread_of(family, args[1].double(), args[2].double())
                e = proto.rel_err(a[ok], b[ok].double(), floor[ok])
                same = float((a[ok] == b[ok]).double().mean())
                cells.append(f"{float(e.max()):.1e} ({same:.0%} equal)")
            print(f"   {name:42s} " + "  ".join(cells))


PARTS = {"D": part_d, "R": proto.part_r, "K1": proto.part_k1, "P": proto.part_p,
         "G": proto.part_g, "C": proto.part_c}

if __name__ == "__main__":
    for key in sys.argv[1:] or list(PARTS):
        PARTS[key]()
