"""Accuracy of the formulas of design 0010 (appendix A of the design).

Run from this folder: ``../../../.venv/bin/python accuracy.py results/accuracy.json``.

References are independent of ``proto.py``: the quantile function is rebuilt in numpy,
piece by piece with explicit branches, and integrated by ``scipy.integrate.quad`` with the
knot levels as break points.
"""

import json
import sys

import numpy as np
import torch
from scipy import integrate

import proto

F32, F64 = torch.float32, torch.float64
SEED = 0


def stats(err: np.ndarray) -> dict[str, float]:
    """Summary of errors: max, p99, median."""
    err = np.asarray(err, dtype=np.float64).ravel()
    return {
        "max": float(np.max(err)),
        "p99": float(np.quantile(err, 0.99)),
        "median": float(np.median(err)),
        "n": int(err.size),
    }


def np_quantile(knots: np.ndarray, levels: np.ndarray, s_l: float, s_r: float, a: float) -> float:
    """Reference quantile function with explicit branches."""
    if a < levels[0]:
        return knots[0] + s_l * np.log(a / levels[0])
    if a > levels[-1]:
        return knots[-1] - s_r * np.log((1 - a) / (1 - levels[-1]))
    i = min(int(np.searchsorted(levels, a, side="right")) - 1, len(levels) - 2)
    return knots[i] + (knots[i + 1] - knots[i]) * (a - levels[i]) / (levels[i + 1] - levels[i])


def np_cdf(knots: np.ndarray, levels: np.ndarray, s_l: float, s_r: float, y: float) -> float:
    """Reference cdf with explicit branches."""
    if y < knots[0]:
        return levels[0] * np.exp((y - knots[0]) / s_l)
    if y >= knots[-1]:
        return 1 - (1 - levels[-1]) * np.exp(-(y - knots[-1]) / s_r)
    i = int(np.searchsorted(knots, y, side="right")) - 1
    return levels[i] + (levels[i + 1] - levels[i]) * (y - knots[i]) / (knots[i + 1] - knots[i])


def ref_crps(knots: np.ndarray, levels: np.ndarray, s_l: float, s_r: float, y: float) -> float:
    """``2 int_0^1 pinball_a(y - Q(a)) da`` by adaptive quadrature in the level."""
    f_y = np_cdf(knots, levels, s_l, s_r, y)

    def integrand(a: float) -> float:
        q = np_quantile(knots, levels, s_l, s_r, a)
        return 2 * (y - q) * (a - float(y < q))

    points = sorted({*levels.tolist(), min(max(f_y, 1e-300), 1 - 1e-16)})
    edges = [0.0, *points, 1.0]
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if hi > lo:
            total += integrate.quad(integrand, lo, hi, epsabs=1e-13, epsrel=1e-13, limit=200)[0]
    return total


def ref_moments(knots: np.ndarray, levels: np.ndarray, s_l: float, s_r: float) -> tuple[float, float]:
    """Mean and variance by quadrature of ``Q`` and ``(Q - mean)^2`` in the level."""
    edges = [0.0, *levels.tolist(), 1.0]

    def moment(fn) -> float:  # noqa: ANN001 - prototype
        return sum(
            integrate.quad(fn, lo, hi, epsabs=1e-13, epsrel=1e-13, limit=200)[0]
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        )

    m = moment(lambda a: np_quantile(knots, levels, s_l, s_r, a))
    v = moment(lambda a: (np_quantile(knots, levels, s_l, s_r, a) - m) ** 2)
    return m, v


def draw(num: int, num_knots: int, raw_scale: float, dtype: torch.dtype, gen: torch.Generator):
    """Random quantile functions from raw values of the given scale."""
    levels = proto.default_levels(num_knots)
    raw = (raw_scale * torch.randn(num, num_knots + 2, generator=gen, dtype=F64)).to(dtype)
    return levels, proto.fixed_params(raw, levels)


def targets(q: proto.Spline, gen: torch.Generator) -> torch.Tensor:
    """One target per row: inside the knots, at a knot, or out in a tail."""
    knots = q.knots
    n = knots.shape[0]
    lo, hi = knots[:, 0] - 4 * q.s_l, knots[:, -1] + 4 * q.s_r
    y = lo + (hi - lo) * torch.rand(n, generator=gen, dtype=F64).to(knots.dtype)
    at_knot = knots[torch.arange(n), torch.randint(0, knots.shape[1], (n,), generator=gen)]
    pick = torch.rand(n, generator=gen)
    return torch.where(pick < 0.1, at_knot, y)


def from_knots(q: proto.Spline) -> proto.Spline:
    """The same distribution with gaps and offsets recovered from the knots (first version)."""
    knots = q.knots
    zero = torch.zeros_like(q.anchor)
    return proto.Spline(zero, knots, knots[..., 1:] - knots[..., :-1], q.levels, q.s_l, q.s_r)


def a1_closed_forms(gen: torch.Generator) -> dict:
    """A1: CRPS, mean and variance in float64 against quadrature."""
    out = {}
    for raw_scale in (1.0, 3.0):
        crps_err, mean_err, var_err = [], [], []
        for num_knots in (3, 9, 19):
            levels, q = draw(120, num_knots, raw_scale, F64, gen)
            y = targets(q, gen)
            got = proto.crps(q, y).numpy()
            got_m = proto.mean(q).numpy()
            got_v = proto.variance(q).numpy()
            knots = q.knots
            for i in range(knots.shape[0]):
                args = (knots[i].numpy(), np.array(levels), float(q.s_l[i]), float(q.s_r[i]))
                ref = ref_crps(*args, float(y[i]))
                crps_err.append(abs(got[i] - ref) / max(abs(ref), 1e-300))
                m, v = ref_moments(*args)
                mean_err.append(abs(got_m[i] - m) / np.sqrt(v))
                var_err.append(abs(got_v[i] - v) / v)
        out[f"raw_scale={raw_scale:g}"] = {
            "crps_relative": stats(np.array(crps_err)),
            "mean_over_stddev": stats(np.array(mean_err)),
            "variance_relative": stats(np.array(var_err)),
        }
    return out


def a2_round_trip(gen: torch.Generator) -> dict:
    """A2: ``cdf(Q(u)) - u`` for levels in [1e-4, 1 - 1e-4], and the density against the cdf."""
    out = {}
    for dtype, name in ((F64, "float64"), (F32, "float32")):
        for raw_scale in (1.0, 10.0, 30.0):
            _, q = draw(50000, 9, raw_scale, dtype, gen)
            u = (1e-4 + (1 - 2e-4) * torch.rand(50000, generator=gen, dtype=F64)).to(dtype)
            x = proto.quantile(q, u)
            back = proto.cdf(q, x)
            # Where a gap is at its floor the cdf jumps, and every level of the jump has
            # the same quantile: the level cannot come back, the value can.
            sd = proto.variance(q).sqrt()
            ulp = torch.finfo(dtype).eps * x.abs()
            out[f"{name}, raw_scale={raw_scale:g}"] = {
                "level": stats((back - u).abs().numpy()),
                "value_over_stddev_or_ulp": stats(
                    ((proto.quantile(q, back) - x).abs() / torch.maximum(sd, ulp)).numpy()
                ),
            }
    _, q = draw(5000, 9, 1.0, F64, gen)
    y = targets(q, gen)
    near = ((y[:, None] - q.knots).abs().min(-1).values) < 1e-5
    h = 1e-7
    fd = (proto.cdf(q, y + h) - proto.cdf(q, y - h)) / (2 * h)
    dens = proto.log_prob(q, y).exp()
    out["density vs d cdf/dy (float64, relative)"] = stats(((dens - fd).abs() / dens)[~near].numpy())
    return out


def a3_float32(gen: torch.Generator) -> dict:
    """A3: float32 against float64 at the same (float32-rounded) distribution parameters."""
    out = {}
    for raw_scale in (1.0, 10.0, 30.0):
        _, q32 = draw(50000, 9, raw_scale, F32, gen)
        q64 = q32.double()
        y32 = targets(q64, gen).float()
        y64 = y32.double()
        row = {}
        c64 = proto.crps(q64, y64)
        c32 = proto.crps(q32, y32).double()
        sd64 = proto.variance(q64).sqrt()
        row["crps_over_stddev"] = stats(((c32 - c64).abs() / sd64).numpy())
        row["crps_relative"] = stats(((c32 - c64).abs() / c64).numpy())
        p32, p64 = proto.log_prob(q32, y32), proto.log_prob(q64, y64)
        same_piece = (y32[:, None] - q32.anchor[:, None] >= q32.offsets).sum(-1) == (
            y64[:, None] - q64.anchor[:, None] >= q64.offsets
        ).sum(-1)
        row["log_prob_absolute (same piece)"] = stats((p32.double() - p64).abs()[same_piece].numpy())
        row["log_prob_other_piece_fraction"] = float((~same_piece).double().mean())
        row["log_prob_finite"] = bool(torch.isfinite(p32).all())
        m64 = proto.mean(q64)
        floor = torch.maximum(sd64, 2.0**-23 * m64.abs())  # SPEC 8: float32 resolves |loc| 2^-24
        row["mean_over_stddev_or_ulp"] = stats(((proto.mean(q32).double() - m64).abs() / floor).numpy())
        sd32 = proto.variance(q32).sqrt().double()
        row["stddev_relative"] = stats(((sd32 - sd64).abs() / sd64).numpy())
        first = proto.crps(from_knots(q32), y32)
        row["first version (gaps from knots): crps not finite, fraction"] = float(
            (~torch.isfinite(first)).double().mean()
        )
        out[f"raw_scale={raw_scale:g}"] = row
    return out


def a4_offset(gen: torch.Generator) -> dict:
    """A4: a large location in float32 (target_loc = 250000, target_scale = 0.5)."""
    loc, scale = 250000.0, 0.5
    levels = proto.default_levels(9)
    raw = torch.randn(50000, 11, generator=gen, dtype=F64).float()
    q32 = proto.fixed_params(raw, levels, loc=loc, scale=scale)
    q64 = q32.double()
    y32 = targets(q64, gen).float()
    y64 = y32.double()
    sd64 = proto.variance(q64).sqrt()
    out = {
        "stddev_relative": stats(((proto.variance(q32).sqrt().double() - sd64).abs() / sd64).numpy()),
        "mean_absolute_over_ulp_of_loc": stats(
            ((proto.mean(q32).double() - proto.mean(q64)).abs() / (loc * 2.0**-24)).numpy()
        ),
        "crps_relative": stats(
            ((proto.crps(q32, y32).double() - proto.crps(q64, y64)).abs() / proto.crps(q64, y64)).numpy()
        ),
    }
    # the first version and the uncentred second moment, for comparison
    k32 = from_knots(q32)
    c_first = proto.crps(k32, y32).double()
    c64 = proto.crps(q64, y64)
    bad = ~torch.isfinite(c_first)
    out["first version (gaps from knots): crps not finite, fraction"] = float(bad.double().mean())
    out["first version: crps_relative where finite"] = stats(((c_first - c64).abs() / c64)[~bad].numpy())
    lv = q32.levels
    a, b = lv[:-1], lv[1:]
    knots = q32.knots
    u, v = knots[:, :-1], knots[:, 1:]
    second = (
        lv[0] * ((knots[:, 0] - q32.s_l) ** 2 + q32.s_l**2)
        + ((b - a) * (u * u + u * v + v * v) / 3).sum(-1)
        + (1 - lv[-1]) * ((knots[:, -1] + q32.s_r) ** 2 + q32.s_r**2)
    )
    naive = (second - proto.mean(q32) ** 2).clamp(min=0).sqrt().double()
    out["uncentred E[y^2] - mean^2: stddev_relative"] = stats(((naive - sd64).abs() / sd64).numpy())
    return out


def a5_gradients(gen: torch.Generator) -> dict:
    """A5: finite losses and gradients at large raw values and far targets."""
    out = {}
    levels = proto.default_levels(9)
    for dtype, name in ((F32, "float32"), (F64, "float64")):
        for raw_scale in (10.0, 30.0):
            raw = (raw_scale * torch.randn(20000, 11, generator=gen, dtype=F64)).to(dtype)
            raw.requires_grad_(True)
            y = (torch.randn(20000, generator=gen, dtype=F64) * 3).to(dtype)
            y[::7] *= 1e4
            row = {}
            for loss_name, fn in (("crps", proto.crps), ("nll", lambda q, t: -proto.log_prob(q, t))):
                loss = fn(proto.fixed_params(raw, levels), y)
                (grad,) = torch.autograd.grad(loss.sum(), raw)
                row[loss_name] = {
                    "finite_loss": bool(torch.isfinite(loss).all()),
                    "finite_grad": bool(torch.isfinite(grad).all()),
                    "max_abs_grad": float(grad.abs().max()),
                }
            out[f"{name}, raw_scale={raw_scale:g}"] = row
    return out


def a6_gluonts(gen: torch.Generator) -> dict:
    """A6: ``crps`` on learned levels against the formula of GluonTS's PiecewiseLinear."""
    out = {}
    for pieces in (2, 5, 10):
        raw = torch.randn(20000, 2 * pieces + 1, generator=gen, dtype=F64)
        q = proto.learned_params(raw, pieces, min_positive=0.0)
        knots = q.knots
        y = knots[:, 0] - 0.5 + (knots[:, -1] - knots[:, 0] + 1.0) * torch.rand(
            20000, generator=gen, dtype=F64
        )
        mine = proto.crps(q, y)
        slopes = torch.nn.functional.softplus(raw[:, 1 : pieces + 1])
        spacing = torch.softmax(raw[:, pieces + 1 :], -1)
        theirs = proto.crps_gluonts(raw[:, 0], slopes, spacing, y)
        out[f"pieces={pieces}"] = stats(((mine - theirs).abs() / mine).numpy())
    return out


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/accuracy.json"
    gen = torch.Generator().manual_seed(SEED)
    results = {
        "A1 closed forms against quadrature (float64)": a1_closed_forms(gen),
        "A2 round trips": a2_round_trip(gen),
        "A3 float32 against float64": a3_float32(gen),
        "A4 large location in float32": a4_offset(gen),
        "A5 gradients at large raw values": a5_gradients(gen),
        "A6 CRPS against the GluonTS formula": a6_gluonts(gen),
    }
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1)

    def show(node: object, depth: int = 0) -> None:
        for key, value in node.items():  # type: ignore[attr-defined]
            if isinstance(value, dict) and "max" in value:
                print("  " * depth + f"{key}: max {value['max']:.2e}  p99 {value['p99']:.2e}  median {value['median']:.2e}")
            elif isinstance(value, dict):
                print("  " * depth + f"{key}:")
                show(value, depth + 1)
            else:
                print("  " * depth + f"{key}: {value}")

    show(results)


if __name__ == "__main__":
    main()
