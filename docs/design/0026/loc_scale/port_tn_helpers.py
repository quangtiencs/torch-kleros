

# CRPS (draft design 0026). The interval in standard units is split into pieces that start
# at a point a >= 0 of the parent and run away from its median, where the density is
# phi(a) h(s), h(s) = exp(-s (a + s / 2)). Per piece, closed forms in the Mills ratio
# M(x) = Phi(-x) / phi(x) through T1(x) = 1 / M(x) - x, divided by M(a) so that nothing
# underflows far in a tail, where q = L (c + L / 2) >= _CRPS_Q_SWITCH; Gauss-Legendre
# quadrature below, where the closed forms cancel (W loses at most a factor 1.9 at q = 3).
_CRPS_Q_SWITCH = 3.0
_SQRT2 = math.sqrt(2.0)
_SQRT_HALF_PI = math.sqrt(math.pi / 2)
_INV_M0 = math.sqrt(2 / math.pi)  # 1 / M(0) = T1(0)
# T1 from the continued fraction from _T1_CF_FROM on (float32, float64), with these terms.
_T1_CF_FROM = (3.0, 4.0)
_T1_CF_TERMS = (20, 40)
# Chebyshev coefficients of T1 on [0, 3] (degree 10, interpolated at 64 nodes from
# math.erfc), for float32, where 1 / M - x from erfcx loses up to 1.5e-6 near x = 1.8.
_T1_CHEBYSHEV = (
    0.4885659702067292,
    -0.24899371358354064,
    0.05091581945379469,
    -0.008339245473924959,
    0.0010190991404158442,
    -6.37498441329182e-05,
    -8.600161855354762e-06,
    3.6883344859835856e-06,
    -6.826488601738649e-07,
    7.000527891358282e-08,
    1.3270361682638158e-09,
)
_GL_NODES = (0.0, -0.5384693101056831, 0.5384693101056831, -0.9061798459386640, 0.9061798459386640)
_GL_WEIGHTS = (
    0.5688888888888889,
    0.4786286704993665,
    0.4786286704993665,
    0.2369268850561891,
    0.2369268850561891,
)


def _gl_rule(panels: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the nodes and weights of composite 5-point Gauss-Legendre on ``[0, 1]``."""
    nodes, weights = [], []
    for k in range(panels):
        mid, half = (2 * k + 1) / (2 * panels), 1 / (2 * panels)
        for x, wt in zip(_GL_NODES, _GL_WEIGHTS, strict=True):
            nodes.append(mid + half * x)
            weights.append(half * wt)
    return tuple(nodes), tuple(weights)


# Panels: 2 in float32, 8 in float64. The log-derivative of an integrand times its
# interval is at most 2 _CRPS_Q_SWITCH = 6.
_GL_RULES = (_gl_rule(2), _gl_rule(8))


def _gl(f: Callable[[Tensor], Tensor], length: Tensor) -> Tensor:
    """Return ``int_0^length f(s) ds`` by composite Gauss-Legendre quadrature.

    ``f`` receives the nodes as a tensor of shape ``(*length.shape, K)``.
    """
    nodes, weights = _GL_RULES[int(length.dtype == torch.float64)]
    x = torch.tensor(nodes, dtype=length.dtype, device=length.device)
    wt = torch.tensor(weights, dtype=length.dtype, device=length.device)
    return length * (f(length[..., None] * x) * wt).sum(-1)


def _clenshaw(t: Tensor, coeffs: tuple[float, ...]) -> Tensor:
    """Evaluate the Chebyshev series ``sum_k coeffs[k] T_k(t)`` by Clenshaw's recurrence."""
    b1 = torch.zeros_like(t)
    b2 = torch.zeros_like(t)
    for c in reversed(coeffs[1:]):
        b1, b2 = 2 * t * b1 - b2 + c, b1
    return t * b1 - b2 + coeffs[0]


def _mills_t1(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``1 / M(x)`` and ``T1(x) = 1 / M(x) - x`` for ``x >= 0``.

    From 3 (float32) or 4 (float64) on, the continued fraction ``T1 = 1 / (x + 2 / (x + 3
    / (x + ...)))``, whose terms are all positive; below, ``1 / M`` from ``erfcx``
    (float64) or the Chebyshev series of ``T1`` (float32).
    """
    is64 = x.dtype == torch.float64
    xcf = _T1_CF_FROM[int(is64)]
    far = x >= xcf
    xf = torch.where(far, x, torch.full_like(x, xcf))
    t = torch.zeros_like(xf)
    for k in range(_T1_CF_TERMS[int(is64)], 1, -1):
        t = k / (xf + t)
    t1_far = 1 / (xf + t)
    xn = torch.where(far, torch.zeros_like(x), x)
    if is64:
        t1_near = 1 / (_SQRT_HALF_PI * torch.special.erfcx(xn / _SQRT2)) - xn
    else:
        t1_near = _clenshaw(xn * (2 / xcf) - 1, _T1_CHEBYSHEV)
    t1 = torch.where(far, t1_far, t1_near)
    return x + t1, t1


def _mills_many(*xs: Tensor) -> list[tuple[Tensor, Tensor]]:
    """Return :func:`_mills_t1` of several tensors of one shape, in one evaluation."""
    inv, t1 = _mills_t1(torch.stack(xs))
    return list(zip(inv.unbind(0), t1.unbind(0), strict=True))


def _ratio(c: Tensor, length: Tensor, inv_c: Tensor, inv_end: Tensor) -> Tensor:
    """Return ``r(c, L) = exp(-L (c + L / 2)) M(c + L) / M(c)``, in ``(0, 1]``."""
    return torch.exp(-length * (c + 0.5 * length)) * inv_c / inv_end


def _decay(c: Tensor) -> Callable[[Tensor], Tensor]:
    """Return ``s -> exp(-s (c + s / 2))`` for nodes ``s`` of shape ``(*c.shape, K)``."""
    cc = c[..., None]
    return lambda s: torch.exp(-s * (cc + 0.5 * s))


def _pair_infinite(x: Tensor, inv_x: Tensor, t1_x: Tensor, inv_2: Tensor, t1_2: Tensor) -> Tensor:
    """Return ``(sqrt2 M(sqrt2 x) - M(x)) / M(x)^2`` for ``x >= 0``.

    Written ``(T1(x) - T1(sqrt2 x) / sqrt2) sqrt2 M(sqrt2 x) / M(x)``, with ``inv_2``,
    ``t1_2`` the values at ``sqrt2 x``: the difference keeps at least 0.29 of its first
    term.
    """
    return (t1_x - t1_2 / _SQRT2) * _SQRT2 * inv_x / inv_2


def _pair_quadrature(a: Tensor, w: Tensor) -> Tensor:
    """Return ``W`` of a piece of width ``w`` by quadrature, not divided by ``M(a)^2``.

    ``W = int_0^{2w} exp(-p (a + p / 4)) (1 - exp(-min(p, 2w - p)^2 / 4)) dp``, from
    ``p = s + r``, ``m = r - s``: a non-negative integrand, split at ``p = w``.
    """
    ac, wc = a[..., None], w[..., None]

    def first(p: Tensor) -> Tensor:
        return torch.exp(-p * (ac + 0.25 * p)) * -torch.expm1(-0.25 * p * p)

    def second(t: Tensor) -> Tensor:
        p = wc + t
        m = wc - t
        return torch.exp(-p * (ac + 0.25 * p)) * -torch.expm1(-0.25 * m * m)

    return _gl(first, w) + _gl(second, w)


def _crps_piece(
    a: Tensor, w: Tensor, v: Tensor, u: Tensor, z: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return the integrals of ``h(s) = exp(-s (a + s / 2))`` over one piece ``[0, w]``.

    ``a >= 0``, ``w`` may be infinite; the target sits at ``v`` in ``[0, w]``,
    ``u = w - v`` and ``z = a + v``. Returns, divided by ``M(a)`` (``W`` by ``M(a)^2``):
    ``d = int h``, ``m = int s h``, ``n = int |s - v| h``, the pair integral
    ``W = int int_{s < r} (r - s) h(s) h(r)``, then ``n - v d`` where the integral below
    ``v`` takes its closed form, and the mask of targets where it does not.
    """
    inf_w = torch.isinf(w)
    one = torch.ones_like(w)
    zero = torch.zeros_like(w)
    ws = torch.where(inf_w, one, w)
    us = torch.where(inf_w, one, u)
    b = a + ws
    (inv_a, t1_a), (inv_z, t1_z), (inv_b, t1_b), (inv_a2, t1_a2), (inv_b2, t1_b2) = _mills_many(
        a, z, b, _SQRT2 * a, _SQRT2 * b
    )
    q_w = ws * (a + 0.5 * ws)
    q_v = v * (a + 0.5 * v)
    q_u = us * (z + 0.5 * us)
    r_w = torch.where(inf_w, zero, _ratio(a, ws, inv_a, inv_b))
    r_v = _ratio(a, v, inv_a, inv_z)
    r_u = torch.where(inf_w, zero, _ratio(z, us, inv_z, inv_b))
    close_w = (q_w < _CRPS_Q_SWITCH) & ~inf_w
    close_v = q_v < _CRPS_Q_SWITCH
    close_u = (q_u < _CRPS_Q_SWITCH) & ~inf_w
    wc = torch.where(close_w, ws, zero)
    vc = torch.where(close_v, v, zero)
    uc = torch.where(close_u, us, zero)
    h_a, h_z = _decay(a), _decay(z)
    dm = _gl(lambda s: torch.stack([h_a(s), s * h_a(s)]), wc)
    d = torch.where(close_w, inv_a * dm[0], 1 - r_w)
    m = torch.where(close_w, inv_a * dm[1], t1_a - r_w * (ws + t1_b))
    vcc = vc[..., None]
    below_gl = inv_a * _gl(lambda s: (vcc - s) * h_a(s), vc)
    below = torch.where(close_v, below_gl, v - t1_a + r_v * t1_z)
    above_gl = inv_z * _gl(lambda s: s * h_z(s), uc)
    above = torch.where(close_u, above_gl, t1_z - r_u * (us + t1_b))
    n = below + r_v * above
    # n - v d where below is closed: what is left once the target's distance v is taken
    # out, every term bounded by the spread.
    excess = -t1_a + r_v * (t1_z + above) + v * r_w
    pair = _pair_infinite(a, inv_a, t1_a, inv_a2, t1_a2)
    pair = pair - r_w * r_w * _pair_infinite(b, inv_b, t1_b, inv_b2, t1_b2)
    pair = pair - r_w * (ws - (t1_a - t1_b))
    big_w = torch.where(close_w, inv_a * inv_a * _pair_quadrature(a, wc), pair)
    return d, m, n, big_w, excess, close_v


def _crps_piece_from_mode(w: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``d``, ``m`` and ``W`` of :func:`_crps_piece` for ``a = 0``, over ``M(0)``."""
    inf_w = torch.isinf(w)
    zero = torch.zeros_like(w)
    ws = torch.where(inf_w, torch.ones_like(w), w)
    (inv_b, t1_b), (inv_b2, t1_b2) = _mills_many(ws, _SQRT2 * ws)
    pair_0 = (_INV_M0 - _INV_M0 / _SQRT2) * _SQRT2
    r_w = torch.where(inf_w, zero, torch.exp(-0.5 * ws * ws) * _INV_M0 / inv_b)
    close_w = (0.5 * ws * ws < _CRPS_Q_SWITCH) & ~inf_w
    wc = torch.where(close_w, ws, zero)
    h0 = _decay(zero)
    dm = _gl(lambda s: torch.stack([h0(s), s * h0(s)]), wc)
    d = torch.where(close_w, _INV_M0 * dm[0], 1 - r_w)
    m = torch.where(close_w, _INV_M0 * dm[1], _INV_M0 - r_w * (ws + t1_b))
    pair = pair_0 - r_w * r_w * _pair_infinite(ws, inv_b, t1_b, inv_b2, t1_b2)
    pair = pair - r_w * (ws - (_INV_M0 - t1_b))
    big_w = torch.where(close_w, _INV_M0 * _INV_M0 * _pair_quadrature(zero, wc), pair)
    return d, m, big_w
