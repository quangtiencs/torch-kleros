"""Root finders with implicit gradients: bisection, Newton and Halley steps."""

import contextvars
from collections.abc import Callable

import torch
from torch import Tensor


def bisect(
    cdf: Callable[[Tensor], Tensor],
    lo: Tensor,
    hi: Tensor,
    levels: Tensor,
    steps: int,
    density: Callable[[Tensor], Tensor] | None = None,
    newton_steps: int = 0,
) -> Tensor:
    """Solve ``cdf(x) = levels`` by bisection between ``lo`` and ``hi``.

    ``lo``, ``hi`` and the result have shape ``[..., S]``; ``levels`` broadcasts against
    them. ``cdf`` is elementwise in ``x``. The loop is unrolled into ``steps`` iterations
    of ONNX-safe operations. With ``density`` (the derivative of ``cdf``), ``newton_steps``
    safeguarded Newton steps follow from the midpoint of the last bracket: a step is kept
    only where it stays inside that bracket and lowers ``|cdf(x) - levels|`` (design 0021).

    Gradients follow the implicit function theorem: ``cdf(x; theta) = levels(theta)``
    gives ``dx/dtheta = -(dcdf/dtheta - dlevels/dtheta) / cdf'(x)``. Autograd through the
    loop would only see the brackets, because the comparisons have no derivative. When
    gradients are recorded, the loop therefore runs without them and
    :func:`implicit_gradient` attaches that gradient to the root.
    """
    with torch.no_grad():
        for _ in range(steps):
            mid = (lo + hi) / 2
            below = cdf(mid) < levels
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        x = (lo + hi) / 2
        if density is not None and newton_steps > 0:
            residual = cdf(x) - levels
            for _ in range(newton_steps):
                trial = x - residual / density(x)
                inside = (trial >= lo) & (trial <= hi)  # False where trial is nan
                trial = torch.where(inside, trial, x)
                trial_residual = cdf(trial) - levels
                better = trial_residual.abs() < residual.abs()
                x = torch.where(better, trial, x)
                residual = torch.where(better, trial_residual, residual)
    return implicit_gradient(x, cdf, levels)


def implicit_gradient(x: Tensor, cdf: Callable[[Tensor], Tensor], levels: Tensor) -> Tensor:
    """Return the root ``x`` of ``cdf(x) = levels``, found without gradient, with its gradient.

    The implicit function theorem gives ``dx/dtheta = -(dcdf/dtheta - dlevels/dtheta) /
    cdf'(x)``. The result is ``x - (r - r.detach()) / cdf'(x)`` with the residual
    ``r = cdf(x) - levels``: the same value, and that gradient. ``cdf'`` comes from
    forward-mode differentiation and is treated as a constant; where it is 0, or below the
    smallest normal number (a root that underflowed), the gradient is 0. Without
    gradients (serving, export) nothing is added to the graph.
    """
    if not torch.is_grad_enabled():
        return x
    residual = cdf(x) - levels
    if not residual.requires_grad:
        return x
    token = _SLOPE_PASS.set(True)
    try:
        with torch.no_grad():
            slope = torch.func.jvp(cdf, (x,), (torch.ones_like(x),))[1]
    finally:
        _SLOPE_PASS.reset(token)
    with torch.no_grad():
        # A slope below the smallest normal number counts as 0: its reciprocal overflows.
        positive = slope >= torch.finfo(slope.dtype).tiny
        safe = torch.where(positive, slope, torch.ones_like(slope))
    step = (residual - residual.detach()) / safe
    return x - torch.where(positive, step, torch.zeros_like(step))


def newton_bisect(
    fn: Callable[[Tensor], tuple[Tensor, Tensor]],
    lo: Tensor,
    hi: Tensor,
    x0: Tensor,
    steps: int,
    *,
    best: bool = False,
) -> Tensor:
    """Solve ``g(x) = 0`` for an increasing ``g`` with a root in ``[lo, hi]``.

    ``fn(x)`` returns ``g(x)`` and its slope. Each step shrinks the bracket by the sign of
    ``g`` and takes the Newton step when it stays inside, the midpoint otherwise (safeguarded
    Newton), so it converges quadratically near the root and never leaves the bracket. For
    the inverses of the normal scores (design 0004, C1), whose ``g`` compares log tail
    probabilities. No gradient. Unrolled into ONNX-safe operations.

    With ``best``, the result is the evaluated point with the smallest ``|g|``, and the last
    step is not taken: ``steps`` counts evaluations. For a ``g`` that is rounding noise in
    part of the bracket, where a step can land anywhere inside it (design 0023, D1).
    """
    x = torch.minimum(torch.maximum(x0, lo), hi)
    best_x, best_g = x, None
    for i in range(steps):
        g, slope = fn(x)
        if best:
            size = g.abs()
            if best_g is None:
                best_x, best_g = x, size
            else:
                better = size < best_g
                best_x = torch.where(better, x, best_x)
                best_g = torch.where(better, size, best_g)
            if i == steps - 1:
                break
        up = g < 0
        lo = torch.where(up, x, lo)
        hi = torch.where(up, hi, x)
        newton = x - g / slope
        # Closed bounds: at the root the step lands on the bound it just set.
        inside = (newton >= lo) & (newton <= hi)
        x = torch.where(inside, newton, (lo + hi) / 2)
    return (best_x if best else x).detach()


def newton_root(
    fn: Callable[[Tensor], tuple[Tensor, Tensor]],
    cdf: Callable[[Tensor], Tensor],
    lo: Tensor,
    hi: Tensor,
    levels: Tensor,
    x0: Tensor,
    steps: int,
) -> Tensor:
    """Solve ``cdf(x) = levels`` by safeguarded Newton from ``x0``, inside ``[lo, hi]``.

    ``fn(x)`` returns an increasing function ``g(x)`` with the same root, for example
    ``cdf(x) - levels`` or ``log cdf(x) - log levels``, and its slope, or a close
    approximation of it: a step only needs it to point the right way, and the bracket
    catches a poor one. The steps are those of :func:`newton_bisect`, run without gradient;
    :func:`implicit_gradient` then attaches the gradient of the root from ``cdf`` itself, as
    :func:`bisect` does. The quantiles of the gamma and beta families (design 0009, D1).
    Unrolled into ONNX-safe operations.
    """
    with torch.no_grad():
        x = newton_bisect(fn, lo, hi, x0, steps)
    return implicit_gradient(x, cdf, levels)


def halley_bisect(
    fn: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]],
    lo: Tensor,
    hi: Tensor,
    x0: Tensor,
    steps: int,
) -> Tensor:
    """Solve ``g(x) = 0`` for an increasing ``g`` with a root in ``[lo, hi]``, by Halley.

    ``fn(x)`` returns ``g(x)``, its slope and its second derivative. Each step shrinks the
    bracket by the sign of ``g`` and takes Halley's step ``(g / g') / (1 - g g'' / (2 g'^2))``
    when it stays inside, the midpoint otherwise, so it converges cubically near the root
    and never leaves the bracket. The denominator is kept in ``[1/2, 2]``: far from the
    root, where the curvature term is unreliable, the step stays within a factor two of
    Newton's. A step beyond an end of the bracket that no evaluation has replaced goes to
    that end, so a root at the end, such as a quantile below the smallest float, is reached
    in one step rather than by halving. The beta quantiles (design 0009, D8). No gradient.
    Unrolled into ONNX-safe operations.
    """
    x = torch.minimum(torch.maximum(x0, lo), hi)
    lo0, hi0 = lo, hi
    for _ in range(steps):
        g, slope, curvature = fn(x)
        up = g < 0
        lo = torch.where(up, x, lo)
        hi = torch.where(up, hi, x)
        newton = g / slope
        halley = x - newton / (1 - newton * curvature / (2 * slope)).clamp(0.5, 2.0)
        # Closed bounds: at the root the step lands on the bound it just set.
        inside = (halley >= lo) & (halley <= hi)
        # An end equal to its start value has not been replaced, unless x sits on it.
        to_lo = (halley < lo) & (lo == lo0) & (x != lo0)
        to_hi = (halley > hi) & (hi == hi0) & (x != hi0)
        x = torch.where(inside, halley, (lo + hi) / 2)
        x = torch.where(to_lo, lo0, torch.where(to_hi, hi0, x))
    return x.detach()


def halley_root(
    fn: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]],
    cdf: Callable[[Tensor], Tensor],
    lo: Tensor,
    hi: Tensor,
    levels: Tensor,
    x0: Tensor,
    steps: int,
) -> Tensor:
    """Solve ``cdf(x) = levels`` by safeguarded Halley from ``x0``, inside ``[lo, hi]``.

    As :func:`newton_root`, with the steps of :func:`halley_bisect`: ``fn(x)`` also returns
    the second derivative of ``g``. :func:`implicit_gradient` attaches the gradient of the
    root from ``cdf`` itself. Unrolled into ONNX-safe operations.
    """
    with torch.no_grad():
        x = halley_bisect(fn, lo, hi, x0, steps)
    return implicit_gradient(x, cdf, levels)


# True while implicit_gradient takes its forward-mode slope (see no_grad_below_normal).
_SLOPE_PASS: contextvars.ContextVar[bool] = contextvars.ContextVar("slope_pass", default=False)


def no_grad_below_normal(x: Tensor) -> Tensor:
    """Return ``x``, without its gradient where it lies below the smallest normal number.

    There ``1 / x``, the derivative of ``log x``, overflows, and ``inf * 0`` would make
    every gradient nan. The functions of a quantile that underflowed (a beta or gamma
    head of shape near 0, a level near 0) then keep the gradient in their other
    arguments; the value is unchanged. A term of a series below it passes no gradient
    either: it is at most the smallest normal number relative to the first term, 1.
    Without gradients (serving, export) it returns ``x`` and adds nothing to the graph;
    the forward-mode slope of :func:`implicit_gradient`, taken under ``no_grad``, needs
    it as well.
    """
    if not (torch.is_grad_enabled() or _SLOPE_PASS.get()):
        return x
    return torch.where(x < torch.finfo(x.dtype).tiny, x.detach(), x)
