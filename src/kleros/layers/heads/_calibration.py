"""Optimisers of the calibration fits of the heads (design 0034).

Both work on many independent problems at once, one per element (or per joint vector) of the
target, in float64. Neither imports a head, so ``_base`` and ``_temperature`` can use them.
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor

# σ-scaling: the grid of log s, then golden-section search within one grid step on each side.
_LOG_S_MAX = math.log(1e3)
_LOG_S_STEP = 0.125
_GOLDEN_TOL = 1e-10
_INV_PHI = (math.sqrt(5) - 1) / 2

# Platt and vector scaling: Newton's method with a backtracking line search.
_NEWTON_STEPS = 100
_NEWTON_TOL = 1e-12
_ARMIJO = 1e-4
_HALVINGS = 40
_PARAM_MAX = 2.0**30


def _sigma_grid(device: torch.device | None = None) -> Tensor:
    """Return the grid of ``log s``: ``[-log 1e3, log 1e3]`` in 111 equal steps of about 1/8."""
    n = round(2 * _LOG_S_MAX / _LOG_S_STEP)
    return torch.linspace(-_LOG_S_MAX, _LOG_S_MAX, n + 1, dtype=torch.float64, device=device)


def minimise_log_scale(
    objective: Callable[[Tensor], Tensor], problems: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Return the minimiser of ``objective`` in ``t = log s`` for every problem, and its index.

    ``objective(t)`` takes ``t`` of shape ``(problems,)`` and returns the objective of every
    problem, of shape ``(problems,)``. The best point of the grid is found first; the second
    tensor returned is its index, so that the caller can reject an end of the grid. Golden-
    section search then refines within one grid step on each side of it.
    """
    grid = _sigma_grid(device)
    values = torch.stack([objective(t.expand(problems).clone()) for t in grid])
    values = torch.where(torch.isnan(values), torch.full_like(values, math.inf), values)
    best = values.argmin(0)
    lo = grid[(best - 1).clamp(min=0)]
    hi = grid[(best + 1).clamp(max=len(grid) - 1)]
    c = hi - _INV_PHI * (hi - lo)
    d = lo + _INV_PHI * (hi - lo)
    fc, fd = objective(c), objective(d)
    while bool(((hi - lo) > _GOLDEN_TOL).any()):
        left = fc <= fd  # the minimum lies in [lo, d]
        lo, hi = torch.where(left, lo, c), torch.where(left, d, hi)
        new = torch.where(left, hi - _INV_PHI * (hi - lo), lo + _INV_PHI * (hi - lo))
        fnew = objective(new)
        c, d, fc, fd = (
            torch.where(left, new, d),
            torch.where(left, c, new),
            torch.where(left, fnew, fd),
            torch.where(left, fc, fnew),
        )
    return 0.5 * (lo + hi), best


def newton(
    objective: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]],
    start: Tensor,
) -> tuple[Tensor, bool]:
    """Minimise a convex objective of many independent problems by Newton's method.

    ``objective(theta)`` takes ``theta`` of shape ``(problems, d)`` and returns the
    objective ``(problems,)``, its gradient ``(problems, d)`` and Hessian ``(problems, d,
    d)``. Each step solves the Newton system and halves the step until the Armijo condition
    holds. Returns the minimiser and whether every problem converged: a step that moved
    every parameter by less than ``1e-12 (1 + |theta|)``, within 100 steps and with every
    parameter below ``2**30`` in absolute value.
    """
    theta = start.clone()
    done = torch.zeros(theta.shape[0], dtype=torch.bool, device=theta.device)
    eye = torch.eye(theta.shape[1], dtype=theta.dtype, device=theta.device)
    for _ in range(_NEWTON_STEPS):
        f, g, h = objective(theta)
        # A tiny ridge keeps the solve defined where a direction is flat (rounding only).
        ridge = 1e-14 * h.diagonal(dim1=-2, dim2=-1).abs().amax(-1).clamp(min=1e-300)
        step = -torch.linalg.solve(h + ridge[:, None, None] * eye, g[..., None])[..., 0]
        slope = (g * step).sum(-1)
        alpha = torch.ones_like(f)
        accepted = done.clone()
        for _ in range(_HALVINGS):
            trial = theta + alpha[:, None] * step
            ft, _, _ = objective(trial)
            ok = ft <= f + _ARMIJO * alpha * slope
            accepted = accepted | ok
            if bool(accepted.all()):
                break
            alpha = torch.where(accepted, alpha, alpha / 2)
        moved = alpha[:, None] * step
        moved = torch.where(done[:, None], torch.zeros_like(moved), moved)
        theta = theta + moved
        small = (moved.abs() <= _NEWTON_TOL * (1 + theta.abs())).all(-1)
        done = done | small
        if bool((theta.abs() > _PARAM_MAX).any()):
            return theta, False
        if bool(done.all()):
            return theta, True
    return theta, False
