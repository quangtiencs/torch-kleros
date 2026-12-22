"""Private base of the label heads with temperature, Platt and vector scaling (0029, 0034)."""

import math
from collections.abc import Callable, Sequence
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros._typing import Params
from kleros.layers.heads import _calibration
from kleros.layers.heads._base import DistributionHead, ParamSpec

# The fit doubles 1 / T from 1 while the NLL still decreases; past this value (T below
# 2**-30, about 1e-9) the logits separate the targets and the NLL has no minimum.
_MAX_INVERSE_TEMPERATURE = 2.0**30
# Newton iterations after the bracket; each one is a pass over the data.
_MAX_STEPS = 100
# Relative step of 1 / T below which the fit stops.
_STEP_TOL = 1e-12


def _temperature_buffer(value: float, head: str) -> Tensor:
    """Check a constructor ``temperature`` and return its float32 buffer of shape ()."""
    t = float("nan") if isinstance(value, bool) else float(value)
    if not (math.isfinite(t) and t > 0):
        raise ValueError(
            f"{head} needs a finite temperature > 0, got {value!r}; pass 1.0 for no scaling, "
            "or fit it on held-out data with fit_calibration_"
        )
    return torch.tensor(t, dtype=torch.float32)


def _inverse_temperature(derivatives: Callable[[float], tuple[float, float]], call: str) -> float:
    """Return the minimiser ``b > 0`` of a convex NLL in ``b = 1 / T``.

    ``derivatives(b)`` returns the first and second derivative of the mean NLL at ``b``. The
    root of the first is bracketed by doubling ``b`` from 1, then found by Newton's method,
    with a bisection step whenever Newton leaves the bracket.
    """
    g0, _ = derivatives(0.0)
    if not g0 < 0:
        raise ValueError(
            f"{call} found that the NLL only decreases as the temperature grows: on these "
            "targets the logits predict no better than equal probabilities, or predict the "
            "opposite of y. Check that raw and y belong to the same rows of held-out data"
        )
    lo, hi = 0.0, 1.0
    g, _ = derivatives(hi)
    while not g > 0:
        lo, hi = hi, 2 * hi
        if hi > _MAX_INVERSE_TEMPERATURE:
            raise ValueError(
                f"{call} found that the NLL still decreases at temperature "
                f"{1 / _MAX_INVERSE_TEMPERATURE:.1e}: the logits separate these targets "
                "perfectly, so the fit would set every probability to 0 or 1. Fit on more "
                "held-out data, or pass temperature= to the constructor"
            )
        g, _ = derivatives(hi)
    b = 0.5 * (lo + hi)
    for _ in range(_MAX_STEPS):
        g, h = derivatives(b)
        if g == 0:
            break
        if g < 0:
            lo = b
        else:
            hi = b
        newton = b - g / h if h > 0 else math.nan
        nxt = newton if lo < newton < hi else 0.5 * (lo + hi)
        done = abs(nxt - b) <= _STEP_TOL * b
        b = nxt
        if done:
            break
    return b


def _not_converged(call: str) -> ValueError:
    return ValueError(
        f"{call} did not converge in 100 Newton steps: on a convex NLL this means that the "
        "logits separate these targets, so the fit would set probabilities to 0 or 1. Fit "
        "on more held-out data, or use method='temperature'"
    )


def _opposite(call: str, where: list[tuple[int, ...]]) -> ValueError:
    return ValueError(
        f"{call} found a scale a <= 0 at {where[:5]} (indices of logit_scale): the logits "
        "there predict the opposite of the targets, so the map would reverse their order. "
        "Check that raw and y belong to the same rows of held-out data, or use "
        "method='temperature'"
    )


def _platt(logits: Tensor, y: Tensor, w: Tensor, call: str) -> tuple[Tensor, Tensor]:
    """Fit ``a l + b`` of every column of ``logits`` (shape ``(n, P)``) by Newton's method."""
    count = w.sum(0)
    positive = (w * y).sum(0)
    flat = ((positive == 0) | (positive == count)).nonzero()[:, 0].tolist()
    if flat:
        raise ValueError(
            f"{call} found elements whose observed targets are all 0 or all 1, at flat indices "
            f"{flat[:5]} of event_shape: their bias would go to -inf or inf. Fit on more "
            "held-out rows, or use method='temperature'"
        )

    def objective(theta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        a, b = theta[:, 0], theta[:, 1]
        z = a * logits + b
        f = (w * (F.softplus(z) - y * z)).sum(0) / count
        r = w * (torch.sigmoid(z) - y)
        g = torch.stack([(r * logits).sum(0), r.sum(0)], -1) / count[:, None]
        v = w * torch.sigmoid(z) * torch.sigmoid(-z)
        haa, hab, hbb = (v * logits**2).sum(0), (v * logits).sum(0), v.sum(0)
        h = torch.stack([torch.stack([haa, hab], -1), torch.stack([hab, hbb], -1)], -2)
        return f, g, h / count[:, None, None]

    start = torch.tensor([1.0, 0.0], dtype=logits.dtype, device=logits.device)
    start = start.expand(logits.shape[1], 2)
    theta, converged = _calibration.newton(objective, start)
    if not converged:
        raise _not_converged(call)
    return theta[:, 0], theta[:, 1]


def _vector(logits: Tensor, y: Tensor, w: Tensor, call: str) -> tuple[Tensor, Tensor]:
    """Fit ``a_k l_k + b_k`` of logits of shape ``(n, P, K)`` by Newton's method."""
    n, p, k = logits.shape
    onehot = F.one_hot(y.long(), k).to(logits.dtype)
    count = w.sum(0)
    seen = (w[..., None] * onehot).sum(0)
    missing = (seen == 0).nonzero().tolist()
    if missing:
        raise ValueError(
            f"{call} found classes that no observed target takes, at (flat element, class) "
            f"{[tuple(m) for m in missing[:5]]}: their bias would go to -inf. Fit on more "
            "held-out rows, or use method='temperature'"
        )
    pad = logits.new_zeros(p, 1)

    def objective(theta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        a, b = theta[:, :k], torch.cat([theta[:, k:], pad], -1)
        z = a * logits + b
        lse = torch.logsumexp(z, -1)
        f = (w * (lse - (z * onehot).sum(-1))).sum(0) / count
        prob = torch.exp(z - lse[..., None])
        r = w[..., None] * (prob - onehot)
        g = torch.cat([(r * logits).sum(0), r.sum(0)[:, : k - 1]], -1) / count[:, None]
        wp = w[..., None] * prob
        diag = torch.cat([(wp * logits**2).sum(0), wp.sum(0)[:, : k - 1]], -1)
        h = torch.diag_embed(diag)
        cross = (wp * logits).sum(0)[:, : k - 1]
        idx = torch.arange(k - 1, device=logits.device)
        h[:, idx, k + idx] = cross
        h[:, k + idx, idx] = cross
        v = torch.cat([prob * logits, prob[..., : k - 1]], -1)  # (n, P, 2K - 1)
        vw = v * w[..., None]
        h = h - torch.einsum("npi,npj->pij", vw, v)
        return f, g, h / count[:, None, None]

    start = torch.cat([logits.new_ones(p, k), logits.new_zeros(p, k - 1)], -1)
    theta, converged = _calibration.newton(objective, start)
    if not converged:
        raise _not_converged(call)
    b = torch.cat([theta[:, k:], pad], -1)
    return theta[:, :k], b - b.mean(-1, keepdim=True)


class _TemperatureHead(DistributionHead):
    """A head whose one distribution parameter ``logits`` is recalibrated after training.

    The served logits are ``logit_scale * l / temperature + logit_bias``, with ``l`` the
    logits at temperature 1. Subclasses compute ``l`` in ``_untempered_logits``, the
    derivatives of their mean NLL in ``1 / T`` in ``_nll_derivatives``, and name their
    affine map (``"platt"`` or ``"vector"``) in ``_affine_method``.
    """

    temperature: Tensor
    logit_scale: Tensor
    logit_bias: Tensor
    _affine_method: ClassVar[str]

    def __init__(self, *, event_shape: int | Sequence[int] = (), temperature: float = 1.0) -> None:
        super().__init__(event_shape=event_shape)
        self.register_buffer("temperature", _temperature_buffer(temperature, type(self).__name__))
        shape = self.param_specs()["logits"].shape
        self.register_buffer("logit_scale", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("logit_bias", torch.zeros(shape, dtype=torch.float32))

    @property
    def calibration_methods(self) -> tuple[str, ...]:
        """Return ``("temperature", "platt")`` or ``("temperature", "vector")``.

        Temperature scaling is the default; the second map adds a scale and a bias per
        element (Bernoulli) or per element and class (categorical).

        Returns
        -------
        tuple of str
            The names accepted by ``fit_calibration_(method=...)``.

        See Also
        --------
        fit_calibration_ : Fit one of these maps on held-out data.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentBernoulli().calibration_methods
        ('temperature', 'platt')
        >>> kleros.layers.IndependentCategorical(num_categories=3).calibration_methods
        ('temperature', 'vector')
        """
        return ("temperature", self._affine_method)

    def _untempered_logits(self, raw: Tensor) -> Tensor:
        """Return ``logits`` at temperature 1: the constraint step, and a link if any."""
        return super()._unit_params(raw)["logits"]

    def _unit_params(self, raw: Tensor) -> Params:
        logits = self._untempered_logits(raw)
        scale, bias = self._affine(logits)
        return {"logits": logits * scale + bias}

    def _affine(self, like: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``logit_scale / temperature`` and ``logit_bias`` in the dtype of ``like``."""
        a, b, t = (x.to(dtype=like.dtype, device=like.device) for x in self._calibration())
        return a / t, b

    def _calibration(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return the buffers ``logit_scale``, ``logit_bias`` and ``temperature``."""
        return self.logit_scale, self.logit_bias, self.temperature

    def _raw_from_init(
        self, name: str, value: Tensor, spec: ParamSpec, *, is_probs: bool
    ) -> Tensor:
        logits = super()._raw_from_init(name, value, spec, is_probs=is_probs)
        scale, bias = self._affine(logits)
        return (logits - bias) / scale

    def _nll_derivatives(self, logits: Tensor, y: Tensor) -> Callable[[float], tuple[float, float]]:
        """Return ``b -> (d/db, d²/db²)`` of the mean NLL of ``y`` under ``b * logits``.

        ``logits`` holds the observed elements, of shape ``(n, *logits.shape[1:])``, and ``y``
        their targets, of shape ``(n,)``, both float64.
        """
        raise NotImplementedError

    def _fit_calibration(
        self,
        method: str,
        call: str,
        raw: Tensor,
        y: Tensor,
        observed: Tensor,
        target_loc: Tensor | None,
        target_scale: Tensor | None,
        known: dict[str, Tensor],
    ) -> None:
        # The keywords of forward: a label head takes none, so these raise their TypeError.
        batch = tuple(raw.shape[:-1])
        self._known_values(known, batch, raw.dtype, raw.device)
        self._row_stat(target_loc, "target_loc", batch, raw.dtype)
        self._row_stat(target_scale, "target_scale", batch, raw.dtype)
        logits = self._untempered_logits(raw)
        if method == "temperature":
            b = _inverse_temperature(self._nll_derivatives(logits[observed], y[observed]), call)
            self.temperature.fill_(1 / b)
            self.logit_scale.fill_(1.0)
            self.logit_bias.fill_(0.0)
            return
        n = math.prod(batch)
        shape = self.logit_scale.shape
        w = observed.reshape(n, -1).to(logits.dtype)
        if method == "platt":
            a, b0 = _platt(logits.reshape(n, -1), y.reshape(n, -1), w, call)
        else:
            k = shape[-1]
            a, b0 = _vector(logits.reshape(n, -1, k), y.reshape(n, -1), w, call)
        if bool((a <= 0).any()):
            where = [tuple(i) for i in (a.reshape(shape) <= 0).nonzero().tolist()]
            raise _opposite(call, where)
        self.temperature.fill_(1.0)
        self.logit_scale.copy_(a.reshape(shape).to(self.logit_scale.dtype))
        self.logit_bias.copy_(b0.reshape(shape).to(self.logit_bias.dtype))
