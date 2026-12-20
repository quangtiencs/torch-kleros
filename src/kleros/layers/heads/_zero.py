"""Private base of hurdle and zero-inflated heads: a gate for zeros plus a base family."""

from collections.abc import Sequence
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec


class _ZeroHead(DistributionHead):
    """``P(0) = pi + (1 - pi) P_c(0)`` and ``P(y) = (1 - pi) P_c(y)`` with ``pi = sigmoid(gate)``.

    With a continuous base, ``P_c(0) = 0``: zeros come from the gate only (a hurdle model).
    With a count base, zeros come from both (zero inflation). Subclasses build the base head
    in :meth:`_make_base`, with the same ``event_shape``; its distribution parameters follow
    ``gate_logits`` in the raw layout.
    """

    _continuous_base: ClassVar[bool] = True
    _base: DistributionHead

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        object.__setattr__(self, "_base", self._make_base(event_shape, min_positive))
        kwargs: dict[str, object] = {"target_scale": target_scale}
        if target_loc is not None:
            kwargs["target_loc"] = target_loc
        super().__init__(event_shape=event_shape, min_positive=min_positive, **kwargs)  # type: ignore[arg-type]

    def _make_base(self, event_shape: int | Sequence[int], min_positive: float) -> DistributionHead:
        raise NotImplementedError

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``gate_logits``, then the distribution parameters of the base family.

        ``gate_logits`` (``"logits_sigmoid"``, no role) gives ``pi = P(gate)``, the
        probability of a structural zero. The base family's distribution parameters keep
        their constraints and roles.

        Returns
        -------
        dict of str to ParamSpec
            The distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentZeroInflatedPoisson().param_specs())
        ['gate_logits', 'rate']
        """
        return {
            "gate_logits": ParamSpec(self.event_shape, "logits_sigmoid"),
            **self._base.param_specs(),
        }

    # ------------------------------------------------------------------ helpers

    def _split(self, p: Params) -> tuple[Tensor, Tensor, Params]:
        """Return ``log pi``, ``log(1 - pi)`` and the base family's distribution parameters."""
        gate = p["gate_logits"]
        base = {k: v for k, v in p.items() if k != "gate_logits"}
        return -F.softplus(-gate), -F.softplus(gate), base

    def _in_support(self, y: Tensor) -> Tensor:
        return (y == 0) | self._base._in_support(y)

    def _stats_mask(self, y: Tensor) -> Tensor:
        # Continuous bases standardise their positive part only (zeros come from the gate).
        return y > 0 if self._continuous_base else torch.ones_like(y, dtype=torch.bool)

    def _target_transform(self, y: Tensor) -> Tensor:
        return self._base._target_transform(y)

    # ------------------------------------------------------------------ densities

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        log_pi, log_1m, base = self._split(p)
        zero = y == 0
        base_y = self._base._safe_value(base) if self._continuous_base else y
        y_base = torch.where(zero, base_y, y)
        lp_base = self._base._log_prob(base, y_base)
        if self._continuous_base:
            lp_zero = log_pi
        else:
            lp_zero = torch.logaddexp(log_pi, log_1m + lp_base)
        lp = torch.where(zero, lp_zero, log_1m + lp_base)
        return torch.where(self._in_support(y), lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        log_pi, log_1m, base = self._split(p)
        pi, one_m = torch.exp(log_pi), torch.exp(log_1m)
        y_base = y.clamp(min=0.0)
        c = pi + one_m * self._base._cdf(base, y_base)
        return torch.where(y < 0, torch.zeros_like(c), c.clamp(max=1.0))

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # The atom at 0 counts only above 0; the base family may have atoms of its own.
        log_pi, log_1m, base = self._split(p)
        pi, one_m = torch.exp(log_pi), torch.exp(log_1m)
        c = pi + one_m * self._base._cdf_below(base, y.clamp(min=0.0))
        return torch.where(y <= 0, torch.zeros_like(c), c.clamp(max=1.0))

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # A point mass pi at 0 and a base B >= 0. From E|X - y| - E|X - X'| / 2 over the
        # mixture, CRPS = (1 - pi) CRPS_B(y) + pi (|y| - (1 - pi) CRPS_B(0)), written as
        # pi |y| + (1 - pi)^2 CRPS_B(0) + (1 - pi) (CRPS_B(y) - CRPS_B(0)): at y = 0 the
        # last term is 0 exactly, where the first form cancels to eps / (1 - pi) relative.
        log_pi, log_1m, base = self._split(p)
        at_y = self._weighted_base_crps(base, y, log_1m)
        at_0 = self._weighted_base_crps(base, torch.zeros_like(y), log_1m)
        step = torch.where(y == 0, torch.zeros_like(at_y), at_y - at_0)
        value = torch.exp(log_pi) * y.abs() + torch.exp(log_1m) * at_0 + step
        return value.clamp(min=0.0)

    def _weighted_base_crps(self, base: Params, y: Tensor, log_w: Tensor) -> Tensor:
        """Return ``exp(log_w) * CRPS_B(y)``; a scale family forms it without overflow."""
        return torch.exp(log_w) * self._base._crps(base, y)

    def _crps_unit(self, dtype: torch.dtype, device: torch.device) -> Tensor | None:
        # The base family's unit, from this head's statistics (the base has none).
        return type(self._base)._crps_unit(self, dtype, device)

    def _mean(self, p: Params) -> Tensor:
        _, log_1m, base = self._split(p)
        return torch.exp(log_1m) * self._base._mean(base)

    def _stddev(self, p: Params) -> Tensor:
        # Centred: (1 - pi) Var_c + pi (1 - pi) E_c^2.
        log_pi, log_1m, base = self._split(p)
        pi, one_m = torch.exp(log_pi), torch.exp(log_1m)
        m, s = self._base._mean(base), self._base._stddev(base)
        return torch.sqrt(one_m * (s * s + pi * m * m))

    # ------------------------------------------------------------------ tail risk

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # pi E[(0 - k)+] + (1 - pi) E_B[(B - k)+]: two non-negative terms.
        log_pi, log_1m, base = self._split(p)
        zero = torch.exp(log_pi) * torch.relu(-k)
        return zero + torch.exp(log_1m) * self._base._expected_excess(base, k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        log_pi, log_1m, base = self._split(p)
        zero = torch.exp(log_pi) * torch.relu(k)
        return zero + torch.exp(log_1m) * self._base._expected_deficit(base, k)

    # ------------------------------------------------------------------ quantiles

    def _base_quantile_at(self, base: Params, q: Tensor, q_upper: Tensor) -> Tensor:
        """Quantiles of the base family at levels ``q`` (and ``1 - q``), ``[..., *q.shape]``."""
        raise NotImplementedError

    def _quantile_at(self, p: Params, q: Tensor) -> Tensor:
        # The mixture cdf is pi + (1 - pi) F_c(y) for y >= 0, at least pi at 0: the quantile is
        # 0 for q <= pi, and otherwise the base quantile at (q - pi) / (1 - pi). One base
        # quantile, continuous or integer, so the graph has one root finder.
        log_pi, log_1m, base = self._split(p)
        pi, one_m = torch.exp(log_pi)[..., None], torch.exp(log_1m)[..., None]
        above = q > pi
        # The base level (q - pi) / (1 - pi) and its complement (1 - q) / (1 - pi).
        info = torch.finfo(q.dtype)
        level = ((q - pi) / one_m).clamp(info.tiny, 1 - info.eps)
        upper = ((1 - q) / one_m).clamp(info.tiny, 1 - info.eps)
        # Below the gate the result is 0: give the base a harmless level there, so that its
        # quantile gradient at a level near 0 cannot reach the sum as NaN.
        half = torch.full_like(level, 0.5)
        level, upper = torch.where(above, level, half), torch.where(above, upper, half)
        yq = self._base_quantile_at(base, level, upper)
        return torch.where(above, yq, torch.zeros_like(yq))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["gate_logits"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q)

    # ------------------------------------------------------------------ sampling

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["gate_logits"])

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return _math.open_uniform(shape, dtype, device, generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return _math.levels_last(self._quantile_at, p, p["gate_logits"], noise)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, batch = self._check_params(p)
        log_pi, _, base = self._split(p)
        shape = tuple(int(s) for s in sample_shape) + batch + self.event_shape
        u = torch.rand(shape, dtype=log_pi.dtype, device=log_pi.device, generator=generator)
        draws = self._base.sample(base, sample_shape, generator)
        return torch.where(u < torch.exp(log_pi), torch.zeros_like(draws), draws)
