"""Private base of the per-element mixtures of one location-scale family."""

from collections.abc import Sequence
from typing import ClassVar

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads._location_scale import _LocationScaleHead

# Newton steps after the bisection of the quantiles, in float64 only (design 0021).
MIXTURE_NEWTON_STEPS = 2


class _MixtureHead(DistributionHead):
    """``K`` components of one location-scale family per element, with weights ``logits``.

    Subclasses return the family in :meth:`_make_component` (a location-scale head whose
    ``_standard_*`` hooks act on ``z = (t - loc) / scale``). With ``_log_target`` the
    mixture lives on ``t = log y`` (log-normal components).
    """

    _noise_names = ("eps", "u")
    has_cvar = True
    _log_target: ClassVar[bool] = False
    _comp: _LocationScaleHead  # standard family, for densities, cdfs, quantiles and noise
    _moment_comp: _LocationScaleHead  # family in original units, for moments and to_torch

    def __init__(
        self,
        *,
        num_components: int,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
        bisection_steps: int = 30,
    ) -> None:
        name = type(self).__name__
        if (
            isinstance(num_components, bool)
            or not isinstance(num_components, int)
            or (num_components < 1)
        ):
            raise ValueError(f"{name} needs an int num_components >= 1, got {num_components!r}")
        if (
            isinstance(bisection_steps, bool)
            or not isinstance(bisection_steps, int)
            or (bisection_steps < 1)
        ):
            raise ValueError(f"bisection_steps must be an int >= 1, got {bisection_steps!r}")
        self.num_components = num_components
        self.bisection_steps = bisection_steps
        comp, moment_comp = self._make_component()
        # Plain attributes, not submodules: they hold no weights and no state.
        object.__setattr__(self, "_comp", comp)
        object.__setattr__(self, "_moment_comp", moment_comp)
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def _make_component(self) -> tuple[_LocationScaleHead, _LocationScaleHead]:
        raise NotImplementedError

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits``, ``loc`` and ``scale``, each of shape ``(*event_shape, K)``.

        The raw layout lists all logits, then all locations, then all scales, each
        flattened row-major with the component index varying fastest.

        Returns
        -------
        dict of str to ParamSpec
            The three distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.IndependentMixtureNormal(num_components=2)
        >>> {name: spec.shape for name, spec in head.param_specs().items()}
        {'logits': (2,), 'loc': (2,), 'scale': (2,)}
        """
        shape = self.event_shape + (self.num_components,)
        return {
            "logits": ParamSpec(shape, "logits_softmax"),
            "loc": ParamSpec(shape, "real", role="location"),
            "scale": ParamSpec(shape, "positive", role="scale"),
        }

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "num_components": self.num_components}

    def _constructor_kwargs(self) -> dict[str, object]:
        return {**super()._constructor_kwargs(), "bisection_steps": self.bisection_steps}

    def supported_summaries(self) -> tuple[str, ...]:
        """Return the summaries that exist for the component family.

        A mixture has a mean or a standard deviation exactly when its components do: always
        for most families, for ``df > 1`` and ``df > 2`` with Student's t components. The
        entropy of a mixture has no closed form, so the components' ``"entropy"`` is left
        out.

        Returns
        -------
        tuple of str
            A subset of ``("mean", "stddev")``.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentMixtureNormal(num_components=2).supported_summaries()
        ('mean', 'stddev')
        """
        own = self._moment_comp.supported_summaries()
        return tuple(s for s in own if s != "entropy") + self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return the default summaries of the component family.

        ``("mean",)`` when the mean exists, otherwise nothing; quantiles are served anyway.

        Returns
        -------
        tuple of str
            The summaries that ``export_onnx`` serves by default.

        See Also
        --------
        DistributionHead.default_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentMixtureNormal(num_components=2).default_summaries()
        ('mean',)
        """
        return self._moment_comp.default_summaries()

    # ------------------------------------------------------------------ the target space

    def _target_transform(self, y: Tensor) -> Tensor:
        return torch.log(y) if self._log_target else y

    def _in_support(self, y: Tensor) -> Tensor:
        finite = torch.isfinite(y)
        return finite & (y > 0) if self._log_target else finite

    def _to_space(self, y: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``t`` (``log y`` for log targets, safe outside the support) and a mask."""
        if not self._log_target:
            return y, torch.ones_like(y, dtype=torch.bool)
        positive = y > 0
        return torch.log(torch.where(positive, y, torch.ones_like(y))), positive

    def _from_space(self, t: Tensor) -> Tensor:
        return torch.exp(t) if self._log_target else t

    # ------------------------------------------------------------------ hooks

    def _bisection_cdf(self, z: Tensor) -> Tensor:
        """Return the standard component cdf used inside the bisection."""
        return self._comp._standard_cdf(z)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        t, valid = self._to_space(y)
        scale = p["scale"]
        z = (t[..., None] - p["loc"]) / scale
        comp = self._comp._standard_log_prob(z) - torch.log(scale)
        lp = torch.logsumexp(torch.log_softmax(p["logits"], -1) + comp, -1)
        if self._log_target:
            lp = lp - t
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _cdf_at(self, p: Params, x: Tensor, tails: bool = False) -> Tensor:
        """Cdf at points ``x`` of the target space, shape ``[B..., *E, S]``.

        ``tails`` uses the component's own cdf; bisection may use a cheaper one whose
        absolute accuracy suffices for levels in ``[1e-4, 1 - 1e-4]``.
        """
        w = torch.softmax(p["logits"], -1)[..., None]
        z = (x[..., None, :] - p["loc"][..., None]) / p["scale"][..., None]
        cdf = self._comp._standard_cdf(z) if tails else self._bisection_cdf(z)
        return (w * cdf).sum(-2)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        t, valid = self._to_space(y)
        c = self._cdf_at(p, t[..., None], tails=True)[..., 0]
        return torch.where(valid, c, torch.zeros_like(c))

    def _component_moments(self, p: Params) -> tuple[Tensor, Tensor]:
        comp_p = {"loc": p["loc"], "scale": p["scale"]}
        return self._moment_comp._mean(comp_p), self._moment_comp._stddev(comp_p)

    def _mean(self, p: Params) -> Tensor:
        # The component means alone: a Student's t mixture with 1 < df <= 2 has no stddev.
        m = self._moment_comp._mean({"loc": p["loc"], "scale": p["scale"]})
        return (torch.softmax(p["logits"], -1) * m).sum(-1)

    def _stddev(self, p: Params) -> Tensor:
        # Centred: sum_k w_k (s_k^2 + (m_k - mean)^2), never sum_k w_k (s_k^2 + m_k^2) - mean^2.
        w = torch.softmax(p["logits"], -1)
        m, s = self._component_moments(p)
        mean = (w * m).sum(-1, keepdim=True)
        return torch.sqrt((w * (s * s + (m - mean) ** 2)).sum(-1))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(self._comp._standard_quantiles(levels), dtype=loc.dtype, device=loc.device)
        # Exact bracket: at the smallest component quantile every component cdf is <= q, at
        # the largest every one is >= q, so the mixture cdf straddles q.
        component_q = loc[..., None] + p["scale"][..., None] * z  # [B..., *E, K, S]
        lo, hi = component_q.amin(-2), component_q.amax(-2)
        target = torch.tensor(levels, dtype=loc.dtype, device=loc.device)
        # float64 polishes the root with Newton: 30 steps leave up to 3e-5 in level where the
        # components lie far apart, 2 Newton steps 3e-12. float32 is at its rounding after
        # the bisection, so it gains nothing (design 0021).
        polish = MIXTURE_NEWTON_STEPS if loc.dtype == torch.float64 else 0
        t = _math.bisect(
            lambda x: self._cdf_at(p, x),
            lo,
            hi,
            target,
            self.bisection_steps,
            density=lambda x: self._density_at(p, x),
            newton_steps=polish,
        )
        return self._from_space(t)

    # ------------------------------------------------------------------ tail risk

    def _check_mixture_mean(self) -> None:
        if "mean" not in self._moment_comp.supported_summaries():
            df = getattr(self, "df", None)
            raise ValueError(
                f"{type(self).__name__} has no mean for df <= 1, got df={df!r}, so its "
                "expected excess and conditional values at risk are infinite; use df > 1"
            )

    def _weighted(self, p: Params, k: Tensor, upper: bool, axis: int = 0) -> Tensor:
        """Return ``sum_j w_j E_j[(Y - k)+]`` (or the deficit), the components on the last axis.

        ``axis`` is the number of axes between the element and the component axis of the
        distribution parameters that ``k`` carries, 1 for a levels axis.
        """
        self._check_mixture_mean()
        expand = (...,) + (None,) * axis + (slice(None),)
        comp = {"loc": p["loc"][expand], "scale": p["scale"][expand]}
        w = torch.softmax(p["logits"], -1)[expand]
        part = (
            self._moment_comp._expected_excess(comp, k[..., None])
            if upper
            else self._moment_comp._expected_deficit(comp, k[..., None])
        )
        return (w * part).sum(-1)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        return self._weighted(p, k, upper=True)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        return self._weighted(p, k, upper=False)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # Rockafellar and Uryasev at the bisected quantile: an error d of the quantile
        # moves the result by about f d^2 / (1 - level), second order.
        self._check_mixture_mean()
        q = self._quantiles(p, levels)
        inv = [1 / (1 - lv) if upper else 1 / lv for lv in levels]
        mass = torch.tensor(inv, dtype=q.dtype, device=q.device)
        part = self._weighted(p, q, upper, axis=1)
        return q + part * mass if upper else q - part * mass

    def _density_at(self, p: Params, x: Tensor) -> Tensor:
        """Density at points ``x`` of the target space (of ``log y`` for log targets)."""
        log_w = torch.log_softmax(p["logits"], -1)[..., None]
        scale = p["scale"][..., None]
        z = (x[..., None, :] - p["loc"][..., None]) / scale
        comp = self._comp._standard_log_prob(z) - torch.log(scale)
        return torch.exp(torch.logsumexp(log_w + comp, -2))

    def _safe_value(self, p: Params) -> Tensor:
        first = p["loc"][..., 0]
        return torch.exp(first.clamp(-80, 80)) if self._log_target else first

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        eps = self._comp._draw_noise(shape, dtype, device, generator)
        assert isinstance(eps, Tensor)
        return {"eps": eps, "u": torch.rand(shape, dtype=dtype, device=device, generator=generator)}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        u, eps = noise["u"], noise["eps"]
        k = self.num_components
        cum = torch.cumsum(torch.softmax(p["logits"], -1), -1)
        index = (cum < u[..., None]).sum(-1, keepdim=True).clamp(max=k - 1)
        shape = tuple(u.shape) + (k,)
        loc = torch.gather(p["loc"].expand(shape), -1, index)[..., 0]
        scale = torch.gather(p["scale"].expand(shape), -1, index)[..., 0]
        return self._from_space(loc + scale * eps)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        components = self._moment_comp._to_torch({"loc": p["loc"], "scale": p["scale"]})
        return torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(logits=p["logits"]), components
        )
