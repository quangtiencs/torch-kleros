"""Private base of heads with one ``loc`` and one ``scale`` per element."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec


class _MarginalRisk:
    """Tail risk of a head whose elements are ``loc + scale * Z``, Z of a standard family.

    Mixed in before :class:`DistributionHead` by joint heads (their marginals) and by
    last layers (their predictive distribution): ``_marginal`` returns ``loc`` and
    ``scale`` of each element and ``_standard_head`` a head of the family, whose
    constants of the standard distribution serve ``loc + scale * c`` (SPEC §9.16,
    design 0027).
    """

    has_cvar = True

    def _marginal(self, p: Params) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    @property
    def _standard_head(self) -> "_LocationScaleHead":
        raise NotImplementedError

    def _check_marginal_mean(self) -> None:
        if "mean" not in self._standard_head.supported_summaries():
            df = getattr(self, "df", None)
            raise ValueError(
                f"{type(self).__name__} has no mean for df <= 1, got df={df!r}, so its "
                "expected excess and conditional values at risk are infinite; use df > 1"
            )

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        self._check_marginal_mean()
        loc, scale = self._marginal(p)
        return scale * self._standard_head._standard_excess((k - loc) / scale)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        self._check_marginal_mean()
        loc, scale = self._marginal(p)
        return scale * self._standard_head._standard_deficit((k - loc) / scale)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        self._check_marginal_mean()
        loc, scale = self._marginal(p)
        c = self._standard_head._standard_tail_means(levels, upper)
        ct = torch.tensor(c, dtype=loc.dtype, device=loc.device)
        return loc[..., None] + scale[..., None] * ct


class _LocationScaleHead(DistributionHead):
    """``loc`` (real, location) and ``scale`` (positive, scale), both of shape event_shape.

    Subclasses provide the standard family through ``_standard_*`` hooks on
    ``z = (y - loc) / scale`` and ``_standard_quantiles``.
    """

    has_rsample = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` and ``scale``, both of shape ``event_shape``.

        ``loc`` is ``"real"`` with role ``"location"``; ``scale`` is ``"positive"`` with role
        ``"scale"``. The raw layout lists all locations, then all scales, row-major.

        Returns
        -------
        dict of str to ParamSpec
            The two distribution parameters, in raw-layout order.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentNormal(event_shape=2).param_specs())
        ['loc', 'scale']
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "scale": ParamSpec(e, "positive", role="scale"),
        }

    # Standard family, on z = (y - loc) / scale.
    def _standard_log_prob(self, z: Tensor) -> Tensor:
        raise NotImplementedError

    def _standard_cdf(self, z: Tensor) -> Tensor:
        raise NotImplementedError

    def _standard_quantiles(self, levels: list[float]) -> list[float]:
        raise NotImplementedError

    def _standard_log_cdf_pair(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``log F(z)`` and ``log(1 - F(z))``, each accurate in its tail."""
        raise NotImplementedError

    def _standard_from_log_pair(self, log_f: Tensor, log_s: Tensor) -> Tensor:
        """Return ``F^-1`` of the level given as ``log q`` and ``log(1 - q)``."""
        raise NotImplementedError

    def _standard_excess(self, z: Tensor) -> Tensor:
        """Return ``E[(Z - z)+]`` of the standard distribution, ONNX-safe."""
        raise NotImplementedError

    def _standard_deficit(self, z: Tensor) -> Tensor:
        """Return ``E[(z - Z)+]``; ``_standard_excess(-z)`` for a symmetric family."""
        return self._standard_excess(-z)

    def _standard_tail_means(self, levels: list[float], upper: bool) -> list[float]:
        """Return the conditional values at risk of the standard distribution, in Python."""
        raise NotImplementedError

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        scale = p["scale"]
        return scale * self._standard_excess((k - p["loc"]) / scale)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        scale = p["scale"]
        return scale * self._standard_deficit((k - p["loc"]) / scale)

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # loc + scale * c, with c the constant of the standard distribution (design 0027).
        loc = p["loc"]
        c = self._standard_tail_means(levels, upper)
        ct = torch.tensor(c, dtype=loc.dtype, device=loc.device)
        return loc[..., None] + p["scale"][..., None] * ct

    def _normal_score(self, p: Params, y: Tensor) -> Tensor:
        log_f, log_s = self._standard_log_cdf_pair((y - p["loc"]) / p["scale"])
        return _math.ndtri_log(log_f, log_s)

    def _from_normal_score(self, p: Params, w: Tensor) -> Tensor:
        z = self._standard_from_log_pair(_math.log_ndtr_safe(w), _math.log_ndtr_safe(-w))
        return p["loc"] + p["scale"] * z

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        loc, scale = p["loc"], p["scale"]
        return self._standard_log_prob((y - loc) / scale) - torch.log(scale)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return self._standard_cdf((y - p["loc"]) / p["scale"])

    def _mean(self, p: Params) -> Tensor:
        return p["loc"]

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(self._standard_quantiles(levels), dtype=loc.dtype, device=loc.device)
        return loc[..., None] + p["scale"][..., None] * z

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return p["loc"] + p["scale"] * noise
