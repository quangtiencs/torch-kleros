"""Shared base of matrix-valued Wishart and inverse-Wishart heads."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros._typing import Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

# Relative tolerance for checking symmetry of an input matrix: |Y - Y^T| <= tol * max(1, |Y|).
SYMMETRY_TOLERANCE = 1e-5


def check_matrix_shape(name: str, event_shape: int | Sequence[int]) -> int:
    """Validate ``event_shape`` ending in ``(p, p)`` with ``p >= 2`` and return ``p``."""
    shape = (event_shape,) if isinstance(event_shape, int) else tuple(event_shape)
    if (
        len(shape) < 2
        or not isinstance(shape[-1], int)
        or not isinstance(shape[-2], int)
        or shape[-1] != shape[-2]
        or shape[-1] < 2
    ):
        raise ValueError(
            f"{name} models symmetric positive-definite matrices: event_shape must end in "
            f"(p, p) with p >= 2, got {event_shape!r}"
        )
    return shape[-1]


def log_multivariate_gamma(a: float, p: int) -> float:
    """Return ``log Gamma_p(a) = p(p - 1)/4 log pi + sum_{i=1}^p lgamma(a + (1 - i)/2)``."""
    return 0.25 * p * (p - 1) * math.log(math.pi) + sum(
        math.lgamma(a + 0.5 * (1 - i)) for i in range(1, p + 1)
    )


def bartlett_factor(
    shape: tuple[int, ...],
    df: float,
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    """Draw the lower-triangular Bartlett factor ``A`` with ``A A^T ~ Wishart(df, I_p)``.

    Diagonal entry ``i`` (0-based) is ``sqrt(chi2(df - i))``; strictly lower entries are
    standard normal. ``shape`` ends in ``(p, p)``.
    """
    p = shape[-1]
    batch = shape[:-2]
    z = torch.randn(shape, dtype=dtype, device=device, generator=generator)
    tril_mask = torch.tril(torch.ones(p, p, dtype=dtype, device=device), -1)
    lower = z * tril_mask
    # Diagonal entries: sqrt(2 * Gamma((df - i) / 2, 1)).
    conc = torch.tensor([0.5 * (df - i) for i in range(p)], dtype=dtype, device=device)
    rate = torch.ones_like(conc)
    chi2 = 2.0 * torch.distributions.Gamma(conc, rate).rsample(batch, generator=generator)
    diag = torch.sqrt(chi2.clamp(min=torch.finfo(dtype).tiny))
    return lower + torch.diag_embed(diag)


def cholesky_check(y: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(L_y, valid)`` for symmetric positive-definite matrices ``y``.

    ``valid`` has shape ``y.shape[:-2]`` and is ``True`` where ``y`` is finite, symmetric
    within :data:`SYMMETRY_TOLERANCE` and positive definite. Invalid entries get the
    identity matrix in ``L_y`` so downstream solves keep finite gradients.
    """
    p = y.shape[-1]
    finite = torch.isfinite(y).all((-2, -1))
    y_fin = torch.where(finite[..., None, None], y, torch.zeros_like(y))
    scale = y_fin.abs().amax((-2, -1)).clamp(min=1.0)
    sym = (y_fin - y_fin.mT).abs().amax((-2, -1)) <= SYMMETRY_TOLERANCE * scale
    y_sym = 0.5 * (y_fin + y_fin.mT)
    eye = torch.eye(p, dtype=y.dtype, device=y.device)
    y_safe = torch.where((finite & sym)[..., None, None], y_sym, eye)
    lower, info = torch.linalg.cholesky_ex(y_safe)
    valid = finite & sym & (info == 0)
    return torch.where(valid[..., None, None], lower, eye), valid


class _WishartHead(DistributionHead):
    """Joint head over symmetric positive-definite matrices of shape ``(..., p, p)``."""

    joint_ndims = 2
    has_rsample = True
    has_kl = True
    has_entropy = True
    _tail_error = (
        "symmetric positive-definite matrices have no order, so there is no tail to "
        "average. Use head.mean(p), or head.entropy(p) for the spread"
    )
    # The sign of (p + 1) log|S| in the entropy and of the digamma term's shift: +1 and
    # -(p + 1) for the Wishart, as the inverse-Wishart subclass overrides.
    _inverse = False

    def __init__(
        self,
        *,
        df: float,
        event_shape: Sequence[int],
        min_positive: float = 1e-6,
    ) -> None:
        name = type(self).__name__
        p = check_matrix_shape(name, event_shape)
        df = float(df)
        if not (math.isfinite(df) and df > p - 1):
            raise ValueError(
                f"{name} needs a finite df > p - 1 ({p - 1}) for event_shape={event_shape!r}, "
                f"got df={df!r}"
            )
        self.df = df
        self._dim = p
        self._log_norm = -0.5 * df * p * math.log(2.0) - log_multivariate_gamma(0.5 * df, p)
        # psi_p(df / 2) = sum_i psi(df / 2 + (1 - i) / 2), in float64 once.
        args = torch.tensor([0.5 * (df + 1 - i) for i in range(1, p + 1)], dtype=torch.float64)
        psi = float(torch.special.digamma(args).sum())
        # H = (p + 1) / 2 log|S| + c, with S = L L^T: for the Wishart
        # c = p (p + 1) / 2 log 2 + log Gamma_p(df / 2) - (df - p - 1) / 2 psi_p + df p / 2,
        # and for the inverse Wishart (X^-1, Jacobian |X|^-(p + 1)) the log 2 term with a
        # minus sign and -(df + p + 1) / 2 psi_p.
        sign = -1.0 if self._inverse else 1.0
        shift = (df + p + 1) if self._inverse else (df - p - 1)
        self._entropy_constant = (
            sign * 0.5 * p * (p + 1) * math.log(2.0)
            + log_multivariate_gamma(0.5 * df, p)
            - 0.5 * shift * psi
            + 0.5 * df * p
        )
        super().__init__(event_shape=event_shape, min_positive=min_positive)

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "df": self.df}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``scale_tril`` of shape ``event_shape`` (``"lower_cholesky"``, no role).

        Only the lower triangle of each ``(p, p)`` matrix is stored in the raw layout.
        No standardisation role is used: matrix-valued targets are not shifted or
        elementwise rescaled.

        Returns
        -------
        dict of str to ParamSpec
            The single distribution parameter ``scale_tril``.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.Wishart(event_shape=(2, 2), df=4.0).param_specs()
        {'scale_tril': ParamSpec(shape=(2, 2), constraint='lower_cholesky', role=None)}
        """
        return {"scale_tril": ParamSpec(self.event_shape, "lower_cholesky")}

    def default_quantiles(self) -> tuple[float, ...]:
        """Return ``()``: SPD matrices have no total order, hence no quantiles.

        Asking ``export_onnx`` for quantiles raises ``NotImplementedError``.

        Returns
        -------
        tuple of float
            The empty tuple.

        See Also
        --------
        DistributionHead.default_quantiles : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.Wishart(event_shape=(2, 2), df=4.0).default_quantiles()
        ()
        """
        return ()

    def _entropy(self, p: Params) -> Tensor:
        # (p + 1) / 2 log|L L^T| = (p + 1) sum log diag L.
        diag = torch.diagonal(p["scale_tril"], dim1=-2, dim2=-1)
        return (self._dim + 1) * torch.log(diag).sum(-1) + self._entropy_constant

    def _in_support(self, y: Tensor) -> Tensor:
        _, valid = cholesky_check(y)
        return valid[..., None, None].expand_as(y)

    def _in_support_observed(self, y: Tensor, observed: Tensor) -> Tensor:
        # A matrix is observed whole: a partially observed matrix is out of support.
        all_obs = observed.all((-2, -1))
        any_obs = observed.any((-2, -1))
        partial = any_obs & ~all_obs
        return self._in_support(y) & ~partial[..., None, None]

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        all_obs = observed.all((-2, -1))
        any_obs = observed.any((-2, -1))
        lp = self._log_prob(p, y)
        return torch.where(any_obs & ~all_obs, torch.full_like(lp, -torch.inf), lp)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} has no cdf: symmetric positive-definite matrices have no order"
        )

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} has no quantiles: symmetric positive-definite matrices "
            "have no order"
        )

    def _safe_value(self, p: Params) -> Tensor:
        lower = p["scale_tril"]
        return torch.eye(self._dim, dtype=lower.dtype, device=lower.device).expand_as(lower)

    def _to_support(self, y: Tensor) -> Tensor:
        # Keep draws strictly SPD even when float32 rounding makes a sample near-singular.
        info = torch.finfo(y.dtype)
        y = 0.5 * (y + y.mT)
        y = y.clamp(-info.max / (2 * self._dim), info.max / (2 * self._dim))
        diag_max = torch.diagonal(y, dim1=-2, dim2=-1).amax(-1, keepdim=True).clamp(min=info.tiny)
        eye = torch.eye(self._dim, dtype=y.dtype, device=y.device)
        return y + (100 * info.eps) * diag_max[..., None] * eye
