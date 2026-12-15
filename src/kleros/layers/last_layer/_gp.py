"""Shared core of the sparse variational Gaussian-process last layers (design 0006).

``J`` latent functions ``f_j`` (outputs or classes) share one isotropic kernel (RBF or
Matérn, design 0014) and one whitened variational covariance ``S = L_S L_S^T`` over ``M``
inducing points ``Z``:

    a        = L^-1 k(Z, phi)                      with K_ZZ = L L^T
    mean_j   = c_j + a^T m_j
    var      = sigma0^2 - ||a||^2 + ||L_S^T a||^2   clamped at 0, shared by every j
    KL       = J/2 (tr S - M - log|S|) + 1/2 sum_j ||m_j||^2

The Cholesky factor is computed in float64 (float32 with a larger jitter on MPS, which has
no float64), and always used through its explicit inverse, so that eager, ``.pt2`` and ONNX
results agree. ONNX has no Cholesky: the exporters enter :meth:`_SparseGP._export_constants`,
which computes the inverse once and makes ``forward`` use it as a constant (design 0006, D5).
"""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros import _math
from kleros.layers.last_layer._base import factor_kl, factor_of, quadratic, raw_factor

# Jitter of K_ZZ relative to sigma0^2: fixed (no retry loop, which would be a Python `if`
# on a tensor value), and larger in float32 (GPyTorch's float32 default).
JITTER = {torch.float64: 1e-6, torch.float32: 1e-4}
# Floor of the lengthscale and the output scale.
FLOOR = 1e-6
# Rows used to set the initial lengthscale: the mean pairwise distance of at most this many.
LENGTHSCALE_ROWS = 1000
# Quantiles of the raw OOD score on validation data kept for ood_rank (design 0006, Q3).
OOD_REFERENCE_SIZE = 1001
# Kernels of the sparse GP heads and of RandomFourierFeatures (design 0014, D1).
KERNELS = ("rbf", "matern32", "matern52")
# Floor of the squared distance before its square root in the Matérn kernels. At d2 = 0
# the slope of sqrt is infinite and that of the kernel in r is 0: autograd multiplies them
# into NaN, which reaches the lengthscale through d2 / ell^2. Below the floor the clamp
# passes no gradient, which is exact: every gradient through d2 is 0 where d2 = 0, because
# d(d2)/dx = 2 (x - z) and d2 / ell^2 is 0 for every ell. A floor above 0 keeps d2 = 0
# strictly below it, whatever the clamp passes at its bound. This is the diagonal of K_ZZ,
# and any feature on an inducing point (init_inducing_ puts them on training rows) (design
# 0014, D2).
SQ_DIST_FLOOR = 1e-30


def check_num_inducing(name: str, num_inducing: object) -> int:
    """Return ``num_inducing`` as an int >= 1, or raise ``ValueError``."""
    if isinstance(num_inducing, bool) or not isinstance(num_inducing, int) or num_inducing < 1:
        raise ValueError(
            f"{name} needs an int num_inducing >= 1, the number of inducing points, got "
            f"{num_inducing!r}; 50 is a good start, more costs O(M^2) per sample"
        )
    return num_inducing


def check_kernel(name: str, kernel: object) -> str:
    """Return ``kernel`` if it is one of :data:`KERNELS`, or raise ``ValueError``."""
    if not isinstance(kernel, str) or kernel not in KERNELS:
        raise ValueError(
            f'{name} takes kernel="rbf" (smooth functions), "matern52" (twice '
            f'differentiable) or "matern32" (once differentiable, kinks), got {kernel!r}'
        )
    return kernel


def correlation(d2: Tensor, kernel: str) -> Tensor:
    """Return the kernel at squared distance ``d2``, measured in lengthscales: 1 at 0.

    ``rbf``: ``exp(-d2 / 2)``. ``matern32``: ``(1 + a) exp(-a)``, ``a = sqrt(3 d2)``.
    ``matern52``: ``(1 + a + a^2 / 3) exp(-a)``, ``a = sqrt(5 d2)``. ``kernel`` is a Python
    string, so the choice is not a tensor branch (SPEC §8).
    """
    if kernel == "rbf":
        return torch.exp(-0.5 * d2)
    nu2 = 3.0 if kernel == "matern32" else 5.0
    a = torch.sqrt(nu2 * torch.clamp(d2, min=SQ_DIST_FLOOR))
    poly = 1 + a if kernel == "matern32" else 1 + a + a * a / 3
    return poly * torch.exp(-a)


def _softplus_inverse(value: float) -> float:
    return float(_math.inverse_softplus(torch.tensor(value - FLOOR, dtype=torch.float64)))


def _sq_dist(a: Tensor, b: Tensor) -> Tensor:
    """Squared distances ``[..., P, Q]`` in the expanded form, clamped at 0.

    Callers centre both arguments on the mean of the inducing points first, which keeps
    the expanded form as accurate as direct differences (design 0006, D4).
    """
    cross = a @ b.transpose(-1, -2)
    d2 = a.pow(2).sum(-1, keepdim=True) - 2 * cross + b.pow(2).sum(-1)[..., None, :]
    return torch.clamp(d2, min=0)


class _SparseGP:
    """Mixin of the sparse GP heads: parameters, forward pass, KL, initialisation, export.

    The head calls :meth:`_init_gp` after ``super().__init__`` and :meth:`_gp` on the
    features in ``_unit_params``.
    """

    in_features: int
    inducing_points: nn.Parameter
    inducing_loc: nn.Parameter
    constant: nn.Parameter
    scale_tril_raw: nn.Parameter
    lengthscale_rho: nn.Parameter
    outputscale_rho: nn.Parameter
    kernel: str
    inducing_initialised: Tensor
    ood_reference: Tensor | None
    _frozen_inverse: Tensor | None

    def _init_gp(self, num_latent: int, num_inducing: int, kernel: str) -> None:
        module = self
        assert isinstance(module, nn.Module)
        M, D = num_inducing, self.in_features
        self.kernel = kernel
        module.inducing_points = nn.Parameter(torch.randn(M, D))
        module.lengthscale_rho = nn.Parameter(torch.tensor(_softplus_inverse(1.0)))
        module.outputscale_rho = nn.Parameter(torch.tensor(_softplus_inverse(1.0)))
        module.inducing_loc = nn.Parameter(torch.zeros(num_latent, M))
        module.constant = nn.Parameter(torch.zeros(num_latent))
        # S = I: the whitened prior, as GPyTorch's Cholesky variational distribution starts.
        module.scale_tril_raw = nn.Parameter(raw_factor(1, M, True, 1.0))
        module.register_buffer("inducing_initialised", torch.tensor(False))
        module.register_buffer("ood_reference", None)
        self._frozen_inverse = None

    # ------------------------------------------------------------------ hyper-parameters

    @property
    def num_inducing(self) -> int:
        """Number of inducing points :math:`M`.

        Set by the constructor's ``num_inducing``; the inducing points are a parameter of
        shape ``(num_inducing, in_features)``.

        See Also
        --------
        init_inducing_ : Places the inducing points on training features.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.SparseGPRegressionNormal(in_features=4, num_inducing=7).num_inducing
        7
        """
        return int(self.inducing_points.shape[0])

    def _lengthscale(self) -> Tensor:
        return F.softplus(self.lengthscale_rho) + FLOOR

    def _outputscale(self) -> Tensor:
        """Return the prior variance ``sigma0^2`` of every latent function."""
        return F.softplus(self.outputscale_rho) + FLOOR

    def _scale_tril(self) -> Tensor:
        return factor_of(self.scale_tril_raw, self.num_inducing, True)[0]

    # ------------------------------------------------------------------ core

    def _cholesky_dtype(self) -> torch.dtype:
        # MPS has no float64; the device type is a Python value, not a tensor value.
        return torch.float32 if self.inducing_points.device.type == "mps" else torch.float64

    def _inverse(self) -> Tensor:
        """Return ``L^-1``, ``L L^T = K_ZZ + jitter * sigma0^2 * I``, ``[M, M]``."""
        if self._frozen_inverse is not None:
            return self._frozen_inverse
        dtype = self._cholesky_dtype()
        z = self.inducing_points.to(dtype)
        z = z - z.mean(0)
        ell, s0 = self._lengthscale().to(dtype), self._outputscale().to(dtype)
        eye = torch.eye(self.num_inducing, dtype=dtype, device=z.device)
        kzz = s0 * correlation(_sq_dist(z, z) / (ell * ell), self.kernel)
        kzz = kzz + JITTER[dtype] * s0 * eye
        chol = torch.linalg.cholesky(kzz)
        inverse: Tensor = torch.linalg.solve_triangular(chol, eye, upper=False)
        return inverse

    def _basis(self, phi: Tensor) -> tuple[Tensor, Tensor]:
        """Return the rows ``a = L^-1 k(Z, phi)``, ``[..., M]``, and ``sigma0^2``.

        ``phi`` is in the compute dtype (at least float32), ``[..., D]``.
        """
        dtype = phi.dtype
        z = self.inducing_points.to(dtype)
        centre = z.mean(0)
        ell, s0 = self._lengthscale().to(dtype), self._outputscale().to(dtype)
        d2 = _sq_dist((phi - centre)[..., None, :], z - centre)[..., 0, :]  # [..., M]
        kxz = s0 * correlation(d2 / (ell * ell), self.kernel)
        return kxz @ self._inverse().to(dtype).T, s0

    def _gp(self, phi: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the latent means ``[..., J]``, the shared variance ``[...]`` and ``sigma0^2``.

        ``phi`` is in the compute dtype (at least float32), ``[..., D]``.
        """
        dtype = phi.dtype
        a, s0 = self._basis(phi)
        mean = self.constant.to(dtype) + a @ self.inducing_loc.to(dtype).T
        spread = quadratic(a, self._scale_tril().to(dtype)[None], True)[..., 0]
        var = torch.clamp(s0 - a.pow(2).sum(-1) + spread, min=0)
        return mean, var, s0

    def _gp_kl(self) -> Tensor:
        """Return the centred KL divergence from ``q(u)`` to the whitened prior."""
        dtype = torch.promote_types(self.inducing_loc.dtype, torch.float32)
        factor = self._scale_tril().to(dtype)[None]
        rows = torch.ones(1, self.inducing_loc.shape[0], dtype=dtype, device=factor.device)
        return factor_kl(factor, True, rows) + 0.5 * self.inducing_loc.to(dtype).pow(2).sum()

    # ------------------------------------------------------------------ export

    @contextmanager
    def _export_constants(self) -> Iterator[None]:
        """Use ``L^-1`` as a constant inside the block: the exporters enter it (D5)."""
        with torch.no_grad():
            self._frozen_inverse = self._inverse().detach()
        try:
            yield
        finally:
            self._frozen_inverse = None

    def _gp_export_warnings(self) -> list[str]:
        messages = []
        if not bool(self.inducing_initialised):
            messages.append(self._not_initialised_message())
        with torch.no_grad():
            z = self.inducing_points.double()
            widest = float(torch.pdist(z).max()) if self.num_inducing > 1 else 0.0
            ell = float(self._lengthscale())
        if ell > widest:
            messages.append(
                f"{self._gp_name()}: the lengthscale {ell:.3g} exceeds the largest distance "
                f"between inducing points ({widest:.3g}), so every input looks close to them "
                "and ood_score loses its meaning; train longer, or call init_inducing_ on "
                "features that cover the data"
            )
        return messages

    def _not_initialised_message(self) -> str:
        return (
            f"{self._gp_name()}: the inducing points were never initialised, so they lie far "
            "from the features and the head cannot fit; call head.init_inducing_(features) "
            "with the features of training inputs before training"
        )

    def _gp_name(self) -> str:
        assert isinstance(self, nn.Module)
        return type(self).__name__

    # ------------------------------------------------------------------ initialisation

    @torch.no_grad()
    def _init_inducing(self, features: Tensor, generator: torch.Generator | None) -> None:
        name, M, D = self._gp_name(), self.num_inducing, self.in_features
        if not isinstance(features, Tensor) or features.ndim < 2 or features.shape[-1] != D:
            shape = tuple(features.shape) if isinstance(features, Tensor) else type(features)
            raise ValueError(
                f"{name}.init_inducing_ expects features of shape [N, in_features] = [N, {D}], "
                f"got {shape}; pass backbone(x_train) for a sample of training inputs"
            )
        rows = features.detach().reshape(-1, D)
        n = rows.shape[0]
        if n < M:
            raise ValueError(
                f"{name}.init_inducing_ draws num_inducing={M} rows without replacement, got "
                f"{n} rows; pass more training features, or build the head with "
                f"num_inducing={n}"
            )
        if not bool(torch.isfinite(rows).all()):
            raise ValueError(f"{name}.init_inducing_ got features that are not finite")
        if n < 2:
            raise ValueError(
                f"{name}.init_inducing_ sets the lengthscale from distances between rows and "
                f"needs at least 2 rows, got {n}; pass more training features"
            )
        pick = torch.randperm(n, generator=generator)[:M].to(rows.device)
        sub = torch.randperm(n, generator=generator)[:LENGTHSCALE_ROWS].to(rows.device)
        ell = float(torch.pdist(rows[sub].double()).mean())
        if not ell > 0:
            raise ValueError(
                f"{name}.init_inducing_ got features that are all equal: the backbone maps "
                "every input to the same point; check the backbone and its inputs"
            )
        self.inducing_points.copy_(rows[pick])
        self.lengthscale_rho.fill_(_softplus_inverse(max(ell, 2 * FLOOR)))
        # The whitened posterior refers to the old points: restart it at the prior.
        self.inducing_loc.zero_()
        self.scale_tril_raw.copy_(raw_factor(1, M, True, 1.0))
        self.inducing_initialised.fill_(True)

    # ------------------------------------------------------------------ OOD rank (Q3, Q6)

    def _ood_raw(self, raw: Tensor) -> Tensor:
        """Return the raw OOD score of the features ``raw``, higher = more unfamiliar."""
        raise NotImplementedError

    def _ood_rank(self, score: Tensor) -> Tensor:
        """Return the mid-rank of ``score`` among the reference, ``[...]``, in ``[0, 1]``.

        Comparisons and a mean only (no ``searchsorted``, which ONNX lacks, SPEC §8).
        """
        assert self.ood_reference is not None
        ref = self.ood_reference.to(score.dtype)
        above = (score[..., None] > ref).to(score.dtype).mean(-1)
        at_or_above = (score[..., None] >= ref).to(score.dtype).mean(-1)
        return 0.5 * (above + at_or_above)

    @torch.no_grad()
    def _fit_ood_reference(self, batches: Tensor | Iterable[Tensor]) -> None:
        name, D = self._gp_name(), self.in_features
        if isinstance(batches, Tensor):
            batches = [batches]
        scores = []
        for features in batches:
            if not isinstance(features, Tensor) or features.shape[-1:] != (D,):
                shape = tuple(features.shape) if isinstance(features, Tensor) else type(features)
                raise ValueError(
                    f"{name}.estimate_ood_reference_ expects features of shape [B..., {D}], "
                    f"got {shape}; pass backbone(x_val) for held-out validation inputs"
                )
            raw = features.detach().reshape(-1, D)
            raw = raw.to(torch.promote_types(raw.dtype, torch.float32))
            scores.append(self._ood_raw(raw).double().cpu())
        r = torch.cat(scores) if scores else torch.empty(0, dtype=torch.float64)
        if r.numel() == 0:
            raise ValueError(
                f"{name}.estimate_ood_reference_ got no features; pass backbone(x_val) for "
                "held-out validation inputs"
            )
        if not bool(torch.isfinite(r).all()):
            raise ValueError(
                f"{name}.estimate_ood_reference_ got features whose score is not finite; "
                "check that the features are finite"
            )
        # Linear interpolation between order statistics (torch.quantile caps the size).
        ordered = torch.sort(r).values
        pos = torch.linspace(0, 1, OOD_REFERENCE_SIZE, dtype=torch.float64) * (r.numel() - 1)
        lo = torch.floor(pos).long()
        hi = torch.clamp(lo + 1, max=r.numel() - 1)
        ref = ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
        self.ood_reference = ref.float().to(self.inducing_points.device)

    def _rank_hint(self, name: str) -> str:
        if name == "ood_rank" and self.ood_reference is None:
            return (
                "; call head.estimate_ood_reference_(backbone(x_val)) on held-out validation "
                "features first"
            )
        return ""

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # The reference exists only after estimate_ood_reference_: create it so that a
        # state dict with one loads into a new head.
        key = prefix + "ood_reference"
        if key in state_dict and self.ood_reference is None:
            self.ood_reference = torch.empty_like(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)  # type: ignore[misc]
