"""Private base of the last-layer heads: heads that own a Bayesian last layer (design 0002).

A last-layer head is a distribution head and a Bayesian module at the same time. Its input
is the features of the network, not raw outputs, and its forward pass integrates over the
posterior of its own weights in closed form, so it never samples them.

The posterior covariance of a weight row is ``D_s L~ L~^T D_s`` with ``D_s = diag(s)`` the
prior scales and ``L~`` a lower-triangular factor with a positive diagonal. ``L~`` is
unit-free (``L~ = I`` is the prior), which keeps the KL divergence a sum of non-negative
terms that does not depend on ``s`` (design 0002, section 3).
"""

import math
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros import _math, constraints
from kleros._typing import Params
from kleros.layers.bayesian._base import BayesianModule
from kleros.layers.ensemble.linear import LinearEnsemble
from kleros.layers.heads._base import DistributionHead, _dtype_of
from kleros.layers.matryoshka.linear import MatryoshkaLinear

# Jitter of the fitted class covariances of the feature density, relative to the mean
# feature variance.
DENSITY_JITTER = 1e-4
# Floor of the diagonal of L~. L~ is unit-free, so the floor is relative to the prior scale.
TRIL_FLOOR = 1e-6
COVARIANCES = ("dense", "diagonal")


def check_in_features(name: str, in_features: object) -> int:
    """Return ``in_features`` as an int >= 1, or raise ``ValueError``."""
    if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features < 1:
        raise ValueError(
            f"{name} needs an int in_features >= 1, the number of features of the layer "
            f"below, got {in_features!r}"
        )
    return in_features


def check_positive(name: str, arg: str, value: object) -> float:
    """Return ``value`` as a finite float > 0, or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} needs a finite {arg} > 0, got {value!r}")
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} needs a finite {arg} > 0, got {value!r}")
    return value


def check_init_scale(name: str, init_scale: object) -> float:
    """Return ``init_scale`` in ``(0, 1]``, or raise ``ValueError``."""
    if isinstance(init_scale, bool) or not isinstance(init_scale, int | float):
        raise ValueError(f"{name} needs 0 < init_scale <= 1, got {init_scale!r}")
    if not 0 < float(init_scale) <= 1:
        raise ValueError(
            f"{name} needs 0 < init_scale <= 1 (the initial posterior scale as a fraction of "
            f"the prior scale), got {init_scale!r}"
        )
    return float(init_scale)


def check_covariance(name: str, covariance: object) -> str:
    """Return ``covariance`` if it is ``"dense"`` or ``"diagonal"``, or raise ``ValueError``."""
    if covariance not in COVARIANCES:
        raise ValueError(
            f"{name} takes covariance='dense' or 'diagonal', got {covariance!r}; 'diagonal' "
            "costs D weights instead of D(D + 1)/2"
        )
    return str(covariance)


def raw_factor(count: int, n: int, dense: bool, init_scale: float) -> Tensor:
    """Return the raw values of ``count`` factors ``L~ = init_scale * I`` of size ``n``.

    Dense factors are packed row by row as the ``lower_cholesky`` constraint stores them
    (``[count, n(n + 1)/2]``); diagonal factors are ``[count, n]``.
    """
    diag = float(_math.inverse_softplus(torch.tensor(init_scale - TRIL_FLOOR, dtype=torch.float64)))
    if not dense:
        return torch.full((count, n), diag)
    rows, cols = torch.tril_indices(n, n)
    packed = torch.zeros(count, n * (n + 1) // 2)
    packed[:, rows == cols] = diag
    return packed


def factor_of(raw: Tensor, n: int, dense: bool) -> Tensor:
    """Return ``L~`` (``[count, n, n]``) or its diagonal (``[count, n]``) from ``raw``."""
    if not dense:
        return F.softplus(raw) + TRIL_FLOOR
    c = constraints.get("lower_cholesky")
    return c.forward(c.unflatten(raw, (n, n)), TRIL_FLOOR)


def quadratic(u: Tensor, factor: Tensor, dense: bool) -> Tensor:
    """Return ``||L~_c^T u||^2`` for every factor ``c``: ``[..., count]``.

    One matmul against the factors side by side, ``[..., n] @ [n, count * n]``, so no
    ``[..., count, n, n]`` broadcast is ever formed (design 0002, D3).
    """
    if not dense:
        return (u[..., None, :] * factor).pow(2).sum(-1)
    count, n = factor.shape[0], factor.shape[-1]
    side = factor.permute(1, 0, 2).reshape(n, count * n)
    return (u @ side).reshape(u.shape[:-1] + (count, n)).pow(2).sum(-1)


def factor_kl(factor: Tensor, dense: bool, scale: Tensor) -> Tensor:
    """Return ``sum_rows 1/2 [sum_i phi(c d_i^2) + c sum_{i>k} L_ik^2]`` for the rows' ``c``.

    ``factor`` holds ``count`` factors and ``scale`` one ``c`` per weight row,
    ``[count, rows]`` (rows share a factor along the second axis). This is the covariance
    part of ``KL(N(m, c D_s L L^T D_s) || N(0, D_s^2))``; every term is >= 0 and it is 0 at
    the prior (SPEC §8).
    """
    d = factor if not dense else torch.diagonal(factor, dim1=-2, dim2=-1)
    r = scale[..., None] * (d * d)[:, None, :]  # [count, rows, n]
    total = _math.phi_ratio(r, torch.ones_like(r)).sum()
    if dense:
        off = torch.tril(factor, -1).pow(2).sum((-1, -2))  # [count]
        total = total + (scale * off[:, None]).sum()
    return 0.5 * total


def singular_range(factor: Tensor, dense: bool) -> tuple[Tensor, Tensor]:
    """Return the smallest and largest singular values of each factor, ``[count]`` each."""
    if not dense:
        return factor.amin(-1), factor.amax(-1)
    s = torch.linalg.svdvals(factor.double())
    return s[..., -1].to(factor.dtype), s[..., 0].to(factor.dtype)


class _LastLayerHead(DistributionHead, BayesianModule):
    """A distribution head that owns its last layer and a Gaussian posterior over it.

    Subclasses set ``self._layer_*`` hyper-parameters, register their weights after
    ``super().__init__`` and implement ``_unit_params`` (features to standardised
    distribution parameters), ``_train_nll`` and :meth:`kl`.
    """

    # Last-layer heads integrate over their posterior; they never sample their weights.
    _samples_weights: ClassVar[bool] = False
    # Hyper-parameters of the prior, set by the subclasses (the bias ones if they have one).
    _layer_prior_scale: float
    _layer_bias: bool = False
    _layer_bias_prior_scale: float = 1.0

    def __init__(
        self,
        *,
        in_features: int,
        event_shape: int | Sequence[int] = (),
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        self.in_features = check_in_features(type(self).__name__, in_features)
        super().__init__(
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )
        # The input is the features: input_size, params_size and the size error follow.
        self._input_size = self.in_features

    def _signature_kwargs(self) -> dict[str, object]:
        return {"in_features": self.in_features, **super()._signature_kwargs()}

    @property
    def sampling(self) -> bool:
        """Always ``False``: the head integrates over its posterior instead of sampling.

        Training mode and :func:`kleros.infer.mc_sample` leave its output unchanged, so an
        exported graph keeps the epistemic uncertainty (design 0002, D6).

        See Also
        --------
        kleros.layers.BayesianModule.sampling : The flag of the modules that sample.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.VariationalRegressionNormal(in_features=4).sampling
        False
        """
        return False

    def init_bias_(
        self,
        proj: nn.Linear | LinearEnsemble | MatryoshkaLinear,
        zero_weight: bool = False,
        **values: float | Tensor,
    ) -> None:
        """Raise ``TypeError``: a last-layer head has no projection to initialise.

        The head's input is the features, not the output of a projection, so there is no
        bias to set; its starting point comes from the standardisation statistics.

        Parameters
        ----------
        proj : torch.nn.Module
            Ignored.
        zero_weight : bool, default=False
            Ignored.
        **values : float or Tensor
            Ignored.

        Raises
        ------
        TypeError
            Always.

        See Also
        --------
        DistributionHead.estimate_target_stats_ : Sets the starting point of the head.

        Examples
        --------
        >>> import torch.nn as nn
        >>> import kleros
        >>> head = kleros.layers.VariationalRegressionNormal(in_features=4)
        >>> head.init_bias_(nn.Linear(2, 4), loc=0.0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        TypeError: VariationalRegressionNormal owns its last layer, so there is no proj ...
        """
        raise TypeError(
            f"{type(self).__name__} owns its last layer, so there is no proj to initialise; "
            "it starts at loc = target_loc and noise_scale = target_scale (regression) or "
            "at the class prior (classification): call estimate_target_stats_(y) or pass "
            "target_loc and target_scale to the constructor instead"
        )

    def train_nll(self, p: Params, y: Tensor) -> Tensor:
        """Compute the per-element training loss: the negative expected log likelihood.

        The expectation is over the posterior of the head's weights, in closed form, so it
        is a deterministic lower bound on the evidence once the KL divergence of
        :meth:`kl` is added (design 0002, section 3). The exception is
        :class:`~kleros.layers.SparseGPClassificationCategorical` with
        ``expected_nll="delta"``, whose second-order approximation of the expectation is
        not a bound. :class:`~kleros.losses.ELBOLoss` sums
        it over event dims and adds the KL; :meth:`log_prob` is the predictive density.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, *event_shape)
            Targets in original units.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            Loss per element.

        See Also
        --------
        log_prob : The predictive log density, for evaluation and serving.
        kleros.losses.ELBOLoss : The training loss.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.VariationalRegressionNormal(in_features=4)
        >>> head.train_nll(head(torch.zeros(3, 4)), torch.zeros(3)).shape
        torch.Size([3])
        """
        p, batch = self._check_params(p)
        y = self._check_y(y, batch, _dtype_of(p), "train_nll")
        return self._train_nll(p, y)

    def _train_nll(self, p: Params, y: Tensor) -> Tensor:
        raise NotImplementedError

    def kl(self) -> Tensor:
        """Return the KL divergence from the posterior to the prior, a scalar tensor.

        Closed form and centred: a sum of non-negative terms, 0 when the posterior equals
        the prior (SPEC §8). Recomputed on every call.

        Returns
        -------
        Tensor
            A scalar, at least float32.

        See Also
        --------
        kleros.infer.kl_divergence : The sum over a model.
        kleros.losses.ELBOLoss : Adds it, divided by the training set size, to the loss.

        Examples
        --------
        >>> import kleros
        >>> head = kleros.layers.VariationalRegressionNormal(in_features=4)
        >>> bool(head.kl() >= 0)
        True
        """
        return self._posterior_kl()

    def _posterior_kl(self) -> Tensor:
        raise NotImplementedError

    def _prior_spread_message(self, u_norm_lo: Tensor, u_norm_hi: Tensor) -> list[str]:
        """Return the W1 warning when the prior predictive spread is far from 1 (design D10).

        ``u_norm_lo`` and ``u_norm_hi`` bound ``||s * phi~||`` per row; the bias feature
        contributes ``bias_prior_scale``, which is removed to judge the weights' prior.
        """
        bias2 = self._layer_bias_prior_scale**2 if self._layer_bias else 0.0
        lo = torch.sqrt(torch.clamp(u_norm_lo.detach().double() ** 2 - bias2, min=0)).median()
        hi = torch.sqrt(torch.clamp(u_norm_hi.detach().double() ** 2 - bias2, min=0)).median()
        if float(hi) >= 0.1 and float(lo) <= 10:
            return []
        spread = float(hi) if float(hi) < 0.1 else float(lo)
        s_w = self._layer_prior_scale
        suggestion = s_w / max(spread, 1e-30)
        return [
            f"{self._call_repr()}: prior_scale={s_w:.3g} gives a prior predictive spread of "
            f"{spread:.3g} target spreads on this batch, where about 1 is expected; "
            f"prior_scale=None (1/sqrt(in_features)) assumes features of order 1 per "
            f"dimension. Pass prior_scale≈{suggestion:.3g}, or rescale the features "
            "(design 0002, E1)"
        ]


class _FeatureDensity:
    """Mixin: a class-conditional Gaussian density of the features, fitted after training.

    The estimator of deep deterministic uncertainty (DDU): per-class means and full
    covariances fitted by maximum likelihood, served as ``log sum_k pi_k N(phi | mu_k,
    Sigma_k)``. Shared by the generative classification head (design 0002) and the sparse
    GP classification head (design 0006, Q6). The head calls :meth:`_init_density` after
    ``super().__init__``.
    """

    in_features: int
    num_categories: int
    density_loc: Tensor | None
    density_inv_tril: Tensor | None
    density_log_norm: Tensor | None
    _DENSITY_BUFFERS = ("density_loc", "density_inv_tril", "density_log_norm")

    def _init_density(self) -> None:
        module = self
        assert isinstance(module, nn.Module)
        for buffer in self._DENSITY_BUFFERS:
            module.register_buffer(buffer, None)

    def _density_estimated(self) -> bool:
        return self.density_loc is not None

    def _density(self, raw: Tensor) -> Tensor:
        """Return the fitted log density of the features ``raw``, ``[...]``."""
        assert self.density_loc is not None and self.density_inv_tril is not None
        assert self.density_log_norm is not None
        dtype = raw.dtype
        D = self.in_features
        batch = raw.shape[:-1]
        diff = raw.reshape(-1, 1, D) - self.density_loc.to(dtype)  # [B, K, D], centred
        # One matmul per class, [K, B, D] @ [K, D, D]: no [B, K, D, D] broadcast.
        z = diff.transpose(0, 1) @ self.density_inv_tril.to(dtype).transpose(-1, -2)
        log_p = self.density_log_norm.to(dtype)[:, None] - 0.5 * z.pow(2).sum(-1)  # [K, B]
        return torch.logsumexp(log_p, 0).reshape(batch)

    @torch.no_grad()
    def _fit_density(
        self, batches: Iterable[tuple[Tensor, Tensor]], log_prior: Tensor | None
    ) -> None:
        """Fit the density over ``batches``; ``log_prior=None`` takes the class shares."""
        K, D = self.num_categories, self.in_features
        name = type(self).__name__
        count = torch.zeros(K, dtype=torch.float64)
        mean = torch.zeros(K, D, dtype=torch.float64)
        scatter = torch.zeros(K, D, D, dtype=torch.float64)
        for features, labels in batches:
            if not isinstance(features, Tensor) or not isinstance(labels, Tensor):
                raise ValueError(
                    f"{name}.estimate_feature_density_ takes pairs of tensors (features, labels)"
                )
            if features.shape[-1:] != (D,) or labels.shape != features.shape[:-1]:
                raise ValueError(
                    f"{name}.estimate_feature_density_ expects features of shape [B..., {D}] "
                    f"and labels of shape [B...], got {tuple(features.shape)} and "
                    f"{tuple(labels.shape)}"
                )
            x = features.detach().reshape(-1, D).double().cpu()
            y = labels.detach().reshape(-1).cpu()
            if y.numel() and not bool(
                ((y >= 0) & (y < K) & (y == torch.floor(y.double()).to(y.dtype))).all()
            ):
                raise ValueError(
                    f"{name}.estimate_feature_density_ expects class indices 0, ..., {K - 1}, got "
                    f"values from {float(y.min())} to {float(y.max())}"
                )
            y = y.long()
            for k in torch.unique(y).tolist():
                xk = x[y == k]
                nb = float(len(xk))
                mb = xk.mean(0)
                cb = xk - mb
                sb = cb.T @ cb
                n = float(count[k])
                delta = mb - mean[k]
                total = n + nb
                mean[k] += delta * (nb / total)
                scatter[k] += sb + torch.outer(delta, delta) * (n * nb / total)
                count[k] = total
        missing = (count == 0).nonzero().flatten().tolist()
        if missing:
            raise ValueError(
                f"{name}.estimate_feature_density_ found no sample of classes {missing[:5]}; pass "
                "training features of every class"
            )
        cov = scatter / count[:, None, None]
        jitter = DENSITY_JITTER * float(torch.diagonal(cov, dim1=-2, dim2=-1).mean()) + 1e-12
        cov = cov + jitter * torch.eye(D, dtype=torch.float64)
        tril = torch.linalg.cholesky(cov)
        eye = torch.eye(D, dtype=torch.float64).expand(K, D, D)
        inv = torch.linalg.solve_triangular(tril, eye, upper=False)
        log_det_half = torch.log(torch.diagonal(tril, dim1=-2, dim2=-1)).sum(-1)
        prior = torch.log(count / count.sum()) if log_prior is None else log_prior.double().cpu()
        log_norm = prior - log_det_half - 0.5 * D * math.log(2 * math.pi)
        assert isinstance(self, nn.Module)
        device = next(self.parameters()).device
        self.density_loc = mean.float().to(device)
        self.density_inv_tril = inv.float().to(device)
        self.density_log_norm = log_norm.float().to(device)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # The density buffers exist only after estimate_feature_density_: create them so
        # that a fitted state dict loads into a new head.
        for buffer in self._DENSITY_BUFFERS:
            key = prefix + buffer
            if key in state_dict and getattr(self, buffer) is None:
                setattr(self, buffer, torch.empty_like(state_dict[key]))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)  # type: ignore[misc]

    def _density_hint(self, name: str) -> str:
        if name == "feature_log_density" and not self._density_estimated():
            return (
                "; call head.estimate_feature_density_([(features, labels)]) on the training "
                "features first"
            )
        return ""
