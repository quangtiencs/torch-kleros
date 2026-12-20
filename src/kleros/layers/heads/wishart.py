"""Wishart distribution head for symmetric positive-definite matrices."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._wishart import _WishartHead, bartlett_factor, cholesky_check

__all__ = ["Wishart"]


class Wishart(_WishartHead):
    r"""Wishart distribution head for symmetric positive-definite matrices.

    Maps the network output to the lower-triangular Cholesky factor of the scale matrix
    of a Wishart distribution [1]_ with fixed degrees of freedom. It models random
    covariance or scatter matrices of shape ``(p, p)``, such as covariances estimated
    from a window of observations.

    Read more in the :ref:`User Guide <heads-wishart>`.

    Parameters
    ----------
    df : float
        Degrees of freedom :math:`\nu > p - 1`. Fixed, not learned.
    event_shape : tuple of int
        Shape of one target, ending in ``(p, p)`` with ``p >= 2``. Leading dims, if any,
        index independent matrices.
    min_positive : float, default=1e-6
        Floor of the diagonal of ``scale_tril``.

    Attributes
    ----------
    df : float
        Degrees of freedom.
    joint_ndims : int
        2: ``log_prob`` is the joint density of the ``(p, p)`` matrix.
    input_size : int
        Number of raw features the head expects, ``prod(event_shape[:-2]) * p (p + 1) / 2``.

    Raises
    ------
    ValueError
        If ``event_shape`` does not end in ``(p, p)`` with ``p >= 2``, ``df <= p - 1``,
        or another argument is invalid.

    See Also
    --------
    InverseWishart : The conjugate prior over covariances, heavier right tails on entries.
    MultivariateNormalTriL : Random vectors with a predicted covariance.

    Notes
    -----
    The support is the set of symmetric positive-definite ``(p, p)`` matrices
    :math:`Y \succ 0`. With :math:`L` = ``scale_tril`` (``"lower_cholesky"``, no role)
    and scale matrix :math:`V = L L^\top`, the density is

    .. math::

        p(Y) = \frac{|Y|^{(\nu - p - 1)/2} \exp(-\tfrac12 \operatorname{tr}(V^{-1} Y))}
                    {2^{\nu p / 2} |V|^{\nu / 2} \Gamma_p(\nu / 2)}.

    ``log_prob`` factorises :math:`Y = L_Y L_Y^\top` with ``cholesky_ex`` and computes
    :math:`\operatorname{tr}(V^{-1} Y) = \lVert L^{-1} L_Y \rVert_F^2`, so it never
    forms :math:`V^{-1}` or squares the condition number. Non-symmetric or
    non-positive-definite matrices get ``log_prob = -inf``. A matrix is observed whole:
    a partial mask puts it out of support.

    ``mean`` is :math:`\nu V` and ``stddev`` is the per-entry standard deviation
    :math:`\sqrt{\nu (V_{ij}^2 + V_{ii} V_{jj})}`. The cdf and quantiles raise
    ``NotImplementedError``: SPD matrices have no total order. ``base_noise`` draws the
    lower-triangular Bartlett factor [2]_ :math:`A` (depends only on ``df`` and ``p``), and
    ``transform_noise`` returns :math:`(L A)(L A)^\top`, which is ONNX-safe and
    differentiable, so ``rsample`` is available. Every sample is symmetrised and gets
    :math:`100\,\epsilon \max_i S_{ii}` added to its diagonal (:math:`\epsilon` the
    machine epsilon of the dtype), so that rounding never leaves it singular: a relative
    shift of 1.2e-5 in float32 and 2.2e-14 in float64.

    There is no standardisation: ``log_prob`` and every summary are in the units of
    the target, and ``min_positive`` is an absolute floor on the diagonal of
    ``scale_tril`` (lower it for matrices whose entries are below about ``1e-10``).
    Start the head at the scale of the data with
    ``init_bias_(proj, zero_weight=True, scale_tril=torch.linalg.cholesky(S))``, where
    ``S`` is the mean training matrix divided by ``df``, so that
    training does not begin orders of magnitude away.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head: with :math:`M = L_2^{-1} L_1`,
    :math:`\frac{\nu}{2} (\sum_i \varphi(M_{ii}^2) + \sum_{i > j} M_{ij}^2)`, a sum of
    non-negative terms.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\frac{p + 1}{2} \log|S| + \frac{p (p + 1)}{2} \log 2 + \log \Gamma_p(\nu/2)
    - \frac{\nu - p - 1}{2} \psi_p(\nu/2) + \frac{\nu p}{2}` with
    :math:`S = LL^\top`; the constant is computed once in Python.

    References
    ----------
    .. [1] Wishart, J. (1928). The generalised product moment distribution in samples
       from a normal multivariate population. *Biometrika* 20A(1-2), 32-52.
       :doi:`10.1093/biomet/20A.1-2.32`
    .. [2] Smith, W. B. and Hocking, R. R. (1972). Algorithm AS 53: Wishart variate
       generator. *Journal of the Royal Statistical Society, Series C* 21(3), 341-345.
       :doi:`10.2307/2346290`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.Wishart(event_shape=(2, 2), df=5.0)
    >>> head.input_size
    3
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.mean(params).shape
    torch.Size([4, 2, 2])
    >>> head.log_prob(params, torch.eye(2).expand(4, 2, 2)).shape
    torch.Size([4])
    """

    def __init__(
        self,
        *,
        df: float,
        event_shape: Sequence[int],
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(df=df, event_shape=event_shape, min_positive=min_positive)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        lower = p["scale_tril"]
        l_y, valid = cholesky_check(y)
        u: Tensor = torch.linalg.solve_triangular(lower, l_y, upper=False)
        trace_term = (u * u).sum((-2, -1))
        log_det_y = 2.0 * torch.log(torch.diagonal(l_y, dim1=-2, dim2=-1)).sum(-1)
        log_det_l = torch.log(torch.diagonal(lower, dim1=-2, dim2=-1)).sum(-1)
        lp = (
            0.5 * (self.df - self._dim - 1) * log_det_y
            - 0.5 * trace_term
            - self.df * log_det_l
            + self._log_norm
        )
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _mean(self, p: Params) -> Tensor:
        lower = p["scale_tril"]
        return self.df * (lower @ lower.mT)

    def _safe_value(self, p: Params) -> Tensor:
        # t I with t = tiny / eps, not I: log_prob of t I has the trace term t ||L^-1||_F^2,
        # which with I overflows for an ill-conditioned scale_tril (a diagonal at the
        # min_positive floor under large off-diagonal entries). Among matrices whose
        # smallest eigenvalue is at least t, t I has the smallest trace term, since
        # tr(Sigma^-1 Y) >= lambda_min(Y) tr(Sigma^-1). t keeps the matrix and its Cholesky
        # factor normal floats with a margin of 1 / eps.
        lower = p["scale_tril"]
        info = torch.finfo(lower.dtype)
        eye = torch.eye(self._dim, dtype=lower.dtype, device=lower.device)
        return ((info.tiny / info.eps) * eye).expand_as(lower)

    def _stddev(self, p: Params) -> Tensor:
        lower = p["scale_tril"]
        v = lower @ lower.mT
        diag = torch.diagonal(v, dim1=-2, dim2=-1)
        var = self.df * (v * v + diag[..., :, None] * diag[..., None, :])
        return torch.sqrt(var)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return bartlett_factor(shape, self.df, dtype, device, generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        m = p["scale_tril"] @ noise
        y = m @ m.mT
        return 0.5 * (y + y.mT)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        lower = p["scale_tril"]
        df = torch.full(lower.shape[:-2], self.df, dtype=lower.dtype, device=lower.device)
        return torch.distributions.Wishart(df=df, scale_tril=lower)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # With M = L2^-1 L1 (lower triangular):
        # (df / 2) * (sum_i phi(M_ii^2) + sum_{i>j} M_ij^2), all non-negative.
        l1, l2 = p["scale_tril"], q["scale_tril"]
        m: Tensor = torch.linalg.solve_triangular(l2, l1, upper=False)
        d1 = torch.diagonal(l1, dim1=-2, dim2=-1)
        d2 = torch.diagonal(l2, dim1=-2, dim2=-1)
        off = torch.tril(m, -1)
        diag = _math.phi_ratio(d1 * d1, d2 * d2).sum(-1)
        return 0.5 * self.df * (diag + (off * off).sum((-2, -1)))
