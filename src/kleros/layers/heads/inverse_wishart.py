"""Inverse-Wishart distribution head for symmetric positive-definite matrices."""

from collections.abc import Sequence

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._wishart import _WishartHead, bartlett_factor, cholesky_check

__all__ = ["InverseWishart"]


class InverseWishart(_WishartHead):
    r"""Inverse-Wishart distribution head for symmetric positive-definite matrices.

    Maps the network output to the lower-triangular Cholesky factor of the scale matrix
    of an inverse-Wishart distribution, that of the inverse of a Wishart matrix [1]_,
    with fixed degrees of freedom. It is the conjugate distribution over covariance
    matrices, with heavier upper tails on variances than :class:`Wishart`.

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
    Wishart : The distribution of the inverse matrix :math:`Y^{-1}`.
    MultivariateNormalTriL : Random vectors with a predicted covariance.

    Notes
    -----
    The support is the set of symmetric positive-definite ``(p, p)`` matrices
    :math:`Y \succ 0`. With :math:`L` = ``scale_tril`` (``"lower_cholesky"``, no role)
    and scale matrix :math:`\Psi = L L^\top`, the density is

    .. math::

        p(Y) = \frac{|\Psi|^{\nu / 2} |Y|^{-(\nu + p + 1)/2}
                     \exp(-\tfrac12 \operatorname{tr}(\Psi Y^{-1}))}
                    {2^{\nu p / 2} \Gamma_p(\nu / 2)}.

    ``log_prob`` factorises :math:`Y = L_Y L_Y^\top` with ``cholesky_ex`` and computes
    :math:`\operatorname{tr}(\Psi Y^{-1}) = \lVert L_Y^{-1} L \rVert_F^2`, so it never
    forms :math:`Y^{-1}` or squares the condition number. Non-symmetric or
    non-positive-definite matrices get ``log_prob = -inf``. A matrix is observed whole:
    a partial mask puts it out of support.

    ``mean`` is :math:`\Psi / (\nu - p - 1)` (exists for :math:`\nu > p + 1`) and
    ``stddev`` is the per-entry standard deviation
    :math:`\sqrt{((\nu - p + 1) \Psi_{ij}^2 + (\nu - p - 1) \Psi_{ii} \Psi_{jj}) /
    ((\nu - p)(\nu - p - 1)^2(\nu - p - 3))}` (exists for :math:`\nu > p + 3`);
    otherwise they raise ``ValueError`` and are not served. The cdf and quantiles raise
    ``NotImplementedError``: SPD matrices have no total order.

    ``base_noise`` draws the Bartlett factor [2]_ :math:`A` and inverts it to
    :math:`B = A^{-\top}` outside the serving graph; ``transform_noise`` returns
    :math:`(L B)(L B)^\top`, which uses matrix multiplications only, is ONNX-safe and
    differentiable, so ``rsample`` is available. As for :class:`Wishart`, every sample
    gets :math:`100\,\epsilon \max_i S_{ii}` added to its diagonal, so that rounding never
    leaves it singular. ``to_torch`` raises
    ``NotImplementedError``.

    There is no standardisation: ``log_prob`` and every summary are in the units of
    the target, and ``min_positive`` is an absolute floor on the diagonal of
    ``scale_tril`` (lower it for matrices whose entries are below about ``1e-10``).
    Start the head at the scale of the data with
    ``init_bias_(proj, zero_weight=True, scale_tril=torch.linalg.cholesky(S))``, where
    ``S`` is the mean training matrix times ``df - p - 1``, so that
    training does not begin orders of magnitude away.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head: with :math:`M = L_1^{-1} L_2`,
    :math:`\frac{\nu}{2} (\sum_i \varphi(M_{ii}^2) + \sum_{i > j} M_{ij}^2)`, a sum of
    non-negative terms.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`\frac{p + 1}{2} \log|S| - \frac{p (p + 1)}{2} \log 2 + \log \Gamma_p(\nu/2)
    - \frac{\nu + p + 1}{2} \psi_p(\nu/2) + \frac{\nu p}{2}` with
    :math:`S = LL^\top`, the Wishart's with the Jacobian :math:`|X|^{-(p + 1)}` of the
    inverse; it exists for every ``df``.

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
    >>> head = kleros.layers.InverseWishart(event_shape=(2, 2), df=7.0)
    >>> head.input_size
    3
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.mean(params).shape
    torch.Size([4, 2, 2])
    >>> head.log_prob(params, torch.eye(2).expand(4, 2, 2)).shape
    torch.Size([4])
    """

    _inverse = True

    def __init__(
        self,
        *,
        df: float,
        event_shape: Sequence[int],
        min_positive: float = 1e-6,
    ) -> None:
        super().__init__(df=df, event_shape=event_shape, min_positive=min_positive)

    def supported_summaries(self) -> tuple[str, ...]:
        """Return the summaries that exist for this ``df`` and matrix size ``p``.

        The mean exists for ``df > p + 1`` and the standard deviation for ``df > p + 3``;
        the entropy for every ``df``.

        Returns
        -------
        tuple of str
            A subset of ``("mean", "stddev")``, then ``"entropy"``.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.InverseWishart(event_shape=(2, 2), df=4.0).supported_summaries()
        ('mean', 'entropy')
        """
        p = self._dim
        return (
            tuple(
                name for name, ok in (("mean", self.df > p + 1), ("stddev", self.df > p + 3)) if ok
            )
            + self._entropy_summary()
        )

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("mean",)``, or nothing when the mean does not exist (``df <= p + 1``).

        The mean is the only default summary; quantiles do not exist for SPD matrices.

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
        >>> kleros.layers.InverseWishart(event_shape=(2, 2), df=2.5).default_summaries()
        ()
        """
        return ("mean",) if self.df > self._dim + 1 else ()

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        lower = p["scale_tril"]
        l_y, valid = cholesky_check(y)
        u: Tensor = torch.linalg.solve_triangular(l_y, lower, upper=False)
        trace_term = (u * u).sum((-2, -1))
        log_det_y = 2.0 * torch.log(torch.diagonal(l_y, dim1=-2, dim2=-1)).sum(-1)
        log_det_l = torch.log(torch.diagonal(lower, dim1=-2, dim2=-1)).sum(-1)
        lp = (
            self.df * log_det_l
            - 0.5 * (self.df + self._dim + 1) * log_det_y
            - 0.5 * trace_term
            + self._log_norm
        )
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _mean(self, p: Params) -> Tensor:
        lower = p["scale_tril"]
        return (lower @ lower.mT) / (self.df - self._dim - 1)

    def _stddev(self, p: Params) -> Tensor:
        lower = p["scale_tril"]
        psi = lower @ lower.mT
        diag = torch.diagonal(psi, dim1=-2, dim2=-1)
        nu, dim = self.df, self._dim
        denom = (nu - dim) * (nu - dim - 1) ** 2 * (nu - dim - 3)
        var = (
            (nu - dim + 1) * (psi * psi) + (nu - dim - 1) * diag[..., :, None] * diag[..., None, :]
        ) / denom
        return torch.sqrt(var)

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        # Draw Bartlett factor A (A A^T ~ Wishart(df, I)) and return B = A^-T.
        # Then Y = (L B)(L B)^T = L A^-T A^-1 L^T ~ InverseWishart(df, L L^T).
        a = bartlett_factor(shape, self.df, dtype, device, generator)
        eye = torch.eye(self._dim, dtype=dtype, device=device).expand_as(a)
        a_inv: Tensor = torch.linalg.solve_triangular(a, eye, upper=False)
        return a_inv.mT

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        m = p["scale_tril"] @ noise
        y = m @ m.mT
        return 0.5 * (y + y.mT)

    def _kl(self, p: Params, q: Params) -> Tensor:
        # KL(IW(df, Psi1) || IW(df, Psi2)) = KL(W(df, Psi1^-1) || W(df, Psi2^-1)).
        # With M = L1^-1 L2 (lower triangular):
        # (df / 2) * (sum_i phi(M_ii^2) + sum_{i>j} M_ij^2), all non-negative.
        l1, l2 = p["scale_tril"], q["scale_tril"]
        m: Tensor = torch.linalg.solve_triangular(l1, l2, upper=False)
        d1 = torch.diagonal(l1, dim1=-2, dim2=-1)
        d2 = torch.diagonal(l2, dim1=-2, dim2=-1)
        off = torch.tril(m, -1)
        diag = _math.phi_ratio(d2 * d2, d1 * d1).sum(-1)
        return 0.5 * self.df * (diag + (off * off).sum((-2, -1)))
