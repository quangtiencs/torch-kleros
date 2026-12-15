"""Bayesian embedding table."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros.layers.bayesian._base import (
    BayesianModule,
    check_scales,
    gaussian_kl,
    rho_for,
    scale_of,
)

__all__ = ["BayesianEmbedding"]


class BayesianEmbedding(BayesianModule):
    r"""Embedding table with a mean-field Gaussian posterior over its rows.

    The Bayesian counterpart of :class:`torch.nn.Embedding`: every entry of every row has a
    learned mean and standard deviation. In training, each lookup draws its row from the
    posterior, independently for every index in the batch; only the rows looked up are
    sampled, so the cost is that of two lookups. Rare categories keep a wide posterior,
    which marks the predictions that rest on them. In ``eval`` mode the layer returns the
    posterior mean.

    Read more in the :ref:`User Guide <bayesian>`.

    Parameters
    ----------
    num_embeddings : int
        Number of rows, one per category.
    embedding_dim : int
        Size of each row.
    prior_scale : float, default=1.0
        Standard deviation of the zero-mean Gaussian prior of every entry, which matches
        the standard normal initialisation of :class:`torch.nn.Embedding`.
    init_scale : float, default=0.1
        Initial posterior standard deviation, as a fraction of ``prior_scale``.

    Attributes
    ----------
    weight_loc, weight_rho : Parameter of shape (num_embeddings, embedding_dim)
        Posterior mean of the table and its unconstrained scale.
    prior_scale : float
        The prior standard deviation in use.

    Raises
    ------
    ValueError
        If a size is not a positive int, ``prior_scale`` is not positive and finite, or
        ``init_scale`` is not in ``(0, 1]``.

    See Also
    --------
    BayesianLinear : The fully connected counterpart, with the formulas.

    Notes
    -----
    The posterior, the prior, the scale floor and the centred KL divergence are those of
    :class:`~kleros.layers.BayesianLinear`, summed over the whole table: rows that no
    training sample looks up stay at their initial posterior, and the KL term pulls them
    toward the prior. A row looked up twice gets two independent draws, which keeps each
    lookup's distribution exact. Across samples, this is a weight draw per sample, and
    the loss stays an unbiased estimate of the ELBO; within one sample, such as a
    sequence that repeats an index, the lookups would share one draw, and there it is
    not. The means start from :math:`\mathcal{N}(0, \sigma_p^2)`.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> table = kleros.layers.BayesianEmbedding(num_embeddings=10, embedding_dim=3)
    >>> table.eval()(torch.tensor([[1, 2], [4, 9]])).shape
    torch.Size([2, 2, 3])
    """

    def __init__(
        self,
        *,
        num_embeddings: int,
        embedding_dim: int,
        prior_scale: float = 1.0,
        init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        for name, size in (("num_embeddings", num_embeddings), ("embedding_dim", embedding_dim)):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(f"BayesianEmbedding needs an int {name} >= 1, got {size!r}")
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.prior_scale = check_scales("BayesianEmbedding", prior_scale, init_scale, 1)
        self.init_scale = float(init_scale)
        self.weight_loc = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.weight_rho = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Draw the means from the prior; set the scales to ``init_scale * prior_scale``.

        The means come from :math:`\mathcal{N}(0, \sigma_p^2)`, as the rows of
        :class:`torch.nn.Embedding` do from :math:`\mathcal{N}(0, 1)`. The constructor
        calls it.

        See Also
        --------
        torch.nn.Embedding.reset_parameters : The initialisation of the plain table.

        Examples
        --------
        >>> import kleros
        >>> table = kleros.layers.BayesianEmbedding(num_embeddings=5, embedding_dim=2)
        >>> table.reset_parameters()
        """
        with torch.no_grad():
            self.weight_loc.normal_(0.0, self.prior_scale)
            self.weight_rho.fill_(rho_for(self.init_scale * self.prior_scale, self.prior_scale))

    def forward(self, index: Tensor) -> Tensor:
        """Look up rows: posterior draws, or the posterior mean.

        When :attr:`sampling`, every looked-up row is drawn from its posterior, a new
        draw for every index; otherwise the posterior mean is returned, as
        :class:`torch.nn.Embedding` would.

        Parameters
        ----------
        index : Tensor of shape (*), dtype=int64
            Row indices in ``[0, num_embeddings)``.

        Returns
        -------
        Tensor of shape (*, embedding_dim)
            A draw of each looked-up row when :attr:`sampling`, otherwise its mean.

        See Also
        --------
        kleros.infer.mc_predict : Several sampled passes, stacked.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> table = kleros.layers.BayesianEmbedding(num_embeddings=5, embedding_dim=2)
        >>> table(torch.tensor([0, 4, 4])).shape
        torch.Size([3, 2])
        """
        mean = F.embedding(index, self.weight_loc)
        if not self.sampling:
            return mean
        scale = F.embedding(index, scale_of(self.weight_rho, self.prior_scale))
        return mean + scale * torch.randn_like(mean)

    def kl(self) -> Tensor:
        """Return the KL divergence from the posterior to the prior, a scalar tensor.

        The centred closed form of :class:`~kleros.layers.BayesianLinear`, summed over the
        whole table, recomputed on every call, never cached.

        Returns
        -------
        Tensor
            A scalar, at least float32.

        See Also
        --------
        kleros.infer.kl_divergence : The sum over a model.

        Examples
        --------
        >>> import kleros
        >>> table = kleros.layers.BayesianEmbedding(num_embeddings=5, embedding_dim=2)
        >>> table.kl().shape
        torch.Size([])
        """
        return gaussian_kl(
            self.weight_loc, scale_of(self.weight_rho, self.prior_scale), self.prior_scale
        )

    def extra_repr(self) -> str:
        """Return the sizes and prior shown by ``repr``."""
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"prior_scale={self.prior_scale:.4g}"
        )
