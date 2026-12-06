.. _latent:

Latent variables and VAEs
=========================

A variational autoencoder (VAE) learns a code :math:`z` for each sample :math:`x`. Its
encoder outputs a distribution :math:`q(z \mid x)`, its decoder a distribution
:math:`p(x \mid z)`, and training maximises the evidence lower bound

.. math::

    \mathrm{ELBO} = \mathbb{E}_{q(z \mid x)}[\log p(x \mid z)]
                    - \mathrm{KL}(q(z \mid x) \,\|\, p(z)).

Both distributions are Kleros heads. The **encoder** ends in a head for :math:`z`, which
gives reparameterised codes with ``rsample`` and the divergence from the prior with
:meth:`~kleros.layers.DistributionHead.kl_divergence`. The **decoder** ends in any head for
the data, so a decoder can model counts, proportions, heavy tails or noise that depends on
:math:`z`, where a squared-error decoder assumes one fixed noise level.

.. code-block:: python

    latent = kleros.layers.IndependentNormal(event_shape=2)           # no estimate_target_stats_
    encoder = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, latent.input_size), latent)
    data_head = kleros.layers.IndependentNormal(event_shape=8).estimate_target_stats_(x_train)
    decoder = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, data_head.input_size), data_head)

    q = encoder(x)
    prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
    z = latent.rsample(q)
    loss = kleros.losses.NLLLoss(data_head)(decoder(z), x) + latent.kl_divergence(q, prior).sum(-1).mean()

Standardisation
---------------

``estimate_target_stats_`` belongs to heads of **observed** targets: call it on the decoder's head
with the training data. The encoder's head has no observed target; the prior fixes the scale
of :math:`z`, so it keeps the identity statistics. For images whose border pixels are always 0,
per-element statistics have zero spread: pass scalars instead
(``target_loc=float(x.mean())``, ``target_scale=float(x.std())``), or use
:class:`~kleros.layers.IndependentBeta` or :class:`~kleros.layers.IndependentBernoulli`, which
need none.

Which heads
-----------

``kl_divergence`` is closed form between two parameter sets of the same head (``has_kl``) for
the normal, log-normal, Laplace, Cauchy, Gumbel, Weibull, gamma, beta, Dirichlet, both
multivariate normals, Bernoulli, categorical, Poisson and von Mises heads. The latent of a VAE
also needs ``rsample``, which leaves the continuous ones: :class:`~kleros.layers.IndependentNormal`
for the usual diagonal posterior, :class:`~kleros.layers.MultivariateNormalTriL` or
:class:`~kleros.layers.MultivariateNormalLowRank` for correlated codes, and
:class:`~kleros.layers.Dirichlet` for codes on the simplex. The prior is a parameter set of the
same head, with the same shape as the posterior. For codes on the sphere,
:class:`~kleros.layers.PowerSpherical` has ``rsample`` and
:meth:`~kleros.layers.PowerSpherical.kl_divergence_uniform`, the divergence from the
uniform prior on the sphere (:ref:`sphx_glr_auto_examples_plot_hyperspherical_vae.py`).

The formulas are centred: they are sums of non-negative terms, never differences of large
:math:`\log\Gamma` values, so the divergence stays accurate when the posterior is close to the
prior and at large concentrations, also in float32.

Limits
------

* Other families have no closed form; estimate the divergence by Monte Carlo with
  ``rsample`` where it exists.
* Quantiles are differentiable, also those found by root finding (see :ref:`quantiles`),
  so they can enter a loss. Quantiles of counts are whole numbers and have no gradient.
* The encoder and the decoder export separately with :func:`kleros.serving.export_onnx` or
  :func:`kleros.serving.export_pt2`: the encoder serves the posterior's mean and quantiles, the
  decoder generates data from codes that the caller draws from the prior.

.. figure:: /auto_examples/images/sphx_glr_plot_vae_001.png
   :target: ../auto_examples/plot_vae.html
   :align: center

   A decoder with a learned scale covers 90 % of the data where the noise is small and where
   it is large; the squared-error decoder is too wide everywhere
   (:ref:`sphx_glr_auto_examples_plot_vae.py`).
