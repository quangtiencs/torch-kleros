``kleros.layers``
=================

.. automodule:: kleros.layers
   :no-members:

Distribution heads
------------------

.. currentmodule:: kleros.layers

.. autosummary::
   :toctree: generated
   :nosignatures:

   IndependentNormal
   IndependentLaplace
   IndependentLogistic
   IndependentGumbel
   IndependentCauchy
   IndependentAsymmetricLaplace
   IndependentJohnsonSU
   IndependentBernoulli
   IndependentCategorical
   IndependentOrdinalLogistic
   IndependentBinomial
   IndependentBetaBinomial
   IndependentTruncatedNormal
   IndependentCensoredNormal
   IndependentHurdleLogNormal
   IndependentHurdleGamma
   IndependentZeroInflatedPoisson
   IndependentZeroInflatedNegativeBinomial
   MultivariateNormalTriL
   MultivariateNormalLowRank
   MultivariateStudentTTriL
   MultivariateStudentTLowRank
   GaussianCopulaLowRank
   MixtureMultivariateNormalDiag
   Dirichlet
   IndependentLogNormal
   IndependentWeibull
   IndependentVonMises
   VonMisesFisher
   PowerSpherical
   IndependentGamma
   IndependentBeta
   IndependentPoisson
   IndependentNegativeBinomial
   IndependentStudentT
   IndependentMixtureNormal
   IndependentMixtureLaplace
   IndependentMixtureLogistic
   IndependentMixtureLogNormal
   IndependentMixtureStudentT

Bayesian modules
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   BayesianLinear
   BayesianConv1d
   BayesianConv2d
   BayesianEmbedding

Spectral layers
---------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   SpectralLinear
   SpectralConv1d
   SpectralConv2d
   SpectralBatchNorm1d
   SpectralBatchNorm2d

Numerical embeddings
--------------------

Layers that map each numerical feature to a vector before the backbone. See
:ref:`numerical-embeddings`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   LinearEmbeddings
   LinearReLUEmbeddings
   PeriodicEmbeddings
   PiecewiseLinearEncoding
   PiecewiseLinearEmbeddings

Last-layer heads
----------------

Heads that own a Bayesian last layer: their input is the features, and their forward pass
integrates over the posterior of their weights. See :ref:`last-layer`, and
:ref:`sparse-gp` for the Gaussian-process heads and their OOD score.

.. autosummary::
   :toctree: generated
   :nosignatures:

   VariationalRegressionNormal
   VariationalRegressionStudentT
   VariationalDiscriminativeClassificationCategorical
   VariationalGenerativeClassificationCategorical
   SparseGPRegressionNormal
   SparseGPClassificationCategorical

Base classes
------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   DistributionHead
   ParamSpec
   BayesianModule
