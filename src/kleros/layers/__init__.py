"""Layers: heads, Bayesian modules, spectral layers, embeddings, features, ensembles.

Like :mod:`torch.nn`, this namespace re-exports names that live in private files below it,
so files can be split without changing import paths.
"""

from kleros.layers.bayesian._base import BayesianModule
from kleros.layers.bayesian.conv import BayesianConv1d, BayesianConv2d
from kleros.layers.bayesian.embedding import BayesianEmbedding
from kleros.layers.bayesian.linear import BayesianLinear
from kleros.layers.embeddings.linear import LinearEmbeddings, LinearReLUEmbeddings
from kleros.layers.embeddings.periodic import PeriodicEmbeddings
from kleros.layers.embeddings.piecewise_linear import (
    PiecewiseLinearEmbeddings,
    PiecewiseLinearEncoding,
)
from kleros.layers.ensemble.linear import LinearEnsemble
from kleros.layers.ensemble.select import select_members_
from kleros.layers.ensemble.tabm import TabMBackbone
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.any_order_categorical import AnyOrderCategorical
from kleros.layers.heads.asymmetric_laplace import IndependentAsymmetricLaplace
from kleros.layers.heads.bernoulli import IndependentBernoulli
from kleros.layers.heads.beta import IndependentBeta
from kleros.layers.heads.beta_binomial import IndependentBetaBinomial
from kleros.layers.heads.binomial import IndependentBinomial
from kleros.layers.heads.categorical import IndependentCategorical
from kleros.layers.heads.cauchy import IndependentCauchy
from kleros.layers.heads.censored_normal import IndependentCensoredNormal
from kleros.layers.heads.dagum import IndependentDagum
from kleros.layers.heads.dirichlet import Dirichlet
from kleros.layers.heads.discrete_laplace import IndependentDiscreteLaplace
from kleros.layers.heads.discretized_logistic import IndependentMixtureDiscretizedLogistic
from kleros.layers.heads.ensemble_average import EnsembleAverageDistribution
from kleros.layers.heads.gamma import IndependentGamma
from kleros.layers.heads.gaussian_copula import GaussianCopulaLowRank
from kleros.layers.heads.gumbel import IndependentGumbel
from kleros.layers.heads.histogram import IndependentHistogram
from kleros.layers.heads.hurdle_gamma import IndependentHurdleGamma
from kleros.layers.heads.hurdle_lognormal import IndependentHurdleLogNormal
from kleros.layers.heads.inverse_wishart import InverseWishart
from kleros.layers.heads.johnson_su import IndependentJohnsonSU
from kleros.layers.heads.kumaraswamy import IndependentKumaraswamy
from kleros.layers.heads.laplace import IndependentLaplace
from kleros.layers.heads.levy import IndependentLevy
from kleros.layers.heads.logistic import IndependentLogistic
from kleros.layers.heads.loglogistic import IndependentLogLogistic
from kleros.layers.heads.lognormal import IndependentLogNormal
from kleros.layers.heads.mixture_laplace import IndependentMixtureLaplace
from kleros.layers.heads.mixture_logistic import IndependentMixtureLogistic
from kleros.layers.heads.mixture_lognormal import IndependentMixtureLogNormal
from kleros.layers.heads.mixture_multivariate_normal import MixtureMultivariateNormalDiag
from kleros.layers.heads.mixture_normal import IndependentMixtureNormal
from kleros.layers.heads.mixture_student_t import IndependentMixtureStudentT
from kleros.layers.heads.multivariate_normal import MultivariateNormalTriL
from kleros.layers.heads.multivariate_normal_lowrank import MultivariateNormalLowRank
from kleros.layers.heads.multivariate_student_t import (
    MultivariateStudentTLowRank,
    MultivariateStudentTTriL,
)
from kleros.layers.heads.negative_binomial import IndependentNegativeBinomial
from kleros.layers.heads.normal import IndependentNormal
from kleros.layers.heads.ordinal_logistic import IndependentOrdinalLogistic
from kleros.layers.heads.poisson import IndependentPoisson
from kleros.layers.heads.power_spherical import PowerSpherical
from kleros.layers.heads.rational_quadratic_spline import IndependentRationalQuadraticSpline
from kleros.layers.heads.right_censored_lognormal import IndependentRightCensoredLogNormal
from kleros.layers.heads.right_censored_weibull import IndependentRightCensoredWeibull
from kleros.layers.heads.skew_student_t import IndependentSkewStudentT
from kleros.layers.heads.spline_quantile import IndependentSplineQuantile
from kleros.layers.heads.stable import IndependentStable
from kleros.layers.heads.student_t import IndependentStudentT
from kleros.layers.heads.student_t_copula import StudentTCopulaLowRank
from kleros.layers.heads.student_t_learned_df import IndependentStudentTLearnedDf
from kleros.layers.heads.truncated_normal import IndependentTruncatedNormal
from kleros.layers.heads.tweedie import IndependentTweedie
from kleros.layers.heads.von_mises_fisher import VonMisesFisher
from kleros.layers.heads.vonmises import IndependentVonMises
from kleros.layers.heads.weibull import IndependentWeibull
from kleros.layers.heads.wishart import Wishart
from kleros.layers.heads.zero_inflated_negative_binomial import (
    IndependentZeroInflatedNegativeBinomial,
)
from kleros.layers.heads.zero_inflated_poisson import IndependentZeroInflatedPoisson
from kleros.layers.heads.zero_one_inflated_beta import IndependentZeroOneInflatedBeta
from kleros.layers.last_layer.classification import (
    SparseGPClassificationCategorical,
    VariationalDiscriminativeClassificationCategorical,
    VariationalGenerativeClassificationCategorical,
)
from kleros.layers.last_layer.regression import (
    SparseGPRegressionNormal,
    VariationalRegressionNormal,
    VariationalRegressionStudentT,
)
from kleros.layers.matryoshka.linear import MatryoshkaLinear
from kleros.layers.random_features.fourier import RandomFourierFeatures
from kleros.layers.spectral.aol import AOLConv1d, AOLConv2d, AOLLinear
from kleros.layers.spectral.batchnorm import SpectralBatchNorm1d, SpectralBatchNorm2d
from kleros.layers.spectral.conv import SpectralConv1d, SpectralConv2d
from kleros.layers.spectral.linear import SpectralLinear

__all__ = [
    "AOLConv1d",
    "AOLConv2d",
    "AOLLinear",
    "AnyOrderCategorical",
    "BayesianConv1d",
    "BayesianConv2d",
    "BayesianEmbedding",
    "BayesianLinear",
    "BayesianModule",
    "Dirichlet",
    "EnsembleAverageDistribution",
    "MixtureMultivariateNormalDiag",
    "GaussianCopulaLowRank",
    "MultivariateNormalLowRank",
    "MultivariateStudentTLowRank",
    "MultivariateStudentTTriL",
    "MultivariateNormalTriL",
    "DistributionHead",
    "IndependentAsymmetricLaplace",
    "IndependentBernoulli",
    "IndependentBeta",
    "IndependentBetaBinomial",
    "IndependentBinomial",
    "IndependentCategorical",
    "IndependentCauchy",
    "IndependentCensoredNormal",
    "IndependentDiscreteLaplace",
    "IndependentGamma",
    "IndependentGumbel",
    "IndependentHistogram",
    "IndependentHurdleGamma",
    "IndependentHurdleLogNormal",
    "IndependentJohnsonSU",
    "IndependentLaplace",
    "IndependentLevy",
    "IndependentLogLogistic",
    "IndependentDagum",
    "IndependentKumaraswamy",
    "IndependentLogNormal",
    "IndependentLogistic",
    "IndependentMixtureDiscretizedLogistic",
    "IndependentMixtureLaplace",
    "IndependentMixtureLogNormal",
    "IndependentMixtureLogistic",
    "IndependentMixtureNormal",
    "IndependentMixtureStudentT",
    "IndependentNegativeBinomial",
    "IndependentNormal",
    "IndependentOrdinalLogistic",
    "IndependentPoisson",
    "IndependentRationalQuadraticSpline",
    "IndependentRightCensoredLogNormal",
    "IndependentRightCensoredWeibull",
    "IndependentSkewStudentT",
    "IndependentSplineQuantile",
    "IndependentStable",
    "IndependentStudentT",
    "IndependentStudentTLearnedDf",
    "IndependentTruncatedNormal",
    "IndependentTweedie",
    "IndependentVonMises",
    "PowerSpherical",
    "RandomFourierFeatures",
    "VonMisesFisher",
    "IndependentWeibull",
    "IndependentZeroInflatedNegativeBinomial",
    "IndependentZeroInflatedPoisson",
    "IndependentZeroOneInflatedBeta",
    "InverseWishart",
    "StudentTCopulaLowRank",
    "Wishart",
    "LinearEmbeddings",
    "LinearEnsemble",
    "LinearReLUEmbeddings",
    "MatryoshkaLinear",
    "ParamSpec",
    "PeriodicEmbeddings",
    "PiecewiseLinearEmbeddings",
    "PiecewiseLinearEncoding",
    "SparseGPClassificationCategorical",
    "SparseGPRegressionNormal",
    "SpectralBatchNorm1d",
    "SpectralBatchNorm2d",
    "SpectralConv1d",
    "SpectralConv2d",
    "SpectralLinear",
    "TabMBackbone",
    "VariationalDiscriminativeClassificationCategorical",
    "VariationalGenerativeClassificationCategorical",
    "VariationalRegressionNormal",
    "VariationalRegressionStudentT",
    "select_members_",
]
