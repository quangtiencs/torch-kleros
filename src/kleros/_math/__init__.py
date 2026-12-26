"""Shared numerical helpers.

Every function used on the serving path is built from ONNX-safe operations only (SPEC §8).
The helpers live in one module per family, below; this package re-exports each of them,
and imports its module when it is first read (:mod:`kleros._lazy`), so that a caller
depends on the families it uses only.
"""

from typing import TYPE_CHECKING

from kleros import _lazy

if TYPE_CHECKING:
    from kleros._math.basic import _ERF_SERIES as _ERF_SERIES
    from kleros._math.basic import ERF_SERIES_TERMS as ERF_SERIES_TERMS
    from kleros._math.basic import EULER_GAMMA as EULER_GAMMA
    from kleros._math.basic import EXPM1_ORDER as EXPM1_ORDER
    from kleros._math.basic import LOG_HALF as LOG_HALF
    from kleros._math.basic import LOG_SQRT_2PI as LOG_SQRT_2PI
    from kleros._math.basic import SQRT_2 as SQRT_2
    from kleros._math.basic import _zeta as _zeta
    from kleros._math.basic import clamp_finite as clamp_finite
    from kleros._math.basic import clamp_open_unit as clamp_open_unit
    from kleros._math.basic import clamp_positive as clamp_positive
    from kleros._math.basic import erf_small as erf_small
    from kleros._math.basic import expm1 as expm1
    from kleros._math.basic import expm1_minus as expm1_minus
    from kleros._math.basic import inverse_softplus as inverse_softplus
    from kleros._math.basic import levels_last as levels_last
    from kleros._math.basic import log1mexp as log1mexp
    from kleros._math.basic import log1p as log1p
    from kleros._math.basic import log_sum_exp_series as log_sum_exp_series
    from kleros._math.basic import log_sum_exp_series_blocks as log_sum_exp_series_blocks
    from kleros._math.basic import normal_abs_mean as normal_abs_mean
    from kleros._math.basic import normal_cdf as normal_cdf
    from kleros._math.basic import normal_log_pdf as normal_log_pdf
    from kleros._math.basic import normal_quantiles as normal_quantiles
    from kleros._math.basic import open_uniform as open_uniform
    from kleros._math.basic import phi_ratio as phi_ratio
    from kleros._math.bessel import _DEBYE_POLYNOMIALS as _DEBYE_POLYNOMIALS
    from kleros._math.bessel import BESSEL_DEBYE_TERMS as BESSEL_DEBYE_TERMS
    from kleros._math.bessel import BESSEL_SERIES_TERMS as BESSEL_SERIES_TERMS
    from kleros._math.bessel import BESSEL_SWITCH as BESSEL_SWITCH
    from kleros._math.bessel import _bessel_series_log_terms as _bessel_series_log_terms
    from kleros._math.bessel import _bessel_split as _bessel_split
    from kleros._math.bessel import _debye_parts as _debye_parts
    from kleros._math.bessel import _debye_polynomials as _debye_polynomials
    from kleros._math.bessel import _hypot as _hypot
    from kleros._math.bessel import _polyval as _polyval
    from kleros._math.bessel import bessel_ratio_moments as bessel_ratio_moments
    from kleros._math.bessel import log_bessel_iv_scaled as log_bessel_iv_scaled
    from kleros._math.beta import BETAINC_BGRAT_LGAMMA_TERMS as BETAINC_BGRAT_LGAMMA_TERMS
    from kleros._math.beta import BETAINC_BGRAT_MIN as BETAINC_BGRAT_MIN
    from kleros._math.beta import BETAINC_BGRAT_Q_STEPS as BETAINC_BGRAT_Q_STEPS
    from kleros._math.beta import BETAINC_BGRAT_Q_SWITCH as BETAINC_BGRAT_Q_SWITCH
    from kleros._math.beta import BETAINC_BGRAT_Q_TERMS as BETAINC_BGRAT_Q_TERMS
    from kleros._math.beta import BETAINC_BGRAT_TERMS as BETAINC_BGRAT_TERMS
    from kleros._math.beta import BETAINC_BLOCK as BETAINC_BLOCK
    from kleros._math.beta import BETAINC_CF_STEPS as BETAINC_CF_STEPS
    from kleros._math.beta import BETAINC_SERIES_TERMS as BETAINC_SERIES_TERMS
    from kleros._math.beta import BETAINC_SWITCH as BETAINC_SWITCH
    from kleros._math.beta import BETAINC_SWITCHES as BETAINC_SWITCHES
    from kleros._math.beta import BETAINC_TERMS as BETAINC_TERMS
    from kleros._math.beta import _bfrac_coefficients as _bfrac_coefficients
    from kleros._math.beta import _bfrac_value as _bfrac_value
    from kleros._math.beta import _bgrat_coefficients as _bgrat_coefficients
    from kleros._math.beta import _bgrat_log as _bgrat_log
    from kleros._math.beta import _continuant_product as _continuant_product
    from kleros._math.beta import _lgamma1p as _lgamma1p
    from kleros._math.beta import _lgamma2p_series as _lgamma2p_series
    from kleros._math.beta import _log_gammaincc_below_one as _log_gammaincc_below_one
    from kleros._math.beta import _stirling_series as _stirling_series
    from kleros._math.beta import betainc as betainc
    from kleros._math.beta import betainc_at as betainc_at
    from kleros._math.beta import log_beta_prefactor as log_beta_prefactor
    from kleros._math.beta import log_betainc_lower as log_betainc_lower
    from kleros._math.counts import _LOG1P_BREGMAN_TERMS as _LOG1P_BREGMAN_TERMS
    from kleros._math.counts import BINOMIAL_ROOT_STEPS as BINOMIAL_ROOT_STEPS
    from kleros._math.counts import NEGATIVE_BINOMIAL_ROOT_STEPS as NEGATIVE_BINOMIAL_ROOT_STEPS
    from kleros._math.counts import PICK_STEPS as PICK_STEPS
    from kleros._math.counts import POISSON_ROOT_STEPS as POISSON_ROOT_STEPS
    from kleros._math.counts import _binomial_signed_root_at as _binomial_signed_root_at
    from kleros._math.counts import _negative_binomial_divergence as _negative_binomial_divergence
    from kleros._math.counts import _poisson_signed_root_at as _poisson_signed_root_at
    from kleros._math.counts import binomial_signed_root as binomial_signed_root
    from kleros._math.counts import count_quantile_pick as count_quantile_pick
    from kleros._math.counts import integer_bisect as integer_bisect
    from kleros._math.counts import log1p_bregman as log1p_bregman
    from kleros._math.counts import negative_binomial_signed_root as negative_binomial_signed_root
    from kleros._math.counts import poisson_signed_root as poisson_signed_root
    from kleros._math.expint import _E1_CF_FLOAT_STEPS as _E1_CF_FLOAT_STEPS
    from kleros._math.expint import _EIN_FLOAT_SWITCH as _EIN_FLOAT_SWITCH
    from kleros._math.expint import _ein_series_float as _ein_series_float
    from kleros._math.expint import e1_cf_float as e1_cf_float
    from kleros._math.expint import e1_float as e1_float
    from kleros._math.expint import ein_float as ein_float
    from kleros._math.gamma import _ATANH_TERMS as _ATANH_TERMS
    from kleros._math.gamma import _DIGAMMA_SERIES as _DIGAMMA_SERIES
    from kleros._math.gamma import _EIN_SERIES as _EIN_SERIES
    from kleros._math.gamma import _LANCZOS as _LANCZOS
    from kleros._math.gamma import _LANCZOS_G as _LANCZOS_G
    from kleros._math.gamma import _STIRLING_SHIFTS as _STIRLING_SHIFTS
    from kleros._math.gamma import _TEMME_ETA as _TEMME_ETA
    from kleros._math.gamma import _TEMME_INV_L as _TEMME_INV_L
    from kleros._math.gamma import _TEMME_TAYLOR as _TEMME_TAYLOR
    from kleros._math.gamma import DIGAMMA_SHIFT as DIGAMMA_SHIFT
    from kleros._math.gamma import EIN_CF_STEPS as EIN_CF_STEPS
    from kleros._math.gamma import EIN_LOG_SWITCH as EIN_LOG_SWITCH
    from kleros._math.gamma import EIN_TERMS as EIN_TERMS
    from kleros._math.gamma import GAMMAINC_BLOCK as GAMMAINC_BLOCK
    from kleros._math.gamma import GAMMAINC_SPLIT_TERMS as GAMMAINC_SPLIT_TERMS
    from kleros._math.gamma import GAMMAINC_SWITCH as GAMMAINC_SWITCH
    from kleros._math.gamma import GAMMAINC_TERMS as GAMMAINC_TERMS
    from kleros._math.gamma import GAMMAINCC_CF_STEPS as GAMMAINCC_CF_STEPS
    from kleros._math.gamma import GAMMAINCC_SMALL_TERMS as GAMMAINCC_SMALL_TERMS
    from kleros._math.gamma import TEMME_ETA_SPLIT as TEMME_ETA_SPLIT
    from kleros._math.gamma import TEMME_TERMS as TEMME_TERMS
    from kleros._math.gamma import _cbrt1p_minus_1 as _cbrt1p_minus_1
    from kleros._math.gamma import _gammainc_log_sum as _gammainc_log_sum
    from kleros._math.gamma import _lanczos as _lanczos
    from kleros._math.gamma import _lgamma1p_series as _lgamma1p_series
    from kleros._math.gamma import _log_gammaincc_cf as _log_gammaincc_cf
    from kleros._math.gamma import _log_gammaincc_small_a as _log_gammaincc_small_a
    from kleros._math.gamma import _powers as _powers
    from kleros._math.gamma import _split_terms as _split_terms
    from kleros._math.gamma import _stirling_rem_derivative as _stirling_rem_derivative
    from kleros._math.gamma import _stirling_rem_lanczos as _stirling_rem_lanczos
    from kleros._math.gamma import _stirling_step as _stirling_step
    from kleros._math.gamma import _stirling_step_derivative as _stirling_step_derivative
    from kleros._math.gamma import _TemmeAt as _TemmeAt
    from kleros._math.gamma import digamma as digamma
    from kleros._math.gamma import ein_exp as ein_exp
    from kleros._math.gamma import gammainc as gammainc
    from kleros._math.gamma import gammainc_at as gammainc_at
    from kleros._math.gamma import lgamma as lgamma
    from kleros._math.gamma import lgamma_bregman as lgamma_bregman
    from kleros._math.gamma import log_gammainc_pair as log_gammainc_pair
    from kleros._math.gamma import stirling_rem as stirling_rem
    from kleros._math.gamma import stirling_rem_derivative_safe as stirling_rem_derivative_safe
    from kleros._math.gamma import wilson_hilferty as wilson_hilferty
    from kleros._math.normal import _ACKLAM_A as _ACKLAM_A
    from kleros._math.normal import _ACKLAM_B as _ACKLAM_B
    from kleros._math.normal import _ACKLAM_C as _ACKLAM_C
    from kleros._math.normal import _ACKLAM_D as _ACKLAM_D
    from kleros._math.normal import _ERFC_P as _ERFC_P
    from kleros._math.normal import _ERFC_Q as _ERFC_Q
    from kleros._math.normal import _ERFC_R as _ERFC_R
    from kleros._math.normal import _ERFC_S as _ERFC_S
    from kleros._math.normal import _ERFCC as _ERFCC
    from kleros._math.normal import _LOG_ACKLAM_SPLIT as _LOG_ACKLAM_SPLIT
    from kleros._math.normal import LOG_NDTR_TAIL as LOG_NDTR_TAIL
    from kleros._math.normal import LOG_NDTR_UPPER as LOG_NDTR_UPPER
    from kleros._math.normal import NDTRI_LOG_NEWTON_STEPS as NDTRI_LOG_NEWTON_STEPS
    from kleros._math.normal import NDTRI_NEWTON_STEPS as NDTRI_NEWTON_STEPS
    from kleros._math.normal import _log_mills_lower as _log_mills_lower
    from kleros._math.normal import _log_ndtr_lower as _log_ndtr_lower
    from kleros._math.normal import _ndtr_lower as _ndtr_lower
    from kleros._math.normal import _poly as _poly
    from kleros._math.normal import log_ndtr as log_ndtr
    from kleros._math.normal import log_ndtr_safe as log_ndtr_safe
    from kleros._math.normal import ndtr as ndtr
    from kleros._math.normal import ndtri as ndtri
    from kleros._math.normal import ndtri_log as ndtri_log
    from kleros._math.roots import _SLOPE_PASS as _SLOPE_PASS
    from kleros._math.roots import bisect as bisect
    from kleros._math.roots import halley_bisect as halley_bisect
    from kleros._math.roots import halley_root as halley_root
    from kleros._math.roots import implicit_gradient as implicit_gradient
    from kleros._math.roots import newton_bisect as newton_bisect
    from kleros._math.roots import newton_root as newton_root
    from kleros._math.roots import no_grad_below_normal as no_grad_below_normal
    from kleros._math.rps import parseval_rps as parseval_rps
    from kleros._math.rps import sin_minus_x as sin_minus_x
    from kleros._math.student_t import STUDENT_T_CHEB_MAX_DEGREE as STUDENT_T_CHEB_MAX_DEGREE
    from kleros._math.student_t import STUDENT_T_CHEB_NODES as STUDENT_T_CHEB_NODES
    from kleros._math.student_t import STUDENT_T_CHEB_TOL as STUDENT_T_CHEB_TOL
    from kleros._math.student_t import _betacf_float as _betacf_float
    from kleros._math.student_t import _betainc_float as _betainc_float
    from kleros._math.student_t import _digamma_half_step_float as _digamma_half_step_float
    from kleros._math.student_t import _log_beta_prefactor_float as _log_beta_prefactor_float
    from kleros._math.student_t import _phi_ratio_float as _phi_ratio_float
    from kleros._math.student_t import _stirling_rem_float as _stirling_rem_float
    from kleros._math.student_t import _student_t_below_float as _student_t_below_float
    from kleros._math.student_t import _student_t_cheb_all as _student_t_cheb_all
    from kleros._math.student_t import _student_t_h as _student_t_h
    from kleros._math.student_t import _student_t_h_float as _student_t_h_float
    from kleros._math.student_t import _u_minus_log1p_float as _u_minus_log1p_float
    from kleros._math.student_t import (
        multivariate_student_t_entropy_float as multivariate_student_t_entropy_float,
    )
    from kleros._math.student_t import student_t_cdf_cheb as student_t_cdf_cheb
    from kleros._math.student_t import student_t_cdf_chebyshev as student_t_cdf_chebyshev
    from kleros._math.student_t import student_t_entropy_float as student_t_entropy_float
    from kleros._math.student_t import student_t_log_tail_cheb as student_t_log_tail_cheb
    from kleros._math.student_t import student_t_log_w as student_t_log_w
    from kleros._math.student_t import student_t_ppf as student_t_ppf
    from kleros._math.vonmises import _BESSEL_RATIO_ASYMPTOTIC as _BESSEL_RATIO_ASYMPTOTIC
    from kleros._math.vonmises import _CRPS_C as _CRPS_C
    from kleros._math.vonmises import _CRPS_M as _CRPS_M
    from kleros._math.vonmises import _CRPS_ORDER as _CRPS_ORDER
    from kleros._math.vonmises import _CRPS_Q as _CRPS_Q
    from kleros._math.vonmises import _CRPS_R as _CRPS_R
    from kleros._math.vonmises import _CRPS_TAIL as _CRPS_TAIL
    from kleros._math.vonmises import _CRPS_TINY as _CRPS_TINY
    from kleros._math.vonmises import _I0E_ASYMPTOTIC as _I0E_ASYMPTOTIC
    from kleros._math.vonmises import _ODD_ORDERS as _ODD_ORDERS
    from kleros._math.vonmises import _PI_LO as _PI_LO
    from kleros._math.vonmises import VONMISES_NEWTON_STEPS as VONMISES_NEWTON_STEPS
    from kleros._math.vonmises import VONMISES_SWITCH as VONMISES_SWITCH
    from kleros._math.vonmises import VONMISES_TERMS as VONMISES_TERMS
    from kleros._math.vonmises import _bessel_ratios as _bessel_ratios
    from kleros._math.vonmises import _circular_crps_coefficients as _circular_crps_coefficients
    from kleros._math.vonmises import _crps_q as _crps_q
    from kleros._math.vonmises import _double_factorial as _double_factorial
    from kleros._math.vonmises import _horner as _horner
    from kleros._math.vonmises import _vonmises_crps_large as _vonmises_crps_large
    from kleros._math.vonmises import _vonmises_crps_series as _vonmises_crps_series
    from kleros._math.vonmises import _vonmises_normal_b as _vonmises_normal_b
    from kleros._math.vonmises import _vonmises_series_at as _vonmises_series_at
    from kleros._math.vonmises import _vonmises_split as _vonmises_split
    from kleros._math.vonmises import log_bessel_ratio as log_bessel_ratio
    from kleros._math.vonmises import vonmises_cdf_at as vonmises_cdf_at
    from kleros._math.vonmises import vonmises_crps as vonmises_crps
    from kleros._math.vonmises import vonmises_quantile as vonmises_quantile
    from kleros._math.vonmises import wrap_angle as wrap_angle
    from kleros._math.weibull import _WEIBULL_SERIES as _WEIBULL_SERIES
    from kleros._math.weibull import weibull_moments as weibull_moments

# Where each name lives: its file is imported when the name is first read (kleros._lazy).
_WHERE = {
    "BESSEL_DEBYE_TERMS": "kleros._math.bessel",
    "BESSEL_SERIES_TERMS": "kleros._math.bessel",
    "BESSEL_SWITCH": "kleros._math.bessel",
    "BETAINC_BGRAT_LGAMMA_TERMS": "kleros._math.beta",
    "BETAINC_BGRAT_MIN": "kleros._math.beta",
    "BETAINC_BGRAT_Q_STEPS": "kleros._math.beta",
    "BETAINC_BGRAT_Q_SWITCH": "kleros._math.beta",
    "BETAINC_BGRAT_Q_TERMS": "kleros._math.beta",
    "BETAINC_BGRAT_TERMS": "kleros._math.beta",
    "BETAINC_BLOCK": "kleros._math.beta",
    "BETAINC_CF_STEPS": "kleros._math.beta",
    "BETAINC_SERIES_TERMS": "kleros._math.beta",
    "BETAINC_SWITCH": "kleros._math.beta",
    "BETAINC_SWITCHES": "kleros._math.beta",
    "BETAINC_TERMS": "kleros._math.beta",
    "BINOMIAL_ROOT_STEPS": "kleros._math.counts",
    "DIGAMMA_SHIFT": "kleros._math.gamma",
    "EIN_CF_STEPS": "kleros._math.gamma",
    "EIN_LOG_SWITCH": "kleros._math.gamma",
    "EIN_TERMS": "kleros._math.gamma",
    "ERF_SERIES_TERMS": "kleros._math.basic",
    "EULER_GAMMA": "kleros._math.basic",
    "EXPM1_ORDER": "kleros._math.basic",
    "GAMMAINCC_CF_STEPS": "kleros._math.gamma",
    "GAMMAINCC_SMALL_TERMS": "kleros._math.gamma",
    "GAMMAINC_BLOCK": "kleros._math.gamma",
    "GAMMAINC_SPLIT_TERMS": "kleros._math.gamma",
    "GAMMAINC_SWITCH": "kleros._math.gamma",
    "GAMMAINC_TERMS": "kleros._math.gamma",
    "LOG_HALF": "kleros._math.basic",
    "LOG_NDTR_TAIL": "kleros._math.normal",
    "LOG_NDTR_UPPER": "kleros._math.normal",
    "LOG_SQRT_2PI": "kleros._math.basic",
    "NDTRI_LOG_NEWTON_STEPS": "kleros._math.normal",
    "NDTRI_NEWTON_STEPS": "kleros._math.normal",
    "NEGATIVE_BINOMIAL_ROOT_STEPS": "kleros._math.counts",
    "PICK_STEPS": "kleros._math.counts",
    "POISSON_ROOT_STEPS": "kleros._math.counts",
    "SQRT_2": "kleros._math.basic",
    "STUDENT_T_CHEB_MAX_DEGREE": "kleros._math.student_t",
    "STUDENT_T_CHEB_NODES": "kleros._math.student_t",
    "STUDENT_T_CHEB_TOL": "kleros._math.student_t",
    "TEMME_ETA_SPLIT": "kleros._math.gamma",
    "TEMME_TERMS": "kleros._math.gamma",
    "VONMISES_NEWTON_STEPS": "kleros._math.vonmises",
    "VONMISES_SWITCH": "kleros._math.vonmises",
    "VONMISES_TERMS": "kleros._math.vonmises",
    "_ACKLAM_A": "kleros._math.normal",
    "_ACKLAM_B": "kleros._math.normal",
    "_ACKLAM_C": "kleros._math.normal",
    "_ACKLAM_D": "kleros._math.normal",
    "_ATANH_TERMS": "kleros._math.gamma",
    "_BESSEL_RATIO_ASYMPTOTIC": "kleros._math.vonmises",
    "_CRPS_C": "kleros._math.vonmises",
    "_CRPS_M": "kleros._math.vonmises",
    "_CRPS_ORDER": "kleros._math.vonmises",
    "_CRPS_Q": "kleros._math.vonmises",
    "_CRPS_R": "kleros._math.vonmises",
    "_CRPS_TAIL": "kleros._math.vonmises",
    "_CRPS_TINY": "kleros._math.vonmises",
    "_DEBYE_POLYNOMIALS": "kleros._math.bessel",
    "_DIGAMMA_SERIES": "kleros._math.gamma",
    "_E1_CF_FLOAT_STEPS": "kleros._math.expint",
    "_EIN_FLOAT_SWITCH": "kleros._math.expint",
    "_EIN_SERIES": "kleros._math.gamma",
    "_ERFCC": "kleros._math.normal",
    "_ERFC_P": "kleros._math.normal",
    "_ERFC_Q": "kleros._math.normal",
    "_ERFC_R": "kleros._math.normal",
    "_ERFC_S": "kleros._math.normal",
    "_ERF_SERIES": "kleros._math.basic",
    "_I0E_ASYMPTOTIC": "kleros._math.vonmises",
    "_LANCZOS": "kleros._math.gamma",
    "_LANCZOS_G": "kleros._math.gamma",
    "_LOG1P_BREGMAN_TERMS": "kleros._math.counts",
    "_LOG_ACKLAM_SPLIT": "kleros._math.normal",
    "_ODD_ORDERS": "kleros._math.vonmises",
    "_PI_LO": "kleros._math.vonmises",
    "_SLOPE_PASS": "kleros._math.roots",
    "_STIRLING_SHIFTS": "kleros._math.gamma",
    "_TEMME_ETA": "kleros._math.gamma",
    "_TEMME_INV_L": "kleros._math.gamma",
    "_TEMME_TAYLOR": "kleros._math.gamma",
    "_TemmeAt": "kleros._math.gamma",
    "_WEIBULL_SERIES": "kleros._math.weibull",
    "_bessel_ratios": "kleros._math.vonmises",
    "_bessel_series_log_terms": "kleros._math.bessel",
    "_bessel_split": "kleros._math.bessel",
    "_betacf_float": "kleros._math.student_t",
    "_betainc_float": "kleros._math.student_t",
    "_bfrac_coefficients": "kleros._math.beta",
    "_bfrac_value": "kleros._math.beta",
    "_bgrat_coefficients": "kleros._math.beta",
    "_bgrat_log": "kleros._math.beta",
    "_binomial_signed_root_at": "kleros._math.counts",
    "_cbrt1p_minus_1": "kleros._math.gamma",
    "_circular_crps_coefficients": "kleros._math.vonmises",
    "_continuant_product": "kleros._math.beta",
    "_crps_q": "kleros._math.vonmises",
    "_debye_parts": "kleros._math.bessel",
    "_debye_polynomials": "kleros._math.bessel",
    "_digamma_half_step_float": "kleros._math.student_t",
    "_double_factorial": "kleros._math.vonmises",
    "_ein_series_float": "kleros._math.expint",
    "_gammainc_log_sum": "kleros._math.gamma",
    "_horner": "kleros._math.vonmises",
    "_hypot": "kleros._math.bessel",
    "_lanczos": "kleros._math.gamma",
    "_lgamma1p": "kleros._math.beta",
    "_lgamma1p_series": "kleros._math.gamma",
    "_lgamma2p_series": "kleros._math.beta",
    "_log_beta_prefactor_float": "kleros._math.student_t",
    "_log_gammaincc_below_one": "kleros._math.beta",
    "_log_gammaincc_cf": "kleros._math.gamma",
    "_log_gammaincc_small_a": "kleros._math.gamma",
    "_log_mills_lower": "kleros._math.normal",
    "_log_ndtr_lower": "kleros._math.normal",
    "_ndtr_lower": "kleros._math.normal",
    "_negative_binomial_divergence": "kleros._math.counts",
    "_phi_ratio_float": "kleros._math.student_t",
    "_poisson_signed_root_at": "kleros._math.counts",
    "_poly": "kleros._math.normal",
    "_polyval": "kleros._math.bessel",
    "_powers": "kleros._math.gamma",
    "_split_terms": "kleros._math.gamma",
    "_stirling_rem_derivative": "kleros._math.gamma",
    "_stirling_rem_float": "kleros._math.student_t",
    "_stirling_rem_lanczos": "kleros._math.gamma",
    "_stirling_series": "kleros._math.beta",
    "_stirling_step": "kleros._math.gamma",
    "_stirling_step_derivative": "kleros._math.gamma",
    "_student_t_below_float": "kleros._math.student_t",
    "_student_t_cheb_all": "kleros._math.student_t",
    "_student_t_h": "kleros._math.student_t",
    "_student_t_h_float": "kleros._math.student_t",
    "_u_minus_log1p_float": "kleros._math.student_t",
    "_vonmises_crps_large": "kleros._math.vonmises",
    "_vonmises_crps_series": "kleros._math.vonmises",
    "_vonmises_normal_b": "kleros._math.vonmises",
    "_vonmises_series_at": "kleros._math.vonmises",
    "_vonmises_split": "kleros._math.vonmises",
    "_zeta": "kleros._math.basic",
    "bessel_ratio_moments": "kleros._math.bessel",
    "betainc": "kleros._math.beta",
    "betainc_at": "kleros._math.beta",
    "binomial_signed_root": "kleros._math.counts",
    "bisect": "kleros._math.roots",
    "clamp_finite": "kleros._math.basic",
    "clamp_open_unit": "kleros._math.basic",
    "clamp_positive": "kleros._math.basic",
    "count_quantile_pick": "kleros._math.counts",
    "digamma": "kleros._math.gamma",
    "e1_cf_float": "kleros._math.expint",
    "e1_float": "kleros._math.expint",
    "ein_exp": "kleros._math.gamma",
    "ein_float": "kleros._math.expint",
    "erf_small": "kleros._math.basic",
    "expm1": "kleros._math.basic",
    "expm1_minus": "kleros._math.basic",
    "gammainc": "kleros._math.gamma",
    "gammainc_at": "kleros._math.gamma",
    "halley_bisect": "kleros._math.roots",
    "halley_root": "kleros._math.roots",
    "implicit_gradient": "kleros._math.roots",
    "integer_bisect": "kleros._math.counts",
    "inverse_softplus": "kleros._math.basic",
    "levels_last": "kleros._math.basic",
    "lgamma": "kleros._math.gamma",
    "lgamma_bregman": "kleros._math.gamma",
    "log1mexp": "kleros._math.basic",
    "log1p": "kleros._math.basic",
    "log1p_bregman": "kleros._math.counts",
    "log_bessel_iv_scaled": "kleros._math.bessel",
    "log_bessel_ratio": "kleros._math.vonmises",
    "log_beta_prefactor": "kleros._math.beta",
    "log_betainc_lower": "kleros._math.beta",
    "log_gammainc_pair": "kleros._math.gamma",
    "log_ndtr": "kleros._math.normal",
    "log_ndtr_safe": "kleros._math.normal",
    "log_sum_exp_series": "kleros._math.basic",
    "log_sum_exp_series_blocks": "kleros._math.basic",
    "multivariate_student_t_entropy_float": "kleros._math.student_t",
    "ndtr": "kleros._math.normal",
    "ndtri": "kleros._math.normal",
    "ndtri_log": "kleros._math.normal",
    "negative_binomial_signed_root": "kleros._math.counts",
    "newton_bisect": "kleros._math.roots",
    "newton_root": "kleros._math.roots",
    "no_grad_below_normal": "kleros._math.roots",
    "normal_abs_mean": "kleros._math.basic",
    "normal_cdf": "kleros._math.basic",
    "normal_log_pdf": "kleros._math.basic",
    "normal_quantiles": "kleros._math.basic",
    "open_uniform": "kleros._math.basic",
    "parseval_rps": "kleros._math.rps",
    "phi_ratio": "kleros._math.basic",
    "poisson_signed_root": "kleros._math.counts",
    "sin_minus_x": "kleros._math.rps",
    "stirling_rem": "kleros._math.gamma",
    "stirling_rem_derivative_safe": "kleros._math.gamma",
    "student_t_cdf_cheb": "kleros._math.student_t",
    "student_t_cdf_chebyshev": "kleros._math.student_t",
    "student_t_entropy_float": "kleros._math.student_t",
    "student_t_log_tail_cheb": "kleros._math.student_t",
    "student_t_log_w": "kleros._math.student_t",
    "student_t_ppf": "kleros._math.student_t",
    "vonmises_cdf_at": "kleros._math.vonmises",
    "vonmises_crps": "kleros._math.vonmises",
    "vonmises_quantile": "kleros._math.vonmises",
    "weibull_moments": "kleros._math.weibull",
    "wilson_hilferty": "kleros._math.gamma",
    "wrap_angle": "kleros._math.vonmises",
}

if not TYPE_CHECKING:
    __getattr__, __dir__ = _lazy.attach(__name__, _WHERE, tuple(_WHERE))
