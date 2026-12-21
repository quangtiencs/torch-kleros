"""Pinned raw layouts (SPEC §5, §15). A change here is a breaking change: update this file first."""

import torch

import kleros


def _positions(head: kleros.layers.DistributionHead) -> dict[str, list[int]]:
    """Feed raw = [0, 1, 2, ...] through identity constraints and read back the indices."""
    raw = torch.arange(head.input_size, dtype=torch.float64)[None]
    out = {}
    for name, _, offset, size in head._layout:
        out[name] = raw[0, offset : offset + size].long().tolist()
    return out


def test_normal_family_layout() -> None:
    for cls in (
        kleros.layers.IndependentNormal,
        kleros.layers.IndependentLaplace,
        kleros.layers.IndependentLogNormal,
        kleros.layers.IndependentCauchy,
        kleros.layers.IndependentGumbel,
        kleros.layers.IndependentLogistic,
    ):
        head = cls(event_shape=3)
        assert list(head.param_specs()) == ["loc", "scale"]
        assert _positions(head) == {"loc": [0, 1, 2], "scale": [3, 4, 5]}
    head = kleros.layers.IndependentStudentT(event_shape=3, df=4.0)
    assert _positions(head) == {"loc": [0, 1, 2], "scale": [3, 4, 5]}
    # df comes from the head's own weight, not from raw (design 0013).
    head = kleros.layers.IndependentStudentTLearnedDf(event_shape=3)
    assert list(head.param_specs()) == ["loc", "scale", "df"]
    assert _positions(head) == {"loc": [0, 1, 2], "scale": [3, 4, 5], "df": []}
    assert head.input_size == 6


def test_stable_layout() -> None:
    # alpha and beta are the head's weights: no raw columns.
    head = kleros.layers.IndependentStable(event_shape=3)
    assert list(head.param_specs()) == ["loc", "scale", "alpha", "beta"]
    assert _positions(head) == {"loc": [0, 1, 2], "scale": [3, 4, 5], "alpha": [], "beta": []}
    assert head.input_size == 6


def test_loc_values_follow_the_layout() -> None:
    head = kleros.layers.IndependentNormal(event_shape=(2, 2))
    raw = torch.arange(8, dtype=torch.float64)[None]
    p = head(raw)
    assert p["loc"].tolist() == [[[0.0, 1.0], [2.0, 3.0]]]


def test_mixture_layout() -> None:
    head = kleros.layers.IndependentMixtureNormal(event_shape=2, num_components=3)
    assert list(head.param_specs()) == ["logits", "loc", "scale"]
    assert _positions(head) == {
        "logits": [0, 1, 2, 3, 4, 5],
        "loc": [6, 7, 8, 9, 10, 11],
        "scale": [12, 13, 14, 15, 16, 17],
    }
    raw = torch.arange(18, dtype=torch.float64)[None]
    p = head(raw)
    # Row-major: element 0 holds components 0..2, element 1 holds 3..5.
    assert p["loc"].tolist() == [[[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]]
    assert p["logits"].tolist() == [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]


def test_asymmetric_laplace_layout() -> None:
    head = kleros.layers.IndependentAsymmetricLaplace(event_shape=2)
    assert list(head.param_specs()) == ["loc", "scale", "asymmetry"]
    assert _positions(head) == {"loc": [0, 1], "scale": [2, 3], "asymmetry": [4, 5]}


def test_spline_quantile_layout() -> None:
    head = kleros.layers.IndependentSplineQuantile(event_shape=2, num_knots=3)
    assert list(head.param_specs()) == ["loc", "gaps", "left_scale", "right_scale"]
    assert _positions(head) == {
        "loc": [0, 1],
        "gaps": [2, 3, 4, 5],
        "left_scale": [6, 7],
        "right_scale": [8, 9],
    }
    raw = torch.arange(10, dtype=torch.float64)[None]
    p = head(raw)
    # Row-major: element 0 holds the gaps of pieces 0 and 1, element 1 those at 4 and 5.
    softplus = torch.nn.functional.softplus
    expected = softplus(torch.tensor([[[2.0, 3.0], [4.0, 5.0]]], dtype=torch.float64)) + 1e-6
    assert torch.equal(p["gaps"], expected)
    assert p["loc"].tolist() == [[0.0, 1.0]]


def test_johnson_su_layout() -> None:
    head = kleros.layers.IndependentJohnsonSU(event_shape=2)
    assert list(head.param_specs()) == ["loc", "scale", "skewness", "tailweight"]
    assert _positions(head) == {
        "loc": [0, 1],
        "scale": [2, 3],
        "skewness": [4, 5],
        "tailweight": [6, 7],
    }


def test_bernoulli_layout() -> None:
    head = kleros.layers.IndependentBernoulli(event_shape=3)
    assert list(head.param_specs()) == ["logits"]
    assert _positions(head) == {"logits": [0, 1, 2]}
    assert head.input_size == 3 and not hasattr(head, "target_loc")


def test_weibull_layout() -> None:
    head = kleros.layers.IndependentWeibull(event_shape=2)
    assert list(head.param_specs()) == ["scale", "concentration"]
    assert _positions(head) == {"scale": [0, 1], "concentration": [2, 3]}


def test_loglogistic_layout() -> None:
    head = kleros.layers.IndependentLogLogistic(event_shape=2)
    assert list(head.param_specs()) == ["scale", "concentration"]
    assert _positions(head) == {"scale": [0, 1], "concentration": [2, 3]}
    assert not hasattr(head, "target_loc")


def test_dagum_layout() -> None:
    head = kleros.layers.IndependentDagum(event_shape=2)
    assert list(head.param_specs()) == ["scale", "concentration", "shape"]
    assert _positions(head) == {"scale": [0, 1], "concentration": [2, 3], "shape": [4, 5]}
    assert not hasattr(head, "target_loc")


def test_kumaraswamy_layout() -> None:
    head = kleros.layers.IndependentKumaraswamy(event_shape=2)
    assert list(head.param_specs()) == ["concentration1", "concentration0"]
    assert _positions(head) == {"concentration1": [0, 1], "concentration0": [2, 3]}
    assert not hasattr(head, "target_scale")


def test_tweedie_layout() -> None:
    head = kleros.layers.IndependentTweedie(event_shape=2, power=1.5)
    assert list(head.param_specs()) == ["rate", "event_rate"]
    assert _positions(head) == {"rate": [0, 1], "event_rate": [2, 3]}
    assert not hasattr(head, "target_loc")


def test_levy_layout() -> None:
    head = kleros.layers.IndependentLevy(event_shape=2)
    assert list(head.param_specs()) == ["scale"]
    assert _positions(head) == {"scale": [0, 1]}
    assert head.input_size == 2 and not hasattr(head, "target_loc")


def test_gamma_layout() -> None:
    head = kleros.layers.IndependentGamma(event_shape=2)
    assert list(head.param_specs()) == ["concentration", "scale"]
    assert _positions(head) == {"concentration": [0, 1], "scale": [2, 3]}


def test_beta_layout() -> None:
    head = kleros.layers.IndependentBeta(event_shape=2)
    assert list(head.param_specs()) == ["proportion", "concentration"]
    assert _positions(head) == {"proportion": [0, 1], "concentration": [2, 3]}


def test_poisson_layout() -> None:
    head = kleros.layers.IndependentPoisson(event_shape=3)
    assert _positions(head) == {"rate": [0, 1, 2]}
    assert sorted(dict(head.named_buffers())) == ["target_scale"]


def test_negative_binomial_layout() -> None:
    head = kleros.layers.IndependentNegativeBinomial(event_shape=2)
    assert list(head.param_specs()) == ["rate", "concentration"]
    assert _positions(head) == {"rate": [0, 1], "concentration": [2, 3]}


def test_categorical_layout() -> None:
    head = kleros.layers.IndependentCategorical(event_shape=2, num_categories=3)
    assert _positions(head) == {"logits": [0, 1, 2, 3, 4, 5]}
    raw = torch.arange(6, dtype=torch.float64)[None]
    assert head(raw)["logits"].tolist() == [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]


def test_histogram_layout() -> None:
    head = kleros.layers.IndependentHistogram(event_shape=2, bounds=(0.0, 1.0), num_bins=3)
    assert _positions(head) == {"logits": [0, 1, 2, 3, 4, 5]}
    raw = torch.arange(6, dtype=torch.float64)[None]
    assert head(raw)["logits"].tolist() == [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]


def test_truncated_normal_layout() -> None:
    head = kleros.layers.IndependentTruncatedNormal(event_shape=2, low=0.0)
    assert _positions(head) == {"loc": [0, 1], "scale": [2, 3]}


def test_censored_normal_layout() -> None:
    head = kleros.layers.IndependentCensoredNormal(event_shape=2, low=0.0)
    assert _positions(head) == {"loc": [0, 1], "scale": [2, 3]}


def test_multivariate_normal_tril_layout() -> None:
    # loc, then the lower triangle of scale_tril row by row: [L00, L10, L11, L20, L21, L22].
    head = kleros.layers.MultivariateNormalTriL(event_shape=3)
    assert list(head.param_specs()) == ["loc", "scale_tril"]
    assert _positions(head) == {"loc": [0, 1, 2], "scale_tril": [3, 4, 5, 6, 7, 8]}
    raw = torch.arange(9, dtype=torch.float64)[None]
    lower = head(raw)["scale_tril"][0]
    assert lower[1, 0] == 4 and lower[2, 0] == 6 and lower[2, 1] == 7
    assert lower[0, 1] == 0 and lower[0, 2] == 0 and lower[1, 2] == 0


def test_multivariate_normal_lowrank_layout() -> None:
    # loc, then cov_factor row by row (E rows of R), then scale_diag.
    head = kleros.layers.MultivariateNormalLowRank(event_shape=3, rank=2)
    assert list(head.param_specs()) == ["loc", "cov_factor", "scale_diag"]
    assert _positions(head) == {
        "loc": [0, 1, 2],
        "cov_factor": [3, 4, 5, 6, 7, 8],
        "scale_diag": [9, 10, 11],
    }
    p = head(torch.arange(12, dtype=torch.float64)[None])
    assert p["cov_factor"][0].tolist() == [[3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]


def test_mixture_multivariate_normal_diag_layout() -> None:
    # K shared logits, then loc and scale of shape (E, K), element by element.
    head = kleros.layers.MixtureMultivariateNormalDiag(event_shape=2, num_components=3)
    assert list(head.param_specs()) == ["logits", "loc", "scale"]
    assert _positions(head) == {
        "logits": [0, 1, 2],
        "loc": [3, 4, 5, 6, 7, 8],
        "scale": [9, 10, 11, 12, 13, 14],
    }
    p = head(torch.arange(15, dtype=torch.float64)[None])
    assert p["loc"][0].tolist() == [[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]


def test_dirichlet_layout() -> None:
    head = kleros.layers.Dirichlet(event_shape=3)
    assert _positions(head) == {"concentration": [0, 1, 2]}


def test_vonmises_layout() -> None:
    head = kleros.layers.IndependentVonMises(event_shape=2)
    assert _positions(head) == {"loc": [0, 1], "concentration": [2, 3]}


def test_skew_student_t_layout() -> None:
    head = kleros.layers.IndependentSkewStudentT(event_shape=2, df=4.0)
    assert list(head.param_specs()) == ["loc", "scale", "asymmetry"]
    assert _positions(head) == {"loc": [0, 1], "scale": [2, 3], "asymmetry": [4, 5]}


def test_wishart_and_inverse_wishart_layout() -> None:
    for cls in (kleros.layers.Wishart, kleros.layers.InverseWishart):
        head = cls(event_shape=(3, 3), df=6.0)
        assert list(head.param_specs()) == ["scale_tril"]
        assert _positions(head) == {"scale_tril": [0, 1, 2, 3, 4, 5]}


def test_right_censored_layouts() -> None:
    w = kleros.layers.IndependentRightCensoredWeibull(event_shape=2)
    assert list(w.param_specs()) == ["scale", "concentration", "uncensored"]
    assert _positions(w) == {"scale": [0, 1], "concentration": [2, 3], "uncensored": []}
    ln = kleros.layers.IndependentRightCensoredLogNormal(event_shape=2)
    assert list(ln.param_specs()) == ["loc", "scale", "uncensored"]
    assert _positions(ln) == {"loc": [0, 1], "scale": [2, 3], "uncensored": []}


def test_discrete_laplace_layout() -> None:
    head = kleros.layers.IndependentDiscreteLaplace(event_shape=2)
    assert list(head.param_specs()) == ["rate_pos", "rate_neg"]
    assert _positions(head) == {"rate_pos": [0, 1], "rate_neg": [2, 3]}


def test_zero_one_inflated_beta_layout() -> None:
    head = kleros.layers.IndependentZeroOneInflatedBeta(event_shape=2)
    assert list(head.param_specs()) == ["gate_logits", "proportion", "concentration"]
    assert _positions(head) == {
        "gate_logits": [0, 1, 2, 3, 4, 5],
        "proportion": [6, 7],
        "concentration": [8, 9],
    }


def test_student_t_copula_layout() -> None:
    head = kleros.layers.StudentTCopulaLowRank(
        marginal=kleros.layers.IndependentNormal(event_shape=3), df=5.0, rank=2
    )
    assert list(head.param_specs()) == ["loc", "scale", "cov_factor", "scale_diag"]
    assert _positions(head) == {
        "loc": [0, 1, 2],
        "scale": [3, 4, 5],
        "cov_factor": [6, 7, 8, 9, 10, 11],
        "scale_diag": [12, 13, 14],
    }
