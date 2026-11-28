import pytest
import torch

import kleros


def _params(head: kleros.layers.DistributionHead, batch: int = 6) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return head(torch.randn(batch, head.input_size, generator=g, dtype=torch.float64))


_JOINT = [
    kleros.layers.MultivariateNormalTriL(event_shape=3),
    kleros.layers.MultivariateNormalLowRank(event_shape=3, rank=2),
    kleros.layers.MixtureMultivariateNormalDiag(event_shape=3, num_components=2),
]


@pytest.mark.parametrize("head", _JOINT, ids=repr)
def test_masked_loss_is_the_marginal_of_the_observed_elements(
    head: kleros.layers.DistributionHead,
) -> None:
    p = _params(head)
    y = torch.randn(6, 3, dtype=torch.float64)
    y[:, 1] = float("nan")
    mask = ~torch.isnan(y)
    loss = kleros.losses.NLLLoss(head, reduction="none")(p, y, mask=mask)
    keep = [0, 2]
    if isinstance(head, kleros.layers.MixtureMultivariateNormalDiag):
        marginal = torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(logits=p["logits"]),
            torch.distributions.Independent(
                torch.distributions.Normal(p["loc"][:, keep].mT, p["scale"][:, keep].mT), 1
            ),
        )
        torch.testing.assert_close(loss, -marginal.log_prob(y[:, keep]))
        return
    cov = head.to_torch(p).covariance_matrix
    marginal = torch.distributions.MultivariateNormal(
        p["loc"][:, keep], covariance_matrix=cov[:, keep][:, :, keep]
    )
    torch.testing.assert_close(loss, -marginal.log_prob(y[:, keep]))


def test_fully_masked_vectors_contribute_nothing() -> None:
    head = kleros.layers.MultivariateNormalTriL(event_shape=2)
    p = _params(head, batch=3)
    y = torch.zeros(3, 2, dtype=torch.float64)
    mask = torch.tensor([[True, True], [False, False], [True, False]])
    loss = kleros.losses.NLLLoss(head, reduction="none")(p, y, mask=mask)
    assert loss[1] == 0 and torch.isfinite(loss).all()


def test_weights_must_be_constant_within_a_vector() -> None:
    head = kleros.layers.MultivariateNormalTriL(event_shape=2)
    p = _params(head, batch=3)
    y = torch.zeros(3, 2, dtype=torch.float64)
    loss_fn = kleros.losses.NLLLoss(head)
    loss_fn(p, y, weight=torch.ones(3))
    with pytest.raises(ValueError, match="constant within a vector"):
        loss_fn(p, y, weight=torch.tensor([[1.0, 2.0]] * 3))


def test_scale_role_multiplies_rows() -> None:
    unit = kleros.layers.MultivariateNormalTriL(event_shape=2)
    head = kleros.layers.MultivariateNormalTriL(
        event_shape=2, target_scale=torch.tensor([2.0, 5.0])
    )
    raw = torch.randn(4, unit.input_size, dtype=torch.float64)
    torch.testing.assert_close(
        head(raw)["scale_tril"], unit(raw)["scale_tril"] * torch.tensor([[2.0], [5.0]])
    )


def test_event_shape_must_be_one_vector() -> None:
    for bad in (1, (2, 3), ()):
        with pytest.raises(ValueError, match="one random vector"):
            kleros.layers.MultivariateNormalTriL(event_shape=bad)


def test_init_bias_from_a_covariance() -> None:
    head = kleros.layers.MultivariateNormalTriL(event_shape=2)
    proj = torch.nn.Linear(4, head.input_size)
    cov = torch.tensor([[2.0, 0.6], [0.6, 1.0]])
    head.init_bias_(proj, zero_weight=True, loc=0.0, scale_tril=torch.linalg.cholesky(cov))
    p = head(proj(torch.randn(3, 4)))
    torch.testing.assert_close(
        (p["scale_tril"] @ p["scale_tril"].transpose(-1, -2)).detach(),
        cov.expand(3, 2, 2),
        rtol=1e-5,
        atol=1e-5,
    )


def test_lowrank_rank_must_be_positive() -> None:
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="rank >= 1"):
            kleros.layers.MultivariateNormalLowRank(event_shape=3, rank=bad)


def test_lowrank_sample_covariance() -> None:
    head = kleros.layers.MultivariateNormalLowRank(event_shape=3, rank=1)
    p = _params(head, batch=1)
    n = 200_000
    s = head.sample(p, (n,), generator=torch.Generator().manual_seed(1))[:, 0]
    cov = head.to_torch(p).covariance_matrix[0]
    # the standard error of a sample covariance is at most sqrt(2 / n) * max variance
    tol = 5 * (2 / n) ** 0.5 * float(cov.diagonal().max())
    assert (torch.cov(s.T) - cov).abs().max() < tol


def test_lowrank_noise_parts_have_their_own_shapes() -> None:
    head = kleros.layers.MultivariateNormalLowRank(event_shape=4, rank=2)
    p = _params(head, batch=3)
    noise = head.base_noise(p, (5,))
    assert noise["factor"].shape == (5, 3, 2) and noise["diag"].shape == (5, 3, 4)
    with pytest.raises(ValueError, match=r"noise\['factor'\]"):
        head.transform_noise(p, {"factor": noise["diag"], "diag": noise["diag"]})


@pytest.mark.parametrize("head", _JOINT, ids=repr)
def test_extreme_parameters_stay_finite_in_float32(head: kleros.layers.DistributionHead) -> None:
    # raw * 30: scale diagonals at min_positive next to large factors.
    g = torch.Generator().manual_seed(3)
    raw = (torch.randn(64, head.input_size, generator=g) * 30).requires_grad_()
    y = head.sample(head(raw), generator=g)
    mask = torch.rand(64, 3, generator=g) > 0.3
    for m in (None, mask):
        p = head(raw)
        loss = kleros.losses.NLLLoss(head)(p, y, mask=m)
        (grad,) = torch.autograd.grad(loss, raw)
        assert torch.isfinite(loss) and torch.isfinite(grad).all()


def test_mixture_samples_keep_the_elements_paired() -> None:
    # Two well separated components at (-5, -5) and (5, 5): a vector never mixes them.
    head = kleros.layers.MixtureMultivariateNormalDiag(event_shape=2, num_components=2)
    p = {
        "logits": torch.zeros(1, 2),
        "loc": torch.tensor([[[-5.0, 5.0], [-5.0, 5.0]]]),
        "scale": torch.full((1, 2, 2), 0.1),
    }
    s = head.sample(p, (2000,), generator=torch.Generator().manual_seed(0))[:, 0]
    assert torch.all(torch.sign(s[:, 0]) == torch.sign(s[:, 1]))
    share = (s[:, 0] > 0).float().mean()
    assert abs(share - 0.5) < 4 * (0.25 / 2000) ** 0.5
