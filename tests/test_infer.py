"""kleros.infer: mc_sample, mc_predict and kl_divergence; and ELBOLoss."""

import pytest
import torch
import torch.nn as nn

import kleros


def _model() -> tuple[nn.Module, kleros.layers.DistributionHead]:
    torch.manual_seed(0)
    head = kleros.layers.IndependentNormal(event_shape=1)
    model = nn.Sequential(
        kleros.layers.BayesianLinear(in_features=3, out_features=8),
        nn.SiLU(),
        kleros.layers.BayesianLinear(in_features=8, out_features=head.input_size),
        head,
    )
    return model, head


def test_mc_sample_enables_sampling_and_restores_it() -> None:
    model, _ = _model()
    model.eval()
    layers = [m for m in model.modules() if isinstance(m, kleros.layers.BayesianModule)]
    with kleros.infer.mc_sample(model):
        assert all(m.sampling for m in layers)
        with kleros.infer.mc_sample(model):  # nested
            pass
        assert all(m.sampling for m in layers)
    assert not any(m.sampling for m in layers)
    with pytest.raises(RuntimeError), kleros.infer.mc_sample(model):
        raise RuntimeError
    assert not any(m.sampling for m in layers)
    assert not model.training  # other modes are untouched
    with pytest.raises(TypeError, match="nn.Module"):
        with kleros.infer.mc_sample("model"):  # type: ignore[arg-type]
            pass


def test_mc_predict_stacks_params_and_tensors() -> None:
    model, head = _model()
    model.eval()
    x = torch.randn(5, 3)
    params = kleros.infer.mc_predict(model, x, num_samples=7)
    assert isinstance(params, dict) and params["loc"].shape == (7, 5, 1)
    assert not torch.equal(params["loc"][0], params["loc"][1])  # new weights per pass
    assert head.sample(params, (3,)).shape == (3, 7, 5, 1)
    body = model[0]
    assert kleros.infer.mc_predict(body, x, num_samples=2).shape == (2, 5, 8)
    with pytest.raises(ValueError, match="num_samples >= 1"):
        kleros.infer.mc_predict(model, x, num_samples=0)
    with pytest.raises(ValueError, match="no Bayesian module"):
        kleros.infer.mc_predict(nn.Linear(3, 2), x, num_samples=2)


def test_kl_divergence_sums_the_modules() -> None:
    model, _ = _model()
    want = model[0].kl() + model[2].kl()
    torch.testing.assert_close(kleros.infer.kl_divergence(model), want)
    assert kleros.infer.kl_divergence(nn.Linear(2, 2)).item() == 0


def test_elbo_loss_is_nll_plus_scaled_kl() -> None:
    model, head = _model()
    x, y = torch.randn(16, 3), torch.randn(16, 1)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=500, kl_weight=0.5)
    model.eval()  # deterministic, so both sides see the same params
    params = model(x)
    want = kleros.losses.NLLLoss(head)(params, y) + 0.5 * kleros.infer.kl_divergence(model) / 500
    torch.testing.assert_close(loss_fn(params, y), want)
    assert loss_fn.state_dict() == {} and list(loss_fn.children()) == []
    assert "num_train=500" in repr(loss_fn)
    model.train()
    loss_fn(model(x), y).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_elbo_loss_errors() -> None:
    model, head = _model()
    with pytest.raises(TypeError, match="head object"):
        kleros.losses.ELBOLoss(model, model, num_train=10)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_train >= 1"):
        kleros.losses.ELBOLoss(head, model, num_train=0)
    with pytest.raises(ValueError, match="kl_weight >= 0"):
        kleros.losses.ELBOLoss(head, model, num_train=10, kl_weight=-1.0)
    with pytest.raises(ValueError, match="kl_weight >= 0, got True"):
        kleros.losses.ELBOLoss(head, model, num_train=10, kl_weight=True)
    with pytest.raises(ValueError, match="use kleros.losses.NLLLoss"):
        kleros.losses.ELBOLoss(head, nn.Sequential(nn.Linear(3, 2), head), num_train=10)
    with pytest.raises(TypeError, match="expected an nn.Module"):
        kleros.losses.ELBOLoss(head, "model", num_train=10)  # type: ignore[arg-type]
    # The errors of the likelihood term name the loss that the user built.
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=10)
    params = model(torch.randn(4, 3))
    with pytest.raises(ValueError, match=r"\.ELBOLoss expects y of shape"):
        loss_fn(params, torch.randn(4, 1, 1))


@pytest.mark.onnx
def test_export_uses_the_posterior_mean(tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    model, head = _model()
    path = tmp_path / "m.onnx"
    with kleros.infer.mc_sample(model):  # still deterministic, and the flag survives
        kleros.serving.export_onnx(model, torch.randn(4, 3), path)
        assert model[0].sampling
    x = torch.randn(6, 3)
    model.eval()
    with torch.no_grad():
        want = head.mean(model(x))
    got = ort.InferenceSession(str(path)).run(["mean"], {"x": x.numpy()})[0]
    torch.testing.assert_close(torch.from_numpy(got), want, rtol=1e-4, atol=1e-5)
