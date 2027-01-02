"""Single-stage InSwapper U-Net architecture, topology, and client split contract."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from models.generator import Generator, InSwapper
from models.generator.inswapper import FiLM, IDInject, residual_rms_norm
from swapface.config import _normalize_generator
from swapface.contracts import CHECKPOINT_VERSION
from swapface.inference import load_generator
from swapface.split_identity import PrecomputedFiLM, build_split_models


def test_identity_residual_initialization() -> None:
    torch.manual_seed(2026)
    block = IDInject(channels=128, w_dim=512)
    for film, gamma_std, gamma_bias, beta_std in (
        (block.film0, 0.01, 1.0, 0.01),
        (block.film1, 0.01, 0.1, 0.01),
    ):
        gamma, beta = film.linear.weight.chunk(2)
        gamma_b, beta_b = film.linear.bias.chunk(2)
        assert gamma.std().item() == pytest.approx(gamma_std, rel=0.02)
        assert beta.std().item() == pytest.approx(beta_std, rel=0.02)
        torch.testing.assert_close(gamma_b, torch.full_like(gamma_b, gamma_bias))
        torch.testing.assert_close(beta_b, torch.zeros_like(beta_b))


def test_residual_rms_norm_preserves_sample_direction_and_bounds_rms() -> None:
    x = torch.randn(2, 8, 4, 4, generator=torch.Generator().manual_seed(13))
    x[1].mul_(1e4)
    expected = torch.nn.functional.rms_norm(x, x.shape[1:], eps=1e-5)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        v = x.to(dtype)
        normalized = residual_rms_norm(v)
        assert normalized.dtype == dtype
        torch.testing.assert_close(normalized.float(), expected, atol=0.015, rtol=0.015)
        torch.testing.assert_close(normalized.float().square().mean((1, 2, 3)), torch.ones(2), atol=0.005, rtol=0.005)
    assert torch.count_nonzero(residual_rms_norm(torch.zeros_like(x))) == 0


def test_identity_residual_normalizes_both_convolutions_before_film() -> None:
    torch.manual_seed(13)
    block = IDInject(channels=8, w_dim=16)
    x = torch.randn(2, 8, 4, 4)
    w = torch.randn(2, 16)
    with torch.no_grad():
        block.conv0.weight.mul_(3)
        block.conv1.weight.mul_(5)
        first = torch.nn.functional.rms_norm(block.conv0(x), x.shape[1:], eps=1e-5)
        second = block.conv1(block.act(block.film0(first, w)))
        expected = x + block.film1(
            torch.nn.functional.rms_norm(second, x.shape[1:], eps=1e-5), w,
        )
        torch.testing.assert_close(block(x, w), expected)


def test_identity_residual_is_bounded_independently_of_input_scale() -> None:
    torch.manual_seed(13)
    block = IDInject(channels=8, w_dim=16)
    w = torch.randn(2, 16)
    x = torch.randn(2, 8, 4, 4)
    gamma, beta = block.film1.linear(w).chunk(2, dim=1)
    bound = gamma.abs().amax(dim=1) + beta.square().mean(dim=1).sqrt()
    # Large weights and inputs must not create multiplicative residual growth.
    with torch.no_grad():
        block.conv0.weight.mul_(100)
        block.conv1.weight.mul_(100)
    for scale in (1.0, 1000.0):
        features = (x * scale).requires_grad_()
        result = block(features, w)
        delta = (result - features).square().mean((1, 2, 3)).sqrt()
        assert torch.all(delta <= bound + 1e-3)
        result.square().mean().backward()
        assert torch.isfinite(features.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
        block.zero_grad(set_to_none=True)


def test_film_static_slice_matches_chunk_forward_and_gradients() -> None:
    film = FiLM(channels=7, w_dim=5)
    x = torch.randn(2, 7, 8, 8, requires_grad=True)
    w = torch.randn(2, 5, requires_grad=True)
    gamma, beta = film.linear(w).chunk(2, dim=1)
    expected = x * gamma[:, :, None, None] + beta[:, :, None, None]
    actual = film(x, w)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probe = torch.randn_like(actual)
    inputs = (x, w, *film.parameters())
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual, inputs, probe),
        torch.autograd.grad(expected, inputs, probe),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_film_preserves_feature_statistics_under_affine_modulation() -> None:
    film = FiLM(channels=2, w_dim=2)
    with torch.no_grad():
        film.linear.weight.copy_(torch.eye(2).repeat(2, 1))
        film.linear.bias.zero_()

    x = torch.arange(1, 17, dtype=torch.float32).reshape(2, 2, 2, 2)
    w = torch.tensor([[2.0, -1.0], [0.5, 3.0]])
    expected = x * w[:, :, None, None] + w[:, :, None, None]
    torch.testing.assert_close(film(x, w), expected)
    torch.testing.assert_close(PrecomputedFiLM(2)(x, film.linear(w)), expected)
    assert not any(isinstance(m, nn.InstanceNorm2d) for m in film.modules())


@pytest.mark.parametrize("mode", ["cat", "add"])
@pytest.mark.parametrize("layers", [[], [0, 2, 4], [0, 1, 2, 3, 4]])
def test_skip_initialization_scales_only_consumed_cat_channels(mode, layers) -> None:
    original = nn.Conv2d.reset_parameters
    initial_weights = {}

    def capture(conv):
        original(conv)
        initial_weights[conv] = conv.weight.detach().clone()

    with patch.object(nn.Conv2d, "reset_parameters", capture):
        model = InSwapper(img_resolution=256, latent_resolution=8, num_latent=1,
                          base_ch=4, max_ch=16, skip_mode=mode, skip_layers=layers)

    if mode == "cat":
        for index in layers:
            conv = model.decoder[index + 1][1] if index < 4 else model.to_rgb[0]
            initial_weights[conv][:, conv.in_channels // 2:].mul_(0.1 if index <= 2 else 0.25)
    for conv, expected in initial_weights.items():
        torch.testing.assert_close(conv.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["cat", "add"])
@pytest.mark.parametrize("layers", [[], [0], [1], [0, 1]])
def test_skip_fusion_matches_selected_encoder_features(mode: str, layers: list[int]) -> None:
    torch.manual_seed(13)
    model = InSwapper(img_resolution=16, latent_resolution=4, num_latent=1, base_ch=8, max_ch=16, id_dim=8, skip_mode=mode, skip_layers=layers)
    captured: dict[str, torch.Tensor] = {}
    handles = []
    for i, block in enumerate(model.encoder):
        handles.append(block.register_forward_hook(lambda _module, _args, output, i=i: captured.__setitem__(f"e{i}", output)))
    handles.append(model.from_rgb.register_forward_hook(lambda _module, _args, output: captured.__setitem__("from", output)))
    for i, block in enumerate(model.decoder):
        handles.append(block.register_forward_hook(lambda _module, _args, output, i=i: captured.__setitem__(f"d{i}", output)))
    handles.append(model.to_rgb.register_forward_pre_hook(lambda _module, args: captured.__setitem__("rgb_input", args[0])))
    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    identity = torch.randn(2, 8, requires_grad=True)
    try:
        output, resized = model(x, identity, return_resize_in=True)
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(resized, x)
    assert output.shape == (2, 3, 16, 16)
    # Deepest decoder skip comes from the last encoder output above bottleneck.
    expected_channels = model.from_rgb[2].out_channels * (2 if 1 in layers and mode == "cat" else 1)
    assert model.to_rgb[0].in_channels == expected_channels
    if layers and layers[-1] == 1:
        expected = torch.cat((captured["d1"], captured["from"]), dim=1) if mode == "cat" else captured["d1"] + captured["from"]
        torch.testing.assert_close(captured["rgb_input"], expected)
    else:
        torch.testing.assert_close(captured["rgb_input"], captured["d1"])
    output.square().mean().backward()
    assert torch.count_nonzero(x.grad) > 0
    assert torch.count_nonzero(identity.grad) > 0
    assert torch.count_nonzero(model.from_rgb[0].weight.grad) > 0


@pytest.mark.parametrize("mode", ["cat", "add"])
@pytest.mark.parametrize("layers", [[], [0], [1], [0, 1]])
def test_split_runtime_equals_generator(mode: str, layers: list[int]) -> None:
    generator = Generator(img_resolution=16, id_dim=512, latent_resolution=4, num_latent=1, base_ch=4, max_ch=8, skip_mode=mode, skip_layers=layers).eval()
    server, client = build_split_models(generator, nn.Identity())
    x, identity = torch.randn(1, 3, 16, 16), torch.randn(1, 512)
    with torch.no_grad():
        expected = generator(x, identity)
        actual = client(x, server(identity))
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("mode", ["cat", "add"])
def test_network_configuration_and_checkpoint_round_trip(mode: str, tmp_path: Path) -> None:
    raw = {
        "type": "inswapper",
        "img_resolution": 16,
        "id_dim": 512,
        "latent_resolution": 4,
        "num_latent": 1,
        "base_ch": 4,
        "max_ch": 8,
        "skip_mode": mode,
        "skip_layers": [1, 0],
    }
    normalized = _normalize_generator({"generator": raw})
    assert normalized["skip_layers"] == [0, 1]
    model = Generator(**normalized)
    assert model.network_cfg == normalized
    path = tmp_path / "step_000000003.pth"
    torch.save(
        {"version": CHECKPOINT_VERSION, "face_alignment": "ffhq", "step": 3, "identity_encoders": {"generator": "WEBFACE600K_ARCFACE_R50"}, "net_g": {"network_cfg": model.network_cfg, "state_dict": model.state_dict()}}, path
    )
    loaded, _, step = load_generator(path)
    assert step == 3 and loaded.network_cfg == model.network_cfg
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[key])


@pytest.mark.parametrize("invalid", [[0, 0], [2], [-1], [True], "1", [1.0]])
def test_skip_layer_validation(invalid) -> None:
    with pytest.raises((ValueError, TypeError), match="skip_layers"):
        _normalize_generator({"generator": {"type": "inswapper", "img_resolution": 16, "latent_resolution": 4, "skip_layers": invalid}})


def test_invalid_mode_and_strict_type_separation() -> None:
    with pytest.raises(ValueError, match="skip_mode"):
        _normalize_generator({"generator": {"type": "inswapper", "skip_mode": "concat"}})
    with pytest.raises(ValueError, match="unknown"):
        Generator(type="invalid")
    with pytest.raises(ValueError, match="未知字段"):
        _normalize_generator({"generator": {"type": "stylegan2", "skip_layers": [0]}})
    with pytest.raises(ValueError, match="未知字段"):
        _normalize_generator({"generator": {"type": "inswapper", "mask_enabled": True}})


@pytest.mark.parametrize("latent_resolution", [0, 1])
def test_reflection_padding_requires_at_least_two_bottleneck_pixels(latent_resolution: int) -> None:
    with pytest.raises(ValueError, match="latent_resolution"):
        _normalize_generator({"generator": {"img_resolution": 16, "latent_resolution": latent_resolution}})
    with pytest.raises(ValueError, match="latent_resolution"):
        InSwapper(img_resolution=16, latent_resolution=latent_resolution)


def test_two_pixel_bottleneck_is_valid() -> None:
    model = InSwapper(img_resolution=8, latent_resolution=2, num_latent=1, base_ch=4, max_ch=8, id_dim=8)
    with torch.no_grad():
        assert model(torch.randn(1, 3, 8, 8), torch.randn(1, 8)).shape == (1, 3, 8, 8)


@pytest.mark.parametrize("mode", ["cat", "add"])
@pytest.mark.parametrize("layers", [[], [0], [1], [2], [0, 2], [0, 1, 2]])
@pytest.mark.parametrize("client", [False, True])
def test_unused_skip_features_are_released_before_bottleneck(mode: str, layers: list[int], client: bool) -> None:
    """Inference should not keep unselected high-resolution Encoder tensors alive."""
    import weakref

    generator = Generator(img_resolution=32, latent_resolution=4, num_latent=1,
                          base_ch=4, max_ch=8, skip_mode=mode, skip_layers=layers).eval()
    if client:
        server, runtime = build_split_models(generator, nn.Identity())
        model = runtime.core
        conditioning = server(torch.randn(1, 512))
    else:
        model = generator.core
        conditioning = torch.randn(1, 512)

    refs: dict[int, weakref.ReferenceType[torch.Tensor]] = {}
    observed = []
    handles = []
    depth = len(model.encoder)

    def capture(index: int):
        def hook(_module, _args, output):
            refs[index] = weakref.ref(output)
        return hook

    handles.append(model.from_rgb.register_forward_hook(capture(depth - 1)))
    for encoder_index, block in enumerate(model.encoder[:-1]):
        handles.append(block.register_forward_hook(capture(depth - encoder_index - 2)))

    def inspect(_module, _args):
        observed.append({index for index, reference in refs.items() if reference() is not None})

    bottleneck = model.layers[0] if client else model.latent_space
    handles.append(bottleneck.register_forward_pre_hook(inspect))
    try:
        with torch.no_grad():
            result = model(torch.randn(1, 3, 32, 32), conditioning)
    finally:
        for handle in handles:
            handle.remove()
    assert result.shape == (1, 3, 32, 32)
    assert observed == [set(layers)]
