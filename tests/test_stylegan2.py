import pytest
import torch

from models.generator.stylegan2 import FIRBlur, StyleGAN2Generator as Generator


def make_model(img_resolution: int = 32) -> Generator:
    return Generator(
        img_resolution=img_resolution,
        mapping_layers=1,
        channels=(64, 256),
    )


@pytest.mark.parametrize("size", [4, 8, 16, 32])
def test_full_generator_output(size: int) -> None:
    model = make_model(img_resolution=size)
    target = torch.randn(1, 3, size, size)
    identity = torch.randn(1, 512)

    with torch.no_grad():
        result = model(target, identity)

    assert result.shape == target.shape
    assert torch.isfinite(result).all()
    assert not any("mask" in name for name, _ in model.named_parameters())
    assert "use_mask" not in model.network_cfg


@pytest.mark.parametrize("base_ch,max_ch", [(128, 512), (64, 256), (64, 512)])
def test_channels_and_synthesis_shapes_match_styleswap_concat(base_ch: int, max_ch: int) -> None:
    model = Generator(img_resolution=128, mapping_layers=1, channels=(base_ch, max_ch))
    assert model.channels == {
        resolution: min(max_ch, base_ch * (128 // resolution))
        for resolution in (4, 8, 16, 32, 64, 128)
    }
    assert model.conv_first.conv.in_ch == model.channels[4]
    assert model.conv_first.bias.shape[1] == 2 * model.channels[4]
    assert model.to_rgb_first.conv.in_ch == 2 * model.channels[4]
    for resolution, stage in zip([8, 16, 32, 64, 128], model.stages, strict=True):
        assert stage.conv0.conv.in_ch == 2 * model.channels[resolution // 2]
        assert stage.conv0.conv.out_ch == model.channels[resolution]
        assert stage.conv1.conv.in_ch == 2 * model.channels[resolution]
        assert stage.to_rgb.conv.in_ch == 2 * model.channels[resolution]
        assert stage.conv0.bias.shape[1] == 2 * model.channels[resolution]
        assert stage.conv1.bias.shape[1] == 2 * model.channels[resolution]


def test_styled_conv_concatenates_target_features_after_modulated_conv() -> None:
    from models.generator.stylegan2 import StyledConv

    torch.manual_seed(1)
    layer = StyledConv(16, 8, 32)
    x = torch.randn(2, 16, 4, 4)
    w = torch.randn(2, 32)
    features = torch.randn(2, 8, 4, 4)

    with torch.no_grad():
        layer.inject_gain.fill_(0.25)
        expected = torch.nn.functional.leaky_relu(
            torch.cat((layer.conv(x, w), 0.25 * features), dim=1) + layer.bias,
            negative_slope=0.2,
        ) * (2**0.5)
        actual = layer(x, w, features)

    torch.testing.assert_close(actual, expected)
    assert actual.shape == (2, 16, 4, 4)


def test_each_resolution_injects_at_both_styled_convs() -> None:
    model = make_model(img_resolution=32)
    calls: list[tuple[int, tuple[int, ...]]] = []
    handles = []

    def record_input(module, args):
        calls.append((module.conv.out_ch, tuple(args[2].shape)))

    for module in [model.conv_first, *(conv for stage in model.stages for conv in (stage.conv0, stage.conv1))]:
        handles.append(module.register_forward_pre_hook(record_input))
    try:
        with torch.no_grad():
            model(torch.randn(1, 3, 32, 32), torch.randn(1, 512))
    finally:
        for handle in handles:
            handle.remove()

    # Official StyleSwap: one injection at 4x4 and two at every higher resolution.
    assert [shape[-1] for _, shape in calls] == [4, 8, 8, 16, 16, 32, 32]
    assert all(channels == shape[1] for channels, shape in calls)


def test_full_generator_training_gradients() -> None:
    model = make_model(img_resolution=8)
    # Nonzero injection gain lets gradients flow into the target encoder.
    for module in model.modules():
        if hasattr(module, "inject_gain"):
            module.inject_gain.data.fill_(0.5)

    target = torch.randn(1, 3, 8, 8, requires_grad=True)
    identity = torch.randn(1, 512, requires_grad=True)
    output = model(target, identity)
    output.square().mean().backward()

    assert target.grad is not None and target.grad.abs().sum() > 0
    assert identity.grad is not None and identity.grad.abs().sum() > 0
    assert model.encoder.from_rgb.weight.grad is not None
    assert model.encoder.from_rgb.weight.grad.abs().sum() > 0
    assert model.conv_first.conv.weight.grad is not None


def test_full_generator_invalid_config_and_inputs() -> None:
    with pytest.raises(ValueError, match="power of two"):
        make_model(img_resolution=48)
    model = make_model()
    with pytest.raises(ValueError, match="target"):
        model(torch.randn(1, 3, 64, 64), torch.randn(1, 512))
    with pytest.raises(ValueError, match="id_feat"):
        model(torch.randn(1, 3, 32, 32), torch.randn(1, 256))


def test_stylegan2_blur_preserves_double_resolution() -> None:
    # Transposed convolution output is (2H + 1) before the FIR filter.
    filter_up = FIRBlur((1, 3, 3, 1), (1, 1), gain=4.0)
    result = filter_up(torch.ones(1, 1, 9, 9))
    assert result.shape == (1, 1, 8, 8)
    torch.testing.assert_close(
        result[..., 2:-2, 2:-2],
        torch.full_like(result[..., 2:-2, 2:-2], 4.0),
    )


def test_modulated_upsample_uses_stylegan2_gain() -> None:
    model = make_model()
    for stage in model.stages:
        assert stage.conv0.conv.blur.gain == pytest.approx(4.0)
        assert stage.to_rgb.upsample.gain == 4
    assert model.encoder.downs[0].blur.gain == pytest.approx(1.0)


@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_cuda_autocast_forward_backward_with_fp32_fir_filters(
    amp_dtype: torch.dtype,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm is not available")
    if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is not supported by this GPU")

    model = make_model(img_resolution=8).cuda().train()
    target = torch.randn(1, 3, 8, 8, device="cuda", requires_grad=True)
    identity = torch.randn(1, 512, device="cuda", requires_grad=True)

    with torch.autocast(device_type="cuda", dtype=amp_dtype):
        output = model(target, identity)
        loss = output.float().square().mean()

    loss.backward()

    assert torch.isfinite(output).all()
    assert identity.grad is not None and torch.isfinite(identity.grad).all()
    assert target.grad is not None and torch.isfinite(target.grad).all()
    assert model.conv_first.conv.weight.grad is not None
    assert torch.isfinite(model.conv_first.conv.weight.grad).all()

    # AMP does not mutate FIR filter storage dtype.
    for module in model.modules():
        if isinstance(module, FIRBlur):
            assert module.kernel.dtype == torch.float32


@pytest.mark.parametrize("mode", ["concat", "add"])
def test_selective_target_injection_has_correct_channels_and_gradients(mode: str) -> None:
    torch.manual_seed(7)
    model = Generator(
        img_resolution=32, mapping_layers=1, target_inject_mode=mode,
        target_inject_layers=(0, 1, 2),
    )
    layers = (model.conv_first, *(conv for stage in model.stages for conv in (stage.conv0, stage.conv1)))
    enabled = (True, True, True, True, True, False, False)
    for conv, is_enabled in zip(layers, enabled, strict=True):
        assert conv.inject_target is is_enabled
        assert hasattr(conv, "inject_gain") is is_enabled
        assert conv.output_channels == conv.conv.out_ch * (2 if is_enabled and mode == "concat" else 1)
        assert conv.bias.shape[1] == conv.output_channels
    assert model.stages[-1].conv0.conv.in_ch == model.stages[-2].conv1.output_channels
    assert model.stages[-1].to_rgb.conv.in_ch == model.stages[-1].conv1.output_channels
    for conv in layers:
        if conv.inject_target:
            conv.inject_gain.data.fill_(0.5)

    target = torch.randn(1, 3, 32, 32, requires_grad=True)
    identity = torch.randn(1, 512, requires_grad=True)
    output = model(target, identity)
    assert output.shape == target.shape
    output.square().mean().backward()
    assert target.grad is not None and target.grad.abs().sum() > 0
    assert identity.grad is not None and identity.grad.abs().sum() > 0


def test_add_injection_and_disabled_layer_operations() -> None:
    from models.generator.stylegan2 import StyledConv

    torch.manual_seed(11)
    x = torch.randn(2, 16, 4, 4)
    w = torch.randn(2, 32)
    features = torch.randn(2, 8, 4, 4)
    layer = StyledConv(16, 8, 32, inject_mode="add")
    with torch.no_grad():
        layer.inject_gain.fill_(0.25)
        expected = torch.nn.functional.leaky_relu(
            layer.conv(x, w) + 0.25 * features + layer.bias, negative_slope=0.2,
        ) * (2**0.5)
        torch.testing.assert_close(layer(x, w, features), expected)
    disabled = StyledConv(16, 8, 32, inject_mode="concat", inject_target=False)
    assert not hasattr(disabled, "inject_gain")
    assert disabled(x, w).shape == (2, 8, 4, 4)
    with torch.no_grad():
        torch.testing.assert_close(disabled(x, w, features), disabled(x, w))


@pytest.mark.parametrize("mode", ["concat", "add"])
def test_empty_target_layers_completely_disables_target_condition(mode: str) -> None:
    torch.manual_seed(23)
    model = Generator(img_resolution=8, mapping_layers=1, target_inject_mode=mode, target_inject_layers=())
    identity = torch.randn(1, 512)
    with torch.no_grad():
        a = model(torch.randn(1, 3, 8, 8), identity)
        b = model(torch.randn(1, 3, 8, 8), identity)
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("layers", [(0, 0), (-1,), (3,), (True,), ("1",)])
def test_invalid_target_inject_layer_indices(layers: tuple) -> None:
    with pytest.raises(ValueError, match="target_inject_layers"):
        Generator(img_resolution=16, mapping_layers=1, target_inject_layers=layers)


def test_invalid_target_inject_mode() -> None:
    with pytest.raises(ValueError, match="target_inject_mode"):
        Generator(img_resolution=8, target_inject_mode="invalid")


@pytest.mark.parametrize("mode", ["concat", "add"])
@pytest.mark.parametrize("layers", [(2,), (0, 2), (1, 3), ()])
def test_non_contiguous_target_layer_selection(mode: str, layers: tuple[int, ...]) -> None:
    torch.manual_seed(43)
    model = Generator(img_resolution=32, mapping_layers=1, target_inject_mode=mode, target_inject_layers=layers)
    modules = [model.conv_first, *(conv for stage in model.stages for conv in (stage.conv0, stage.conv1))]
    enabled_indices = [0, 1, 1, 2, 2, 3, 3]
    assert [conv.inject_target for conv in modules] == [index in layers for index in enabled_indices]
    for conv in modules:
        if conv.inject_target:
            conv.inject_gain.data.fill_(0.1)
    target = torch.randn(1, 3, 32, 32)
    identity = torch.randn(1, 512)
    with torch.no_grad():
        output = model(target, identity)
    assert output.shape == target.shape
    assert torch.isfinite(output).all()



@pytest.mark.parametrize("mode", ["concat", "add"])
@pytest.mark.parametrize("layers", [(0,), (1,), (0, 2), ()])
def test_non_default_start_resolution_and_injection(mode: str, layers: tuple[int, ...]) -> None:
    # 32 -> 64 -> 128: layer 0 must mean 32x32, not the old 4x4.
    model = Generator(
        img_resolution=128, start_resolution=32, channels=(8, 32),
        id_dim=32, w_dim=32, mapping_layers=1,
        target_inject_mode=mode, target_inject_layers=layers,
    )
    assert model.synthesis_resolutions == (32, 64, 128)
    assert model.channels == {32: 32, 64: 16, 128: 8}
    assert model.constant.shape == (1, 32, 32, 32)
    assert len(model.stages) == 2
    styled_convs = [model.conv_first, *(c for stage in model.stages for c in (stage.conv0, stage.conv1))]
    assert [c.inject_target for c in styled_convs] == [
        0 in layers, 1 in layers, 1 in layers, 2 in layers, 2 in layers,
    ]
    if layers:
        assert len(model.encoder.downs) == (128 // model.synthesis_resolutions[min(layers)]).bit_length() - 1
    else:
        assert model.encoder is None
    for conv in styled_convs:
        if conv.inject_target:
            conv.inject_gain.data.fill_(0.25)
    target = torch.randn(1, 3, 128, 128, requires_grad=True)
    identity = torch.randn(1, 32, requires_grad=True)
    out = model(target, identity)
    assert out.shape == target.shape
    out.square().mean().backward()
    assert identity.grad is not None and identity.grad.abs().sum() > 0
    if layers:
        assert target.grad is not None and target.grad.abs().sum() > 0
    else:
        assert target.grad is None


@pytest.mark.parametrize("size", [4, 8, 16, 32])
def test_start_resolution_matches_output(size: int) -> None:
    model = Generator(img_resolution=size, start_resolution=size, channels=(8, 16),
                      w_dim=16, id_dim=16, mapping_layers=1, target_inject_layers=(0,))
    assert model.synthesis_resolutions == (size,)
    assert len(model.stages) == 0
    with torch.no_grad():
        output = model(torch.randn(1, 3, size, size), torch.randn(1, 16))
    assert output.shape == (1, 3, size, size)


@pytest.mark.parametrize("start", [0, 3, 12, 256, True])
def test_reject_invalid_start_resolution(start: int) -> None:
    with pytest.raises(ValueError, match="start_resolution"):
        Generator(img_resolution=128, start_resolution=start)


@pytest.mark.parametrize("channels", [[], [8], [16, 8], [0, 16], [-1, 16], [True, 16], [8, 16, 32]])
def test_reject_invalid_channels(channels: list) -> None:
    with pytest.raises(ValueError, match="channels"):
        Generator(img_resolution=8, channels=channels)


def test_start_relative_injection_index_validation() -> None:
    with pytest.raises(ValueError, match="target_inject_layers"):
        Generator(img_resolution=128, start_resolution=32, target_inject_layers=(3,))
