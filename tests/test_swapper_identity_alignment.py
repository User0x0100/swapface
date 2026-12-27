"""推理源身份裁剪必须匹配训练端的 FFHQ / ArcFace-112 几何约定。"""

from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from misc.face_alignment import (
    align_faces,
    make_alignment_grid_theta,
    make_arcface128_to_arcface112_grid,
    make_ffhq_to_arcface_112_grid,
    restore_faces_to_original,
    transform_sampling_grid,
)
from misc.models.id_encoder import IDEncoderProvider, get_alignment_template
from swapface import swapper
from swapface.inference import get_arcface_alignment_template, get_ffhq_alignment_template


class RecordingEncoder(nn.Module):
    def forward(self, faces):
        self.last_input = faces.clone()
        return faces.new_ones((faces.shape[0], 512))


class FakeDetector(nn.Module):
    def detect(self, images):
        return None, [images.shape[0]]


@pytest.mark.parametrize("alignment", ["ffhq", "arcface"])
@pytest.mark.parametrize("resolution", [128, 256, 512])
def test_source_identity_crop_matches_training_geometry(tmp_path, monkeypatch, alignment, resolution):
    device = torch.device("cpu")
    raw_h, raw_w = 480, 560
    y = torch.arange(raw_h)[:, None].expand(raw_h, raw_w)
    x = torch.arange(raw_w)[None, :].expand(raw_h, raw_w)
    image = torch.stack((x % 256, y % 256, (x + y) % 256)).to(torch.uint8)

    template = (
        get_ffhq_alignment_template(resolution, device)
        if alignment == "ffhq"
        else get_arcface_alignment_template(resolution, device)
    )
    landmarks = template[None] * (480.0 / resolution * 0.8) + torch.tensor([60.0, 30.0])

    class FakeGenerator(nn.Module):
        def __init__(self):
            super().__init__()
            self.network_cfg = {"img_resolution": resolution}
            self.face_alignment = alignment

    monkeypatch.setattr(swapper, "load_generator", lambda _: (FakeGenerator(), IDEncoderProvider.BLENDFACE, 1))
    monkeypatch.setattr(swapper, "RetinaFace", lambda **_: FakeDetector())
    monkeypatch.setattr(swapper, "IDEncoder", lambda _: RecordingEncoder())
    monkeypatch.setattr(swapper, "FaceMasker", lambda **_: nn.Identity())
    monkeypatch.setattr(swapper, "decode_image", lambda *args, **kwargs: image)
    monkeypatch.setattr(swapper, "extract_landmarks", lambda _: landmarks)
    path = tmp_path / "model.pth"
    path.touch()
    engine = swapper.SwapFace(str(path), device="cpu")

    # 训练端的身份裁剪定义独立于被测实例，避免使用同一个错误网格得出假阳性。
    expected_grid = (
        make_ffhq_to_arcface_112_grid(resolution, 1, device)
        if alignment == "ffhq"
        else make_arcface128_to_arcface112_grid(resolution, 1, device)
    )
    torch.testing.assert_close(engine.identity_encoder_grid, expected_grid, atol=0, rtol=0)
    theta = make_alignment_grid_theta(landmarks, template, (raw_h, raw_w), resolution)
    identity_grid = transform_sampling_grid(expected_grid, theta)
    if alignment == "arcface":
        # 用独立的 ArcFace-112 五点对齐公式核对复合网格。
        direct_theta = make_alignment_grid_theta(
            landmarks, torch.as_tensor(get_alignment_template(112)), (raw_h, raw_w), 112
        )
        direct_grid = F.affine_grid(direct_theta, (1, 3, 112, 112), align_corners=False)
        torch.testing.assert_close(identity_grid, direct_grid, atol=2e-6, rtol=0)

    expected_faces = F.grid_sample(
        image.float().unsqueeze(0) / 127.5 - 1,
        identity_grid, mode="bilinear", padding_mode="border", align_corners=False,
    )
    with monkeypatch.context() as context:
        original_grid_sample = swapper.NF.grid_sample
        calls = []

        def record_grid_sample(*args, **kwargs):
            calls.append(1)
            return original_grid_sample(*args, **kwargs)

        context.setattr(swapper.NF, "grid_sample", record_grid_sample)
        engine.extract_identity_embedding(tmp_path / "unused.png")
    assert len(calls) == 1
    torch.testing.assert_close(engine.id_encoder.last_input, expected_faces, atol=0, rtol=0)


def test_restore_constant_face_preserves_edges():
    original = torch.full((1, 3, 32, 32), 0.5)
    faces = torch.full((1, 3, 8, 8), 0.5)
    theta = torch.tensor([[[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]]])
    restored = restore_faces_to_original(original, faces, theta, [1])
    torch.testing.assert_close(restored, original)


@pytest.mark.parametrize("inplace", [False, True])
def test_restore_uint8_preserves_uncovered_pixels(inplace):
    image = torch.full((1, 3, 32, 32), 10, dtype=torch.uint8)
    faces = torch.ones(1, 3, 8, 8)
    theta = torch.tensor([[[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]]])
    expected = image.clone()
    expected[:, :, 8:24, 8:24] = 255
    result = restore_faces_to_original(image, faces, theta, [1], inplace=inplace)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert (result is image) == inplace


def test_one_face_per_image_uses_one_sampling_call():
    template = torch.as_tensor(get_alignment_template(112))
    points = torch.stack([template, template + 4, template * 0.8])
    images = torch.rand(3, 3, 128, 128)
    expected = align_faces(list(images), points, [1, 1, 1], template, 112)
    with patch.object(F, "grid_sample", wraps=F.grid_sample) as sample:
        actual = align_faces(images, points, [1, 1, 1], template, 112)
    sample.assert_called_once()
    torch.testing.assert_close(actual, expected)


def test_profile_records_on_selected_device_stream():
    engine = object.__new__(swapper.SwapFace)
    engine.device = torch.device("cuda:1")
    engine.img_resolution = 32
    engine.alignment_template = torch.as_tensor(get_alignment_template(112))
    engine.face_detector = Mock()
    engine.face_detector.detect.return_value = (torch.empty(0, 15), [0])
    frames = torch.zeros(1, 3, 32, 32, dtype=torch.uint8)
    stream = object()
    event = Mock()
    event.elapsed_time.return_value = 1.0
    profile = {}
    with patch.object(torch.cuda, "current_stream", return_value=stream) as current, patch.object(torch.cuda, "Event", return_value=event):
        engine._process_batch(frames, torch.empty(1, 512), True, profile)
    current.assert_called_once_with(engine.device)
    assert len(profile) == 6
    assert event.record.call_count == 7
    assert all(call.args == (stream,) for call in event.record.call_args_list)


@pytest.mark.parametrize("lengths", [[1, 1], [0, 2]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_align_faces_autocast_matches_fp32(lengths, dtype):
    template = torch.as_tensor(get_alignment_template(112))
    points = torch.stack([template + 3.5, template * 0.85 + 9.25]).to(dtype)
    images = torch.rand(2, 3, 128, 128).to(dtype)
    expected = align_faces(images.float(), points.float(), lengths, template, 112)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = align_faces(images, points, lengths, template, 112)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_align_faces_empty_matches_nonempty_precision():
    template = torch.as_tensor(get_alignment_template(112))
    images = torch.zeros(1, 3, 128, 128, dtype=torch.float16)
    faces, theta = align_faces(images, template.half().new_empty(0, 5, 2), [0], template, 112)
    assert faces.dtype == theta.dtype == torch.float32
    assert faces.shape == (0, 3, 112, 112)
    assert theta.shape == (0, 2, 3)


def test_multiface_half_conversion_shares_one_frame():
    template = torch.as_tensor(get_alignment_template(112))
    points = template.unsqueeze(0).expand(6, -1, -1)
    images = torch.rand(1, 3, 128, 128, dtype=torch.float16)
    with patch.object(F, "grid_sample", wraps=F.grid_sample) as sample:
        faces, _ = align_faces(images, points, [6], template, 112)
    sample.assert_called_once()
    source = sample.call_args.args[0]
    assert source.dtype == torch.float32
    assert source.stride(0) == 0
    assert source.untyped_storage().nbytes() == images.numel() * source.element_size()
    torch.testing.assert_close(faces, faces[:1].expand_as(faces))


def test_align_and_restore_double_images_with_float_landmarks():
    template = torch.as_tensor(get_alignment_template(112), dtype=torch.float32)
    images = torch.ones(1, 3, 112, 112, dtype=torch.float64)
    faces, theta = align_faces(images, template[None], [1], template, 112)
    assert faces.dtype == theta.dtype == images.dtype
    restored = restore_faces_to_original(images, -faces, theta, [1])
    torch.testing.assert_close(restored, -images, rtol=0, atol=1e-4)
    empty = align_faces(images, template[None][:0], [0], template, 112)
    assert empty[0].dtype == empty[1].dtype == images.dtype


@pytest.mark.parametrize("face_dtype,theta_dtype", [
    (torch.float64, torch.float32),
    (torch.float16, torch.float64),
    (torch.bfloat16, torch.float32),
])
def test_restore_mixed_precision_preserves_target_dtype(face_dtype, theta_dtype):
    original = torch.zeros(1, 3, 16, 16)
    faces = torch.ones_like(original, dtype=face_dtype)
    theta = torch.eye(2, 3, dtype=theta_dtype)[None]
    restored = restore_faces_to_original(original, faces, theta, [1])
    torch.testing.assert_close(restored, torch.ones_like(original))


@pytest.mark.parametrize("lengths", [[1, 1], [2, 0]])
def test_uint8_alignment_round_trip_preserves_rgb(lengths):
    template = torch.as_tensor(get_alignment_template(112), dtype=torch.float32)
    points = template.expand(2, -1, -1)
    images = torch.tensor([0, 100, 255], dtype=torch.uint8).view(1, 3, 1, 1).expand(2, 3, 112, 112).clone()
    original = images.clone()
    faces, theta = align_faces(images, points, lengths, template, 112)
    torch.testing.assert_close(faces, original.float() / 127.5 - 1, atol=1e-4, rtol=0)
    restored = restore_faces_to_original(images, faces, theta, lengths)
    torch.testing.assert_close(restored, original)
    torch.testing.assert_close(images, original)


def test_uint8_alignment_matches_float_pipeline_with_black_padding():
    template = torch.as_tensor(get_alignment_template(112), dtype=torch.float32)
    points = (template + 17.5).unsqueeze(0)
    images = torch.randint(0, 256, (1, 3, 112, 112), dtype=torch.uint8)
    raw, _ = align_faces(images.float(), points, [1], template, 112)
    faces, _ = align_faces(images, points, [1], template, 112)
    torch.testing.assert_close(faces, raw / 127.5 - 1)
    assert (faces[..., -1, :] == -1).all()


@pytest.mark.parametrize("count", [0, 1])
def test_preview_restores_directly_into_right_half(count):
    frames = torch.full((1, 3, 17, 23), 100, dtype=torch.uint8)
    original = frames.clone()
    faces = torch.ones(count, 3, 17, 23)
    theta = torch.eye(2, 3).expand(count, -1, -1)
    with patch.object(swapper, "restore_faces_to_original", wraps=restore_faces_to_original) as restore:
        preview = swapper.SwapFace._make_preview(frames, faces, theta, [count])
    left, right = preview.chunk(2, dim=3)
    assert restore.call_args.kwargs["inplace"]
    assert restore.call_args.args[0].data_ptr() == right.data_ptr()
    torch.testing.assert_close(frames, original)
    torch.testing.assert_close(left, original)
    torch.testing.assert_close(right, torch.full_like(original, 255) if count else original)
