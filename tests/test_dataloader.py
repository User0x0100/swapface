"""无需 DALI/GPU 的训练数据管线回归检查：pytest -q tests/test_dataloader.py"""

import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from swapface.config import DEFAULT_DATA_CONFIG
from swapface.dataloader import TrainingDataLoader
from swapface.dataloader_common import build_image_pools
from swapface.dataloader_native import make_affine_thetas


def _write_image(path: Path, value: int, size: tuple[int, int] = (48, 40)) -> None:
    height, width = size
    y, x = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[..., 0] = (x + value) % 256
    image[..., 1] = (y + value * 3) % 256
    image[..., 2] = (x + y + value * 7) % 256
    Image.fromarray(image).save(path, quality=95)


def main() -> None:
    # 固定参数下必须精确复现旧 DALI 的 normalized canonical->augmented theta。
    _, theta_restore = make_affine_thetas(
        batch_size=1,
        img_resolution=16,
        rotation_range=(10.0, 10.0),
        scale_factor_range=(1.1, 1.1),
        tx_range=(0.125, 0.125),
        ty_range=(-0.0625, -0.0625),
        device=torch.device("cpu"),
    )
    expected = torch.tensor([[[1.0832886, 0.1910130, 0.23285627], [-0.1910130, 1.0832886, -0.11826712]]])
    torch.testing.assert_close(theta_restore, expected, atol=2e-7, rtol=0)

    with tempfile.TemporaryDirectory(prefix="swapface-dataloader-") as temporary:
        root = Path(temporary)
        src_a, src_b, dst = root / "src_a", root / "src_b", root / "dst"
        src_a.mkdir()
        src_b.mkdir()
        dst.mkdir()
        for index in range(4):
            _write_image(src_a / f"{index}.jpg", index)
        for index in range(9):
            _write_image(src_b / f"{index}.jpg", 20 + index)
        for index in range(6):
            _write_image(dst / f"{index}.jpg", 40 + index)

        # 与旧 DALI external_source 共用同一采样权重公式。
        _, _, info = build_image_pools([(src_a, 0.0), (src_b, 1.0)])
        weights = [item[2] for item in info]
        expected_ratio = (9**0.5 * 2.0) / (4**0.5)
        assert abs(weights[1] / weights[0] - expected_ratio) < 1e-12

        config = {**DEFAULT_DATA_CONFIG["loader"], **DEFAULT_DATA_CONFIG["augmentation"], **DEFAULT_DATA_CONFIG["sampling"]}
        config.update(
            py_num_workers=0,
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            flip_prob=0.5,
            same_prob=0.0,
            rotation_range=(-3.0, 3.0),
            scale_factor_range=(0.95, 1.05),
            tx_range=(-0.05, 0.05),
            ty_range=(-0.05, 0.05),
        )
        # CPU 也通过统一 facade 走 native 后端，并验证实际输出契约。
        loader = TrainingDataLoader(
            batch_size=2,
            device=torch.device("cpu"),
            img_resolution=32,
            src=[str(src_a), (str(src_b), 1.0)],
            dst=[str(dst)],
            **config,
        )
        src, target, canonical, theta, same_mask, identity_faces = loader.next()
        assert src.shape == target.shape == canonical.shape == (2, 3, 32, 32)
        assert theta.shape == (2, 2, 3)
        assert same_mask.shape == (2,)
        assert src.dtype == target.dtype == canonical.dtype == theta.dtype == torch.float32
        assert same_mask.dtype == torch.bool
        assert not same_mask.any()
        assert identity_faces.shape == (2, 3, 112, 112)
        assert -1.0 <= float(src.min()) <= float(src.max()) <= 1.0
        assert -1.0 <= float(target.min()) <= float(target.max()) <= 1.0
        assert -1.0 <= float(canonical.min()) <= float(canonical.max()) <= 1.0
        assert torch.isfinite(theta).all()

        # 无损、通道值不同的图像直接保护 RGB 顺序与归一化，随机图像的值域检查无法发现 BGR 回归。
        rgb_src, rgb_dst = root / "rgb_src", root / "rgb_dst"
        for folder, color in ((rgb_src, (255, 128, 0)), (rgb_dst, (0, 64, 255))):
            folder.mkdir()
            Image.new("RGB", (8, 8), color).save(folder / "color.png")
        config.update(brightness=0.0, contrast=0.0, saturation=0.0, flip_prob=0.0, rotation_range=(0.0, 0.0), scale_factor_range=(1.0, 1.0), tx_range=(0.0, 0.0), ty_range=(0.0, 0.0))
        rgb_loader = TrainingDataLoader(batch_size=1, device=torch.device("cpu"), img_resolution=8, src=[rgb_src], dst=[rgb_dst], **config)
        src, target, canonical, theta, same_mask, identity_faces = rgb_loader.next()
        for actual, color in ((src, (255, 128, 0)), (target, (0, 64, 255)), (canonical, (0, 64, 255))):
            expected = (torch.tensor(color, dtype=torch.float32) / 127.5 - 1.0).view(1, 3, 1, 1).expand(1, 3, 8, 8)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(theta, torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]), atol=0, rtol=0)
        assert not same_mask.item()

        # 关闭色彩、翻转和几何增强时，不应调用任何相关算子；dst 与 canonical 直接共享张量。
        with (
            patch("swapface.dataloader_native._color_twist", side_effect=AssertionError("不应执行色彩增强")),
            patch("swapface.dataloader_native.make_affine_thetas", side_effect=AssertionError("不应构造随机仿射")),
            patch("swapface.dataloader_native.F.affine_grid", side_effect=AssertionError("不应生成仿射网格")),
            patch("swapface.dataloader_native.torch.rand", side_effect=AssertionError("不应采样翻转")),
        ):
            _, fast_target, fast_canonical, fast_theta, _, _ = rgb_loader.next()
        assert fast_target.data_ptr() == fast_canonical.data_ptr()
        torch.testing.assert_close(fast_theta, torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]), atol=0, rtol=0)

        # 三组增强相互独立：仅开启颜色不执行几何；仅开启几何不执行色彩或翻转。
        color_config = {**config, "brightness": 0.2}
        color_loader = TrainingDataLoader(batch_size=1, device=torch.device("cpu"), img_resolution=8, src=[rgb_src], dst=[rgb_dst], **color_config)
        with patch("swapface.dataloader_native.make_affine_thetas", side_effect=AssertionError("颜色增强不应触发几何增强")):
            _, color_target, color_canonical, color_theta, _, _ = color_loader.next()
        assert color_target.data_ptr() == color_canonical.data_ptr()
        torch.testing.assert_close(color_theta, fast_theta, atol=0, rtol=0)

        # 其余均关闭时，只有几何增强发生，canonical 不受影响。
        geometry_config = {**config, "tx_range": (0.25, 0.25)}
        geometry_loader = TrainingDataLoader(batch_size=1, device=torch.device("cpu"), img_resolution=8, src=[rgb_src], dst=[rgb_dst], **geometry_config)
        with (
            patch("swapface.dataloader_native._color_twist", side_effect=AssertionError("几何增强不应执行颜色变换")),
            patch("swapface.dataloader_native.torch.rand", side_effect=AssertionError("几何增强不应执行翻转")),
        ):
            _, geo_target, geo_canonical, geo_theta, _, _ = geometry_loader.next()
        # 常量图片平移后仍应保持原色，不得产生零填充黑边。
        torch.testing.assert_close(geo_target, geo_canonical, atol=1e-6, rtol=0)
        assert float(geo_theta[0, 0, 2]) > 0.0

        # 有纹理的图像平移出界时，应镜像反射而非补黑或重复边缘像素。
        gradient_dst = root / "gradient_dst"
        gradient_dst.mkdir()
        y, x = np.mgrid[:16, :16]
        gradient = np.stack((x * 8, np.full_like(x, 64), np.full_like(x, 128)), axis=-1).astype(np.uint8)
        Image.fromarray(gradient).save(gradient_dst / "gradient.png")
        reflection_loader = TrainingDataLoader(
            batch_size=1, device=torch.device("cpu"), img_resolution=16,
            src=[rgb_src], dst=[gradient_dst], **geometry_config,
        )
        _, reflected, reflected_canonical, _, _, _ = reflection_loader.next()
        # 向右平移 4 像素，最左列应反射采到原图 x=3，而非黑色或 x=0。
        expected_red = 24 / 127.5 - 1.0
        torch.testing.assert_close(reflected[0, 0, 8, 0], torch.tensor(expected_red), atol=1e-6, rtol=0)
        torch.testing.assert_close(reflected_canonical[0, 0, 8, 0], torch.tensor(-1.0), atol=1e-6, rtol=0)

        # same_prob=1 时 src 必须直接来自同一张 dst 原图，而不是继续从 src pool 独立采样。
        config.update(same_prob=1.0)
        same_loader = TrainingDataLoader(batch_size=1, device=torch.device("cpu"), img_resolution=8, src=[rgb_src], dst=[rgb_dst], **config)
        same_src, same_target, same_canonical, _, same_mask, identity_faces = same_loader.next()
        assert same_mask.item()
        torch.testing.assert_close(same_src, same_canonical, atol=1e-6, rtol=0)
        torch.testing.assert_close(same_target, same_canonical, atol=1e-6, rtol=0)

        # canonical 必须绕过 geometric affine；对纯色图像，反射填充不应改变像素。
        config.update(same_prob=0.0)
        config.update(tx_range=(0.25, 0.25))
        shifted_loader = TrainingDataLoader(batch_size=1, device=torch.device("cpu"), img_resolution=8, src=[rgb_src], dst=[rgb_dst], **config)
        _, shifted_target, shifted_canonical, _, shifted_same, identity_faces = shifted_loader.next()
        expected_canonical = (torch.tensor((0, 64, 255), dtype=torch.float32) / 127.5 - 1.0).view(1, 3, 1, 1).expand(1, 3, 8, 8)
        torch.testing.assert_close(shifted_canonical, expected_canonical, atol=1e-6, rtol=0)
        torch.testing.assert_close(shifted_target, shifted_canonical, atol=1e-6, rtol=0)
        assert not shifted_same.item()

    # backend selector 必须真正区分同一个 CUDA device 上的 HIP 与 NVIDIA build。
    selected: list[str] = []

    class FakeNativeLoader:
        def __init__(self, **_kwargs) -> None:
            selected.append("native")

    class FakeDaliLoader:
        def __init__(self, **_kwargs) -> None:
            selected.append("dali")

    native_module = ModuleType("swapface.dataloader_native")
    native_module._NativeTrainingDataLoader = FakeNativeLoader
    dali_module = ModuleType("swapface.dataloader_dali")
    dali_module._DALITrainingDataLoader = FakeDaliLoader
    with patch.dict(sys.modules, {"swapface.dataloader_native": native_module, "swapface.dataloader_dali": dali_module}):
        with patch("swapface.dataloader.torch.version.hip", "6.4.0"):
            TrainingDataLoader(batch_size=1, device=torch.device("cuda"), img_resolution=32, src=[], dst=[])
        with patch("swapface.dataloader.torch.version.hip", None):
            TrainingDataLoader(batch_size=1, device=torch.device("cuda"), img_resolution=32, src=[], dst=[])
    assert selected == ["native", "dali"]

    # 在干净子进程中验证：ROCm/无 CUDA-only 依赖环境下可独立导入 swapface.train，
    # 且导入期不触发 nvidia.dali/torchcodec 加载，也不修改随机种子或后端精度配置。
    import_check = """
import builtins, sys
from unittest.mock import patch
import torch

blocked = ("nvidia.dali", "torchcodec", "onnxruntime", "xformers", "tensorrt", "cv2")
real_import = builtins.__import__
def guard(name, *args, **kwargs):
    if any(name == p or name.startswith(p + ".") for p in blocked):
        raise ModuleNotFoundError(name)
    return real_import(name, *args, **kwargs)

before = (
    torch.backends.cuda.matmul.allow_tf32,
    torch.backends.cudnn.allow_tf32,
    torch.backends.cudnn.benchmark,
    torch.backends.cudnn.deterministic,
)
with (
    patch("builtins.__import__", side_effect=guard),
    patch.object(torch, "compile", side_effect=AssertionError("训练库导入不应隐式编译")),
    patch.object(torch, "manual_seed", side_effect=AssertionError("训练库导入不应修改随机种子")),
    patch.object(torch, "set_float32_matmul_precision", side_effect=AssertionError("训练库导入不应修改矩阵乘精度")),
):
    from swapface import train

after = (
    torch.backends.cuda.matmul.allow_tf32,
    torch.backends.cudnn.allow_tf32,
    torch.backends.cudnn.benchmark,
    torch.backends.cudnn.deterministic,
)
assert after == before
assert "nvidia.dali.plugin.pytorch" not in sys.modules
assert "torchcodec" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", import_check], check=True)
    from swapface import train
    train_source = Path(train.__file__).read_text(encoding="utf-8")
    assert "DALIGenericIterator" not in train_source
    assert "data_backend" not in train_source
    assert "dataloader_native" not in train_source
    assert "dataloader_dali" not in train_source
    print("PASS: unified dataloader facade, affine semantics, sampling weights and lazy DALI import")


def test_dataloader() -> None:
    main()


if __name__ == "__main__":
    main()
