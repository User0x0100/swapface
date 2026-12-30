import argparse
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from misc.models.id_encoder import IDEncoder, IDEncoderProvider
from models.hq_refiner import HQRefiner

from .contracts import ONNX_CONTRACT
from .inference import (
    HQPipeline,
    configure_deterministic_inference_runtime,
    load_generator,
    load_hq_refiner,
    validate_hq_attachment,
)

DEFAULT_ID_ENCODER_PROVIDER_NAME = IDEncoderProvider.BLENDFACE.name


@dataclass(frozen=True, slots=True)
class OnnxExportOptions:
    optimize: bool = False
    opset_version: int | None = None
    report: bool = True


def _image_tensor_shape(batch_size: int, resolution: int, channels: int, *, nhwc: bool) -> tuple[int, int, int, int]:
    return (batch_size, resolution, resolution, channels) if nhwc else (batch_size, channels, resolution, resolution)


# ──────────────────────────────────────────────────────────────────────────────
# Wrappers
# ──────────────────────────────────────────────────────────────────────────────
class SwapFaceNHWCAdapter(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images_nhwc: Tensor, identity_embedding: Tensor) -> Tensor:
        images_nhwc = torch.clamp(images_nhwc, -1.0, 1.0)
        images_nchw = images_nhwc.permute(0, 3, 1, 2).contiguous()
        output = self.model(images_nchw, identity_embedding)
        return output.permute(0, 2, 3, 1)


class HQRefinerNHWCAdapter(nn.Module):
    def __init__(self, model: HQRefiner) -> None:
        super().__init__()
        self.model = model

    def forward(self, swapped_nhwc: Tensor, original_nhwc: Tensor) -> Tensor:
        # 两个 RGB 输入均遵循训练时的数值语义，不额外裁剪。
        swapped = swapped_nhwc.permute(0, 3, 1, 2).contiguous()
        original = original_nhwc.permute(0, 3, 1, 2).contiguous()
        return self.model(swapped, original).permute(0, 2, 3, 1)


class IDEncoderNHWCAdapter(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images_nhwc: Tensor) -> Tensor:
        images_nhwc = torch.clamp(images_nhwc, -1.0, 1.0)
        return self.model(images_nhwc.permute(0, 3, 1, 2).contiguous())


# ──────────────────────────────────────────────────────────────────────────────
# Core export helper
# ──────────────────────────────────────────────────────────────────────────────
def export_to_onnx(
    model: nn.Module,
    example_inputs: tuple[Any, ...],
    output_dir: str | os.PathLike = "onnx_export",
    file_prefix: str | None = None,
    *,
    metadata: dict[str, str],
    input_names: list[str],
    output_name: str,
    options: OnnxExportOptions | None = None,
    export_dir: str | os.PathLike | None = None,
) -> Path:
    options = options or OnnxExportOptions()
    output_dir_path = Path(output_dir)

    prefix = file_prefix or "model"
    export_dir_path = Path(export_dir) if export_dir is not None else output_dir_path / f"{prefix}-{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')}"

    with torch.inference_mode():
        exported_program = torch.export.export(model.eval(), example_inputs, strict=True)
        export_dir_path.mkdir(parents=True, exist_ok=True)
        output_path = export_dir_path / f"{prefix}.onnx"
        onnx_program = torch.onnx.export(
            model=exported_program,
            input_names=input_names,
            output_names=[output_name],
            opset_version=options.opset_version,
            dynamo=True,
            optimize=options.optimize,
            verify=False,
            report=options.report,
            profile=False,
            dump_exported_program=False,
            external_data=False,
            artifacts_dir=export_dir_path,
            verbose=False,
        )

    actual_opset = onnx_program.model.opset_imports.get("")
    export_metadata = {
        "swapface.export.torch": str(torch.__version__),
        "swapface.export.opset": str(actual_opset),
        "swapface.export.strict": "true",
        "swapface.export.dynamo": "true",
        "swapface.export.optimize": str(options.optimize).lower(),
        "swapface.export.verify": "false",
        "swapface.export.report": str(options.report).lower(),
        "swapface.export.profile": "false",
        "swapface.export.dump_exported_program": "false",
        "swapface.export.external_data": "false",
        "swapface.export.opset_version": "auto" if options.opset_version is None else str(options.opset_version),
    }
    onnx_program.model.metadata_props.update(metadata | export_metadata)
    onnx_program.save(output_path, external_data=False)

    print(f"模型成功导出到: {output_path}")
    print(f"导出目录: {export_dir_path}")
    print(f"ONNX: opset={actual_opset}, optimize={options.optimize}, verify=False, report={options.report}")
    return output_path


# ──────────────────────────────────────────────────────────────────────────────
# Export functions
# ──────────────────────────────────────────────────────────────────────────────
def hq_export_metadata(hq: HQRefiner, step: int) -> dict[str, str]:
    return {"swapface.hq.enabled": "true", "swapface.hq.step": str(step),
            "swapface.hq.input_resolution": str(hq.input_resolution),
            "swapface.hq.output_resolution": str(hq.img_resolution)}


def attach_hq_for_export(
    runtime: nn.Module,
    *,
    generator_resolution: int,
    face_alignment: str,
    file_prefix: str,
    hq_checkpoint: str | Path | None,
) -> tuple[nn.Module, int, dict[str, str], str]:
    if hq_checkpoint is None:
        return runtime, generator_resolution, {}, file_prefix
    hq, hq_step = load_hq_refiner(hq_checkpoint)
    validate_hq_attachment(hq, generator_resolution, face_alignment)
    return HQPipeline(runtime, hq).eval(), hq.img_resolution, hq_export_metadata(hq, hq_step), f"{file_prefix}-hq{hq_step}"


def export_swapface(
    checkpoint_path: str,
    batch_size: int = 1,
    nhwc: bool = True,
    device: str = "cuda",
    output_dir: str = "onnx_export",
    file_prefix: str = "swapface",
    export_options: OnnxExportOptions | None = None,
    export_dir: str | os.PathLike | None = None,
    hq_checkpoint: str | Path | None = None,
) -> tuple[Path, IDEncoderProvider]:
    # ONNX export of the StyleGAN2 FIR resampling path must happen on CPU:
    # torch.export.export(strict=True) captures the fused CUDA op before the
    # ONNX-only decomposition branch can run.
    target_device = torch.device("cpu")
    if torch.device(device).type != "cpu":
        print("Generator ONNX 导出固定在 CPU 执行；--device 仅对 IDEncoder 导出生效。")

    if batch_size <= 0:
        raise ValueError("batch_size 必须为正数")
    model, provider, training_step = load_generator(checkpoint_path)
    print(f"Loading EMA checkpoint: {checkpoint_path}, step={training_step}, provider={provider.name}")

    network_config = model.network_cfg
    image_resolution, image_channels, identity_dim = network_config["img_resolution"], network_config.get("img_channels", 3), network_config["id_dim"]

    runtime, image_resolution, hq_metadata, file_prefix = attach_hq_for_export(
        model,
        generator_resolution=model.img_resolution,
        face_alignment=model.face_alignment,
        file_prefix=file_prefix,
        hq_checkpoint=hq_checkpoint,
    )

    wrapped = (SwapFaceNHWCAdapter(runtime) if nhwc else runtime).to(target_device)
    x = torch.randn(_image_tensor_shape(batch_size, image_resolution, image_channels, nhwc=nhwc), device=target_device, dtype=torch.float32)

    identity_embedding = torch.randn((batch_size, identity_dim), device=target_device, dtype=torch.float32)
    output_path = export_to_onnx(
        wrapped,
        (x, identity_embedding),
        output_dir=output_dir,
        file_prefix=f"{file_prefix}-{training_step}",
        metadata=ONNX_CONTRACT | {"swapface.face_alignment": model.face_alignment, "swapface.kind": "generator", "swapface.provider": provider.name, "swapface.layout": "NHWC" if nhwc else "NCHW", "swapface.step": str(training_step)} | hq_metadata,
        input_names=["faces", "identity"],
        output_name="swapped_faces",
        options=export_options,
        export_dir=export_dir,
    )
    return output_path, provider


def export_hq_refiner(
    checkpoint_path: str | Path,
    batch_size: int = 1,
    nhwc: bool = True,
    device: str = "cpu",
    output_dir: str | Path = "onnx_export",
    file_prefix: str = "hq-refiner",
    export_options: OnnxExportOptions | None = None,
    export_dir: str | os.PathLike | None = None,
) -> Path:
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正数")
    target_device = torch.device(device)
    model, step = load_hq_refiner(checkpoint_path)
    resolution = model.network_cfg["input_resolution"]
    wrapped = (HQRefinerNHWCAdapter(model) if nhwc else model).to(target_device)
    shape = _image_tensor_shape(batch_size, resolution, 3, nhwc=nhwc)
    original_shape = _image_tensor_shape(batch_size, model.img_resolution, 3, nhwc=nhwc)
    return export_to_onnx(
        wrapped,
        (torch.randn(shape, device=target_device), torch.randn(original_shape, device=target_device)),
        output_dir=output_dir,
        file_prefix=f"{file_prefix}-{step}",
        metadata={key: value for key, value in ONNX_CONTRACT.items() if key != "swapface.identity_alignment"} | {
            "swapface.kind": "hq_refiner", "swapface.face_alignment": model.face_alignment,
            "swapface.layout": "NHWC" if nhwc else "NCHW", "swapface.step": str(step),
            "swapface.input_resolution": str(resolution),
            "swapface.output_resolution": str(model.img_resolution),
        },
        input_names=["swapped_faces", "original_faces"], output_name="refined_faces", options=export_options, export_dir=export_dir,
    )


def export_id_encoder(
    provider_name: str = DEFAULT_ID_ENCODER_PROVIDER_NAME,
    batch_size: int = 1,
    nhwc: bool = True,
    device: str = "cuda",
    output_dir: str = "onnx_export",
    file_prefix: str = "IDEncoder",
    export_options: OnnxExportOptions | None = None,
    export_dir: str | os.PathLike | None = None,
) -> Path:
    """导出接收 ArcFace 112 对齐图像的编码器；FFHQ 图像须先使用训练端映射。"""
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正数")
    target_device = torch.device(device)
    provider = IDEncoderProvider[provider_name]
    encoder = IDEncoder(provider)

    wrapped = (IDEncoderNHWCAdapter(encoder) if nhwc else encoder).to(target_device).eval()
    x = torch.randn(_image_tensor_shape(batch_size, 112, 3, nhwc=nhwc), device=target_device, dtype=torch.float32)

    return export_to_onnx(
        wrapped,
        (x,),
        output_dir=output_dir,
        file_prefix=f"{file_prefix}-id-encoder-{provider_name}",
        metadata=ONNX_CONTRACT | {"swapface.kind": "id_encoder", "swapface.face_alignment": "arcface112", "swapface.provider": provider.name, "swapface.layout": "NHWC" if nhwc else "NCHW"},
        input_names=["faces"],
        output_name="identity",
        options=export_options,
        export_dir=export_dir,
    )


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
ID_ENCODER_PROVIDER_CHOICES = [p.name for p in IDEncoderProvider]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="将 SwapFace / IDEncoder 模型导出为 ONNX 格式",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── 公共参数工厂 ──────────────────────────────────────────────────────────
    def add_common(p: argparse.ArgumentParser, *, device: str = "cuda", device_help: str = "IDEncoder 导出设备（Generator 导出固定使用 CPU）") -> None:
        p.add_argument("--batch-size", type=int, default=1, metavar="N", help="导出时的 batch size")
        p.add_argument("--nchw", action="store_true", help="使用 NCHW 布局（默认 NHWC）")
        p.add_argument("--device", default=device, help=device_help)
        p.add_argument("--output-dir", default="onnx_export", help="ONNX 文件输出目录")
        p.add_argument("--file-prefix", default="swapface", help="ONNX 文件名")
        p.add_argument("--optimize", action="store_true", help="启用 torch.onnx.export 图优化；SwapFace 默认关闭")
        p.add_argument("--opset-version", type=int, default=None, help="显式指定 ONNX opset；默认由 PyTorch exporter 选择")

    # ── swapface 子命令 ───────────────────────────────────────────────────────
    p_fs = sub.add_parser("swapface", help="导出 Generator（换脸模型）")
    p_fs.add_argument("--checkpoint", required=True, metavar="PATH", help="当前 train.py 保存的检查点路径（.pth）")
    p_fs.add_argument("--hq", "--hq-checkpoint", dest="hq_checkpoint", metavar="PATH", help="可选 HQRefiner checkpoint，合并导出为一个 ONNX")
    add_common(p_fs)

    p_hq = sub.add_parser("hq-refiner", help="导出独立 HQRefiner")
    p_hq.add_argument("--checkpoint", required=True, metavar="PATH")
    add_common(p_hq, device="cpu", device_help="独立 HQRefiner 导出设备（默认 cpu，可指定 cuda 或 cuda:0）")
    p_hq.set_defaults(file_prefix="hq-refiner")

    # ── split 子命令：InSwapper / DFM / StyleGAN2 均使用身份参数预计算 ──
    p_split = sub.add_parser("split", help="分离导出服务端身份映射和客户端 Generator")
    p_split.add_argument("--checkpoint", required=True, metavar="PATH", help="当前 train.py 保存的检查点路径（.pth）")
    p_split.add_argument("--hq", "--hq-checkpoint", dest="hq_checkpoint", metavar="PATH", help="可选 HQRefiner checkpoint，合并到 client ONNX")
    add_common(p_split)
    p_split.set_defaults(opset_version=18)

    # ── id-encoder 子命令 ──────────────────────────────────────────────────────
    p_id = sub.add_parser("id-encoder", help="导出 IDEncoder（人脸识别编码器）")
    p_id.add_argument(
        "--provider",
        default=DEFAULT_ID_ENCODER_PROVIDER_NAME,
        choices=ID_ENCODER_PROVIDER_CHOICES,
        help="IDEncoder 权重/骨干网络选择；输入必须为 ArcFace 112 对齐的 RGB 图像，值域 [-1,1]",
    )
    add_common(p_id)

    # ── all 子命令（两者一起导出）────────────────────────────────────────────
    p_all = sub.add_parser("all", help="同时导出 SwapFace 与 IDEncoder")
    p_all.add_argument("--checkpoint", required=True, metavar="PATH", help="Generator 检查点；自动导出其配套身份编码器")
    p_all.add_argument("--hq", "--hq-checkpoint", dest="hq_checkpoint", metavar="PATH", help="可选 HQRefiner checkpoint，合并到换脸 ONNX")
    add_common(p_all)

    return parser


def main() -> None:
    configure_deterministic_inference_runtime()
    parser = build_parser()
    args = parser.parse_args()

    nhwc = not args.nchw
    export_options = OnnxExportOptions(optimize=args.optimize, opset_version=args.opset_version)
    kwargs = {
        "batch_size": args.batch_size,
        "nhwc": nhwc,
        "device": args.device,
        "output_dir": args.output_dir,
        "file_prefix": args.file_prefix,
        "export_options": export_options,
    }

    if args.command in ("swapface", "all"):
        output_path, provider = export_swapface(checkpoint_path=args.checkpoint, hq_checkpoint=args.hq_checkpoint, **kwargs)

    if args.command == "hq-refiner":
        export_hq_refiner(checkpoint_path=args.checkpoint, **kwargs)

    if args.command == "split":
        from .split_export import export_split
        export_split(checkpoint_path=args.checkpoint, hq_checkpoint=args.hq_checkpoint, **kwargs)

    if args.command == "id-encoder":
        export_id_encoder(provider_name=args.provider, **kwargs)
    elif args.command == "all":
        export_id_encoder(provider_name=provider.name, export_dir=output_path.parent, **kwargs)


if __name__ == "__main__":
    main()
