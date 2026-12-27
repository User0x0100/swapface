"""统一模型参数量与推理计算量分析工具（使用 PyTorch 内置 FlopCounterMode，无需 fvcore）。"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.flop_counter import FlopCounterMode
from torchinfo import summary

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.discriminator import build_discriminator
from models.discriminator.upfirdn2d import initialize_upfirdn2d
from models.networks import Generator
from swapface.config import resolve_discriminator_config, resolve_generator_config


def _upfirdn2d_flop(_x_shape: Any, f_shape: Any, *_rest: Any, out_shape: Any = None) -> int:
    n, c, oh, ow = out_shape
    fh, fw = f_shape
    return int(2 * n * c * oh * ow * fh * fw)


def _custom_flop_mapping(device: torch.device) -> dict[Any, Any]:
    if device.type != "cuda":
        return {}
    initialize_upfirdn2d()
    return {torch.ops.upfirdn2d.upfirdn2d: _upfirdn2d_flop}


def main(default_target: Literal["generator", "discriminator"] = "generator") -> None:
    parser = argparse.ArgumentParser(description="统计单阶段 Generator / Discriminator 的参数量与推理计算量")
    parser.add_argument("--target", choices=("generator", "discriminator"), default=default_target)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "experiments/train.toml")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    with args.config.open("rb") as file:
        raw_cfg = tomllib.load(file)

    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)

    if args.target == "generator":
        network_cfg = resolve_generator_config({"generator": raw_cfg["generator"]})
        model = Generator(**network_cfg).to(device).eval()
        inputs: tuple[torch.Tensor, ...] = (
            torch.randn(args.batch_size, 3, network_cfg["img_resolution"], network_cfg["img_resolution"], device=device),
            torch.randn(args.batch_size, network_cfg["id_dim"], device=device),
        )
    else:
        network_cfg = resolve_discriminator_config({"discriminator": raw_cfg["discriminator"]})
        model = build_discriminator(network_cfg).to(device).eval()
        channels = int(network_cfg.get("img_channels", 3))
        inputs = (torch.randn(args.batch_size, channels, network_cfg["img_resolution"], network_cfg["img_resolution"], device=device),)

    summary(
        model,
        input_data=inputs,
        depth=3,
        col_names=("input_size", "output_size", "num_params", "kernel_size", "mult_adds"),
        row_settings=("var_names",),
    )
    model.requires_grad_(False)
    with torch.no_grad(), FlopCounterMode(display=False, custom_mapping=_custom_flop_mapping(device)) as flop_counter:
        output = model(*inputs)

    total_flops = flop_counter.get_total_flops()
    macs = total_flops / 2.0
    print(f"output: {tuple(output.shape)}")
    print("NetWork_Info:")
    for key, value in network_cfg.items():
        print(f"  {key:30}: {value}")
    print(f"\n模型总MACs（PyTorch FlopCounterMode）: {macs / 1e9:.4f} GMACs")
    print(f"约合FLOPs（按 1 MAC = 2 FLOPs）: {total_flops / 1e9:.4f} GFLOPs")


if __name__ == "__main__":
    main()
