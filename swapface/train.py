"""SwapFace 单阶段生成器训练主入口与 Trainer。"""

from __future__ import annotations

import argparse
import copy
import logging
import pprint
import signal
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import torch
import torch.nn.functional as NF
from timm.utils import ModelEmaV3
from torch import Tensor, optim
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from losses import (
    BlurredL1Loss,
    DiscriminatorAdversarialLoss,
    GazeLoss,
    GeneratorAdversarialLoss,
    IdentityLoss,
    SMIRKMotionLoss,
    VGGPerceptualLoss,
    WeakFeatureMatchingLoss,
    make_l1_loss,
    r1_reg_loss,
)
from misc.face_alignment import (
    arcface_to_identity_112,
    ffhq_to_arcface_112,
    make_adaptive_area_grid,
    make_arcface128_to_arcface112_grid,
    make_ffhq_to_arcface_112_grid,
    sample_affine_area,
    transform_sampling_grid,
)
from misc.models.face_mask import FaceMasker
from misc.models.id_encoder import IDEncoder, IDEncoderProvider
from misc.models.l2cs import L2CSNet
from models.discriminator import FIRMinibatchStdDiscriminator, UNetDiscriminatorSN, build_discriminator
from models.discriminator.upfirdn2d import initialize_upfirdn2d
from models.hq_refiner import HQRefiner
from models.networks import Generator

from .checkpoint import (
    TRAINING_SEMANTICS_VERSION,
)
from .checkpoint import (
    branch_checkpoint_step as _branch_checkpoint_step,
)
from .checkpoint import (
    branch_discriminator_state as _branch_discriminator_state,
)
from .checkpoint import (
    branch_generator_state as _branch_generator_state,
)
from .checkpoint import (
    canonical_generator_config as _canonical_generator_config,
)
from .checkpoint import (
    load_branch_checkpoint as _load_branch_checkpoint,
)
from .checkpoint import (
    load_run_config as _load_run_config,
)
from .checkpoint import (
    prepare_recovery_checkpoint as _prepare_recovery_checkpoint,
)
from .checkpoint import (
    publish_recovery_checkpoint as _publish_recovery_checkpoint,
)
from .checkpoint import (
    require_training_config as _require_training_config,
)
from .checkpoint import (
    state_dict_shapes_match as _state_dict_shapes_match,
)
from .checkpoint import (
    validate_checkpoint_identity_providers as _validate_checkpoint_identity_providers,
)
from .checkpoint import (
    validate_recovery_payload as _validate_recovery_payload,
)
from .config import load_train_config
from .contracts import CHECKPOINT_VERSION, ImageDecoderBackend
from .dataloader import TrainingBatch, TrainingDataLoader
from .dataloader_common import is_identity_geometry
from .experiment import (
    RunLock,
    RunPaths,
    checkpoint_step_from_name,
    config_sha256,
    create_run,
    latest_checkpoint_name,
    load_metadata,
    resolve_branch_target,
    resolve_resume_paths,
    resolve_resume_target,
    update_metadata,
    update_run_train_options,
    write_latest,
)
from .gpu_logger import MAX_PENDING_LOG_COPIES, AsyncGPULogger
from .inference import load_generator
from .occlusion import OcclusionAugmentor, gate_identity_gradient
from .preview import (
    SAMPLE_GRADIENT_HEATMAP_SCALE,
    render_sample_row_rgb,
)
from .preview import (
    format_sample_gradient_rows as _format_sample_gradient_rows,
)
from .r1_matmul import make_r1_matmul_discriminator
from .training_io import TrainingIO, cpu_checkpoint_snapshot, persist_recovery_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CONFIG_PATH = PROJECT_ROOT / "experiments" / "train.toml"
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "experiments" / "runs"
MAX_AMP_OVERFLOW_RETRIES = 16
DEFAULT_EMA_DECAY = 0.999
MIN_FACE_REGION_COVERAGE = 0.01
MAX_EMPTY_REGION_BATCHES = 16
_LOG = logging.getLogger(__name__)


class StepBatch(NamedTuple):
    """完整单步训练输入（含遮挡门控与可选 mask 监督）。"""

    src: Tensor
    dst: Tensor
    canonical: Tensor
    theta_restore: Tensor
    same_mask: Tensor
    identity_faces: Tensor
    gate: Tensor | None
    weights: Tensor | None
    mask_teacher: Tensor | None
    region_mask: Tensor | None = None

    @property
    def training_batch(self) -> TrainingBatch:
        return TrainingBatch(self.src, self.dst, self.canonical, self.theta_restore, self.same_mask, self.identity_faces)


class FaceRegionBatchError(RuntimeError):
    """A usable training batch could not be assembled before a model update."""


class RegionCandidate(NamedTuple):
    batch: StepBatch
    valid: Tensor  # CPU; CUDA producer copies to pinned storage asynchronously.
    ready: torch.cuda.Event | None
    external_inputs: tuple[Tensor, ...] = ()  # Hold DLPack owners until producer completion.


def _slice_step_batch(batch: StepBatch, start: int, end: int | None = None) -> StepBatch:
    return StepBatch(*(item[start:end] if item is not None else None for item in batch))


def _join_step_batches(parts: list[StepBatch]) -> StepBatch:
    if len(parts) == 1:
        return parts[0]
    return StepBatch(*(torch.cat(values, dim=0) if values[0] is not None else None
                       for values in zip(*parts, strict=True)))


@dataclass(slots=True)
class LossContext:
    """生成器训练损失与梯度热力图共享的单步上下文。"""

    target: Tensor
    canonical: Tensor
    theta_restore: Tensor | None
    same_mask: Tensor
    source_identity: Tensor
    restore_grid: Tensor | None
    id_gate: Tensor | None
    smirk_reference: dict[str, Tensor] | None
    smirk_sample_weights: Tensor | None
    mask_logits: Tensor | None = None
    mask_teacher: Tensor | None = None
    hq_input: Tensor | None = None
    region_mask: Tensor | None = None


def _configure_training_runtime() -> None:
    from torch._inductor import config as inductor_config

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    inductor_config.use_fast_math = False
    inductor_config.cuda.use_fast_math = False
    inductor_config.cutlass.use_fast_math = False
    inductor_config.rocm.use_fast_math = False
    torch.backends.cudnn.benchmark = torch.version.hip is None
    torch.backends.cudnn.deterministic = False
    torch.manual_seed(42)


def _supports_compiled_bf16(device_id: int) -> bool:
    """ROCm 由 PyTorch 报告 BF16 能力；NVIDIA 继续要求 Ampere(SM80)+。"""
    if torch.version.hip is not None:
        return True
    return torch.cuda.get_device_capability(device_id)[0] >= 8


def _compile_training_callable(fn: Any, mode: str) -> Any:
    return torch.compile(fn, fullgraph=True, dynamic=False, mode=mode)


def _scaled_backward_step(loss: Tensor, optimizer: optim.Optimizer, scaler: GradScaler) -> bool:
    """执行 backward/optimizer step；FP16 overflow 由 GradScaler 处理。"""
    scaler.scale(loss).backward()
    if not scaler.is_enabled():
        optimizer.step()
        return True

    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= scale_before


def _reduce_reconstruction_loss(rec_per_sample: Tensor, same_mask: Tensor, scope: Literal["same", "all"]) -> Tensor:
    """按配置范围聚合逐样本 reconstruction loss。"""
    if scope == "all":
        return rec_per_sample.mean()
    if scope == "same":
        same_weight = same_mask.to(dtype=rec_per_sample.dtype)
        return (rec_per_sample * same_weight).sum() / same_weight.sum().clamp_min(1.0)
    raise ValueError(f"reconstruction_scope 无效：{scope!r}")


def _compose_loss_region(image: Tensor, reference: Tensor, mask: Tensor | None) -> Tensor:
    """Only the selected output pixels are variables of the downstream loss."""
    if mask is None:
        return image
    reference = reference.detach().float()
    mask = mask.detach().float()
    # Mask before all resampling and frozen networks. Keep exact context even
    # when an untrained, unconstrained background contains nonfinite values.
    return torch.lerp(reference, torch.where(mask > 0, image.float(), reference), mask)


def _discriminator_input(image: Tensor, mask: Tensor | None) -> Tensor:
    """Give both classes the same neutral background (RGB 0 in [-1, 1])."""
    if mask is None:
        return image
    mask = mask.detach().float()
    # Ignore even nonfinite values in unsupervised pixels.
    return torch.where(mask > 0, image.float(), 0.0) * mask


def _region_spatial_mean(loss: Tensor, mask: Tensor | None) -> Tensor:
    """Reduce an already spatially weighted RGB loss, normalized by mask area."""
    result = loss.flatten(1).mean(dim=1)
    if mask is not None:
        area = mask.detach().float().flatten(1).sum(dim=1)
        result = result / (torch.where(area > 0, area, 1.0) / mask[0].numel())
    return result


class Trainer:
    """Single-generator, single-discriminator training loop for both architectures."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        run_dir: str | Path,
        checkpoint_path: str | Path | None = None,
        run_id: str | None = None,
        resolved_config_sha256: str | None = None,
        strict_precision_resume: bool = False,
        checkpoint_mode: Literal["resume", "branch"] = "resume",
        preloaded_checkpoint: dict[str, Any] | None = None,
        reset_discriminator: bool = False,
        start_step: int | None = None,
        allowed_resume_config_hashes: tuple[str, ...] = (),
        run_lock: RunLock | None = None,
    ) -> None:
        train_cfg = config["train"]
        generator_cfg = dict(config["generator"])
        discriminator_cfg = dict(config["discriminator"])
        loss_cfg = config["loss"]
        data_cfg = config["data"]
        hq_cfg = config.get("hq")
        self.hq_training = hq_cfg is not None
        hq_model_cfg = {k: v for k, v in hq_cfg.items() if k != "inswapper_checkpoint"} if self.hq_training else None
        self.img_resolution = hq_cfg["img_resolution"] if self.hq_training else generator_cfg["img_resolution"]
        self.loss_resolution = hq_cfg["input_resolution"] if self.hq_training else self.img_resolution
        self.face_alignment = data_cfg["alignment"]
        self.frozen_inswapper = None
        self.batch_size = train_cfg["batch_size"]
        self.log_interval = train_cfg["log_interval"]
        self.sample_save_every = train_cfg["sample_save_every"]
        self.checkpoint_save_every = train_cfg["checkpoint_save_every"]
        self._completed_step = 0
        self._step_in_progress = False
        self._stop_requested = False
        self.device = torch.device(train_cfg["device"])
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Trainer requires a CUDA/HIP GPU")
        _LOG.info("训练配置:\n%s", pprint.pformat(dict(config), sort_dicts=False))

        compile_module = train_cfg["compile_module"]
        compile_mode = train_cfg["compile_mode"]
        req = train_cfg["precision"]
        device_id = self.device.index if self.device.index is not None else torch.cuda.current_device()
        if req == "bf16" and not (torch.cuda.is_bf16_supported() and (not compile_module or _supports_compiled_bf16(device_id))):
            _LOG.warning("当前设备不支持当前编译模式的 BF16，回退 FP32")
            req = "fp32"
        self.precision = req
        self.amp_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[req]
        self.amp_enabled = self.amp_dtype is not None
        self.training_config = {"semantics_version": TRAINING_SEMANTICS_VERSION, "precision": req}

        checkpoint, state, saved_precision = self._resolve_initial_checkpoint(
            config=config,
            generator_cfg=generator_cfg,
            discriminator_cfg=discriminator_cfg,
            hq_model_cfg=hq_model_cfg,
            checkpoint_path=checkpoint_path,
            checkpoint_mode=checkpoint_mode,
            preloaded_checkpoint=preloaded_checkpoint,
            run_id=run_id,
            resolved_config_sha256=resolved_config_sha256,
            allowed_resume_config_hashes=allowed_resume_config_hashes,
            strict_precision_resume=strict_precision_resume,
            start_step=start_step,
        )
        self._init_models_and_optimizers(
            config=config,
            generator_cfg=generator_cfg,
            discriminator_cfg=discriminator_cfg,
            hq_cfg=hq_cfg,
            hq_model_cfg=hq_model_cfg,
            checkpoint=checkpoint,
            state=state,
            saved_precision=saved_precision,
            reset_discriminator=reset_discriminator,
        )
        self._init_losses_and_data(config=config, generator_cfg=generator_cfg, loss_cfg=loss_cfg, data_cfg=data_cfg)
        self._init_compiled_callables(compile_module=compile_module, compile_mode=compile_mode)

        self.run_paths = RunPaths.from_root(run_dir)
        self.run_id = run_id
        self.resolved_config_sha256 = resolved_config_sha256
        self.io = TrainingIO(
            self.run_paths,
            purge_step=self.completed_step + 1 if state is not None else None,
            saved_step=self.completed_step if state is not None else 0,
            run_lock=run_lock,
        )
        self._checkpoint_due = False
        self._gpu_logger = AsyncGPULogger(MAX_PENDING_LOG_COPIES)

    def _resolve_initial_checkpoint(
        self,
        *,
        config: Mapping[str, Any],
        generator_cfg: dict[str, Any],
        discriminator_cfg: dict[str, Any],
        hq_model_cfg: dict[str, Any] | None,
        checkpoint_path: str | Path | None,
        checkpoint_mode: Literal["resume", "branch"],
        preloaded_checkpoint: dict[str, Any] | None,
        run_id: str | None,
        resolved_config_sha256: str | None,
        allowed_resume_config_hashes: tuple[str, ...],
        strict_precision_resume: bool,
        start_step: int | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        if checkpoint_mode not in ("resume", "branch"):
            raise ValueError("checkpoint_mode must be resume or branch")
        if checkpoint_path is None:
            return None, None, None
        checkpoint = preloaded_checkpoint
        if checkpoint is None:
            checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping):
            raise TypeError("checkpoint must be a state dictionary")
        if checkpoint_mode == "branch":
            self._completed_step = _branch_checkpoint_step(checkpoint) if start_step is None else start_step
            return dict(checkpoint), None, None

        if checkpoint["version"] != CHECKPOINT_VERSION:
            raise ValueError("checkpoint version mismatch")
        if checkpoint.get("face_alignment") != self.face_alignment:
            raise ValueError("checkpoint alignment mismatch")
        saved_cfg = checkpoint["net_g"]["network_cfg"]
        if self.hq_training:
            assert hq_model_cfg is not None
            if saved_cfg != {"type": "hq_refiner", **hq_model_cfg}:
                raise ValueError("checkpoint HQRefiner architecture mismatch")
        elif _canonical_generator_config(saved_cfg) != _canonical_generator_config(generator_cfg):
            raise ValueError("checkpoint Generator architecture mismatch")
        prior = _require_training_config(checkpoint)
        saved_precision = prior["precision"]
        if strict_precision_resume and saved_precision != self.precision:
            raise ValueError("checkpoint precision mismatch")
        _validate_checkpoint_identity_providers(
            checkpoint,
            generator_provider=None if self.hq_training else config["identity"]["provider"],
            identity_loss_provider=config["loss"]["identity"]["provider"],
            checkpoint_mode=checkpoint_mode,
        )
        checkpoint_run = checkpoint["run"]
        if checkpoint_run["id"] != run_id or checkpoint_run["config_sha256"] not in (resolved_config_sha256, *allowed_resume_config_hashes):
            raise ValueError("checkpoint run does not match run config history")
        if checkpoint["net_d"]["network_cfg"] != discriminator_cfg:
            raise ValueError("checkpoint discriminator mismatch")
        self._completed_step = checkpoint["step"]
        return dict(checkpoint), checkpoint["training_state"], saved_precision

    def _init_models_and_optimizers(
        self,
        *,
        config: Mapping[str, Any],
        generator_cfg: dict[str, Any],
        discriminator_cfg: dict[str, Any],
        hq_cfg: Mapping[str, Any] | None,
        hq_model_cfg: dict[str, Any] | None,
        checkpoint: dict[str, Any] | None,
        state: dict[str, Any] | None,
        saved_precision: str | None,
        reset_discriminator: bool,
    ) -> None:
        if self.hq_training:
            assert hq_cfg is not None and hq_model_cfg is not None
            base, provider, _ = load_generator(hq_cfg["inswapper_checkpoint"])
            if base.type not in ("inswapper", "dfm"):
                raise ValueError("hq.inswapper_checkpoint must contain InSwapper or DFM")
            if base.img_resolution != hq_cfg["input_resolution"]:
                raise ValueError("Base generator output resolution must match HQRefiner input_resolution")
            if base.face_alignment != self.face_alignment:
                raise ValueError("Base generator alignment must match data.alignment")
            self.frozen_inswapper = base.to(self.device).eval().requires_grad_(False)
            self.generator_id_encoder_provider = provider
            self.net_g: torch.nn.Module = HQRefiner(**hq_model_cfg).to(self.device).train()
        else:
            self.generator_id_encoder_provider = IDEncoderProvider[config["identity"]["provider"]]
            self.net_g = Generator(**generator_cfg).to(self.device).train()

        self.net_d = build_discriminator(discriminator_cfg).to(self.device).train()
        self.branch_discriminator_state: Literal["inherit", "reset"] | None = None
        if checkpoint is not None:
            if state is not None:
                self.net_g.load_state_dict(state["net_g"], strict=True)
                self.net_d.load_state_dict(checkpoint["net_d"]["state_dict"], strict=True)
            else:
                try:
                    self.net_g.load_state_dict(_branch_generator_state(checkpoint), strict=True)
                except RuntimeError as error:
                    raise ValueError(f"Branch Generator weights cannot be loaded: {error}") from error
                self.branch_discriminator_state = "reset"
                if not reset_discriminator:
                    d_weights = _branch_discriminator_state(checkpoint)
                    if d_weights is None:
                        _LOG.info("Branch: no Discriminator weights in checkpoint; using a new Discriminator")
                    elif not _state_dict_shapes_match(self.net_d, d_weights):
                        _LOG.info("Branch: Discriminator keys/shapes differ; using a new Discriminator")
                    else:
                        try:
                            self.net_d.load_state_dict(d_weights, strict=True)
                        except RuntimeError as error:
                            self.net_d = build_discriminator(discriminator_cfg).to(self.device).train()
                            _LOG.info("Branch: Discriminator weights cannot be loaded; reinitializing: %s", str(error).splitlines()[0])
                        else:
                            self.branch_discriminator_state = "inherit"

        self.ema = ModelEmaV3(self.net_g, decay=DEFAULT_EMA_DECAY, use_warmup=True, warmup_gamma=1.0, warmup_power=1.0)
        self.net_g_ema = self.ema.module.eval().requires_grad_(False)
        if state is not None:
            self.net_g_ema.load_state_dict(checkpoint["net_g"]["state_dict"], strict=True)

        opt = config["optimizer"]
        schedule = config["scheduler"]
        self.optim_g = optim.Adam(tuple(self.net_g.parameters()), lr=opt["generator"]["lr"], betas=(0.0, 0.99), fused=True)
        self.optim_d = optim.Adam(self.net_d.parameters(), lr=opt["discriminator"]["lr"], betas=(0.0, 0.99), fused=True)
        self.scaler_g = GradScaler("cuda", enabled=self.precision == "fp16")
        self.scaler_d = GradScaler("cuda", enabled=self.precision == "fp16")
        if state is not None:
            self.optim_g.load_state_dict(state["optim_g"])
            self.optim_d.load_state_dict(state["optim_d"])
            if saved_precision == self.precision == "fp16":
                if state["scaler_g"] is not None:
                    self.scaler_g.load_state_dict(state["scaler_g"])
                if state["scaler_d"] is not None:
                    self.scaler_d.load_state_dict(state["scaler_d"])

        def _build_scheduler(optimizer: optim.Optimizer, key: str) -> CosineAnnealingLR:
            scheduler = CosineAnnealingLR(optimizer, T_max=schedule[key]["t_max"], eta_min=opt[key]["lr"] * schedule[key]["min_lr_ratio"])
            if state is not None:
                scheduler.load_state_dict(state[f"lr_scheduler_{key[0]}"])
            return scheduler

        self.use_cosine_lr_g = schedule["generator"]["type"] == "cosine"
        self.use_cosine_lr_d = schedule["discriminator"]["type"] == "cosine"
        if self.use_cosine_lr_g:
            self.lr_scheduler_g = _build_scheduler(self.optim_g, "generator")
        if self.use_cosine_lr_d:
            self.lr_scheduler_d = _build_scheduler(self.optim_d, "discriminator")

    def _init_losses_and_data(
        self,
        *,
        config: Mapping[str, Any],
        generator_cfg: dict[str, Any],
        loss_cfg: Mapping[str, Any],
        data_cfg: Mapping[str, Any],
    ) -> None:
        del config
        self.identity_loss_provider = IDEncoderProvider[loss_cfg["identity"]["provider"]]
        self.reuse_generator_identity_for_source = self.identity_loss_provider is self.generator_id_encoder_provider
        self.reconstruction_scope: Literal["same", "all"] = "all" if self.hq_training else loss_cfg["reconstruction"]["scope"]
        self.mask_enabled = not self.hq_training and generator_cfg["type"] == "stylegan2" and generator_cfg["mask_enabled"]
        self.mask_weight = loss_cfg.get("mask", {}).get("weight", 0.0)
        self.enable_mask_loss = self.mask_enabled and self.mask_weight > 0
        self.enable_l1_loss = loss_cfg["l1"]["enable"]
        self.enable_vgg_loss = loss_cfg["vgg"]["enable"]
        self.enable_wfm_loss = loss_cfg["wfm"]["enable"]
        self.enable_gaze_loss = loss_cfg["gaze"]["enable"]
        self.enable_smirk_loss = loss_cfg["smirk"]["enable"]
        self.enable_r1_loss = loss_cfg["r1"]["enable"]
        self.r1_reg_step = loss_cfg["r1"]["interval"]
        self.r1_gamma = loss_cfg["r1"]["gamma"]
        self.r1_matmul_discriminator = (
            make_r1_matmul_discriminator(self.net_d)
            if self.enable_r1_loss and torch.version.hip is not None and self.amp_dtype == torch.bfloat16 and isinstance(self.net_d, FIRMinibatchStdDiscriminator)
            else None
        )
        self.excluded_parsing_labels = tuple(loss_cfg["identity"]["exclude_parsing_labels"])
        self.d_loss = DiscriminatorAdversarialLoss(weight=1, reduction="mean").to(self.device)
        self.gan_loss = GeneratorAdversarialLoss(weight=loss_cfg["gan"]["weight"], reduction="mean").to(self.device)
        if self.enable_wfm_loss:
            self.wfm_loss = WeakFeatureMatchingLoss(loss_cfg["wfm"]["weights"]).to(self.device)
        self.generator_id_encoder = IDEncoder(self.generator_id_encoder_provider).to(self.device).eval().requires_grad_(False)
        self.id_loss = IdentityLoss(
            weight=loss_cfg["identity"]["weight"],
            provider=self.identity_loss_provider,
            min_similarity=loss_cfg["identity"].get("min_similarity"),
            transition_width=loss_cfg["identity"].get("transition_width", 0.03),
        ).to(self.device)

        augmentation = data_cfg["augmentation"]
        max_restore_scale = augmentation["scale_factor_range"][1]
        teacher_size = max(L2CSNet.INPUT_SIZE if self.enable_gaze_loss else 0, 224 if self.enable_smirk_loss else 0)
        self.geometry_loss_resolution = min(self.img_resolution, teacher_size) if teacher_size else self.img_resolution
        self.geometry_restore_samples = max(1, ceil(max_restore_scale * self.img_resolution / self.geometry_loss_resolution))
        if self.face_alignment == "arcface":
            self.arcface_identity_grid = make_arcface128_to_arcface112_grid(self.img_resolution, self.batch_size, self.device, max_scale=max_restore_scale)
        else:
            self.identity_encoder_grid = make_ffhq_to_arcface_112_grid(self.img_resolution, self.batch_size, self.device, max_scale=max_restore_scale)
        if self.hq_training:
            grid_builder = make_arcface128_to_arcface112_grid if self.face_alignment == "arcface" else make_ffhq_to_arcface_112_grid
            self.hq_identity_reference_grid = grid_builder(self.loss_resolution, self.batch_size, self.device, max_scale=max_restore_scale)

        if self.enable_l1_loss:
            l1 = loss_cfg["l1"]
            self.l1_loss = (
                BlurredL1Loss(weight=l1["weight"], resolution=self.loss_resolution, reduction="none", blur_divisor=l1["gaussian_blur"]).to(self.device)
                if l1["gaussian_blur"]
                else make_l1_loss(weight=l1["weight"], reduction="none")
            )
        if self.enable_gaze_loss:
            gaze = loss_cfg["gaze"]
            self.gaze_loss = GazeLoss(weight=gaze["weight"], distribution_weight=gaze["distribution_weight"], confidence_weighted=gaze["confidence_weighted"]).to(self.device)
        if self.enable_smirk_loss:
            smirk = loss_cfg["smirk"]
            self.smirk_loss = SMIRKMotionLoss(
                pose_weight=smirk["pose_weight"],
                expression_weight=smirk["expression_weight"],
                jaw_weight=smirk["jaw_weight"],
                eyelid_weight=smirk["eyelid_weight"],
            ).to(device=self.device, dtype=torch.float32)
        if self.enable_vgg_loss:
            self.vgg_loss = VGGPerceptualLoss(layer_weights=loss_cfg["vgg"]["weights"], reduction="none").to(self.device)

        self.loss_region_face = loss_cfg.get("region", {}).get("mode", "full") == "face"
        self.face_parser: FaceMasker | None = None
        if self.excluded_parsing_labels or self.enable_mask_loss or self.loss_region_face:
            self.face_parser = FaceMasker(mode="parsing").to(self.device)
        self.parsing_exclusion_indices = torch.tensor(self.excluded_parsing_labels, device=self.device, dtype=torch.long) if self.excluded_parsing_labels else None

        self.geometry_augmentation_enabled = not is_identity_geometry(
            tuple(augmentation["rotation_range"]),
            tuple(augmentation["scale_factor_range"]),
            tuple(augmentation["tx_range"]),
            tuple(augmentation["ty_range"]),
        )
        self.geometry_reference_grid = None
        if self.geometry_augmentation_enabled and self.geometry_loss_resolution < self.img_resolution:
            source_size = (self.img_resolution, self.img_resolution)
            loss_size = (self.geometry_loss_resolution, self.geometry_loss_resolution)
            theta = torch.eye(2, 3, device=self.device, dtype=torch.float32).unsqueeze(0)
            reference_samples = max(self.geometry_restore_samples, ceil(self.img_resolution / self.geometry_loss_resolution))
            self.geometry_reference_grid = make_adaptive_area_grid(theta, source_size, loss_size, reference_samples).expand(self.batch_size, -1, -1, -1)

        self.dataset = TrainingDataLoader(
            batch_size=self.batch_size,
            device=self.device,
            img_resolution=self.img_resolution,
            src=[(e["path"], e["adjustment"], e["alignment"], e.get("layout", "flat")) for e in data_cfg["src"]],
            dst=[(e["path"], e["adjustment"], e["alignment"], e.get("layout", "flat")) for e in data_cfg["dst"]],
            **(data_cfg["loader"] | augmentation | data_cfg["sampling"] | {"alignment": self.face_alignment, "decoder_backend": ImageDecoderBackend(data_cfg["loader"]["decoder_backend"])}),
        )
        self.occlusion = None
        occlusion = data_cfg.get("occlusion", {})
        if occlusion.get("prob", 0) > 0:
            self.occlusion = OcclusionAugmentor(
                probability=occlusion["prob"],
                assets_dir=occlusion["assets_dir"],
                device=self.device,
                size_range_pct=occlusion["size_range_pct"],
                center_x_range_pct=occlusion["center_x_range_pct"],
                center_y_range_pct=occlusion["center_y_range_pct"],
                rotation_range_deg=occlusion["rotation_range_deg"],
            )

    def _init_compiled_callables(self, *, compile_module: bool, compile_mode: str) -> None:
        if compile_module:
            initialize_upfirdn2d()

        def wrap(fn: Any) -> Any:
            return _compile_training_callable(fn, compile_mode) if compile_module else fn

        self.train_g = wrap(self.net_g if self.hq_training else self.net_g.core)
        self.train_d = wrap(self.net_d)
        self.generator_id_encoder_forward = wrap(self.generator_id_encoder)
        self.identity_embeddings_forward = wrap(self.id_loss.extract_identity_embeddings)
        if self.enable_gaze_loss:
            self.gaze_loss_forward = wrap(self.gaze_loss)
        if self.enable_smirk_loss:
            self.smirk_reference_forward = wrap(self.smirk_loss.encode_reference)
            self.smirk_loss_forward = wrap(self.smirk_loss.forward_components)
        if self.enable_vgg_loss:
            self.vgg_loss_forward = wrap(self.vgg_loss)

    def _ensure_gpu_logger(self) -> AsyncGPULogger:
        logger = self.__dict__.get("_gpu_logger")
        if logger is None:
            logger = AsyncGPULogger(MAX_PENDING_LOG_COPIES)
            self.__dict__["_gpu_logger"] = logger
        return logger

    @property
    def _log_buffer(self) -> dict[str, Tensor]:
        return self._ensure_gpu_logger().buffer

    @_log_buffer.setter
    def _log_buffer(self, value: dict[str, Tensor]) -> None:
        self._ensure_gpu_logger().buffer = value

    @property
    def _pending_logs(self) -> deque[tuple[Any, int, tuple[str, ...], Tensor]]:
        return self._ensure_gpu_logger().pending

    @_pending_logs.setter
    def _pending_logs(self, value: deque[tuple[Any, int, tuple[str, ...], Tensor]]) -> None:
        self._ensure_gpu_logger().pending = value

    @property
    def completed_step(self) -> int:
        return self._completed_step

    @property
    def can_save_checkpoint(self) -> bool:
        return not self._step_in_progress and self.completed_step > 0

    def request_stop(self) -> None:
        self._stop_requested = True

    @torch.no_grad()
    def log(self, key: str, value: Tensor, *, force: bool = False) -> None:
        if force or (self.completed_step + 1) % self.log_interval == 0:
            self._ensure_gpu_logger().record(key, value)

    def _write_ready_logs(self, *, wait: bool = False) -> None:
        self._ensure_gpu_logger().drain_ready(self.io, wait=wait)

    @torch.no_grad()
    def flush_logs(self) -> None:
        self._ensure_gpu_logger().flush(self.completed_step, self.io)

    def close_logs(self) -> bool:
        try:
            self._close_region_prefetch()
            self._write_ready_logs(wait=True)
        finally:
            complete = self.io.close()
        return complete

    @torch.no_grad()
    def _log_identity_threshold_metrics(self, criterion: IdentityLoss, similarity: Tensor) -> None:
        excess = (criterion.min_similarity - similarity).clamp_min(0)
        self.log("id_similarity_mean", similarity.mean())
        self.log("id_satisfied_fraction", (excess == 0).float().mean())
        self.log("id_gradient_scale_mean", (excess / criterion.transition_width).clamp(max=1).mean())

    def prepare_identity_encoder_faces(self, faces: Tensor, theta_restore: Tensor | None = None) -> Tensor:
        size = tuple(faces.shape[-2:])
        if size == (self.img_resolution, self.img_resolution):
            grid = self.arcface_identity_grid if self.face_alignment == "arcface" else self.identity_encoder_grid
        elif size == (self.loss_resolution, self.loss_resolution):
            grid = self.hq_identity_reference_grid
        else:
            raise ValueError("identity face resolution mismatch")
        if self.face_alignment == "arcface":
            return arcface_to_identity_112(faces, grid, theta_restore)
        if theta_restore is not None:
            return ffhq_to_arcface_112(faces, transform_sampling_grid(grid, theta_restore), padding_mode="reflection")
        return ffhq_to_arcface_112(faces, grid)

    def _is_r1_step(self) -> bool:
        return self.enable_r1_loss and not isinstance(self.net_d, UNetDiscriminatorSN) and self.completed_step % self.r1_reg_step == 0

    def _discriminator_loss(self, fake: Tensor, real: Tensor, region_mask: Tensor | None = None) -> Tensor:
        fake = _discriminator_input(fake.detach(), region_mask)
        if self._is_r1_step():
            r1_bf16 = torch.version.hip is not None and self.amp_dtype == torch.bfloat16 and isinstance(self.net_d, FIRMinibatchStdDiscriminator)
            with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=r1_bf16):
                fake_score = self.net_d(fake.float())
                real_img = real.detach().float().requires_grad_(True)
                r1_discriminator = self.r1_matmul_discriminator if self.r1_matmul_discriminator is not None else self.net_d
                # Differentiate w.r.t. the original real image, not its already
                # composited value, so R1 has the identical spatial support.
                real_score = r1_discriminator(_discriminator_input(real_img, region_mask))
                adv = self.d_loss(fake_score, real_score)
                r1_raw = r1_reg_loss(real_score, real_img, gamma=self.r1_gamma)
                r1 = r1_raw * self.r1_reg_step
            self.log("r1_loss_raw", r1_raw, force=True)
            self.log("r1_loss", r1, force=True)
            total = adv + r1
        else:
            with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                real = _discriminator_input(real.detach(), region_mask)
                scores = self.train_d(torch.cat((fake, real), dim=0), True)
                fake_score, real_score = scores.chunk(2, dim=0)
                adv = self.d_loss(fake_score, real_score)
            total = adv
        self.log("d_loss", adv)
        return total

    def _update_discriminator(self, fake: Tensor, real: Tensor, region_mask: Tensor | None = None) -> None:
        use_native_conv = (
            torch.version.hip is not None
            and isinstance(self.net_d, FIRMinibatchStdDiscriminator)
            and (self._is_r1_step() or (self.amp_enabled and self.amp_dtype == torch.bfloat16))
        )
        backend = torch.backends.cudnn.flags(enabled=False, allow_tf32=False) if use_native_conv else nullcontext()
        with backend:
            for _ in range(MAX_AMP_OVERFLOW_RETRIES):
                self.optim_d.zero_grad(set_to_none=True)
                loss = (self._discriminator_loss(fake, real) if region_mask is None
                        else self._discriminator_loss(fake, real, region_mask))
                if _scaled_backward_step(loss, self.optim_d, self.scaler_d):
                    return
        raise FloatingPointError("Discriminator FP16 overflow retries exhausted")

    def _make_geometry_restore_grid(self, theta: Tensor, dst: Tensor) -> Tensor:
        size = (self.geometry_loss_resolution, self.geometry_loss_resolution)
        return make_adaptive_area_grid(theta, tuple(dst.shape[-2:]), size, self.geometry_restore_samples)

    def _geometry_reference(self, canonical: Tensor) -> Tensor:
        if not self.geometry_augmentation_enabled:
            return canonical
        size = (self.geometry_loss_resolution, self.geometry_loss_resolution)
        if tuple(canonical.shape[-2:]) == size:
            return canonical
        with autocast(device_type="cuda", enabled=False):
            if self.geometry_reference_grid is None:
                raise RuntimeError("missing geometry reference grid")
            return sample_affine_area(canonical, self.geometry_reference_grid, size, padding_mode="reflection", adaptive=False)

    def _restore_for_geometry_loss(self, fake: Tensor, canonical_size: tuple[int, int], restore_grid: Tensor | None) -> Tensor:
        with autocast(device_type="cuda", enabled=False):
            result = fake.float()
            if self.geometry_augmentation_enabled:
                if restore_grid is None:
                    raise RuntimeError("missing geometry restoration grid")
                return sample_affine_area(result, restore_grid, canonical_size, padding_mode="reflection", adaptive=False)
            if tuple(result.shape[-2:]) != canonical_size:
                result = NF.interpolate(result, size=canonical_size, mode="bilinear", align_corners=False, antialias=True)
            return result

    @staticmethod
    def _hq_downsample(image: Tensor, hq_input: Tensor | None) -> Tensor:
        if hq_input is None:
            return image
        return NF.interpolate(image.float().clamp(-1.0, 1.0), size=hq_input.shape[-2:], mode="area")

    @staticmethod
    def _hq_range_loss(image: Tensor, region_mask: Tensor | None = None) -> Tensor:
        if region_mask is None:
            return (image.float().abs() - 1.0).clamp_min(0.0).mean()
        mask = region_mask.detach().float()
        visible = torch.where(mask > 0, image.float(), 0.0)
        return _region_spatial_mean((visible.abs() - 1.0).clamp_min(0.0) * mask, mask).mean()

    @staticmethod
    def _hq_region_reference(hq_input: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Same detached high-resolution background in both low-res comparisons."""
        size = hq_input.shape[-2:]
        mask = mask.detach().float()
        low_mask = NF.interpolate(mask, size=size, mode="area")
        context = NF.interpolate((1 - mask) * target.detach().float(), size=size, mode="area")
        return hq_input.detach().float().clamp(-1, 1) * low_mask + context, low_mask

    def _reconstruction_inputs(self, image: Tensor, ctx: LossContext) -> tuple[Tensor, Tensor, Tensor | None]:
        if ctx.hq_input is None:
            return _compose_loss_region(image, ctx.target, ctx.region_mask), ctx.target, ctx.region_mask
        if ctx.region_mask is None:
            return self._hq_downsample(image, ctx.hq_input), self._clamped_display(ctx.hq_input), None
        reference, mask = self._hq_region_reference(ctx.hq_input, ctx.target, ctx.region_mask)
        # Compose at HQ resolution BEFORE area resampling. Both reference and
        # prediction use the same background contribution, including partial cells.
        comparison = self._hq_downsample(
            _compose_loss_region(image.float().clamp(-1, 1), ctx.target, ctx.region_mask), ctx.hq_input)
        return comparison, reference, mask

    @torch.no_grad()
    def _reference_identity(self, id_vectors: Tensor, identity_faces: Tensor, hq_input: Tensor | None, theta_restore: Tensor | None,
                            *, target: Tensor | None = None, region_mask: Tensor | None = None) -> Tensor:
        if hq_input is not None:
            reference = self._clamped_display(hq_input)
            if region_mask is not None:
                if target is None:
                    raise ValueError("HQ masked identity requires target context")
                reference, _ = self._hq_region_reference(hq_input, target, region_mask)
            faces = self.prepare_identity_encoder_faces(reference, theta_restore)
            # Clone compiled output so a second call to identity_embeddings_forward in the same step
            # cannot overwrite CUDA-graph static output buffers.
            return self.identity_embeddings_forward(faces).detach().clone()
        if self.reuse_generator_identity_for_source:
            return id_vectors
        return self.identity_embeddings_forward(identity_faces).detach().clone()

    # ── 生成器各损失项的单一真相源（训练与梯度热力图共用） ────────────────────
    def _compute_id_loss(self, image: Tensor, ctx: LossContext, *, log_threshold: bool = False) -> Tensor:
        visible = image.float().clamp(-1.0, 1.0) if ctx.hq_input is not None else image
        gated = gate_identity_gradient(_compose_loss_region(visible, ctx.target, ctx.region_mask), ctx.id_gate)
        theta = ctx.theta_restore if self.geometry_augmentation_enabled else None
        identity_output = self.identity_embeddings_forward(self.prepare_identity_encoder_faces(gated, theta))
        if log_threshold and self.id_loss.min_similarity is not None and (self.completed_step + 1) % self.log_interval == 0:
            id_loss, similarity = self.id_loss(identity_output, ctx.source_identity, return_similarity=True)
            self._log_identity_threshold_metrics(self.id_loss, similarity)
            return id_loss
        return self.id_loss(identity_output, ctx.source_identity)

    def _compute_vgg_loss(
        self,
        image: Tensor,
        ctx: LossContext,
        *,
        comparison: Tensor | None = None,
        reference: Tensor | None = None,
    ) -> Tensor:
        if comparison is None or reference is None:
            comparison, reference, _ = self._reconstruction_inputs(image, ctx)
        return _reduce_reconstruction_loss(self.vgg_loss_forward(comparison, reference), ctx.same_mask, self.reconstruction_scope)

    def _compute_l1_loss(
        self,
        image: Tensor,
        ctx: LossContext,
        *,
        comparison: Tensor | None = None,
        reference: Tensor | None = None,
        comparison_mask: Tensor | None = None,
    ) -> Tensor:
        if comparison is None or reference is None:
            comparison, reference, comparison_mask = self._reconstruction_inputs(image, ctx)
        return _reduce_reconstruction_loss(_region_spatial_mean(self.l1_loss(comparison, reference), comparison_mask), ctx.same_mask, self.reconstruction_scope)

    def _compute_smirk_loss(self, restored: Tensor, ctx: LossContext, *, eager: bool = False) -> dict[str, Tensor]:
        fn = self.smirk_loss.forward_components if eager else self.smirk_loss_forward
        return fn(restored, ctx.canonical, reference_features=ctx.smirk_reference, sample_weights=ctx.smirk_sample_weights)

    def _generator_loss(
        self,
        fake: Tensor,
        target: Tensor,
        canonical: Tensor,
        theta_restore: Tensor,
        same_mask: Tensor,
        source_identity: Tensor,
        restore_grid: Tensor | None,
        id_gate: Tensor | None,
        smirk_reference: dict[str, Tensor] | None,
        smirk_sample_weights: Tensor | None,
        mask_logits: Tensor | None = None,
        mask_teacher: Tensor | None = None,
        *,
        hq_input: Tensor | None = None,
        region_mask: Tensor | None = None,
    ) -> Tensor:
        ctx = LossContext(
            target=target,
            canonical=canonical,
            theta_restore=theta_restore,
            same_mask=same_mask,
            source_identity=source_identity,
            restore_grid=restore_grid,
            id_gate=id_gate,
            smirk_reference=smirk_reference,
            smirk_sample_weights=smirk_sample_weights,
            mask_logits=mask_logits,
            mask_teacher=mask_teacher,
            hq_input=hq_input,
            region_mask=region_mask,
        )
        d_fake = _discriminator_input(fake, ctx.region_mask)
        if self.enable_wfm_loss:
            score, fake_features = self.train_d(d_fake, False, True)
        else:
            score = self.train_d(d_fake)
        total = self.gan_loss(score)
        self.log("gan_loss", total)

        if self.enable_mask_loss:
            if ctx.mask_logits is None or ctx.mask_teacher is None:
                raise RuntimeError("missing StyleGAN2 mask supervision")
            teacher = NF.interpolate(ctx.mask_teacher, size=ctx.mask_logits.shape[-2:], mode="area")
            with autocast(device_type="cuda", enabled=False):
                mask_loss = NF.binary_cross_entropy_with_logits(ctx.mask_logits.float(), teacher.float()) * self.mask_weight
            self.log("mask_loss", mask_loss)
            total = total + mask_loss

        if self.enable_wfm_loss:
            with torch.no_grad():
                _, real_features = self.train_d(_discriminator_input(ctx.target, ctx.region_mask), False, True)
            wfm = self.wfm_loss(fake_features, real_features)
            self.log("wfm_loss", wfm)
            total = total + wfm

        id_loss = self._compute_id_loss(fake, ctx, log_threshold=True)
        self.log("id_loss", id_loss)
        total = total + id_loss

        supervised = None
        if self._has_geometry_loss():
            supervised = _compose_loss_region(fake, ctx.target, ctx.region_mask)
            restored = self._restore_for_geometry_loss(supervised, tuple(ctx.canonical.shape[-2:]), ctx.restore_grid)
            if self.enable_gaze_loss:
                gaze = self.gaze_loss_forward(restored, ctx.canonical)
                self.log("gaze_loss", gaze)
                total = total + gaze
            if self.enable_smirk_loss:
                smirk = self._compute_smirk_loss(restored, ctx, eager=False)
                for name, value in smirk.items():
                    self.log(f"smirk_{name}_loss", value)
                if smirk:
                    total = total + torch.stack(tuple(smirk.values())).sum()

        if ctx.hq_input is not None:
            range_loss = self._hq_range_loss(fake, ctx.region_mask)
            self.log("hq_range_loss", range_loss)
            total = total + range_loss

        if self.enable_vgg_loss or self.enable_l1_loss:
            if ctx.hq_input is None and supervised is not None:
                comparison, reference, comparison_mask = supervised, ctx.target, ctx.region_mask
            else:
                comparison, reference, comparison_mask = self._reconstruction_inputs(fake, ctx)
            if self.enable_vgg_loss:
                vgg = self._compute_vgg_loss(fake, ctx, comparison=comparison, reference=reference)
                self.log("vgg_loss", vgg)
                total = total + vgg
            if self.enable_l1_loss:
                l1 = self._compute_l1_loss(fake, ctx, comparison=comparison, reference=reference, comparison_mask=comparison_mask)
                self.log("l1_loss", l1)
                total = total + l1
        return total

    @torch.no_grad()
    def update_ema(self, decay: float | None = None) -> None:
        if decay is None:
            self.ema.update(self.net_g, step=self.completed_step + 1)
            return
        previous_decay = self.ema.decay
        self.ema.decay = decay
        try:
            self.ema.update(self.net_g, step=self.completed_step + 1)
        finally:
            self.ema.decay = previous_decay

    @torch.no_grad()
    def save_ckpt(self, *, wait: bool = False) -> bool:
        if not self.can_save_checkpoint:
            raise RuntimeError("cannot save partial training step")
        if self.completed_step <= self.io.last_requested_step:
            return True
        if wait and not self.io.can_submit_checkpoint():
            self.io.wait_for_checkpoint_slot(5.0)
        if not self.io.can_submit_checkpoint() and not wait:
            self.io.warn("checkpoint-queue", "检查点队列忙，延后保存 step=%d；最近落盘 step=%d", self.completed_step, self.io.last_saved_step)
            return False
        checkpoint = {
            "version": CHECKPOINT_VERSION,
            "step": self.completed_step,
            "face_alignment": self.face_alignment,
            "run": {"id": self.run_id, "config_sha256": self.resolved_config_sha256},
            "identity_encoders": (
                {"identity_loss": self.identity_loss_provider.name}
                if self.hq_training
                else {"generator": self.generator_id_encoder_provider.name, "identity_loss": self.identity_loss_provider.name}
            ),
            "training_config": self.training_config,
            "net_g": {"network_cfg": self.net_g_ema.network_cfg, "state_dict": self.net_g_ema.state_dict()},
            "net_d": {"network_cfg": self.net_d.network_cfg, "state_dict": self.net_d.state_dict()},
            "training_state": {
                "net_g": self.net_g.state_dict(),
                "optim_g": self.optim_g.state_dict(),
                "optim_d": self.optim_d.state_dict(),
                "scaler_g": self.scaler_g.state_dict() if self.precision == "fp16" else None,
                "scaler_d": self.scaler_d.state_dict() if self.precision == "fp16" else None,
                "lr_scheduler_g": self.lr_scheduler_g.state_dict() if self.use_cosine_lr_g else None,
                "lr_scheduler_d": self.lr_scheduler_d.state_dict() if self.use_cosine_lr_d else None,
            },
        }
        snapshot = cpu_checkpoint_snapshot(checkpoint)
        if self.io.submit_checkpoint(snapshot):
            return True
        if wait:
            path = persist_recovery_snapshot(snapshot)
            _LOG.warning("最终检查点未能发布，已保存本地恢复文件 %s", path)
        return False

    def loss_grad_map(self, loss: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
        (grad,) = torch.autograd.grad(loss.sum(), x)
        grad = grad.detach().float()
        return grad.abs().mean(dim=1, keepdim=True), grad

    def _has_geometry_loss(self) -> bool:
        return self.enable_gaze_loss or self.enable_smirk_loss

    @staticmethod
    def _clamped_display(image: Tensor) -> Tensor:
        return image.detach().float().clamp(-1.0, 1.0)

    def _sample_grad_maps(
        self,
        generated: Tensor,
        target: Tensor,
        canonical: Tensor,
        theta_restore: Tensor | None,
        same_mask: Tensor,
        source_identity: Tensor,
        restore_grid: Tensor | None,
        gate: Tensor | None,
        smirk_reference: dict[str, Tensor] | None,
        weights: Tensor | None,
        *,
        hq_input: Tensor | None = None,
        region_mask: Tensor | None = None,
    ) -> list[tuple[str, Tensor]]:
        ctx = LossContext(
            target=target,
            canonical=canonical,
            theta_restore=theta_restore,
            same_mask=same_mask,
            source_identity=source_identity.detach(),
            restore_grid=restore_grid,
            id_gate=gate,
            smirk_reference=smirk_reference,
            smirk_sample_weights=weights,
            hq_input=hq_input,
            region_mask=region_mask,
        )
        rows: list[tuple[str, Tensor]] = []
        leaf = generated.detach().float()
        grads: list[Tensor] = []

        def add(label: str, fn: Callable[[Tensor], Tensor | None]) -> None:
            with torch.enable_grad():
                x = leaf.detach().requires_grad_(True)
                loss = fn(x)
                if loss is None:
                    return
                heat, grad = self.loss_grad_map(loss, x)
            rows.append((label, heat))
            grads.append(grad)

        def d_input(x: Tensor) -> Tensor:
            return _discriminator_input(x, ctx.region_mask)

        was_training = self.net_d.training
        self.net_d.eval()
        try:
            add("GAN GRAD", lambda x: self.gan_loss(self.net_d(d_input(x))))
            if self.enable_wfm_loss:
                with torch.no_grad():
                    _, teacher_features = self.net_d(d_input(ctx.target), False, True)
                add("WFM GRAD", lambda x: self.wfm_loss(self.net_d(d_input(x), False, True)[1], teacher_features))
        finally:
            self.net_d.train(was_training)

        add("ID GRAD", lambda x: self._compute_id_loss(x, ctx, log_threshold=False))

        def restore_fn(x: Tensor) -> Tensor:
            supervised = _compose_loss_region(x, ctx.target, ctx.region_mask)
            return self._restore_for_geometry_loss(supervised, tuple(ctx.canonical.shape[-2:]), ctx.restore_grid)

        if self.enable_gaze_loss:
            add("GAZE GRAD", lambda x: self.gaze_loss_forward(restore_fn(x), ctx.canonical))
        if self.enable_smirk_loss:
            def _smirk(x: Tensor) -> Tensor | None:
                components = self._compute_smirk_loss(restore_fn(x), ctx, eager=True)
                return torch.stack(tuple(components.values())).sum() if components else None

            add("SMIRK GRAD", _smirk)
        if ctx.hq_input is not None:
            add("HQ_RANGE GRAD", lambda x: self._hq_range_loss(x, ctx.region_mask))
        if self.enable_vgg_loss:
            add("VGG GRAD", lambda x: self._compute_vgg_loss(x, ctx))
        if self.enable_l1_loss:
            add("L1 GRAD", lambda x: self._compute_l1_loss(x, ctx))
        return _format_sample_gradient_rows(rows, grads, heatmap_scale=SAMPLE_GRADIENT_HEATMAP_SCALE)

    def _stage_region_candidate(self) -> RegionCandidate:
        device = getattr(self, "device", None)
        stream = getattr(self, "_region_prefetch_stream", None)
        if device is not None and device.type == "cuda" and stream is None:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            self._region_prefetch_stream = stream
        # Independent producer stream: no dependence on the previous G/D
        # queue. DALI uses the current PyTorch stream for its output handoff.
        external_inputs: list[Tensor] = []
        try:
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                batch = self._prepare_training_batch(external_inputs if stream is not None else None)
                assert batch.region_mask is not None
                if stream is not None:
                    # DALI may hand out externally managed DLPack storage. The
                    # PyTorch caching allocator cannot record a consumer stream
                    # for such storage. Clone only non-owned CUDA outputs.
                    def own(item: Tensor | None) -> Tensor | None:
                        if item is not None and item.is_cuda and not item.untyped_storage().resizable():
                            return item.clone()
                        return item
                    batch = StepBatch(*(own(item) for item in batch))
                valid = batch.region_mask.flatten(1).mean(dim=1) >= MIN_FACE_REGION_COVERAGE
                if not valid.is_cuda:
                    return RegionCandidate(batch, valid, None)
                host_valid = torch.empty(valid.shape, dtype=torch.bool, pin_memory=True)
                host_valid.copy_(valid, non_blocking=True)
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(valid.device))
                return RegionCandidate(batch, host_valid, ready, tuple(external_inputs))
        except BaseException:
            # An exception before recording the event must not release DALI
            # owners while earlier producer kernels still read their storage.
            if external_inputs and stream is not None:
                stream.synchronize()
            raise

    def _prefetch_region_candidate(self) -> None:
        if getattr(self, "loss_region_face", False) and self.device.type == "cuda":
            self._region_pending = self._stage_region_candidate()

    def _close_region_prefetch(self) -> None:
        stream = getattr(self, "_region_prefetch_stream", None)
        if stream is None:
            return
        stream.synchronize()
        self._region_prefetch_stream = None
        self._region_pending = self._region_remainder = None

    def _next_training_batch(self) -> StepBatch:
        if not getattr(self, "loss_region_face", False):
            return self._prepare_training_batch()

        # Keep one candidate and unused valid rows from the previous batch.
        # Validation runs on the producer stream alongside previous G/D work.
        pending = getattr(self, "_region_pending", None)
        self._region_pending = None
        remainder = getattr(self, "_region_remainder", None)
        self._region_remainder = None
        parts = [] if remainder is None else [remainder]
        collected = 0 if remainder is None else len(remainder.src)
        empty_streak = 0
        while empty_streak < MAX_EMPTY_REGION_BATCHES:
            candidate = pending if pending is not None else self._stage_region_candidate()
            pending = None
            batch, valid, ready = candidate.batch, candidate.valid, candidate.ready
            # Never turn a CUDA tensor into a Python bool. If data is late,
            # wait only for this candidate event, not later training kernels.
            if ready is not None:
                self._region_gpu_candidates = getattr(self, "_region_gpu_candidates", 0) + 1
                if not ready.query():
                    self._region_prefetch_waits = getattr(self, "_region_prefetch_waits", 0) + 1
                    ready.synchronize()
            count = len(valid)
            valid_count = int(valid.sum())
            self._region_seen = getattr(self, "_region_seen", 0) + count
            self._region_rejected = getattr(self, "_region_rejected", 0) + count - valid_count
            if valid_count != count and hasattr(self, "io"):
                self.io.warn("invalid-region-samples", "面部有效面积不足，丢弃 %d/%d 样本并从后续数据补齐", count - valid_count, count)
            if valid_count == 0:
                empty_streak += 1
                continue
            # Progress resets the empty-batch limit, so a sparse but usable
            # dataset cannot abort merely because filling takes >16 batches.
            empty_streak = 0
            needed = count - collected  # DataLoader always yields complete batches.
            # All GPU inputs now belong to the torch allocator. Mark their
            # actual consumer stream for safe asynchronous lifetime management.
            if batch.src.is_cuda and getattr(self, "_region_prefetch_stream", None) is not None:
                consumer = torch.cuda.current_stream(batch.src.device)
                for item in batch:
                    if item is not None and item.is_cuda:
                        item.record_stream(consumer)
            if valid_count != count:
                indices = valid.nonzero().flatten()
                if batch.src.is_cuda:
                    indices = indices.pin_memory().to(batch.src.device, non_blocking=True)
                batch = StepBatch(*(item.index_select(0, indices) if item is not None else None for item in batch))
            take = min(valid_count, needed)
            parts.append(batch if take == valid_count else _slice_step_batch(batch, 0, take))
            collected += take
            if collected == count:
                if take < valid_count:
                    self._region_remainder = _slice_step_batch(batch, take)
                return _join_step_batches(parts)
        raise FaceRegionBatchError(f"Unable to fill a batch: {MAX_EMPTY_REGION_BATCHES} consecutive candidates have no valid face regions")

    def _prepare_training_batch(self, external_inputs: list[Tensor] | None = None) -> StepBatch:
        batch = self.dataset.next()
        if external_inputs is not None:
            # Retain original DALI outputs before parsing/occlusion, including
            # dst when augmentation replaces it with a PyTorch-owned tensor.
            external_inputs.extend(item for item in batch if item.is_cuda and not item.untyped_storage().resizable())
        src, dst, canonical, theta_restore, same_mask, identity_faces = batch
        labels = None
        if self.face_parser is not None:
            with torch.no_grad(), autocast(device_type="cuda", enabled=False):
                labels = self.face_parser.predict_labels(dst.float())
        visibility = strict_visibility = None
        region_face = getattr(self, "loss_region_face", False)
        if self.occlusion is not None:
            if region_face:
                dst, visibility, strict_visibility = self.occlusion.apply(dst, return_visibility=True)
            else:
                dst, visibility = self.occlusion.apply(dst)
        weights = visibility.detach().float().flatten(1).mean(dim=1).clamp(0, 1) if visibility is not None else None
        keep = None
        if self.parsing_exclusion_indices is not None:
            assert labels is not None
            keep = (~torch.isin(labels, self.parsing_exclusion_indices)).unsqueeze(1).to(dtype=dst.dtype)
        gate = keep if visibility is None else visibility if keep is None else visibility * keep
        mask_teacher = region_mask = None
        if self.enable_mask_loss or region_face:
            assert labels is not None and self.face_parser is not None
            indices = self.face_parser.get_buffer("face_part_indices")
            face_mask = torch.isin(labels, indices).unsqueeze(1).float()
            if self.enable_mask_loss:
                mask_teacher = face_mask if gate is None else face_mask * gate.float()
            if region_face:
                # Feather inward only: excluded parsing labels receive exactly
                # zero RGB-loss gradient, including at the boundary.
                radius = max(1, min(face_mask.shape[-2:]) // 128)
                region_mask = face_mask * NF.avg_pool2d(face_mask, 2 * radius + 1, stride=1,
                                                        padding=radius, count_include_pad=False)
                if strict_visibility is not None:
                    region_mask = region_mask * strict_visibility.detach().float()
                region_mask = region_mask.detach()
                # Visibility is already in the common region. Keep ID-only
                # parsing exclusions without multiplying occlusion alpha twice.
                gate = keep
        return StepBatch(src, dst, canonical, theta_restore, same_mask, identity_faces, gate, weights, mask_teacher, region_mask)

    @torch.no_grad()
    def _hq_input(self, target: Tensor, id_vectors: Tensor) -> Tensor:
        assert self.frozen_inswapper is not None
        return self.frozen_inswapper.core(target, id_vectors)

    def _generate_training(self, dst: Tensor, id_vectors: Tensor, hq_input: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor | None]:
        if self.hq_training:
            if hq_input is None:
                raise RuntimeError("missing HQRefiner training input")
            return self.train_g(hq_input, dst), dst, None
        if self.mask_enabled:
            return self.train_g(dst, id_vectors, return_resize_in=True, return_mask_logits=True)
        generated, target = self.train_g(dst, id_vectors, return_resize_in=True)
        return generated, target, None

    @torch.no_grad()
    def _save_sample(
        self,
        sample_reference: tuple[Tensor, ...],
        current_batch: tuple[Tensor, ...],
        sample_gate: Tensor | None = None,
        current_gate: Tensor | None = None,
        sample_weights: Tensor | None = None,
        current_weights: Tensor | None = None,
        sample_region_mask: Tensor | None = None,
        current_region_mask: Tensor | None = None,
    ) -> None:
        previous = [t.to(self.device) for t in sample_reference]
        half = previous[0].shape[0]
        active = [torch.cat((saved, live[: self.batch_size - half]), dim=0) for saved, live in zip(previous, current_batch, strict=True)]
        src, dst, canonical, theta, same_mask, identity_faces = active
        gate = torch.cat((sample_gate.to(self.device), current_gate[: self.batch_size - half]), dim=0) if sample_gate is not None and current_gate is not None else None
        weights = torch.cat((sample_weights.to(self.device), current_weights[: self.batch_size - half]), dim=0) if sample_weights is not None and current_weights is not None else None
        region_mask = torch.cat((sample_region_mask.to(self.device), current_region_mask[: self.batch_size - half]), dim=0) if sample_region_mask is not None and current_region_mask is not None else None
        with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
            id_vectors = self.generator_id_encoder_forward(identity_faces)
            hq_input = None
            if self.hq_training:
                hq_input = self._hq_input(dst, id_vectors)
                generated, mask = self.net_g_ema(hq_input, dst), None
            elif self.mask_enabled:
                generated, mask = self.net_g_ema(dst, id_vectors, return_mask=True)
            else:
                generated, mask = self.net_g_ema(dst, id_vectors), None
            restore_theta = theta if self.geometry_augmentation_enabled else None
            source_embeddings = self._reference_identity(id_vectors, identity_faces, hq_input, restore_theta,
                                                         target=dst, region_mask=region_mask)
            supervised = _compose_loss_region(generated, dst, region_mask)
            visible = generated.float().clamp(-1.0, 1.0) if hq_input is not None else generated
            id_input = self.prepare_identity_encoder_faces(_compose_loss_region(visible, dst, region_mask), restore_theta)
            rows = [
                ("SOURCE / SRC", src),
                ("TARGET / DST", dst),
                ("OUTPUT", generated),
                ("DST CANONICAL", canonical),
                ("ID INPUT", NF.interpolate(id_input, size=generated.shape[-2:], mode="bilinear", align_corners=False)),
            ]
            if hq_input is not None:
                rows.insert(2, ("HQ INPUT / LR", NF.interpolate(self._clamped_display(hq_input), size=generated.shape[-2:], mode="bilinear", align_corners=False)))
            if region_mask is not None:
                rows.append(("LOSS REGION", region_mask.mul(2).sub(1).expand(-1, 3, -1, -1)))
                rows.append(("MASKED OUTPUT", supervised))
            if mask is not None:
                rows.append(("MASK", mask.mul(2).sub(1).expand(-1, 3, -1, -1)))
            grid = self._make_geometry_restore_grid(theta, dst) if self.geometry_augmentation_enabled and self._has_geometry_loss() else None
            geometry_reference = self._geometry_reference(canonical) if self._has_geometry_loss() else canonical
            reference = self.smirk_loss.encode_reference(geometry_reference) if self.enable_smirk_loss else None
            rows.extend(
                self._sample_grad_maps(
                    generated, dst, geometry_reference, restore_theta,
                    same_mask, source_embeddings, grid, gate, reference, weights, hq_input=hq_input, region_mask=region_mask,
                )
            )
            image = np.concatenate([render_sample_row_rgb(value, label, self.batch_size) for label, value in rows], axis=0)
        self.io.submit_sample(self.completed_step, image)

    def train(self) -> None:
        sample = self._next_training_batch()
        half = self.batch_size // 2
        sample_ref = tuple(x[:half].detach().cpu() for x in sample.training_batch)
        sample_gate = sample.gate[:half].detach().cpu() if sample.gate is not None else None
        sample_weights = sample.weights[:half].detach().cpu() if sample.weights is not None else None
        sample_region_mask = sample.region_mask[:half].detach().cpu() if sample.region_mask is not None else None
        del sample
        with tqdm(total=None, initial=self.completed_step, mininterval=1, bar_format="{n_fmt:7} | 速度 {rate_fmt:3} | 训练时间 {elapsed}") as progress:
            while True:
                torch.compiler.cudagraph_mark_step_begin()
                if self._stop_requested:
                    raise KeyboardInterrupt
                while self.io.checkpoint_stalled():
                    if self._stop_requested:
                        raise KeyboardInterrupt
                    self.io.warn("checkpoint-stalled", "检查点长期无法落盘，暂停训练等待 I/O 恢复；最近保存 step=%d", self.io.last_saved_step)
                    time.sleep(0.5)
                self.optim_g.zero_grad(set_to_none=True)
                batch = self._next_training_batch()
                self._step_in_progress = True
                if batch.region_mask is not None and (self.completed_step + 1) % self.log_interval == 0:
                    self.log("loss_region_coverage", batch.region_mask.mean())
                with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                    with torch.no_grad():
                        id_vectors = self.generator_id_encoder_forward(batch.identity_faces)
                    hq_input = self._hq_input(batch.dst, id_vectors) if self.hq_training else None
                    generated, target, mask_logits = self._generate_training(batch.dst, id_vectors, hq_input)
                self.net_d.requires_grad_(True)
                self._update_discriminator(generated, target, batch.region_mask)
                if self.use_cosine_lr_d:
                    self.lr_scheduler_d.step()
                with torch.no_grad(), autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                    source_identity = self._reference_identity(id_vectors, batch.identity_faces, hq_input, batch.theta_restore if self.geometry_augmentation_enabled else None, target=target, region_mask=batch.region_mask)
                geometry_reference = self._geometry_reference(batch.canonical) if self._has_geometry_loss() else batch.canonical
                smirk_reference = self.smirk_reference_forward(geometry_reference) if self.enable_smirk_loss else None
                self.net_d.requires_grad_(False)
                was_training = self.net_d.training
                self.net_d.eval()
                try:
                    for retry in range(MAX_AMP_OVERFLOW_RETRIES):
                        if retry:
                            self.optim_g.zero_grad(set_to_none=True)
                            with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                                generated, target, mask_logits = self._generate_training(batch.dst, id_vectors, hq_input)
                        with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                            restore_grid = self._make_geometry_restore_grid(batch.theta_restore, batch.dst) if self.geometry_augmentation_enabled and self._has_geometry_loss() else None
                            g_loss = self._generator_loss(
                                generated, target, geometry_reference, batch.theta_restore, batch.same_mask,
                                source_identity, restore_grid, batch.gate, smirk_reference, batch.weights,
                                mask_logits, batch.mask_teacher, hq_input=hq_input, region_mask=batch.region_mask,
                            )
                        if _scaled_backward_step(g_loss, self.optim_g, self.scaler_g):
                            break
                    else:
                        raise FloatingPointError("Generator FP16 overflow retries exhausted")
                finally:
                    self.net_d.train(was_training)
                if self.use_cosine_lr_g:
                    self.lr_scheduler_g.step()
                self.update_ema()
                self._completed_step += 1
                self._step_in_progress = False
                self.flush_logs()
                if batch.region_mask is not None and self.completed_step % self.log_interval == 0:
                    # These counters already live on the CPU; avoid a needless
                    # H2D/D2H round trip through the asynchronous GPU logger.
                    self.io.submit_metrics(
                        self.completed_step,
                        ("loss_region_rejected_ratio", "loss_region_prefetch_wait_ratio"),
                        [self._region_rejected / self._region_seen,
                         getattr(self, "_region_prefetch_waits", 0) / max(1, getattr(self, "_region_gpu_candidates", 0))],
                    )
                progress.update(1)
                if self._stop_requested:
                    raise KeyboardInterrupt
                if self.completed_step % self.checkpoint_save_every == 0:
                    self._checkpoint_due = True
                if self._checkpoint_due:
                    self._checkpoint_due = not self.save_ckpt()
                # The current step is safe and any due checkpoint takes priority.
                # Only then stage the next candidate on its producer stream.
                self._prefetch_region_candidate()
                if self.completed_step % self.sample_save_every == 0:
                    if not self.io.can_submit_sample():
                        self.io.warn("preview-queue", "外围 I/O 队列忙，跳过 step=%d 的预览计算", self.completed_step)
                        continue
                    try:
                        self._save_sample(sample_ref, batch.training_batch, sample_gate, batch.gate, sample_weights, batch.weights, sample_region_mask, batch.region_mask)
                    except torch.cuda.OutOfMemoryError as error:
                        _LOG.warning("预览 step=%d 显存不足，跳过本次样本：%s", self.completed_step, error)
                        torch.cuda.empty_cache()
                    except (OSError, MemoryError, ValueError) as error:
                        _LOG.warning("预览 step=%d 生成失败，跳过：%s", self.completed_step, error)


def _best_effort_metadata(paths: RunPaths, **changes: Any) -> None:
    try:
        update_metadata(paths, **changes)
    except Exception:  # noqa: BLE001
        _LOG.exception("更新 run 元数据失败（保留训练退出状态）")


def _finish_metadata(trainer: Trainer | None, paths: RunPaths, **changes: Any) -> None:
    if trainer is not None and hasattr(trainer, "io"):
        if not trainer.io.submit_metadata(**changes):
            _LOG.warning("run 状态未能排队写入：%s", changes)
    else:
        _best_effort_metadata(paths, **changes)


def _save_exit_checkpoint(trainer: Trainer | None, reason: str, *, announce_queued: bool = False) -> None:
    if trainer is None or not trainer.can_save_checkpoint:
        return
    try:
        if trainer.save_ckpt(wait=True):
            if announce_queued:
                _LOG.info("Queued interrupted checkpoint: %d", trainer.completed_step)
        else:
            _LOG.error("%s时无法排队保存最新检查点", reason)
    except Exception:  # noqa: BLE001
        _LOG.exception("%s检查点创建失败", reason)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SwapFace 单阶段生成器训练")
    sub = parser.add_subparsers(dest="command", required=True)

    p_new = sub.add_parser("new", help="使用配置新建训练 run")
    p_new.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG_PATH)
    p_new.add_argument("--name", type=str, default=None)
    p_new.add_argument("--runs-root", type=Path, default=None)

    p_resume = sub.add_parser("resume", help="从已有 run 的最新检查点严格恢复")
    p_resume.add_argument("target", type=Path, help="run 目录或最新 checkpoint 路径")
    p_resume.add_argument("--strict-precision", action="store_true")
    p_resume.add_argument("--compile-mode", type=str, default=None, help="覆盖 torch.compile mode（持久化至 metadata）")
    p_resume.add_argument("--compile-module", choices=("true", "false"), default=None, help="覆盖 compile_module（持久化至 metadata）")

    p_branch = sub.add_parser("branch", help="基于已有权重派生新的训练 run")
    p_branch.add_argument("--from", dest="branch_from", type=Path, required=True, help="来源 run 目录或 checkpoint 文件")
    p_branch.add_argument("--config", type=Path, required=True)
    p_branch.add_argument("--name", type=str, default=None)
    p_branch.add_argument("--runs-root", type=Path, default=None)
    p_branch.add_argument("--reset-discriminator", action="store_true")
    p_branch.add_argument("--step", type=int, default=None)

    p_recover = sub.add_parser("recover", help="验证并发布本地恢复检查点，再完整恢复")
    p_recover.add_argument("run_dir", type=Path, help="目标 run 目录")
    p_recover.add_argument("--checkpoint", type=Path, required=True, help="本地恢复检查点路径")
    p_recover.add_argument("--strict-precision", action="store_true")
    p_recover.add_argument("--compile-mode", type=str, default=None, help="覆盖 torch.compile mode（持久化至 metadata）")
    p_recover.add_argument("--compile-module", choices=("true", "false"), default=None, help="覆盖 compile_module（持久化至 metadata）")

    return parser


def _run_with_signal_handling(trainer: Trainer) -> None:
    handled_signals = (signal.SIGINT, signal.SIGTERM)
    previous_handlers = {sig: signal.getsignal(sig) for sig in handled_signals}
    already_interrupted = False

    def on_signal(signum: int, _frame: Any) -> None:
        nonlocal already_interrupted
        if already_interrupted:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
            raise KeyboardInterrupt
        already_interrupted = True
        trainer.request_stop()
        sig_name = signal.Signals(signum).name
        _LOG.info("收到 %s；将在完整 step 结束后保存 checkpoint", sig_name)

    for sig in handled_signals:
        signal.signal(sig, on_signal)
    try:
        trainer.train()
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def main() -> None:
    logging.basicConfig(format="%(levelname)s %(message)s")
    _LOG.setLevel(logging.INFO)
    _configure_training_runtime()
    parser = build_parser()
    args = parser.parse_args()

    command: str = args.command
    is_resume = command in ("resume", "recover")
    is_recovery = command == "recover"
    is_branch = command == "branch"

    if is_branch and args.step is not None and args.step < 0:
        parser.error("--step must be nonnegative")
    if is_recovery and not args.run_dir.is_dir():
        parser.error("recover requires an existing RUN_DIRECTORY")

    checkpoint: Path | None = None
    preloaded: dict[str, Any] | None = None
    recovery_digest: bytes | None = None
    repair_latest = False
    checkpoint_mode: Literal["resume", "branch"] = "resume"
    resolved: dict[str, Any] = {}

    if is_recovery:
        paths, checkpoint = RunPaths.from_root(args.run_dir), args.checkpoint.resolve()
    elif command == "resume":
        paths = resolve_resume_paths(args.target)
    elif is_branch:
        checkpoint = resolve_branch_target(args.branch_from)
        resolved = load_train_config(args.config)
        preloaded, parent = _load_branch_checkpoint(checkpoint, reset_discriminator=args.reset_discriminator)
        paths = create_run(args.runs_root or DEFAULT_RUNS_ROOT, args.config, resolved, name=args.name, parent=parent)
        checkpoint_mode = "branch"
    else:
        resolved = load_train_config(args.config)
        paths = create_run(args.runs_root or DEFAULT_RUNS_ROOT, args.config, resolved, name=args.name)

    with RunLock(paths) as run_lock:
        metadata = load_metadata(paths)
        train_updates: dict[str, str | bool] = {}
        allowed_hashes: tuple[str, ...] = ()
        if is_resume:
            if not is_recovery:
                _, checkpoint = resolve_resume_target(args.target)
                repair_latest = latest_checkpoint_name(paths) != checkpoint.name
            resolved = _load_run_config(paths)
            allowed_hashes = (metadata["config_sha256"], *metadata.get("prior_config_sha256", []))
            if is_recovery:
                assert checkpoint is not None
                preloaded, recovery_digest = _prepare_recovery_checkpoint(paths, checkpoint, run_id=metadata["run_id"], allowed_hashes=allowed_hashes)
            elif repair_latest:
                assert checkpoint is not None
                preloaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
                _validate_recovery_payload(preloaded, run_id=metadata["run_id"], allowed_hashes=allowed_hashes)
                if preloaded["step"] != checkpoint_step_from_name(checkpoint.name):
                    raise ValueError("recovery checkpoint step does not match filename")
                _LOG.warning("发现 latest 未发布的正式检查点 %s，将在完整恢复验证后修复指针", checkpoint.name)
            requested = {
                "compile_mode": args.compile_mode,
                "compile_module": None if args.compile_module is None else args.compile_module == "true",
            }
            train_updates = {key: value for key, value in requested.items() if value is not None and value != resolved["train"][key]}
            if train_updates:
                resolved = copy.deepcopy(resolved)
                resolved["train"].update(train_updates)

        update_metadata(paths, status="running", error=None)
        trainer: Trainer | None = None
        try:
            trainer = Trainer(
                resolved,
                run_dir=paths.root,
                checkpoint_path=checkpoint,
                run_id=metadata["run_id"],
                resolved_config_sha256=config_sha256(resolved),
                strict_precision_resume=getattr(args, "strict_precision", False),
                checkpoint_mode=checkpoint_mode,
                preloaded_checkpoint=preloaded,
                reset_discriminator=getattr(args, "reset_discriminator", False),
                start_step=getattr(args, "step", None),
                allowed_resume_config_hashes=allowed_hashes,
                run_lock=run_lock,
            )
            if is_recovery:
                assert checkpoint is not None and preloaded is not None and recovery_digest is not None
                _publish_recovery_checkpoint(paths, checkpoint, preloaded["step"], recovery_digest)
            elif repair_latest:
                assert checkpoint is not None
                write_latest(paths, checkpoint)
                _LOG.warning("已恢复正式检查点并修复 latest：%s", checkpoint.name)
            if train_updates:
                update_run_train_options(paths, resolved, train_updates)
                train_updates = {}  # 配置提交后才能保存使用新哈希的退出检查点。
            if is_branch:
                parent = dict(metadata["parent"])
                parent["discriminator"] = trainer.branch_discriminator_state
                update_metadata(paths, parent=parent)
                _LOG.info("Branch Discriminator: %s", trainer.branch_discriminator_state)
            _run_with_signal_handling(trainer)
        except KeyboardInterrupt:
            if not train_updates:
                _save_exit_checkpoint(trainer, "中断", announce_queued=True)
            _finish_metadata(trainer, paths, status="interrupted")
            raise SystemExit(130) from None
        except BaseException as exc:
            if not train_updates:
                if isinstance(exc, OSError):
                    _save_exit_checkpoint(trainer, "外部 I/O 故障终止")
                elif isinstance(exc, FaceRegionBatchError):
                    _save_exit_checkpoint(trainer, "有效面部样本不足终止")
            _finish_metadata(trainer, paths, status="failed", error={"type": type(exc).__name__, "message": str(exc)})
            raise
        else:
            _finish_metadata(trainer, paths, status="completed")
        finally:
            if trainer is not None:
                original_error = sys.exc_info()[0] is not None
                try:
                    complete = trainer.close_logs()
                    if complete is False and not original_error:
                        raise RuntimeError("training checkpoint I/O did not finish")
                except Exception:
                    if not original_error:
                        raise
                    _LOG.exception("训练结束清理失败（保留原始异常）")


if __name__ == "__main__":
    main()
