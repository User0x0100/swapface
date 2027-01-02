"""训练实验配置协议（Pydantic v2）：严格 Schema 校验、强类型模型与唯一 canonical config。"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_serializer, model_validator

from losses import MIN_IDENTITY_TRANSITION_WIDTH, gaussian_blur_parameters, get_vgg_layer_names
from misc.models.face_mask import FACE_PARSING_NUM_CLASSES
from misc.models.id_encoder import IDEncoderProvider
from models.discriminator import INSTANCE_NORM_RESIDUAL_MIN_RESOLUTION, DiscriminatorType

from .contracts import (
    DatasetLayout,
    FaceAlignment,
    ImageDecoderBackend,
    MaskGuidanceInterpolation,
    Precision,
    PyStartMethod,
    ReconstructionScope,
    SchedulerType,
    SkipMode,
    TargetInjectMode,
)

DEFAULT_GENERATOR_ID_ENCODER_PROVIDER = IDEncoderProvider.BLENDFACE
DEFAULT_IDENTITY_LOSS_PROVIDER = IDEncoderProvider.MS1MV3_ARCFACE_R50_FP16
DATALOADER_RANGE_KEYS = ("rotation_range", "scale_factor_range", "tx_range", "ty_range")

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
UnitFloat = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
PositiveInt = Annotated[int, Field(ge=1)]


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value.bit_count() == 1


def _validate_provider(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"provider 必须为字符串，实际为 {type(value).__name__}")
    try:
        return IDEncoderProvider[value].name
    except KeyError as exc:
        supported = ", ".join(provider.name for provider in IDEncoderProvider)
        raise ValueError(f"provider={value!r} 无效，可选：{supported}") from exc


def _validate_range(value: object, *, positive: bool = False) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("范围必须为包含两个数值的数组")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"范围端点必须为数值，实际为 {type(item).__name__}")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"范围端点必须为有限值，实际为 {number}")
        result.append(number)
    low, high = result
    if low > high:
        raise ValueError(f"范围必须按从小到大排列，实际为 [{low}, {high}]")
    if positive and low <= 0.0:
        raise ValueError(f"范围必须为正数范围，实际为 [{low}, {high}]")
    return result


def _validate_unique_indices(value: list[int], max_index: int, name: str) -> list[int]:
    if any(i < 0 or i > max_index for i in value) or len(set(value)) != len(value):
        raise ValueError(f"{name} must be unique integer indices in [0,{max_index}]")
    return sorted(value)


def _parse_enum[E: StrEnum](enum_cls: type[E], value: object, name: str, *, lower: bool = False) -> object:
    if isinstance(value, str):
        raw = value.lower() if lower else value
        try:
            return enum_cls(raw)
        except ValueError as exc:
            supported = "、".join(item.value for item in enum_cls)
            raise ValueError(f"{name}={value!r} 无效，可选：{supported}") from exc
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TrainSection(_StrictModel):
    batch_size: PositiveInt = 16
    precision: Precision
    device: str = Field(default="cuda", min_length=1)
    compile_module: bool = True
    compile_mode: str = "max-autotune-no-cudagraphs"
    log_interval: PositiveInt = 10
    sample_save_every: PositiveInt = 1000
    checkpoint_save_every: PositiveInt = 10000

    @field_validator("precision", mode="before")
    @classmethod
    def _parse_precision(cls, value: object) -> Precision:
        return _parse_enum(Precision, value, "train.precision", lower=True)


class OptimizerStageConfig(_StrictModel):
    lr: Annotated[float, Field(ge=1e-30, allow_inf_nan=False)] = 1e-4


class OptimizerConfig(_StrictModel):
    generator: OptimizerStageConfig = Field(default_factory=OptimizerStageConfig)
    discriminator: OptimizerStageConfig = Field(default_factory=OptimizerStageConfig)


class SchedulerStageConfig(_StrictModel):
    type: SchedulerType = SchedulerType.NONE
    t_max: PositiveInt = 20000
    min_lr_ratio: UnitFloat = 0.1

    @field_validator("type", mode="before")
    @classmethod
    def _parse_type(cls, value: object) -> SchedulerType:
        return _parse_enum(SchedulerType, value, "scheduler.type", lower=True)


class SchedulerConfig(_StrictModel):
    generator: SchedulerStageConfig = Field(default_factory=SchedulerStageConfig)
    discriminator: SchedulerStageConfig = Field(default_factory=SchedulerStageConfig)


class IdentitySection(_StrictModel):
    provider: str = DEFAULT_GENERATOR_ID_ENCODER_PROVIDER.name

    @field_validator("provider", mode="before")
    @classmethod
    def _check_provider(cls, value: object) -> str:
        return _validate_provider(value)


class GanLossConfig(_StrictModel):
    weight: NonNegativeFloat = 1.0


class IdentityLossConfig(_StrictModel):
    provider: str = DEFAULT_IDENTITY_LOSS_PROVIDER.name
    weight: NonNegativeFloat = 10.0
    exclude_parsing_labels: list[int] = Field(default_factory=list)
    min_similarity: Annotated[float, Field(ge=-1.0, le=1.0, allow_inf_nan=False)] | None = None
    transition_width: Annotated[float, Field(ge=MIN_IDENTITY_TRANSITION_WIDTH, allow_inf_nan=False)] | None = None

    @field_validator("provider", mode="before")
    @classmethod
    def _check_provider(cls, value: object) -> str:
        return _validate_provider(value)

    @field_validator("exclude_parsing_labels")
    @classmethod
    def _check_labels(cls, value: list[int]) -> list[int]:
        return _validate_unique_indices(value, FACE_PARSING_NUM_CLASSES - 1, "loss.identity.exclude_parsing_labels")

    @model_validator(mode="after")
    def _check_similarity_threshold(self) -> IdentityLossConfig:
        if self.min_similarity is None:
            if self.transition_width is not None:
                raise ValueError("loss.identity.transition_width 要求同时提供 min_similarity")
        elif self.transition_width is None:
            self.transition_width = 0.03
        return self


class R1LossConfig(_StrictModel):
    enable: bool = True
    interval: PositiveInt = 16
    gamma: NonNegativeFloat = 10.0


class WfmLossConfig(_StrictModel):
    enable: bool = False
    weights: dict[str, NonNegativeFloat] = Field(default_factory=lambda: {"0": 0.5, "1": 1.0, "2": 1.0, "3": 1.0})

    @field_validator("weights", mode="before")
    @classmethod
    def _check_weight_keys(cls, value: object) -> object:
        if not isinstance(value, dict):
            raise TypeError("[loss.wfm.weights] 必须为非空表/对象")
        normalized: dict[str, object] = {}
        for raw_index, raw_weight in value.items():
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"loss.wfm.weights 的层索引必须为非负整数，实际为 {raw_index!r}") from exc
            if index < 0 or str(index) != str(raw_index):
                raise ValueError(f"loss.wfm.weights 的层索引必须为规范非负整数，实际为 {raw_index!r}")
            normalized[str(index)] = raw_weight
        return normalized

    @model_validator(mode="after")
    def _check_non_empty_when_enabled(self) -> WfmLossConfig:
        if self.enable and not self.weights:
            raise ValueError("[loss.wfm.weights] 必须为非空表/对象")
        return self


class MaskLossConfig(_StrictModel):
    weight: NonNegativeFloat = 1.0


class LossRegionConfig(_StrictModel):
    mode: Literal["full", "face"] = "full"


class GazeLossConfig(_StrictModel):
    enable: bool = False
    weight: NonNegativeFloat = 1.0
    distribution_weight: NonNegativeFloat = 0.1
    confidence_weighted: bool = True


class SmirkLossConfig(_StrictModel):
    enable: bool = False
    pose_weight: NonNegativeFloat = 1.0
    expression_weight: NonNegativeFloat = 1.0
    jaw_weight: NonNegativeFloat = 1.0
    eyelid_weight: NonNegativeFloat = 1.0


class ReconstructionLossConfig(_StrictModel):
    scope: ReconstructionScope = ReconstructionScope.SAME

    @field_validator("scope", mode="before")
    @classmethod
    def _parse_scope(cls, value: object) -> ReconstructionScope:
        return _parse_enum(ReconstructionScope, value, "loss.reconstruction.scope")


class L1LossConfig(_StrictModel):
    enable: bool = True
    weight: NonNegativeFloat = 10.0
    gaussian_blur: Annotated[int, Field(ge=0)] = 0


class VggLossConfig(_StrictModel):
    enable: bool = True
    weights: dict[str, NonNegativeFloat] = Field(default_factory=lambda: {"conv1_2": 2.5, "conv2_2": 2.5, "conv3_3": 2.5, "conv4_3": 2.5})

    @model_validator(mode="after")
    def _check_non_empty_when_enabled(self) -> VggLossConfig:
        if self.enable and not self.weights:
            raise ValueError("[loss.vgg.weights] 必须为非空表/对象")
        return self


class LossSection(_StrictModel):
    gan: GanLossConfig = Field(default_factory=GanLossConfig)
    identity: IdentityLossConfig = Field(default_factory=IdentityLossConfig)
    r1: R1LossConfig = Field(default_factory=R1LossConfig)
    wfm: WfmLossConfig = Field(default_factory=WfmLossConfig)
    mask: MaskLossConfig | None = None
    region: LossRegionConfig = Field(default_factory=LossRegionConfig)
    gaze: GazeLossConfig = Field(default_factory=GazeLossConfig)
    smirk: SmirkLossConfig = Field(default_factory=SmirkLossConfig)
    reconstruction: ReconstructionLossConfig = Field(default_factory=ReconstructionLossConfig)
    l1: L1LossConfig = Field(default_factory=L1LossConfig)
    vgg: VggLossConfig = Field(default_factory=VggLossConfig)


class InSwapperGeneratorConfig(_StrictModel):
    type: Literal["inswapper"] = "inswapper"
    img_resolution: PositiveInt = 128
    id_dim: PositiveInt = 512
    latent_resolution: PositiveInt = 32
    num_latent: PositiveInt = 6
    base_ch: Annotated[int, Field(ge=2)] = 64
    max_ch: Annotated[int, Field(ge=2)] = 256
    skip_mode: SkipMode = SkipMode.CAT
    skip_layers: list[int] = Field(default_factory=list)

    @field_validator("skip_mode", mode="before")
    @classmethod
    def _parse_skip_mode(cls, value: object) -> SkipMode:
        return _parse_enum(SkipMode, value, "generator.skip_mode")

    @field_validator("skip_layers", mode="before")
    @classmethod
    def _coerce_tuple(cls, value: object) -> object:
        return list(value) if isinstance(value, tuple) else value

    @model_validator(mode="after")
    def _check_geometry(self) -> InSwapperGeneratorConfig:
        if not (4 <= self.img_resolution <= 1024 and _is_power_of_two(self.img_resolution)):
            raise ValueError("generator.img_resolution must be a power of 2 in [4,1024]")
        if self.max_ch < self.base_ch:
            raise ValueError("generator.base_ch/max_ch invalid")
        if self.latent_resolution < 2 or self.latent_resolution >= self.img_resolution or self.img_resolution % self.latent_resolution or not _is_power_of_two(self.img_resolution // self.latent_resolution):
            raise ValueError("generator.latent_resolution must be >= 2 and img_resolution / latent_resolution must be a power of 2 >= 2")
        max_layer = (self.img_resolution // self.latent_resolution).bit_length() - 2
        self.skip_layers = _validate_unique_indices(self.skip_layers, max_layer, "generator.skip_layers")
        return self


class DFMGeneratorConfig(_StrictModel):
    type: Literal["dfm"] = "dfm"
    architecture: Literal["classic", "residual"] = "classic"
    img_resolution: PositiveInt = 512
    id_dim: Literal[512] = 512
    bottleneck_resolution: PositiveInt = 8
    bottleneck_channels: PositiveInt = 64
    bottleneck_dim: PositiveInt = 1024
    base_ch: Annotated[int, Field(ge=2)] = 64
    max_ch: Annotated[int, Field(ge=2)] = 256

    @model_serializer(mode="wrap")
    def _canonical(self, handler):
        result = handler(self)
        # Absent in existing immutable run configs and their resume hashes.
        if self.architecture == "classic":
            result.pop("architecture", None)
        return result

    @model_validator(mode="after")
    def _check_geometry(self) -> DFMGeneratorConfig:
        if not (4 <= self.img_resolution <= 1024 and _is_power_of_two(self.img_resolution)):
            raise ValueError("generator.img_resolution must be a power of 2 in [4,1024]")
        if self.max_ch < self.base_ch or self.bottleneck_channels > self.max_ch:
            raise ValueError("generator.base_ch/max_ch/bottleneck_channels invalid")
        r = self.bottleneck_resolution
        if r < 2 or r >= self.img_resolution or self.img_resolution % r or not _is_power_of_two(self.img_resolution // r):
            raise ValueError("generator.bottleneck_resolution must be >= 2 and img_resolution / bottleneck_resolution must be a power of 2 >= 2")
        return self


class StyleGAN2GeneratorConfig(_StrictModel):
    type: Literal["stylegan2"] = "stylegan2"
    img_resolution: PositiveInt = 512
    id_dim: PositiveInt = 512
    w_dim: PositiveInt = 512
    mapping_layers: PositiveInt = 8
    start_resolution: PositiveInt = 4
    channels: list[PositiveInt] = Field(default_factory=lambda: [128, 512])
    target_inject_mode: TargetInjectMode = TargetInjectMode.CONCAT
    target_inject_layers: list[int] | None = None
    mask_enabled: bool = False
    mask_noise_blank_level: Annotated[int, Field(ge=-1)] = 9
    mask_guidance_epsilon: Annotated[float, Field(ge=1e-8, allow_inf_nan=False)] = 1e-4
    mask_guidance_interpolation: MaskGuidanceInterpolation = MaskGuidanceInterpolation.BILINEAR

    @field_validator("target_inject_mode", mode="before")
    @classmethod
    def _parse_inject_mode(cls, value: object) -> TargetInjectMode:
        return _parse_enum(TargetInjectMode, value, "generator.target_inject_mode")

    @field_validator("mask_guidance_interpolation", mode="before")
    @classmethod
    def _parse_interp(cls, value: object) -> MaskGuidanceInterpolation:
        return _parse_enum(MaskGuidanceInterpolation, value, "generator.mask_guidance_interpolation")

    @field_validator("channels", "target_inject_layers", mode="before")
    @classmethod
    def _coerce_tuple(cls, value: object) -> object:
        return list(value) if isinstance(value, tuple) else value

    @model_validator(mode="after")
    def _check_geometry(self) -> StyleGAN2GeneratorConfig:
        if not (4 <= self.img_resolution <= 1024 and _is_power_of_two(self.img_resolution)):
            raise ValueError("generator.img_resolution must be a power of 2 in [4,1024]")
        if self.start_resolution < 4 or self.start_resolution > self.img_resolution or not _is_power_of_two(self.start_resolution):
            raise ValueError("generator.start_resolution must be power of 2 <= img_resolution")
        if len(self.channels) != 2 or self.channels[0] > self.channels[1]:
            raise ValueError("generator.channels must contain [base_ch,max_ch]")
        max_layer = self.img_resolution.bit_length() - self.start_resolution.bit_length()
        if self.target_inject_layers is None:
            self.target_inject_layers = list(range(max_layer + 1))
        self.target_inject_layers = _validate_unique_indices(self.target_inject_layers, max_layer, "generator.target_inject_layers")
        return self


GeneratorConfig = Annotated[InSwapperGeneratorConfig | DFMGeneratorConfig | StyleGAN2GeneratorConfig, Field(discriminator="type")]


class HQConfig(_StrictModel):
    inswapper_checkpoint: str
    input_resolution: PositiveInt = 128
    img_resolution: PositiveInt = 512
    bottleneck_resolution: PositiveInt = 16
    base_ch: PositiveInt = 8
    max_ch: PositiveInt = 128

    @model_validator(mode="after")
    def _check_hq(self) -> HQConfig:
        if not self.inswapper_checkpoint.strip():
            raise ValueError("[hq].inswapper_checkpoint is required")
        if (
            not all(_is_power_of_two(v) for v in (self.img_resolution, self.input_resolution, self.bottleneck_resolution))
            or not (4 <= self.input_resolution < self.img_resolution <= 1024 and self.bottleneck_resolution < self.img_resolution)
        ):
            raise ValueError("HQRefiner requires power-of-two resolutions, input < output and bottleneck < output")
        if self.base_ch > self.max_ch:
            raise ValueError("hq.base_ch/max_ch invalid")
        return self


class _BaseDiscriminatorConfig(_StrictModel):
    img_resolution: PositiveInt = 128
    base_ch: PositiveInt = 64

    @model_validator(mode="after")
    def _check_resolution(self) -> _BaseDiscriminatorConfig:
        if self.img_resolution < 16 or not _is_power_of_two(self.img_resolution):
            raise ValueError("discriminator.img_resolution must be a power of 2 >= 16")
        return self


class FIRDiscriminatorConfig(_BaseDiscriminatorConfig):
    type: Literal["FIR_MINIBATCH_STD"] = "FIR_MINIBATCH_STD"
    max_ch: PositiveInt = 512
    minibatch_std_group_size: PositiveInt = 4

    @model_validator(mode="after")
    def _check_channels(self) -> FIRDiscriminatorConfig:
        if self.base_ch > self.max_ch:
            raise ValueError("discriminator.base_ch > max_ch")
        return self


class InstanceNormResidualDiscriminatorConfig(_BaseDiscriminatorConfig):
    type: Literal["INSTANCE_NORM_RESIDUAL"] = "INSTANCE_NORM_RESIDUAL"
    max_ch: PositiveInt = 512

    @model_validator(mode="after")
    def _check_channels(self) -> InstanceNormResidualDiscriminatorConfig:
        if self.base_ch > self.max_ch:
            raise ValueError("discriminator.base_ch > max_ch")
        return self


class UNetDiscriminatorConfig(_BaseDiscriminatorConfig):
    type: Literal["UNET"] = "UNET"
    skip_connection: bool = True


DiscriminatorConfig = Annotated[
    FIRDiscriminatorConfig | InstanceNormResidualDiscriminatorConfig | UNetDiscriminatorConfig,
    Field(discriminator="type"),
]


class ImageSourceConfig(_StrictModel):
    path: str = Field(min_length=1)
    adjustment: FiniteFloat = 0.0
    alignment: FaceAlignment = FaceAlignment.FFHQ
    layout: DatasetLayout = DatasetLayout.FLAT

    @field_validator("alignment", mode="before")
    @classmethod
    def _parse_alignment(cls, value: object) -> FaceAlignment:
        return _parse_enum(FaceAlignment, value, "alignment")

    @field_validator("layout", mode="before")
    @classmethod
    def _parse_layout(cls, value: object) -> DatasetLayout:
        return _parse_enum(DatasetLayout, value, "layout")


class DataLoaderConfig(_StrictModel):
    num_threads: PositiveInt = 16
    prefetch_queue_depth: PositiveInt = 4
    py_num_workers: Annotated[int, Field(ge=0)] = 8
    py_start_method: PyStartMethod = PyStartMethod.SPAWN
    reader_prefetch_queue_depth: PositiveInt = 2
    decoder_backend: ImageDecoderBackend = ImageDecoderBackend.MIXED
    decoder_hw_load: UnitFloat = 0.75

    @field_validator("py_start_method", mode="before")
    @classmethod
    def _parse_start_method(cls, value: object) -> PyStartMethod:
        return _parse_enum(PyStartMethod, value, "data.loader.py_start_method")

    @field_validator("decoder_backend", mode="before")
    @classmethod
    def _parse_decoder_backend(cls, value: object) -> ImageDecoderBackend:
        return _parse_enum(ImageDecoderBackend, value, "data.loader.decoder_backend")


class DataAugmentationConfig(_StrictModel):
    brightness: NonNegativeFloat = 0.2
    contrast: NonNegativeFloat = 0.2
    saturation: NonNegativeFloat = 0.2
    flip_prob: UnitFloat = 0.5
    rotation_range: list[float] = Field(default_factory=lambda: [-10.0, 10.0])
    scale_factor_range: list[float] = Field(default_factory=lambda: [1.0 / 1.3, 1.25])
    tx_range: list[float] = Field(default_factory=lambda: [-0.15, 0.15])
    ty_range: list[float] = Field(default_factory=lambda: [-0.15, 0.15])

    @field_validator("rotation_range", "tx_range", "ty_range", mode="before")
    @classmethod
    def _check_range(cls, value: object) -> list[float]:
        return _validate_range(value, positive=False)

    @field_validator("scale_factor_range", mode="before")
    @classmethod
    def _check_positive_range(cls, value: object) -> list[float]:
        return _validate_range(value, positive=True)


class DataSamplingConfig(_StrictModel):
    same_prob: UnitFloat = 0.2
    cross_view_prob: UnitFloat | None = None


class OcclusionConfig(_StrictModel):
    prob: UnitFloat = 0.0
    assets_dir: str = ""
    size_range_pct: list[float] = Field(default_factory=lambda: [40.0, 90.0])
    center_x_range_pct: list[float] = Field(default_factory=lambda: [-15.0, 15.0])
    center_y_range_pct: list[float] = Field(default_factory=lambda: [-15.0, 15.0])
    rotation_range_deg: list[float] = Field(default_factory=lambda: [-40.0, 40.0])

    @field_validator("size_range_pct", mode="before")
    @classmethod
    def _check_size_range(cls, value: object) -> list[float]:
        return _validate_range(value, positive=True)

    @field_validator("center_x_range_pct", "center_y_range_pct", "rotation_range_deg", mode="before")
    @classmethod
    def _check_other_ranges(cls, value: object) -> list[float]:
        return _validate_range(value, positive=False)


class DataSection(_StrictModel):
    alignment: FaceAlignment = FaceAlignment.FFHQ
    loader: DataLoaderConfig = Field(default_factory=DataLoaderConfig)
    augmentation: DataAugmentationConfig = Field(default_factory=DataAugmentationConfig)
    sampling: DataSamplingConfig = Field(default_factory=DataSamplingConfig)
    occlusion: OcclusionConfig | None = None
    src: list[ImageSourceConfig] = Field(min_length=1)
    dst: list[ImageSourceConfig] = Field(min_length=1)

    @field_validator("alignment", mode="before")
    @classmethod
    def _parse_alignment(cls, value: object) -> FaceAlignment:
        return _parse_enum(FaceAlignment, value, "data.alignment")

    @model_validator(mode="after")
    def _check_sources_and_sampling(self) -> DataSection:
        if any(entry.alignment != FaceAlignment.FFHQ for entry in self.dst):
            raise ValueError("data.dst 仅支持 ffhq 对齐；arcface 仅用于 source identity")
        has_identity_dst = any(entry.layout == DatasetLayout.IDENTITY for entry in self.dst)
        if has_identity_dst:
            if self.sampling.cross_view_prob is None:
                self.sampling.cross_view_prob = 0.75
        elif self.sampling.cross_view_prob is not None:
            raise ValueError("[data.sampling] 包含未知字段：['cross_view_prob']")
        return self


def _normalize_discriminator_type_name(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"discriminator.type 必须为字符串，实际为 {type(value).__name__}")
    try:
        return DiscriminatorType[value].name
    except KeyError:
        try:
            return DiscriminatorType(value.lower()).name
        except ValueError as exc:
            supported = ", ".join(item.name for item in DiscriminatorType)
            raise ValueError(f"discriminator.type={value!r} 无效，可选：{supported}") from exc


def _prepare_generator_raw(raw: object) -> dict[str, Any]:
    if raw is None:
        return {"type": "inswapper"}
    if not isinstance(raw, dict):
        raise TypeError("[generator] 必须为表/对象")
    copied = dict(raw)
    copied.setdefault("type", "inswapper")
    return copied


def _prepare_discriminator_raw(raw: object) -> dict[str, Any]:
    if raw is None:
        return {"type": DiscriminatorType.FIR_MINIBATCH_STD.name}
    if not isinstance(raw, dict):
        raise TypeError("[discriminator] 必须为表/对象")
    copied = dict(raw)
    copied["type"] = _normalize_discriminator_type_name(copied.get("type", DiscriminatorType.FIR_MINIBATCH_STD.name))
    return copied


class TrainConfig(_StrictModel):
    train: TrainSection
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    identity: IdentitySection = Field(default_factory=IdentitySection)
    loss: LossSection = Field(default_factory=LossSection)
    data: DataSection
    generator: GeneratorConfig = Field(default_factory=InSwapperGeneratorConfig)
    discriminator: DiscriminatorConfig = Field(default_factory=FIRDiscriminatorConfig)
    hq: HQConfig | None = None

    @field_validator("generator", mode="before")
    @classmethod
    def _prep_generator(cls, value: object) -> dict[str, Any]:
        return _prepare_generator_raw(value)

    @field_validator("discriminator", mode="before")
    @classmethod
    def _prep_discriminator(cls, value: object) -> dict[str, Any]:
        return _prepare_discriminator_raw(value)

    @model_validator(mode="after")
    def _validate_cross_sections(self) -> TrainConfig:
        resolution = self.hq.img_resolution if self.hq is not None else self.generator.img_resolution
        if "img_resolution" not in self.discriminator.model_fields_set:
            # Resolve the dependent default at the training-config boundary.
            # Revalidate so the inherited resolution satisfies the D geometry.
            self.discriminator = type(self.discriminator).model_validate(
                self.discriminator.model_dump() | {"img_resolution": resolution}
            )
        mask_enabled = self.hq is None and isinstance(self.generator, StyleGAN2GeneratorConfig) and self.generator.mask_enabled
        if mask_enabled:
            if self.loss.mask is None:
                self.loss.mask = MaskLossConfig()
        elif self.loss.mask is not None:
            raise ValueError("[loss] 包含未知字段：['mask']")

        loss_resolution = self.hq.input_resolution if self.hq is not None else resolution
        if self.loss.l1.gaussian_blur:
            gaussian_blur_parameters(loss_resolution, self.loss.l1.gaussian_blur)

        if self.loss.vgg.enable:
            layers = get_vgg_layer_names("vgg19")
            requested = self.loss.vgg.weights
            unknown = set(requested) - set(layers)
            if unknown:
                raise ValueError(f"loss.vgg.weights contains unknown VGG19 layers: {sorted(unknown)}")
            deepest = max(layers.index(name) for name in requested)
            min_resolution = 2 ** sum(name.startswith("pool") for name in layers[: deepest + 1])
            if loss_resolution < min_resolution:
                raise ValueError(f"loss.vgg requires resolution >= {min_resolution}, got {loss_resolution}")

        if self.discriminator.img_resolution != resolution:
            expected_field = "hq.img_resolution" if self.hq is not None else "generator.img_resolution"
            raise ValueError(f"discriminator.img_resolution must match {expected_field}")

        if isinstance(self.discriminator, UNetDiscriminatorConfig):
            self.loss.r1.enable = False
            feature_count = 4
        elif isinstance(self.discriminator, FIRDiscriminatorConfig):
            if self.train.batch_size % self.discriminator.minibatch_std_group_size:
                raise ValueError("train.batch_size must be divisible by discriminator.minibatch_std_group_size")
            feature_count = int(math.log2(resolution)) - 2
        else:
            feature_count = int(math.log2(resolution // INSTANCE_NORM_RESIDUAL_MIN_RESOLUTION))

        if self.loss.wfm.enable and max(map(int, self.loss.wfm.weights), default=-1) >= feature_count:
            raise ValueError("loss.wfm.weights exceeds discriminator feature count")
        return self

    def to_canonical_dict(self) -> dict[str, Any]:
        """导出与历史 canonical config 哈希格式完全一致的纯 JSON 字典。"""
        dumped = self.model_dump(mode="json")
        # 省略未启用的可选段，保持最小 canonical 表达。
        if dumped["hq"] is None:
            dumped.pop("hq")
        if dumped["loss"]["mask"] is None:
            dumped["loss"].pop("mask")
        if dumped["loss"]["region"]["mode"] == "full":
            dumped["loss"].pop("region")
        if dumped["loss"]["identity"]["min_similarity"] is None:
            dumped["loss"]["identity"].pop("min_similarity")
            dumped["loss"]["identity"].pop("transition_width")
        if dumped["data"]["occlusion"] is None:
            dumped["data"].pop("occlusion")
        if dumped["data"]["sampling"]["cross_view_prob"] is None:
            dumped["data"]["sampling"].pop("cross_view_prob")
        for key in ("src", "dst"):
            for entry in dumped["data"][key]:
                if entry["layout"] == DatasetLayout.FLAT.value:
                    entry.pop("layout")
        return dumped


def _validate_model[T: BaseModel](model_cls: type[T], data: object) -> T:
    try:
        return model_cls.model_validate(data)
    except ValidationError as exc:
        extra_fields = [
            ".".join(str(part) for part in error["loc"])
            for error in exc.errors()
            if error["type"] == "extra_forbidden"
        ]
        if extra_fields:
            raise ValueError(f"配置包含未知字段：{extra_fields}\n{exc}") from exc
        raise


def resolve_generator_config(config: dict[str, Any]) -> dict[str, Any]:
    """校验并展开 ``[generator]`` 子配置。"""
    raw = _prepare_generator_raw(config.get("generator"))
    if raw["type"] == "inswapper":
        return _validate_model(InSwapperGeneratorConfig, raw).model_dump(mode="json")
    if raw["type"] == "dfm":
        return _validate_model(DFMGeneratorConfig, raw).model_dump(mode="json")
    if raw["type"] == "stylegan2":
        return _validate_model(StyleGAN2GeneratorConfig, raw).model_dump(mode="json")
    raise ValueError("generator.type only supports inswapper/dfm/stylegan2")


def resolve_discriminator_config(config: dict[str, Any]) -> dict[str, Any]:
    """校验并展开 ``[discriminator]`` 子配置。"""
    raw = _prepare_discriminator_raw(config.get("discriminator"))
    kind = raw["type"]
    if kind == DiscriminatorType.UNET.name:
        return _validate_model(UNetDiscriminatorConfig, raw).model_dump(mode="json")
    if kind == DiscriminatorType.FIR_MINIBATCH_STD.name:
        return _validate_model(FIRDiscriminatorConfig, raw).model_dump(mode="json")
    return _validate_model(InstanceNormResidualDiscriminatorConfig, raw).model_dump(mode="json")


# 兼容旧内部测试直接引用。
_normalize_generator = resolve_generator_config
_normalize_discriminator = resolve_discriminator_config


def resolve_train_config_model(config: dict[str, Any]) -> TrainConfig:
    """严格校验配置并返回强类型 ``TrainConfig`` 对象。"""
    if not isinstance(config, dict):
        raise TypeError("配置根节点必须为表/对象")
    return _validate_model(TrainConfig, config)


def resolve_train_config(config: dict[str, Any]) -> dict[str, Any]:
    """严格校验配置并展开默认值，得到唯一 canonical config 字典。"""
    return resolve_train_config_model(config).to_canonical_dict()


def load_train_config_model(path: str | Path) -> TrainConfig:
    """读取用户 TOML 并返回强类型 ``TrainConfig`` 对象。"""
    with Path(path).open("rb") as file:
        raw_config = tomllib.load(file)
    return resolve_train_config_model(raw_config)


def load_train_config(path: str | Path) -> dict[str, Any]:
    """读取用户 TOML 并返回唯一 canonical config 字典。"""
    return load_train_config_model(path).to_canonical_dict()


# 单一真相源导出的默认配置视图（供测试与工具引用）。
DEFAULT_LOSS_CONFIG: dict[str, Any] = {
    **LossSection().model_dump(mode="json", exclude={"mask"}),
    "mask": MaskLossConfig().model_dump(mode="json"),
}
DEFAULT_LOSS_CONFIG["identity"].pop("min_similarity", None)
DEFAULT_LOSS_CONFIG["identity"].pop("transition_width", None)

DEFAULT_DATA_CONFIG: dict[str, Any] = {
    "loader": DataLoaderConfig().model_dump(mode="json"),
    "augmentation": DataAugmentationConfig().model_dump(mode="json"),
    "sampling": {"same_prob": DataSamplingConfig().same_prob},
}
DEFAULT_OCCLUSION_CONFIG: dict[str, Any] = OcclusionConfig().model_dump(mode="json")

_CONFIG_SECTION_ORDER: tuple[str, ...] = (
    "train",
    "hq",
    "generator",
    "discriminator",
    "identity",
    "optimizer",
    "scheduler",
    "loss",
    "data",
)
_INLINE_SECTION_NAMES = frozenset({"optimizer", "scheduler", "loss"})
_DATASET_LIST_KEYS = frozenset({"src", "dst"})
_DATASET_META_ORDER: tuple[str, ...] = ("alignment", "adjustment", "layout")
_MAX_INLINE_WIDTH = 120
_MAX_DATASET_PATH_WIDTH = 60


def _ordered_keys(mapping: Mapping[str, Any], preferred: tuple[str, ...] = ()) -> list[str]:
    ordered = [key for key in preferred if key in mapping]
    seen = set(ordered)
    ordered.extend(key for key in mapping if key not in seen)
    return ordered


def _format_inline_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        if value == "":
            return '""'
        if any(ch in value for ch in "\r\n\t") or value != value.strip():
            return repr(value)
        return value
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_inline_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {_format_inline_value(v)}" for k, v in value.items()) + "}"
    return str(value)


def _is_flat_inline_mapping(value: Any) -> bool:
    return isinstance(value, Mapping) and len(value) <= 2 and all(not isinstance(item, Mapping) for item in value.values())


def _is_dataset_entry_list(key: str, value: Any) -> bool:
    return key in _DATASET_LIST_KEYS and isinstance(value, list) and bool(value) and all(isinstance(item, Mapping) and "path" in item for item in value)


def _format_inline_pairs(pairs: list[tuple[str, str]], *, prefix: str, continuation_indent: str) -> list[str]:
    if not pairs:
        return [prefix.rstrip()]
    tokens = [f"{k}={v}" for k, v in pairs]
    lines: list[str] = []
    current = prefix + tokens[0]
    last_index = len(tokens) - 1
    for index, token in enumerate(tokens[1:], start=1):
        candidate = f"{current}, {token}"
        limit = _MAX_INLINE_WIDTH if index == last_index else _MAX_INLINE_WIDTH - 1
        if len(candidate) <= limit:
            current = candidate
        else:
            lines.append(f"{current},")
            current = continuation_indent + token
    lines.append(current)
    return lines


def _format_inline_mapping(section: str, key: str, mapping: Mapping[str, Any], key_width: int, indent: str) -> list[str]:
    label = f"{indent}{str(key):<{key_width}} : "
    if section == "scheduler" and mapping.get("type") == "none" and set(mapping) <= {"type", "t_max", "min_lr_ratio"}:
        return [f"{label}none"]
    if section == "scheduler" and "type" in mapping:
        sched_type = _format_inline_value(mapping["type"])
        rest = [(k, _format_inline_value(v)) for k, v in mapping.items() if k != "type"]
        if not rest:
            return [f"{label}{sched_type}"]
        prefix = f"{label}{sched_type} | "
        return _format_inline_pairs(rest, prefix=prefix, continuation_indent=" " * len(prefix))
    if section == "loss" and "enable" in mapping and isinstance(mapping["enable"], bool):
        if not mapping["enable"]:
            return [f"{label}OFF"]
        rest = [(k, _format_inline_value(v)) for k, v in mapping.items() if k != "enable"]
        if not rest:
            return [f"{label}ON"]
        prefix = f"{label}ON  | "
        return _format_inline_pairs(rest, prefix=prefix, continuation_indent=" " * len(prefix))
    pairs = [(k, _format_inline_value(v)) for k, v in mapping.items()]
    if not pairs:
        return [f"{label}{{}}"]
    return _format_inline_pairs(pairs, prefix=label, continuation_indent=" " * len(label))


def _format_dataset_list(key: str, entries: list[Mapping[str, Any]], indent: str) -> list[str]:
    lines = [f"{indent}{key} ({len(entries)}):"]
    item_indent = indent + "  "
    index_width = len(str(len(entries)))
    paths = [_format_inline_value(entry["path"]) for entry in entries]
    path_width = max((len(path) for path in paths if len(path) <= _MAX_DATASET_PATH_WIDTH), default=0)

    all_meta_keys: list[str] = []
    seen_meta: set[str] = set()
    for preferred in _DATASET_META_ORDER:
        if any(preferred in entry for entry in entries):
            all_meta_keys.append(preferred)
            seen_meta.add(preferred)
    for entry in entries:
        for meta_key in entry:
            if meta_key != "path" and meta_key not in seen_meta:
                all_meta_keys.append(meta_key)
                seen_meta.add(meta_key)

    meta_widths = {
        meta_key: max(len(f"{meta_key}={_format_inline_value(entry[meta_key])}") for entry in entries if meta_key in entry)
        for meta_key in all_meta_keys
    }

    for idx, (path_text, entry) in enumerate(zip(paths, entries, strict=True), start=1):
        padded_path = f"{path_text:<{path_width}}" if len(path_text) <= path_width else path_text
        meta_parts: list[str] = []
        present_keys = [meta_key for meta_key in all_meta_keys if meta_key in entry]
        for pos, meta_key in enumerate(present_keys):
            token = f"{meta_key}={_format_inline_value(entry[meta_key])}"
            if pos < len(present_keys) - 1:
                token = f"{token:<{meta_widths[meta_key]}}"
            meta_parts.append(token)
        suffix = ("  " + "  ".join(meta_parts)) if meta_parts else ""
        lines.append(f"{item_indent}{idx:>{index_width}}. {padded_path}{suffix}".rstrip())
    return lines


def _format_mapping_block(
    mapping: Mapping[str, Any],
    *,
    indent: str,
    section: str | None = None,
    preferred_keys: tuple[str, ...] = (),
) -> list[str]:
    keys = _ordered_keys(mapping, preferred_keys)
    inline_keys: list[str] = []
    for key in keys:
        value = mapping[key]
        if _is_dataset_entry_list(key, value):
            continue
        if isinstance(value, Mapping):
            if section in _INLINE_SECTION_NAMES or _is_flat_inline_mapping(value):
                inline_keys.append(key)
        elif isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
            continue
        else:
            inline_keys.append(key)
    key_width = max((len(str(key)) for key in inline_keys), default=0)

    lines: list[str] = []
    for key in keys:
        value = mapping[key]
        if _is_dataset_entry_list(key, value):
            lines.extend(_format_dataset_list(key, value, indent))
        elif isinstance(value, Mapping):
            if section in _INLINE_SECTION_NAMES:
                lines.extend(_format_inline_mapping(section, key, value, key_width, indent))
            elif _is_flat_inline_mapping(value):
                lines.extend(_format_inline_mapping(section or "", key, value, key_width, indent))
            else:
                lines.append(f"{indent}{key}:")
                lines.extend(_format_mapping_block(value, indent=indent + "  "))
        elif isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
            lines.append(f"{indent}{key} ({len(value)}):")
            index_width = len(str(len(value)))
            for idx, item in enumerate(value, start=1):
                pairs = [(str(k), _format_inline_value(v)) for k, v in item.items()]
                prefix = f"{indent}  {idx:>{index_width}}. "
                if pairs:
                    lines.extend(_format_inline_pairs(pairs, prefix=prefix, continuation_indent=" " * len(prefix)))
                else:
                    lines.append(f"{prefix}{{}}")
        else:
            lines.append(f"{indent}{str(key):<{key_width}} : {_format_inline_value(value)}")
    return lines


_SECTION_KEY_ORDER: dict[str, tuple[str, ...]] = {
    "generator": ("type",),
    "discriminator": ("type",),
    "data": ("alignment", "sampling", "loader", "augmentation", "occlusion", "src", "dst"),
}


def format_train_config(config: Mapping[str, Any]) -> str:
    """将训练配置格式化为分组对齐、便于日志阅读的纯文本。"""
    blocks: list[str] = []
    for section in _ordered_keys(config, _CONFIG_SECTION_ORDER):
        value = config[section]
        if isinstance(value, Mapping):
            preferred = _SECTION_KEY_ORDER.get(section, ())
            body = _format_mapping_block(value, indent="  ", section=section, preferred_keys=preferred)
            blocks.append("\n".join([f"[{section}]", *body]))
        else:
            blocks.append(f"[{section}] {_format_inline_value(value)}")
    return "\n\n".join(blocks)
