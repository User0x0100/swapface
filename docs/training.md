# SwapFace 训练协议（单阶段）

每个 Run 仅训练一个图像网络和一个 Discriminator：独立换脸 Generator 或由 `[hq]` 启用的 HQRefiner。HQRefiner 不属于 Generator，也不支持联合更新。

## 生成器

现行自有网络统一使用 LeakyReLU(0.2) 替代原 SiLU（包括身份映射与 HQRefiner）。旧 SiLU 权重的形状虽相同，但输出语义不同。检查点协议升级为 v10，旧版本禁止直接推理、导出与 Resume；需要复现旧模型时使用原代码版本或已导出的 ONNX。显式 Branch 仍可初始化新训练。

`[generator].type` 有三个选项：

- `inswapper`：完整分辨率 U-Net，所有激活采用 LeakyReLU(0.2)。`FromRGB → Encoder → LatentBlock → Decoder → ToRGB`；Bottleneck 使用 `WSpaceMap + IDInject/FiLM`：L2 归一化身份向量先乘以 `sqrt(id_dim)` 恢复单位 RMS，再通过固定 `Linear(id_dim, id_dim) → LeakyReLU(0.2) → Linear(id_dim, id_dim)`（无残差，权重采用 PyTorch 默认初始化，偏置零初始化）生成共享 W，各 FiLM 使用独立仿射层从同一 W 生成 gamma/beta，直接计算 `x * gamma + beta`，不执行实例归一化。每个 IDInject 的两次卷积输出均先进行逐样本 CHW RMS 归一化（无可学习参数、FP32 计算、eps=1e-5），再进行 FiLM；主残差通路不归一化。这样残差增量的 RMS 由最后一组 FiLM 的 gamma/beta 决定，而不随输入幅值成比例增长。`latent_resolution` 控制瓶颈分辨率，`num_latent` 控制身份残差块数量，`base_ch/max_ch` 控制各分辨率通道。`skip_mode = "cat" | "add"`；`skip_layers` 按 Decoder 从瓶颈向外、从 0 开始编号。空数组禁用跨级连接，最后一层是 FromRGB 与最高分辨率 Decoder 输出的融合。`latent_resolution >= 2`（Bottleneck 的反射填充卷积要求空间尺寸至少为 2）；仅缓存实际启用的 Skip 特征。
- `dfm`：DFM 风格的全局属性瓶颈，默认复用 InSwapper 的 CNN Encoder/Decoder；可用独立的残差编解码器。两种结构均不使用跨级 Skip。Encoder 特征经 1×1 卷积压缩通道、Flatten、Linear 得到全局属性向量；属性投影与独立身份投影相加后激活并恢复空间特征，由共享 Decoder 生成完整 RGB。classic 的加法注入等价于拼接后线性变换。residual 在属性投影前额外执行 `attributes * (1 + gamma_delta)`，其所有身份条件仍可在服务端预计算。
- `stylegan2`：直接生成完整分辨率 RGB，维持 StyleSwap Target 编码和多分辨率注入。参数：`w_dim`、`mapping_layers`、`start_resolution`、`channels`、`target_inject_mode`、`target_inject_layers`。可选 `mask_enabled`、`mask_noise_blank_level`、`mask_guidance_epsilon`、`mask_guidance_interpolation`。

`cat` 在对应 Decoder 层的上采样完成后与同分辨率 Encoder 特征按通道拼接，后续层的 `in_channels` 自动匹配；`add` 进行逐元素相加。没有 AAD、额外权重门控或隐藏的通道投影。 IDInject 的第一组 FiLM 保持 Gamma/Beta 权重标准差 0.01、Gamma 偏置 1；第二组采用 Gamma 权重标准差 0.01、偏置 0.1，Beta 权重标准差 0.01、偏置 0，以减小初始残差增益。Cat Skip 的消费卷积仅在初始化时将 Skip 输入通道权重乘以 0.1（分辨率不超过 64）或 0.25（更高分辨率）；Decoder 输入通道及 add 模式保持原初始化。

三类生成器配置互斥；不接受其他类型专属字段。训练配置中的 `img_channels` 已删除，Generator 和 Discriminator 都默认使用 RGB 三通道；该字段不进入 canonical config 或检查点网络配置。`id_dim` 等其他参数仍按其原有设计配置。修改分辨率、跳跃层级或融合方式会改变模型架构，需新建 run。旧 AdaIN 和无残差 RMS 归一化的 FiLM InSwapper 检查点不能直接 Resume 或推理，需新建训练 run；显式 Branch 仍按现有权重键名及形状契约加载，但前向语义已改变，不建议用于本次结构验证。

DFM 实验配置示例（将判别器分辨率同步设置为 128）：

```toml
[generator]
type = "dfm"
img_resolution = 128
id_dim = 512
bottleneck_resolution = 8
bottleneck_channels = 64
bottleneck_dim = 1024
base_ch = 64
max_ch = 256
```

**轻量残差编解码器**：在上面的 `[generator]` 中加入 `architecture = "residual"`，使用 `new` 新建训练；省略该字段或填 `"classic"` 保留 classic 编解码器结构。128 像素时，图像路径先用 5×5 stride-2 卷积到 64²，之后用 3×3 stride-2 到 32²、16²、8²；每次解码用 3×3 卷积 + PixelShuffle ×2，上采样至 16²、32²、64²、128²（256、128、64、32 通道），最后用线性 3×3 输出 RGB。编码器与解码器在瓶颈上方最靠近的两个中间尺度设置残差块（仅取存在的中间级，不含 RGB 输出尺度）。例如 8² 瓶颈对应 16²、32²，16² 瓶颈对应 32²、64²。解码器只在残差分支的第一层卷积之后、激活之前应用 FiLM，不调制恒等路径。拆分导出时服务端预计算全部身份条件：本例为 4096 维 seed + 512 维 FiLM16 + 256 维 FiLM32 + 1024 维属性 gamma_delta = 5888 维。增量对应的投影行与偏置均零初始化，初始调制系数为 1。其他尺寸按实际经过的解码级计算，取导出清单 `condition_width`。现有旧 residual 权重不兼容新版结构，须使用 `new` 从头训练。不同模型的身份条件不可混用。

目标图像必须通过全局瓶颈，源身份可在每次推理时独立切换。DFM 的属性编码器、全局瓶颈与解码器采用 LeakyReLU（负半轴斜率 0.2），按 fan-in 使用与激活匹配的 Kaiming 增益及零偏置，避免深层 SiLU 对低幅值信号的累积衰减与高幅值信号的放大；身份 WSpaceMap 同样使用 LeakyReLU(0.2)，身份投影及最终 RGB 保留原初始化增益。不增加归一化或模型配置项。身份输入固定为 512 维。该设计减少空间特征直接泄漏，但不保证身份与属性自动解耦；仍使用原训练损失和采样机制。DFM 与现有 InSwapper 的权重结构不同，需新建 Run。

### 通用面部损失区域（Masked Loss）

```toml
[loss.region]
mode = "face"  # full（默认，省略配置保持历史行为）/ face
```

适用于 InSwapper、DFM、StyleGAN2 和 HQRefiner，不依赖 Generator 的 Mask Head。训练使用干净目标图像的 Face Parsing 标签（复用 FaceMasker 的面部类别），仅向内羽化轮廓并乘以合成遮挡可见性。固定掩码不参与反向传播。ID 专用的解析排除标签保持独立，仅影响 ID 梯度；StyleGAN2 的 `[loss.mask]` 仍独立监督 Mask Head。

- GAN/WFM 对真假样本使用同一面部掩码和相同的中性灰背景（归一化 RGB 为 0），不使用原图补全假样本的背景。R1 通过这一掩码输入对原始真实图像求梯度。旧版 face 模式的检查点仍可加载，但续训时判别目标会切换为这一规则。
- ID、Gaze、SMIRK 保留 mask 外原始目标上下文，先合成再执行对齐、缩放和教师网络。
- L1/VGG 使用相同合成图与参考图比较；L1 按每个样本的有效掩码面积归一化，保留同身份/全样本重建聚合配置。HQ 在原始高分辨率先合成后面积下采样，低分辨率参考由冻结换脸输出和完全相同的背景贡献构成，ID 的冻结教师参考使用同一背景；HQ 范围损失也仅在有效区域计算。
- 样本预览保留原始输出，另显示 LOSS REGION / MASKED OUTPUT；梯度热力图基于实际训练分支，mask 为零处的 RGB 输出梯度严格为零。合成遮挡使用平滑前的严格可见性，因此不透明像素即使位于边界也无 RGB 损失梯度；full 模式的 ID 门控和独立 Mask Head 继续使用原软门控。有效掩码面积小于图像 1% 的样本丢弃，从后续候选批次补齐，保留剩余有效样本、不重复填充，保持静态 batch。连续 16 个候选批次完全无效才报错，退出前保存最近的完整训练步；持续有有效样本时继续补齐。CUDA 在本批 G/D、调度器和 EMA 工作提交后启动独立 producer stream 预取下一个候选批次，不让下一批读取阻塞本批交付。异步 pinned-memory D2H 有效性检查通过 CUDA Event 交接，与已提交的训练工作重叠执行；正常就绪路径不需要同步，候选尚未完成时仅等待其事件。仅复制 DALI 等非 PyTorch 所有的 CUDA 输出存储；解析和遮挡前保留原始输入所有者至生产事件完成，包括被遮挡增强替换的原始 dst；PyTorch 自有张量通过 record_stream 标记消费流，让分配器负责异步生命周期，不额外等待训练流。日志记录 loss_region_coverage 与本次进程累计原始候选拒绝比例 loss_region_rejected_ratio；loss_region_prefetch_wait_ratio 记录候选事件尚未就绪而需要等待的比例。
- 不修改模型拓扑、权重或导出接口。原始输出的 mask 外区域不再保证正常，推理需使用对应融合掩码。启用该模式属于训练配置变更，应通过 new/branch 新建 Run；默认 full 模式的 canonical config 与既有检查点兼容。


## 训练

`[train]` 包含 `batch_size`、`precision` (`fp32/fp16/bf16`)、`device`、`compile_module`、`compile_mode` 和日志/样本/检查点间隔，不再有 `stage`。`compile_mode` 原样传递给 PyTorch `torch.compile(mode=...)`，不额外校验；`compile_module = false` 时不使用。默认 `max-autotune-no-cudagraphs`，常见模式为 `default`（标准优化）、`reduce-overhead`（尝试减少 Python/Kernel Launch 开销，通常使用 CUDA Graph）、`max-autotune`（更积极的内核调优）、`max-autotune-no-cudagraphs`（积极调优但禁用 CUDA Graph）。具体支持模式以安装的 PyTorch 版本为准。

训练进程统一关闭 TF32、FP16/BF16 矩阵乘法低精度归约、FP16 低精度累加以及 Inductor 和自定义 GPU 扩展的 fast-math 优化；FP32 矩阵乘法使用 `highest`。保留配置显式选择的 AMP 精度及原有确定性策略。

- `[optimizer.generator]`、`[optimizer.discriminator]`：两组 Adam 的学习率，`betas=(0,0.99)`，融合优化器。
- `[scheduler.generator]`、`[scheduler.discriminator]`：各自的 `none/cosine` 调度。
- `[discriminator]`：只有一个全分辨率判别器，支持 `FIR_MINIBATCH_STD/INSTANCE_NORM_RESIDUAL/UNET`。UNET 的 R1 强制关闭。
- `[loss.*]`：只有一套 `gan/identity/r1/wfm/gaze/smirk/reconstruction/l1/vgg`。只有 StyleGAN2 能配置 `[loss.mask]`。`reconstruction.scope` 为 `same` 或 `all`；普通 Generator 的 L1/VGG 使用此范围约束；HQ 始终使用全部样本。
- `[identity]`：生成器 Source 身份编码器；`[loss.identity]` 指定独立损失教师，二者可选相同以重用特征。

训练一步：数据加载及增强 → Generator 身份特征 → 生成最终 RGB（可含 Mask Logits）→ 单判别器更新（lazy R1）→ 单组 Generator Loss / backward → EMA / scheduler → 日志/预览/检查点。SMIRK、Gaze、VGG、ID 梯度筛选等逻辑保留。

几何增强（旋转、平移、缩放）越界区域使用镜像反射填充，不再产生常量黑边。PyTorch/ROCm 使用 `grid_sample(padding_mode="reflection")`，NVIDIA DALI 使用 `warp_perspective(border_mode="reflect")` 执行同一仿射变换。极端增强下，反射区域仍可能产生镜像重复纹理。

## 性能优化的作用范围

- **通用路径**：生成器/预览张量及时释放、异步 TensorBoard 日志、IdentityLoss 相似度复用、避免训练热路径重复检查，以及遮挡样本 CPU 索引通过 pinned memory 异步上传，均不依赖具体 GPU 厂商。`upfirdn2d` 在 CUDA/ROCm 上使用对应融合内核，CPU/ONNX 使用标准算子。
- **ROCm 专用路径**：仅对 `FIR_MINIBATCH_STD` 判别器启用 ATen 卷积后端（关闭 MIOpen 路径），用于 BF16 常规判别器更新和 R1 步；其他判别器、CUDA 保持原后端选择。
- **ROCm BF16 R1 专用路径**：仅在 `FIR_MINIBATCH_STD` 上使用共享实时参数的 `unfold + matmul` 卷积前向，以避开昂贵的卷积二阶梯度；R1 的输入图像仍使用 FP32，但部分卷积使用 BF16 autocast。**这会改变相对纯 FP32 R1 的数值精度**，不是严格等价的纯性能替换。

上述后端选择基于当前 ROCm 训练场景，不向其他模型或后端扩展；未来是否启用应以对应硬件上的正确性和性能测试为依据。

## Run / Checkpoint

新训练：`uv run python -m swapface.train new --config experiments/train.toml [--name NAME]`

严格恢复：`uv run python -m swapface.train resume experiments/runs/<run_id> [--strict-precision] [--compile-mode MODE] [--compile-module true|false]`

派生新 run：`uv run python -m swapface.train branch --from <model.pth> --config experiments/train.toml [--step N] [--reset-discriminator]`

恢复本地检查点：`uv run python -m swapface.train recover experiments/runs/<run_id> --checkpoint <recovery.pth> [--strict-precision] [--compile-mode MODE] [--compile-module true|false]`

`runs/<run_id>/config.toml` 在创建后保持严格不可变；通过 `resume` / `recover` 显式传入的 `--compile-mode`/`--compile-module` 覆盖项持久化记录在 `metadata.json["train_overrides"]` 并同步更新 `config.resolved.json` 与 `prior_config_sha256` 历史。

Branch 直接尝试加载 Generator 权重（`load_state_dict(strict=True)`），不再比较来源检查点的模型配置、对齐方式、身份编码器、训练精度或训练语义版本。优先继承 `training_state.net_g`，没有训练权重时可以继承 `net_g.state_dict`（EMA/推理模型），也支持直接保存的原始 Generator `state_dict`。Generator 权重的键名或张量形状不兼容时会明确报错，不会悄悄进行部分加载。判别器权重如果能够完整加载就继承；否则自动重新初始化，并把实际结果写入新 Run 的 `metadata.json`。`--reset-discriminator` 可以强制重置判别器。对于无 step 元数据的模型，默认从 step 0 开始，也可用 `--step` 显式指定。Resume 仍要求原 Run 冻结配置及身份教师一致。不支持旧版本 Coarse/HQ 模型或训练状态迁移。新格式 `CHECKPOINT_VERSION=10`（全局格式版本递增，旧 v9 及更早检查点需使用旧版代码推理或显式 Branch）、普通 Generator 与 HQ 继续共用 `TRAINING_SEMANTICS_VERSION=25`；抗混叠采样、HQ 损失改进及 `UNetDiscriminatorSN` 的 `parametrizations.spectral_norm` 自动键名迁移不改变检查点协议，满足原有 Resume 校验的检查点可直接恢复并使用新实现。检查点包含 `net_g`（EMA）、`net_d` 和 `training_state`（训练权重、优化器、scaler、scheduler）；`face_alignment` 与 Generator identity provider 一并校验。Resume 必须继续原 run 的冻结 canonical config。未显式指定 `discriminator.img_resolution` 时继承当前训练输出分辨率（普通 Generator 或 HQRefiner）；显式指定则必须一致。

预览：`python -m swapface.swapper --model <step.pth> --video <video> --identity <image>`；直接运行完整 Generator，不再提供中间分辨率模式。


---

## 安装 GPU 后端

依赖组按用途与计算后端区分，默认不启用依赖组（`default-groups = []`）。锁文件只面向 Linux x86_64，统一记录公共 PyPI、PyTorch CUDA 12.6、PyTorch ROCm 7.2、NVIDIA DALI 的**官方制品来源**，避免其他运行环境在更新锁文件时访问阿里云内网。

| 组 | 用途 | 依赖来源 |
| --- | --- | --- |
| `nvidia-train` | NVIDIA 最小训练环境 | PyTorch CUDA 12.6 + NVIDIA DALI + PyPI |
| `nvidia` | NVIDIA 完整开发环境（含导出、预览、测试） | PyTorch CUDA 12.6 + NVIDIA DALI + PyPI |
| `rocm` | AMD ROCm 环境 | PyTorch ROCm 7.2 + PyPI |

NVIDIA 最小训练（包含 DALI、SMIRK、VGG、遮挡增强所需的 `segmentation-models-pytorch`、TensorBoard、自定义 CUDA 算子）：

```bash
uv sync --locked --only-group nvidia-train
uv run --no-sync python -m swapface.train new --config experiments/train.toml
```

阿里云 PAI-DSW 如果需要**内网镜像**，使用单独的镜像安装入口：

```bash
bash scripts/sync-pai.sh
uv run --no-sync python -m swapface.train new --config experiments/train.toml
```

`sync-pai.sh` 先从同一份 `uv.lock` 导出 NVIDIA 最小训练组的固定版本和 SHA-256 哈希，再将 PyPI 包和 CUDA 12.6 wheel 分别从 PAI 的阿里云内网镜像安装到项目 `.venv`。因此**无需另设 `nvidia-train-aliyun` 依赖组，也不会重新锁定 ROCm 依赖或改写共享 `uv.lock`**。内网镜像须完整包含锁文件要求的相同 wheel，否则安装应失败，而不是静默更换版本或校验哈希。可以通过 `PAI_PYPI_INDEX`、`PAI_CUDA_WHEELS` 覆盖镜像地址；脚本将额外参数透传给 `uv pip sync`（例如 `--dry-run`）。此入口仅用于阿里云 PAI 或能够访问同一内网的环境。

锁定变更后在公共网络执行 `uv lock --check`。切换依赖组用 `uv sync --locked ...`，避免安装时顺便修改锁文件。**`--only-group` 控制安装范围，不会缩小 uv 重新锁定时要解析的所有依赖组**，因此不可将内网专有 URL 放入项目共享 `tool.uv.index`。

`--only-group` 用于避免安装 `[project].dependencies` 中与训练无关的包。当前最小组不含 TensorRT、ONNX Runtime GPU、TorchCodec、OpenCV；遮挡增强所需的 `segmentation-models-pytorch` 已包含在最小训练组中，无需另行安装。

NVIDIA 完整开发环境：

```bash
uv sync --locked --group nvidia
```

AMD ROCm 环境：

```bash
uv sync --locked --group rocm
```

ROCm 不安装 DALI、TorchCodec、ONNX Runtime GPU 或 TensorRT。NVIDIA 与 ROCm 组互斥。运行训练时建议使用 `uv run --no-sync ...`，避免再次同步环境。

## 训练数据源

训练数据只支持本地图片目录，不再由训练进程访问 Hugging Face、ModelScope 或其他在线数据集。`[[data.src]]` / `[[data.dst]]` 的 schema 包含本地路径、权重调整、对齐方式和目录布局：

```toml
[[data.src]]
path = "/path/to/source_faces"
adjustment = 0.0
alignment = "ffhq"  # 可省略；src 也可设为 arcface

[[data.dst]]
path = "/path/to/target_faces"
adjustment = 0.0
```

`alignment = "arcface"` 仅允许用于 `data.src`。这类目录中的图片应已经是 canonical ArcFace 对齐；训练管线会直接保留其 112×112 身份分支，不再经过 FFHQ→ArcFace 裁剪。`data.dst` 固定使用 FFHQ 对齐。多个目录仍按 `sqrt(file_count) * 2**adjustment` 分配目录采样权重。`backend`、`repo_id`、`revision`、`path_prefix`、在线数据集 proxy/cache 等旧字段均不再接受。模型权重仍可由各模型模块通过 Hugging Face Hub 获取；这与训练数据源是两个独立职责。

### 身份型数据源与跨视角同身份重建

`layout = "flat"`（默认）表示平铺图片；`layout = "identity"` 表示按身份目录组织。身份型数据源可用于普通换脸及自重建。同一个根目录与布局在 SRC/DST 间共享索引。旧 flat 配置的采样及配置哈希不变。

```toml
[data.sampling]
same_prob = 0.2
cross_view_prob = 0.75

[[data.src]]
path = "/mnt/datasets/vggface2-hq"
layout = "identity"
adjustment = 0.0

[[data.dst]]
path = "/mnt/datasets/vggface2-hq"
layout = "identity"
adjustment = 0.0
```

VGGFace2-HQ 可使用 `python -m tools.download_datasets vggface2hq` 下载，并通过 `python -m tools.postprocess_dataset vggface2hq` 保留身份目录进行处理，完整命令见 [数据集工具](../tools/README.md#vggface2-hq-身份目录后处理)。

目录结构固定为根目录/身份目录/图片文件；只扫描两级，忽略根目录图片、非图片文件和空身份目录。只有一张图片的身份仍可参与普通换脸与同图重建。DST 图片必须预先完成 FFHQ 对齐。

```text
vggface2-hq/
├── n000001/
│   ├── 0001.jpg
│   └── 0002.jpg
└── n000002/
    ├── 0001.jpg
    └── 0002.jpg
```

`same_prob` 是同身份重建总概率，`cross_view_prob` 是其中跨视角的条件概率（默认 0.75）。上例对应 80% 独立采样、15% 跨视角重建和 5% 同图重建。普通换脸和同图重建使用全部对应数据源，按图片数量的平方根及 adjustment 选择数据源。身份型数据源先均匀采样身份，再均匀采样图片；普通换脸在 SRC/DST 指向同一身份型数据集时排除目标身份（不同根目录的身份标签不做匹配）。跨视角仅从 DST 的身份型数据源中选择至少两张图片的身份，按可用于跨视角的图片数量计算数据源权重，然后均匀选择一个身份并无放回采样两张图片。没有可用跨视角身份时退回同图重建。仅配置身份型 SRC 不启用跨视角重建。不预生成配对、不进行在线姿态检测；不同图片不保证姿态角度不同。

启动日志输出各身份型数据源的身份总数、有效多视角身份数，以及最终生效的三种采样概率；无可用跨视角身份导致回退时会明确提示。启用跨视角时先选择采样模式，避免无效 DST 采样；禁用时保持历史随机采样顺序。

DALI 支持 `py_num_workers = 0` 的同步读取模式；常规 GPU 训练使用 `spawn`（默认）或 `forkserver`。DALI 的 `fork` 仅能在主进程尚未初始化 CUDA 时启动 worker。每个 worker 在首次采样时独立初始化随机数生成器。

颜色增强按 0～255 像素的中灰 127.5 计算对比度（DALI 在 0～1 浮点范围内进行颜色变换，后续几何增强沿用该值域，最终直接归一化至 -1～1）。这会修正旧实现的增强分布，继续旧实验时配置哈希不变，但启用对比度增强的样本数值会发生变化。FFHQ 生成模式根据有效的 source 对齐类型在初始化阶段选择纯 FFHQ、原生 ArcFace 或混合身份图像路径；ArcFace 生成模式仍直接从原图采样 112×112 teacher。

DALI 与 native 共用路径采样逻辑，跨视角与同图样本均返回 `same_mask=True`，L1/VGG 在 `scope="same"` 时以目标图为监督。身份编码始终使用 source 图片，而非 target。

FairFace 可直接作为额外的 source identity 池。项目固定下载 `HuggingFaceM4/FairFace` 的 `0.25` 配置，并将官方 `train` 与 `validation` 三个 Parquet 统一映射为一个本地 identity pool；这里不保留训练/验证语义，因为 FairFace 仅作为 source ID 素材使用。随后通过项目 RetinaFace 5 点检测重新对齐到 ArcFace 112，而不是简单缩放原始图像：

```bash
uv run --no-sync python -m tools.download_datasets fairface --root datasets/downloads
uv run --no-sync python -m tools.postprocess_dataset fairface \
  datasets/downloads/fairface/*.parquet \
  --output datasets/fairface-arcface112
```

输出按粗粒度目录组织为 `asian/`、`indian/`、`black/`、`white/`、`middle_eastern/`、`latino/`。FairFace 原始 `East Asian` 与 `Southeast Asian` 归入 `asian/`；`Indian` 保留为独立 `indian/`，避免将南亚身份混入主要用于补充东亚/东南亚身份的 source pool。由于训练数据扫描不递归，使用这些目录时应分别配置为 `[[data.src]]`，并设置 `alignment = "arcface"`。

## Run 目录

每次 fresh training 都创建新的唯一 run：

```text
experiments/
├── train.toml
└── runs/
    └── 20260910-162600_blendface-vgg/
        ├── config.toml
        ├── config.resolved.json
        ├── metadata.json
        ├── latest.json
        ├── checkpoints/
        │   ├── step_000010000.pth
        │   └── step_000020000.pth
        ├── samples/
        │   ├── step_000001000.png
        │   └── step_000002000.png
        └── tensorboard/
            └── events.out.tfevents.*
```

各文件职责如下：

- `config.toml`：原始 TOML 配置快照。
- `config.resolved.json`：含全部默认值的 canonical 配置及格式版本；Resume 以此为权威来源。
- `metadata.json`：Run ID、状态、配置哈希及 Branch 父来源。
- `latest.json`：指向最近一次成功发布的 checkpoint；不复制模型数据。Resume 会核对正式文件，以处理指针滞后。
- `checkpoints/`：模型、优化器、AMP scaler、调度器和训练状态。
- `samples/`：EMA 输出、RGB 对比、身份输入和启用损失的梯度热力图。
- `tensorboard/`：TensorBoard event 数据，Resume 可产生多个 event 文件。

每次训练完成一个完整 step 后才可保存检查点。检查点先写临时文件、原子替换，再更新 `latest.json`。
`step_000010000.pth` 表示完成 10,000 步，`step_000010000.png` 是该步的可视化。

训练 Run 使用 `.run.lock` 防止并发 Resume 同一目录；创建新 Run 时自动分配唯一名称。
梯度热力图的 `RMS/STR/DIR/EFF` 度量来自生成图像空间而非参数空间；R1 不参与图像梯度可视化。

身份损失的预测分支和 HQ 原始换脸结果的 ID 参考分支采用 FP32 仿射超采样 + 面积平均，直接生成 ArcFace-112。按配置上限确定静态网格密度；按每个样本的真实源像素足迹决定是否面积采样，未缩小者保持单点双线性，不误模糊。数据加载的源身份条件保留原有裁剪（Native/DALI、推理均不改），避免改变冻结 InSwapper 的身份输入分布。SMIRK 及身份编码器内部缩放启用抗混叠；Gaze 原有抗混叠保持。几何恢复直接采样到不超过原始分辨率的最大启用运动教师输入尺寸（Gaze 448、SMIRK 224），参考图使用匹配的恒等面积网格，采样密度至少覆盖恒等缩放的源像素足迹；两者同时启用时共用 448，再由 SMIRK 缩放至 224。避免恢复完整高分辨率后再次缩放。预览与训练使用同一比较路径。裁剪外、门控、阈值和特征网络自身仍可能产生合理零梯度。固定 112 输入 ONNX、推理输出、模型权重格式不变。

## 恢复、派生与状态管理

- `resume experiments/runs/<run-id>`：继续该 Run 最新正式 checkpoint，并读取冻结的 `config.resolved.json`；必要时验证并修复 `latest`。传入历史 checkpoint 会被拒绝。
- `branch --from /path/to/model.pth --config experiments/train.toml`：创建新 Run，只要求来源 Generator 权重能严格加载，不限制文件名、模型配置元数据、损失教师及数据对齐方式；没有训练权重时尝试 EMA/推理权重。判别器权重不兼容则自动重置。
- 可选 `--step N` 只影响 Branch 的新起始 completed step，不重置权重；`--strict-precision` 可用于 resume 和 recover。
- 收到一次 Ctrl+C 时请求在完整 step 边界保存并退出；进程故障不会将 partial step 误写为 latest。
- Run 状态写入 `metadata.json`：`created`、`running`、`interrupted`、`failed` 或 `completed`。

## TensorBoard

查看全部 run：

```bash
uv run tensorboard --logdir experiments/runs
```

恢复同一个 run 后，TensorBoard 目录可能出现多个 `events.out.tfevents.*`。它们仍属于同一逻辑 run；恢复时会设置 `purge_step`，让 TensorBoard 隐藏上次进程在最后 checkpoint 之后写出的失效 future steps，避免回滚恢复后出现重复曲线。

## 在线遮挡增强

通过 `[data.occlusion]` 启用在线合成遮挡；删除该表或令 `prob = 0.0` 可关闭。`prob` 为样本概率（0～1），`assets_dir` 是本地透明 RGBA PNG/WebP 素材目录；空目录配置可使用程序化遮挡。遮挡影响生成器输入 `dst`，但不改变 Source 身份或目标 canonical 几何参考。ID 梯度可按可见区域过滤，SMIRK 按遮挡的原始可见比例降权；天然遮挡无法由此可靠识别。相关额外教师和遮挡采样可能增加训练时间。

### 已预处理的 NatOcc 遮挡素材（2026-10-23）

已在 AMD 服务器将 [face-occlusion-generation](https://github.com/kennyvoo/face-occlusion-generation) 引用的第三方图像及掩码转为 **328 张独立 RGBA PNG**：COCO Objects 128 张、11k Hands 200 张（只使用与作者提供的 200 张手部 Mask 匹配的图片；没有把完整 11k Hands 当成可用遮挡素材）。每张图裁掉透明边界，保持长宽比，最长边不超过 512 像素。训练加载器会进一步缩放到 192×192、预载入 GPU，并执行批量仿射变换与 Alpha 合成。

- **Hugging Face 私有 Dataset**：[`leehx/swapface-occluders`](https://huggingface.co/datasets/leehx/swapface-occluders)。需使用具有访问权限的账号认证；**训练进程不在线下载素材**，应在训练启动前离线准备。
- **数据包**：`swapface-occluders-20261023.tar.gz`（90,361,739 字节，约 86.18 MiB）；解压后为 `swapface-occluders/rgba/*.png`，另有 `manifest.json`（来源、尺寸、单文件 SHA-256）、`preview.jpg` 与 `README.md`。
- **数据包 SHA-256**：`dd42f5188943cdf068f5cbb4200fd378291127dbf43faf8d66ae2442680fc14a`。此哈希已与 AMD 生成包、Windows 本地包及 Hugging Face LFS 核对一致。
- **Windows 本地备份**：`C:\Users\User0\Downloads\swapface-occluders-20261023.tar.gz`；**预处理服务器**：`/workspace/occlusion-prep-20261023/`（包含生成包和预处理产物）。路径是本次操作记录，未来重建的服务器不保证存在。
- **授权边界**：底层 COCO/11k Hands 与上游生成项目涉及不同来源和使用条款；私有仓库仅作为访问受限的工作副本，不代表取得公开再分发或商业使用许可。不得直接转为公开仓库。

在新训练服务器上先登录 Hugging Face（例如 `hf auth login`），再执行：

```bash
mkdir -p /workspace/datasets
hf download leehx/swapface-occluders \
  swapface-occluders-20261023.tar.gz \
  --repo-type dataset \
  --local-dir /workspace/datasets

cd /workspace/datasets
printf '%s  %s\n' \
  'dd42f5188943cdf068f5cbb4200fd378291127dbf43faf8d66ae2442680fc14a' \
  'swapface-occluders-20261023.tar.gz' | sha256sum -c -

tar -xzf swapface-occluders-20261023.tar.gz
find swapface-occluders/rgba -maxdepth 1 -type f -name '*.png' | wc -l
# 预期 328
```

在当前 SwapFace 训练 TOML 中启用：

```toml
[data.occlusion]
prob = 0.2
assets_dir = "/workspace/datasets/swapface-occluders/rgba"
size_range_pct = [40.0, 90.0]
center_x_range_pct = [-15.0, 15.0]
center_y_range_pct = [-15.0, 15.0]
rotation_range_deg = [-40.0, 40.0]
```

**空间参数统一以训练图像边长为基准，使用直观的百分比数值（例如 `50.0` 表示 50%，不是 `0.5`）**：

- `size_range_pct`：遮挡物 RGBA 画布的最长边占训练图像边长的百分比。默认 `[40, 90]`，比早期写死的 `[20, 50]` 明显更大；允许超过 100%，但超出图像的部分会被裁掉。对 128×128 训练图像，默认名义长边为 51.2～115.2 像素。
- `center_x_range_pct` / `center_y_range_pct`：遮挡物中心相对**训练图像中心**的偏移，正值分别向右、向下，默认均为 `[-15, 15]`；`25.0` 代表向相应方向移动图像边长的 25%，不是移到图像坐标的 25% 处。水平/垂直位置独立随机采样。
- `rotation_range_deg`：旋转角度范围（度），默认 `[-40, 40]`，每张图独立随机采样。可写 `[0, 0]` 固定不旋转。
- `prob`：每张图像是否添加遮挡的概率，**仍使用 0～1 的概率值**，不属于空间百分比；`assets_dir` 则为本地素材目录。

预处理后的素材形状不会被拉伸：加载时先按比例将**最长边缩放到 192 像素**（包括放大小图），再居中放入 192×192 透明 RGBA 画布，因此尺寸百分比独立于原素材的像素分辨率。实际遮挡面积还会受到物体轮廓/Alpha、旋转和超出边界的部分影响。旧实现仅通过 `thumbnail()` 缩小素材，会让小素材填不满缓存画布，从而使实际遮挡比设定值更小；现已修正。 缓存中 RGB 使用**预乘 Alpha**，避免几何插值在透明边界产生暗边，Alpha 仍保留原始覆盖语义。

注意：`assets_dir` **只接受本地目录**，当前不递归扫描子目录；不要填 Hugging Face 仓库 ID 或 `.tar.gz` 路径。启用后需把 328 张素材预加载到 GPU（以 192×192 RGBA FP16 计，纹理本体约 92.25 MiB，另有临时张量与 OCC 模型开销）。关闭可删除 `[data.occlusion]` 或设置 `prob = 0.0`。

### 从原始素材重新转换

NatOcc 原始遮挡物若采用独立的图像目录与 PNG 掩码目录，应**离线转换一次**（训练时无需加载遮挡物 Mask 文件）：

```bash
uv run --no-sync python -m tools.prepare_occluders \
  --images /path/to/NatOcc/images \
  --masks /path/to/NatOcc/masks \
  --output /path/to/rgba-occluders
```

### 生成对齐标准（FFHQ / ArcFace-128 模板体系）

在 TOML 的 `[data]` 节添加 `alignment = "arcface"` 可启用全局 ArcFace-128 模板体系的生成坐标系（始终按 128 基准五点模板缩放，不是 112 模板等比缩放）。
缺省或显式 `alignment = "ffhq"` 均使用 FFHQ 对齐，并在规范化配置中显式记录 `alignment`。

- `alignment = "arcface"`：对 FFHQ 对齐数据采用固定五点模板拟合的仿射近似变换，
  统一转换 Generator source、target、未几何增强的 canonical reference；
  Discriminator、REC/VGG、语义损失与采样预览自然共享该坐标系。
- `[[data.src]].alignment` 是独立的**原始数据池格式**，可为 `ffhq` 或 `arcface`；
  当前 ArcFace 来源按 112 模板数据处理：生成输入必须使用 ArcFace112→ArcFace128 固定变换；身份分支仍保留原始 112 裁剪。
- `[[data.dst]]` 目前仍要求原始文件为 FFHQ 对齐，模型输出规范通过全局模式选择，
  不将已有 ArcFace 数据冒充 FFHQ 数据。
- ArcFace 生成输出给身份 teacher 时使用 ArcFace128→112 固定裁剪。128 输出裁剪 x=[8,120)、y=[0,112)，而不是整图缩放到 112。
- 固定 FFHQ→ArcFace 是基于现有 FFHQ 五点模板的**近似统一映射**，不是重新对每张图做关键点检测；
  极端表情、姿态的精确五点对齐可能存在差异。
- Generator 的对齐类型必须写入 checkpoint，并包含在导出 ONNX 元数据中；缺失字段会拒绝加载；
  严格 resume 禁止切换模式，切换应新建 run（可使用 branch）。
- 切换对齐标准后的图像空间分布不同，不建议将新模型直接视作原 checkpoint 的无缝续训。

## SMIRK 面部动态监督

`[loss.smirk]` 提供 `enable`、`pose_weight`、`expression_weight`、`jaw_weight`、`eyelid_weight`。使用冻结的 SMIRK Encoder 监督生成图像与 Target 的头部姿态、表情、下颌和眼睑运动。几何增强开启时，先恢复至 Target canonical 坐标系，再使用 RGB `[0,1]`、224×224 的 FP32 输入。

Jaw/Eyelid 越界时仍通过 Straight-Through 估计保持训练梯度，Pose 旋转矩阵与损失归约也固定 FP32。SMIRK 权重、输入、前向和损失始终保持 FP32（不受训练 AMP 配置影响）。启用 `compile_module` 时，参考编码和生成分支损失分别使用统一的 `compile_mode` 编译；样本梯度可视化仍使用独立的 Eager 路径。Target 教师结果在一个训练 step 内复用，跳过非有限结果；日志分别记录 `smirk_pose_loss`、`smirk_expression_loss`、`smirk_jaw_loss`、`smirk_eyelid_loss`。该模型不直接约束完整嘴唇轮廓和眼球注视方向（后者由 Gaze Loss 负责）。

SMIRK 预训练模型由 Hugging Face `Skywork/SkyReels-A1` 仓库的 `extra_models/smirk/SMIRK_em1.pt` 自动下载，固定 revision `6cee256d5ea38dbbe87ff026566c95b6401d3124` 与 SHA-256 `26b234e3cc31a5de226bcba4321bb5d7343a2ad48234c028b57a1c2f8c2d22d0`。未获取到可信的权重时拒绝继续，而非使用随机教师。输出是否匹配真实训练人脸仍需单独验证。


## 独立 HQRefiner（128 → 512）

使用同一个 `python -m swapface.train new --config ...` 入口。配置存在 `[hq]` 时仅训练 HQRefiner；没有此段时训练原有 Generator。保留原有换脸 `[generator]` 配置，HQ 训练阶段不使用它来构造换脸模型，而是读取指定检查点所记录的结构。

```toml
[hq]
inswapper_checkpoint = "/path/to/inswapper128.pth"
input_resolution = 128
img_resolution = 512
bottleneck_resolution = 16
base_ch = 8
max_ch = 128

[discriminator]
# 保留原有判别器类型和通道数，分辨率设为 HQ 输出尺寸。
img_resolution = 512

[loss.reconstruction]
# HQ 模式始终使用全部样本，此设置仅影响普通 Generator。
scope = "all"
```

冻结的 InSwapper 或 DFM EMA 在 eval/no_grad 下产生低分辨率结果，使用其自身记录的身份编码器（而非 `identity.provider`）及匹配的数据对齐标准。独立 HQRefiner 接收两个 RGB 张量：低分辨率换脸结果和原始目标面部；双线性重采样在 HQRefiner 内部完成，两图拼接为六通道，随后通过采用 LeakyReLU(0.2) 的 U-Net 结构生成高清输出。仅 HQRefiner 和当前判别器参与优化和保存。

复用现有训练数据、AMP、torch.compile、EMA、日志、预览与 Run 管理。设 X 为冻结基础生成器原始低清输出，Y 为 HQ 高清输出。HQ 的 L1、VGG 先将 Y、X 裁剪到显示值域 [-1,1]，再以 FP32 面积平均下采样后的 D(clamp(Y)) 和 clamp(X) 为比较对象，不使用高清原始目标脸作为重建真值。ID 直接使用原始分辨率的 Y 和 X，分别裁剪到显示值域并以其对应的采样网格执行相同的 ArcFace-112 对齐及几何恢复，再比较身份特征；不先将 Y 下采样到 X 的分辨率，也不使用 SRC identity embedding 直接监督 HQ。ID 阈值和空间梯度门控仍按配置生效（门控在高清输出梯度空间执行）。L1/VGG 始终对全部样本取均值，同身份与跨身份均可，`same_prob` 仅改变采样比例。Gaussian blur 按低清分辨率计算。GAN/R1 仍在高清空间执行；其他可选损失的监督目标不变，采样采用上述抗混叠路径。HQ 预览与梯度热力图使用相同的比较路径，低清参考先裁剪再放大显示。额外的 `hq_range_loss = mean(relu(abs(Y)-1))`（固定系数 1）使越界像素仍有直接回归梯度，训练及热力图一致；没有硬投影，也不修改模型输出或推理结构。VGG 配置在启动时按最深池化层校验实际损失分辨率。低清一致性由损失驱动，并不保证高清高频身份细节完全一致。

`hq.inswapper_checkpoint` 仅存在于 Run 训练配置，不进入 HQRefiner 网络配置、EMA 权重或导出文件。保存的 HQRefiner 可与其他输入尺寸及 RGB/对齐规范一致的 InSwapper 或 DFM 配合，无来源模型版本或哈希绑定。更换训练样本生成器可通过 `branch --from` 新建 Run，沿用原有 Resume 冻结配置约定。

独立 HQRefiner 默认使用 CPU 导出。可通过 `--device cuda` 或 `--device cuda:0` 指定 GPU。

```bash
python -m swapface.export hq-refiner --checkpoint /path/to/hq_checkpoint.pth
```

默认 NHWC，两个输入 `swapped_faces` (128×128) 与 `original_faces` (512×512)，输出 `refined_faces` (512×512)；使用 `--nchw` 可切换布局。导出不加载 InSwapper 或身份编码器；保留实际 RGB 数值，不额外裁剪。


### 可选挂载与融合 ONNX

普通换脸模型和独立 HQ 检查点不需要重新训练或绑定。可选 `--hq` 参数直接在导出图内连接两个网络：

```bash
python -m swapface.export swapface --checkpoint /path/to/inswapper.pth --hq /path/to/hq.pth
python -m swapface.export all --checkpoint /path/to/inswapper.pth --hq /path/to/hq.pth
python -m swapface.export split --checkpoint /path/to/inswapper.pth --hq /path/to/hq.pth
```

合并后的换脸 ONNX 接口仍为 `faces` + `identity`（split 客户端为 `identity_condition`）→ `swapped_faces`。图像输入、输出都是 HQ 的输出分辨率（例如 512×512）；图内把原始脸缩至 InSwapper 的分辨率，再将换脸结果和原始高清脸输入 HQRefiner。Split 只在 client.onnx 中融合 HQ，服务端身份映射、condition_width 和配对标识不变。原始 Generator / HQ 权重文件保持独立。

本地视频预览可直接挂载 HQ 权重：

```bash
python -m swapface.swapper --model /path/to/inswapper.pth --hq /path/to/hq.pth --video input.mp4 --identity src.jpg
python -m swapface.swapper --model /path/to/combined.onnx --video input.mp4 --identity src.jpg
```

也可把独立 HQ checkpoint 挂载到普通换脸 ONNX；已融合 HQ 的 ONNX 不应重复挂载。未指定 HQ 时行为和原先一致。启用 HQ 时对齐裁剪直接使用最终高清分辨率，掩码和逆仿射使用高清结果；不是将低清裁剪放大冒充原始高清脸。

## 训练 I/O 故障隔离

训练循环不直接进行 TensorBoard、样本 PNG 和检查点文件的外部写入。两个独立的有界后台队列分别处理日志/预览和关键检查点：

- GPU 标量仍使用现有异步 D2H 路径，完成的 CPU 标量批量入队；日志队列满、写入失败或 TensorBoard writer 损坏时打印警告并跳过本次日志，随后重建 writer。预览队列满时跳过本次预览计算；PNG 编码及原子发布由外围线程完成，写入失败不终止训练。
- 检查点只在完整 G/D 更新、调度器和 EMA 结束后捕获独立的 CPU 快照。复制状态需要在训练侧安全完成，但 torch.save、磁盘写入、原子替换及 latest 更新都在后台执行。最多一份执行中和一份待处理快照；队列忙时延后下一次捕获，不阻塞正常训练或积累无界内存。
- 检查点写入异常时通用地在系统临时目录生成独立恢复文件（打印准确路径），后台退避重试目标位置。仅当完整目标文件落盘后才更新 latest；若只更新 latest 失败，不重复写模型。成功发布后清理本次恢复文件。持续五分钟不能写入检查点时，在下一完整 step 边界暂停直到恢复，避免无限推进却没有可恢复状态。
- CPU 训练图片文件读取异常时重新采样；连续失败退避，五分钟仍不可读则报错。DALI 在 external_source 阶段处理文件读取失败与空文件；并行 worker 包装的 OSError 在数据读取边界恢复为 I/O 异常，保留原始异常链，退出前保存最近完整步。到期检查点优先于下一批面部区域预取。DALI GPU 解码/其他图执行错误仍按原异常上报，不将任意 GPU 错误误判为 I/O。
- 不捕获并跳过核心前向、梯度、G/D 优化器或 CUDA context 错误；现有 FP16 overflow 重试语义不变。预览的 OOM、图像处理或 CPU 内存错误仅跳过该次非关键预览，其他 GPU 错误继续上报。
- Ctrl+C 会尝试在完整 step 捕获最终快照，关键队列有界等待，非关键 I/O 的关闭有独立短超时；若目标写入仍未完成，尽力保留系统临时目录中的最新恢复检查点并报告路径。系统临时目录不等于持久备份，运行环境被销毁时未发布内容仍可能丢失。保持原有 Resume/Branch 及 checkpoint 格式，不依赖任何特定挂载或云服务。


### 关闭超时与本地检查点恢复

RunLock 不会因为外围 I/O 的关闭超时而提前释放。尚未退出的后台写入线程保留同一把锁，直到它们全部结束；CLI 进程退出时 OS 释放文件描述符。在同一 Notebook/进程内立即重新启动时，如果旧 I/O 仍活跃，会明确拒绝重复写入。普通训练 loop 不等待该锁回收。

日志若打印本地恢复 PTH 路径，且原 Run 的 latest 尚未更新，不需要 Branch 或手动编辑 latest.json。存储恢复后使用：

```bash
python -m swapface.train recover /path/to/original/run --checkpoint /tmp/swapface-recovery-XXXX/step_000010000.pth
```

该操作在原 Run 的锁内验证 checkpoint 版本、run ID、配置哈希历史、完整训练状态以及 step；拒绝回退到已有较新正式检查点，拒绝覆盖同 step 的不同文件。只有 Trainer 实际加载模型、优化器和调度器状态成功后，才按原字节内容原子发布恢复文件并更新 latest，然后继续原 Run。重复执行相同恢复文件是幂等的；来源文件保留，不删除。

普通 `resume RUN` 也会在 RunLock 内检查已原子发布的正式 checkpoint 文件。如果最新文件存在但 latest 缺失、损坏或滞后，先验证其 Run、配置、step 和完整训练状态，再在 Trainer 成功加载后修复 latest；若最新文件验证失败或指针指向一个缺失的更高 step，则报错，不静默回退。显式指定旧 checkpoint 仍需使用 Branch。检查点后台写入发现同一步正式文件已存在时，内容完全一致则仅修复 latest；内容不同则拒绝覆盖，保留本地恢复快照并停止训练。
