# 数据集下载与后处理工具

本目录包含训练数据准备、模型分析与权重转换相关脚本：

- `download_datasets.py`：从 Hugging Face 固定 revision 直接下载数据文件；使用并行 HTTP Range、持久分块和断点续传，默认针对大文件使用 24 路并发。
- `postprocess_dataset.py`：将 ZIP 图片数据转换为统一 PNG、将 VGGFace2-HQ TAR 转换为按身份组织的 PNG，或将 FairFace 转换为按粗粒度人种分类的 ArcFace 112 source identity 数据。
- `prepare_occluders.py`：将独立的 NatOcc RGB 图像与 PNG 掩码离线合成为透明背景 RGBA 遮挡素材。
- `profile_model.py`：统计 Generator / Discriminator 的参数量与推理计算量（MACs/FLOPs）。
- `convert_plsc_face_vit.py`：将官方 PLSC WebFace42M FaceViT-B 权重转换为 `IDEncoder` 使用的 PyTorch `state_dict`。

建议从项目根目录执行本文中的命令。

## 环境

先安装当前硬件对应的项目依赖。例如 NVIDIA：

```bash
uv sync --group nvidia
```

AMD ROCm：

```bash
uv sync --group rocm
```

FairFace 后处理依赖 `pyarrow`，已经包含在项目基础依赖中。下载脚本使用系统 `curl` 执行并行 HTTP Range；常见 Linux 训练镜像默认已包含 `curl`。

## 1. 下载数据集

### 查看支持的数据集

```bash
uv run --no-sync python -m tools.download_datasets --list
```

当前支持：

- `lpff`
- `ffhq`
- `fairface`
- `vggface2hq`
- `all`

不指定数据集时等价于 `all`。

### 下载 FFHQ

```bash
uv run --no-sync python -m tools.download_datasets ffhq
```

默认输出：

```text
datasets/downloads/ffhq/
├── FFHQ-1024-1.zip
└── FFHQ-1024-2.zip
```

### 下载 LPFF

```bash
uv run --no-sync python -m tools.download_datasets lpff
```

默认输出：

```text
datasets/downloads/lpff/
└── stylegan.zip
```

### 下载 FairFace

```bash
uv run --no-sync python -m tools.download_datasets fairface
```

项目使用 `HuggingFaceM4/FairFace` 的 `0.25` 配置。官方 train 与 validation 都会下载，并统一作为 source identity pool 使用，本地不再保留训练集/验证集语义：

```text
datasets/downloads/fairface/
├── part-00000.parquet   # 原 train shard 0
├── part-00001.parquet   # 原 train shard 1
└── part-00002.parquet   # 原 validation shard
```

总计 97,698 张图片。

### 下载 VGGFace2-HQ

```bash
uv run --no-sync python -m tools.download_datasets vggface2hq
```

使用 [RichardErkhov/VGGFace2-HQ](https://huggingface.co/datasets/RichardErkhov/VGGFace2-HQ) 的五个独立未压缩 TAR 分卷（约 96.6 GB），固定 revision 和 SHA-256；不重复下载原始分卷 ZIP。

默认输出：`datasets/downloads/vggface2hq/{1,2,3,4,5}.tar`。该数据源为 FFHQ 对齐的 GFPGAN 恢复图像，仓库标注 CC BY-NC 4.0。

### 指定下载目录

```bash
uv run --no-sync python -m tools.download_datasets fairface \
  --root /workspace/datasets/downloads
```

`--root` 是实际文件输出目录。下载过程中会在目标文件旁创建 `<filename>.parts/` 持久分块目录；每个 `.part` 另有 `.verified` sidecar 记录已经通过 `206 + Content-Range` 校验的前缀字节数。程序退出、Ctrl+C 或网络中断后重新执行相同命令，只复用这些已验证字节；SIGKILL 后孤儿 `curl` 额外写入但未经 Python 确认的尾部会在下次启动时先截掉。完整文件组装时同步计算 SHA-256，不额外再读一遍大文件；固定大小和 SHA-256 都通过后才原子替换为最终文件并删除分块目录。同一个目标文件同时只允许一个下载进程，重复启动会立即报错；活跃的 `curl` 会继承同一文件锁，因此即使 Python 父进程被 SIGTERM/SIGKILL，旧 `curl` 退出前新进程也不能写入同一分块。

### 指定 Hugging Face 源

官方源：

```bash
uv run --no-sync python -m tools.download_datasets fairface \
  --source direct
```

镜像源：

```bash
uv run --no-sync python -m tools.download_datasets fairface \
  --source mirror
```

不传 `--source` 时，若设置了 `HF_ENDPOINT` 则使用该地址，否则默认使用 `hf-mirror.com`。可显式传 `--source direct` 使用 Hugging Face 官方源。HTTP/HTTPS 代理继续遵循 `curl` 的标准环境变量。

### 强制重新下载

```bash
uv run --no-sync python -m tools.download_datasets fairface --force
```

`--force` 会删除对应最终文件和该文件已有的 `.parts` 断点状态，然后从头下载。

### 只查看将要下载的文件

```bash
uv run --no-sync python -m tools.download_datasets fairface --list
```

会打印 artifact 名、仓库、固定 revision、远端文件、本地路径、固定大小和 SHA-256，不执行下载。

## 2. ZIP 图片数据后处理

使用 `zip` 子命令：

该模式会：

1. 扫描输入 ZIP 内支持的图片。
2. 要求输入图片为正方形。
3. 转换为 RGB。
4. 按指定尺寸进行 Lanczos resize。
5. 以 PNG 输出到一个扁平目录。
6. 使用原子写入和 manifest 支持断点续处理。

默认输出尺寸为 `256x256`。

### FFHQ 示例

```bash
uv run --no-sync python -m tools.postprocess_dataset zip \
  datasets/downloads/ffhq/FFHQ-1024-1.zip \
  datasets/downloads/ffhq/FFHQ-1024-2.zip \
  --output datasets/ffhq-256
```

指定输出分辨率：

```bash
uv run --no-sync python -m tools.postprocess_dataset zip \
  datasets/downloads/ffhq/FFHQ-1024-1.zip \
  datasets/downloads/ffhq/FFHQ-1024-2.zip \
  --output datasets/ffhq-512 \
  --size 512
```

指定 CPU worker 数：

```bash
uv run --no-sync python -m tools.postprocess_dataset zip \
  datasets/downloads/ffhq/FFHQ-1024-1.zip \
  datasets/downloads/ffhq/FFHQ-1024-2.zip \
  --output datasets/ffhq-256 \
  --workers 16
```

### LPFF 示例

```bash
uv run --no-sync python -m tools.postprocess_dataset zip \
  datasets/downloads/lpff/stylegan.zip \
  --output datasets/lpff-256
```

注意：ZIP 模式会将目录结构压平成文件名。如果不同 ZIP 或不同子目录中存在同名图片，脚本会直接报错，而不是静默覆盖。

### VGGFace2-HQ 身份目录后处理

```bash
uv run --no-sync python -m tools.postprocess_dataset vggface2hq \
  datasets/downloads/vggface2hq/*.tar \
  --size 512 \
  --output datasets/vggface2-hq
```

直接读取 TAR 中的图片，无需事先解压；复用 RGB PNG、Lanczos resize、并行 worker 和断点续处理。默认尺寸仍为 256，指定 512 则输出 512×512。保留身份目录（如 `1/n000002/0001_01.jpg` → `n000002/0001_01.png`），不重新做人脸检测或对齐。训练配置使用 `layout = "identity"` 和 `alignment = "ffhq"`，可作为 SRC 和 DST 使用。

## 3. FairFace -> ArcFace 112

FairFace 专门作为 `src` 身份池使用。

完整流程：

```bash
uv run --no-sync python -m tools.download_datasets fairface

uv run --no-sync python -m tools.postprocess_dataset fairface \
  datasets/downloads/fairface/*.parquet \
  --output datasets/fairface-arcface112
```

FairFace 模式不会简单把原图 resize 到 112，而是：

1. 从 Parquet 流式读取图片和 `race` 标签。
2. 使用项目内 RetinaFace 检测人脸及 5 点 landmarks。
3. 使用项目统一的 ArcFace canonical template 做仿射对齐。
4. 输出真正的 `112x112 RGB` ArcFace 身份图。
5. 按粗粒度人种目录分类。

默认使用 RetinaFace ResNet-50。

### 输出目录

```text
datasets/fairface-arcface112/
├── asian/
├── indian/
├── black/
├── white/
├── middle_eastern/
├── latino/
├── .postprocess.json
└── .failed.txt
```

当前映射：

| FairFace 原始标签 | 输出目录 |
| --- | --- |
| East Asian | `asian/` |
| Southeast Asian | `asian/` |
| Indian | `indian/` |
| Black | `black/` |
| White | `white/` |
| Middle Eastern | `middle_eastern/` |
| Latino_Hispanic | `latino/` |

`train` 和 `validation` 在这里没有不同用途，三个 Parquet 会一起处理并进入相同的人种目录。

输出文件名使用本地 shard 名保证唯一，例如：

```text
part-00000_000000.png
part-00001_043371.png
part-00002_010953.png
```

### 调整 GPU batch size

默认：

```text
--batch-size 128
```

显存不足时降低：

```bash
uv run --no-sync python -m tools.postprocess_dataset fairface \
  datasets/downloads/fairface/*.parquet \
  --output datasets/fairface-arcface112 \
  --batch-size 32
```

显存充足时可以提高，例如：

```bash
... --batch-size 256
```

是否更快取决于 GPU、RetinaFace 和 CPU 图片解码吞吐。

### 指定设备

默认：

```text
--device cuda
```

指定具体 GPU：

```bash
... --device cuda:0
```

PyTorch ROCm 环境同样使用 `cuda` / `cuda:0` 设备字符串。

### 调整检测置信度

默认：

```text
--confidence 0.9
```

例如：

```bash
... --confidence 0.85
```

不建议无理由降低阈值，因为 FairFace 最终用于身份编码，错误人脸或错误 landmarks 的影响通常比少量丢样本更大。

### 使用轻量 RetinaFace

默认使用 ResNet-50 RetinaFace。需要降低检测计算量时可以：

```bash
... --mobilenet
```

此时改用 MobileNet0.25 RetinaFace。用于正式构建身份数据集时，默认仍建议使用 ResNet-50。

### CPU 解码 / PNG 写入线程

```bash
... --workers 16
```

`--workers` 在 FairFace 模式下用于图片解码和输出 PNG 的线程池，不控制 RetinaFace GPU batch size。

## 4. 断点续处理

三种后处理模式（`zip` / `vggface2hq` / `fairface`）都支持断点续处理。

再次执行完全相同的命令即可：

```bash
uv run --no-sync python -m tools.postprocess_dataset fairface \
  datasets/downloads/fairface/*.parquet \
  --output datasets/fairface-arcface112
```

已经存在的完整 PNG 会被跳过。

输出目录包含：

```text
.postprocess.json
```

它记录输入文件、文件大小、mtime、处理版本和 FairFace 关键参数。若输入或参数与已有结果不一致，脚本会拒绝继续向同一个目录写入，避免把两套不同配置的数据混在一起。

如果要使用不同参数重新处理，建议直接指定新的输出目录，例如：

```bash
--output datasets/fairface-arcface112-conf085
```

### FairFace 无法检测到人脸

FairFace 模式中 RetinaFace 没有检测到人脸的样本会记录到：

```text
.failed.txt
```

再次运行时这些 key 会被跳过，避免永久重复尝试同一个失败样本。

## 5. 在训练配置中使用 FairFace

FairFace 输出已经是 ArcFace 112，因此必须作为 `data.src` 使用，并声明：

```toml
alignment = "arcface"
```

由于训练数据扫描当前不递归，每个人种目录分别配置一个 source：

```toml
[[data.src]]
path = "datasets/fairface-arcface112/asian"
adjustment = 0.0
alignment = "arcface"

[[data.src]]
path = "datasets/fairface-arcface112/indian"
adjustment = 0.0
alignment = "arcface"

[[data.src]]
path = "datasets/fairface-arcface112/black"
adjustment = 0.0
alignment = "arcface"

[[data.src]]
path = "datasets/fairface-arcface112/white"
adjustment = 0.0
alignment = "arcface"

[[data.src]]
path = "datasets/fairface-arcface112/middle_eastern"
adjustment = 0.0
alignment = "arcface"

[[data.src]]
path = "datasets/fairface-arcface112/latino"
adjustment = 0.0
alignment = "arcface"
```

如果当前目的主要是补充亚洲 ID，可以只添加：

```toml
[[data.src]]
path = "datasets/fairface-arcface112/asian"
adjustment = 0.0
alignment = "arcface"
```

`data.dst` 不接受 `alignment = "arcface"`，仍应使用 FFHQ 对齐图像。

## 6. 参数速查

### `download_datasets.py`

```text
dataset                 lpff / ffhq / fairface / vggface2hq / all
--root PATH               实际输出目录，默认 datasets/downloads
--source direct           Hugging Face 官方源
--source mirror           hf-mirror.com
--workers N               单文件并行 Range 数，默认 24
--chunk-size-mib N        持久分块大小，默认 128 MiB
--retries N               每个 Range 的失败重试次数；0 为持续重试
--force                   丢弃最终文件/断点状态后重新下载
--list                    只列出 artifact，不下载
```

### `postprocess_dataset`

子命令：`zip` / `vggface2hq` / `fairface`

```text
python -m tools.postprocess_dataset {zip|vggface2hq|fairface} archives ... --output PATH [--workers N]
```

ZIP / VGGFace2-HQ 模式：

```text
--size N                输出边长，默认 256
```

FairFace 模式：

```text
--size 112              固定为 112，通常无需传
--batch-size N          RetinaFace GPU batch，默认 128
--device DEVICE         默认 cuda
--confidence FLOAT      RetinaFace 阈值，默认 0.9
--mobilenet             使用 MobileNet0.25 RetinaFace
```

## 7. 常见错误

### `output directory belongs to a different postprocess run`

已有输出目录的 `.postprocess.json` 与本次输入或参数不一致。

不要直接混用。删除旧输出，或者换一个新的 `--output`。

### `output directory is not empty but has no .postprocess.json`

脚本拒绝向未知来源的非空目录写数据，以避免覆盖已有文件。

请选择空目录或新的输出路径。

### `flat-name collision`

ZIP 模式检测到两个输入图片压平后拥有相同文件名。需要先处理源数据命名冲突。

### `CUDA/ROCm device requested but torch.cuda.is_available() is false`

当前 PyTorch 环境没有可用 CUDA/ROCm GPU。检查当前 `uv` dependency group、驱动和运行环境。

### FairFace 处理后图片少于 97,698 张

优先检查：

```text
datasets/fairface-arcface112/.failed.txt
```

其中记录 RetinaFace 没检测到人脸的样本。实际最终数量等于 97,698 减去失败样本数。

## 8. PLSC WebFace42M FaceViT-B -> PyTorch

`convert_plsc_face_vit.py` converts the official PLSC
`FaceViT_base_patch9_112_WebFace42M_CosFace_pfc03_droppath005_mask005`
checkpoint into the PyTorch `state_dict` format used by `IDEncoder`.

Official source checkpoint:

```text
https://plsc.bj.bcebos.com/models/face/v2.4/FaceViT_base_patch9_112_WebFace42M_CosFace_pfc03_droppath005_mask005_1n8c_dp_mp_fp16o1.pdparams
SHA256: 2bb7c1a8f1aaf060eb23361aa5d8f16010dec45adc870d017070a2965f71d77b
```

The converter verifies this SHA-256 **before** calling `pickle.load`; any other
file is rejected. This both pins the model provenance and prevents unpickling
an arbitrary checkpoint.

Run from the repository root:

```bash
uv run --no-sync python -m tools.convert_plsc_face_vit \
  FaceViT_base_patch9_112_WebFace42M_CosFace_pfc03_droppath005_mask005_1n8c_dp_mp_fp16o1.pdparams \
  wf42m_cosface_face_vit_b_pfc03.pth
```

Conversion rules:

- Paddle `Linear.weight [in, out]` -> PyTorch `[out, in]` by transpose.
- Convolution and LayerNorm tensors keep their layout.
- BatchNorm `_mean` / `_variance` -> `running_mean` / `running_var`.
- PyTorch `num_batches_tracked` buffers are initialized to zero.
- The resulting state dict is loaded with `strict=True` before it is saved.

The script prints the generated file's SHA-256 for the current serialization.
Do not treat that output hash as a cross-version canonical identifier:
`torch.save` container bytes may differ across PyTorch versions even when all
tensor values are identical. The canonical provenance check is the source
PLSC checkpoint SHA-256 above.

The converted model is exposed as:

```text
IDEncoderProvider.WF42M_COSFACE_FACEVIT_B_PFC03
```

Its inference graph follows the PLSC FaceViT-B architecture and intentionally
does not use TransFace's patch-SE weighting module.
