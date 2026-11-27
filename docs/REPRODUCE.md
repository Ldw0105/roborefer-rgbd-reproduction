# GPU 复现

[README](../README.md) 中的 CPU 复算使用已保存的预测。以下命令沿用 R01–R07 的原始权重、数据和训练入口，适用于 Linux x86_64 / WSL2 的 Bash。CUDA 运行时间及底层浮点计算会受软硬件环境影响。

## 实测环境和资源

原运行环境为 Ubuntu 24.04.5 LTS（WSL2）、Python 3.10.14、RTX 4060 Laptop 8,188 MiB（SM 8.9）、驱动 610.88。使用 PyTorch 2.5.1+cu124、Transformers 4.49.0、Accelerate 1.3.0、FlashAttention 2.7.4.post1、NumPy 1.26.4、Pillow 11.1.0，此外固定 Ray 2.42.0、aiohttp 3.11.12、PEFT 0.14.0、ring-flash-attn 0.1.4 和 ijson 3.3.0。

| 资源 | 修订号 | 用途 |
| --- | --- | --- |
| Zhoues/RoboRefer | `d97a995ad28376720a4c8beb64915c58ed16c844` | 源码和 `Evaluation/summarize_acc.py`。 |
| Zhoues/RoboRefer-2B-SFT | `5838509249e43bc135ce55d05eace34edd2ffaf4` | 统一 SFT 初始化，约 4.94 GB。 |
| BAAI/RefSpatial-Bench | `5cb4c34a36c09962442fc5b76e2e462b75008329` | Location、Placement 和 Unseen 的图像、掩膜和题目。 |
| depth-anything/Depth-Anything-V2-Large | `cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9` | R04 的相对深度权重。 |
| JingkunAn/RefSpatial | `519a6fd43aee2d0ed1366776e50f9456d212f94f` | 仅读取 Simulator 的元数据、RGB 和深度归档。 |

下载器验证文件大小和 SHA-256，普通 Git 对象使用 Git blob 哈希。训练划分按图像固定。 [资产与实验清单](../configs) · [官方评分脚本哈希和 Git 依赖版本](../configs/upstream.json)

## 安装

从仓库根目录运行。使用隔离的 Python 3.10 环境，并确保 NVIDIA 驱动可在 Linux/WSL2 中运行 CUDA 12.4。

~~~bash
release="$PWD"
upstream="$release/.upstream/RoboRefer"
assets="$release/.assets"
artifacts="$release/artifacts"

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -r requirements-replay.txt
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu124

mkdir -p .upstream artifacts
git clone https://github.com/Zhoues/RoboRefer.git "$upstream"
git -C "$upstream" checkout --detach d97a995ad28376720a4c8beb64915c58ed16c844
git -C "$upstream" apply "$release/patches/roborefer-compatibility.patch"
python - "$upstream/pyproject.toml" <<'PY'
from pathlib import Path
import sys

project = Path(sys.argv[1])
data = project.read_text()
old = 's2wrapper@git+https://github.com/bfshi/scaling_on_scales"'
assert data.count(old) == 1
project.write_text(data.replace(old, old[:-1] + '@9c008a37540e761f53574b488979db6e49a64312"'))
PY
~~~

如果已按 CPU 复算步骤检出上游版本，从兼容补丁开始复用该 checkout。CLIP 和 lighteval 已在上游 `pyproject.toml` 固定。Linux CPython 3.10、Torch 2.5 和旧 C++ ABI 使用以下 FlashAttention wheel。命令中的哈希来自 R01 的实测环境。

~~~bash
mkdir -p "$assets/wheels"
wheel="$assets/wheels/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
curl -fL --retry 3 -C - -o "$wheel" \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
printf '%s  %s\n' b267f80a08e516292cdd748056a2178a45b8abedf7fca123292eb17c21c8c87c "$wheel" | sha256sum -c -
python -m pip install --no-deps "$wheel"
DS_BUILD_OPS=0 PIP_BUILD_CONSTRAINT="$release/configs/build-constraints.txt" \
  python -m pip install -c "$release/configs/runtime-constraints.txt" \
  -e "$upstream[train,eval]" peft==0.14.0 ring-flash-attn==0.1.4 ijson==3.3.0
python -m pip check
python - <<'PY'
import llava
import torch
from flash_attn import flash_attn_qkvpacked_func

assert torch.cuda.is_bf16_supported()
x = torch.randn(1, 64, 3, 4, 32, device="cuda", dtype=torch.bfloat16)
y = flash_attn_qkvpacked_func(x)
assert y.shape == (1, 64, 4, 32) and torch.isfinite(y).all().item()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
PY
~~~

R01 所用 Decord 0.6.0 上游 wheel 的内部标签为 `cp36-cp36m-manylinux2010_x86_64`，实测修正为与发布文件名一致的 `py3-none-manylinux2010_x86_64`，重打包后通过 Python 3.10 的 CPU 导入。在 `pip check` 前可先执行以下步骤复现这项修正。

~~~bash
python -m pip download --only-binary=:all: --no-deps -d "$assets/wheels" decord==0.6.0
decord="$assets/wheels/decord-0.6.0-py3-none-manylinux2010_x86_64.whl"
printf '%s  %s\n' 51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976 "$decord" | sha256sum -c -
python scripts/retag_decord.py "$decord" "$assets/wheels/retagged"
python -m pip install --force-reinstall --no-deps "$assets/wheels/retagged/$(basename "$decord")"
python -c 'import decord; print(decord.__version__, decord.cpu())'
~~~

## R02–R04 · 基线

~~~bash
python scripts/fetch_assets.py benchmark sft depth
ln -s "$assets/RefSpatial-Bench" "$upstream/Evaluation/RefSpatial-Bench"

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$upstream"
export ROBO_CKPT="$assets/weights/RoboRefer-2B-SFT"

infer() {
  (cd "$upstream"; python "$release/scripts/eval_refspatial.py")
}
score() {
  (cd "$upstream/Evaluation"; python summarize_acc.py --model_name "$1" --task_name "$2")
}

ROBO_RUN=RoboRefer-R02-rerun ROBO_TASKS=Location ROBO_LIMIT=5 infer
score RoboRefer-R02-rerun Location
ROBO_RUN=RoboRefer-R03-rerun infer

PYTHONPATH="$upstream/API/Depth_Anything_V2:$upstream" \
  python scripts/generate_depth_cache.py \
  --benchmark-dir "$assets/RefSpatial-Bench" \
  --dataset-manifest configs/benchmark-files.json \
  --depth-model-path "$assets/weights/depth-anything-v2-large/depth_anything_v2_vitl.pth" \
  --model-manifest configs/depth-model.json \
  --output-dir "$artifacts/r04-depth" \
  --manifest-out "$artifacts/r04-depth-manifest.json" \
  --input-size 518
ROBO_RUN=RoboRefer-R04-rerun ROBO_DEPTH_ROOT="$artifacts/r04-depth" infer

for task in Location Placement Unseen; do
  score RoboRefer-R03-rerun "$task"
  score RoboRefer-R04-rerun "$task"
done
~~~

R04 的输入尺寸为 518，FP32 估计后按每张图归一化到 8 位灰度并保存为三通道 PNG。文件按任务目录保存，沿用 RGB 文件的编号及分辨率。R07 的逐字节复算要求与原缓存的 PNG 哈希一致。 [R04 的原始缓存索引](../configs/r04-depth.json)

## R05–R07 · 投影层训练

~~~bash
python scripts/fetch_assets.py simulator
python scripts/prepare_simulator.py --run both

python scripts/train.py r05
python scripts/train.py r06 --candidate lr5e-5-s50
python scripts/train.py r06 --candidate lr2p5e-5-s75

python scripts/prepare_dropout.py
python scripts/train.py r07 --arm clean-trained
python scripts/train.py r07 --arm noise-trained
~~~

已完成运行的 projector 哈希、各候选验证 NLL 和固定遮挡组的损失与显存记录见 [checkpoint 清单](../results/checkpoints.json)。重新训练时，封存的基础 SFT 权重从 Hugging Face 获取，投影层由训练入口输出。`artifacts/` 下各 attempt 目录同时包含 `training.log` 和 `training-audit.json`。

| 运行 | 复现后的投影层路径 |
| --- | --- |
| R05 | `artifacts/align-smoke/attempts/r05/projector.safetensors` |
| R06 选定候选 | `artifacts/align-main-seed42/attempts/lr5e-5-s50/projector.safetensors` |
| R07 干净组 | `artifacts/depth-robustness-seed42/attempts/clean-trained/projector.safetensors` |
| R07 噪声组 | `artifacts/depth-robustness-seed42/attempts/noise-trained/projector.safetensors` |

用环境变量 `ROBO_PROJECTOR` 严格替换 SFT 的投影层，再按上一节方法评分。例如，R06 分别用原深度缓存和纯 RGB 复测。

~~~bash
r05="$artifacts/align-smoke/attempts/r05/projector.safetensors"
r06="$artifacts/align-main-seed42/attempts/lr5e-5-s50/projector.safetensors"
ROBO_RUN=RoboRefer-R05-rerun ROBO_LIMIT=5 ROBO_TASKS=Location \
  ROBO_DEPTH_ROOT="$artifacts/r04-depth" ROBO_PROJECTOR="$r05" infer
score RoboRefer-R05-rerun Location

ROBO_RUN=RoboRefer-R06-RGB-D-rerun ROBO_DEPTH_ROOT="$artifacts/r04-depth" ROBO_PROJECTOR="$r06" infer
ROBO_RUN=RoboRefer-R06-RGB-rerun ROBO_PROJECTOR="$r06" infer

r07="$artifacts/depth-robustness-seed42"
for arm in clean-trained noise-trained; do
  projector="$r07/attempts/$arm/projector.safetensors"
  ROBO_RUN="RoboRefer-R07-$arm-original-rerun" ROBO_DEPTH_ROOT="$artifacts/r04-depth" ROBO_PROJECTOR="$projector" infer
  ROBO_RUN="RoboRefer-R07-$arm-perturbed-rerun" ROBO_DEPTH_ROOT="$r07/perturbed-depth-cache" ROBO_PROJECTOR="$projector" infer
done

for run in RoboRefer-R06-{RGB-D,RGB}-rerun RoboRefer-R07-{clean,noise}-trained-{original,perturbed}-rerun; do
  for task in Location Placement Unseen; do score "$run" "$task"; done
done
~~~
