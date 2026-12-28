# FieldSense E113 原始基线

E113 是一个约 1.30 亿参数的原子间势模型。这里收录原始 NC 和 C 两种实现。NC 直接预测力和应力，C 由能量求导得到力和应力。两者使用相同的 16 层 PET 主干。

## 克隆后运行

在 Linux x86_64 上安装 uv。下面的命令会为仓库创建独立的 Python 3.12 环境。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/zhoushouxin00-aka/filedsense-e113.git
cd filedsense-e113
uv sync --locked --extra cpu
uv run --locked --extra cpu python scripts/smoke.py
```

首次安装需要从公开软件包索引获取 Python 和依赖。安装后，CPU 示例可离线运行。它随机初始化原版 NC、C，使用仓库里的原始参考统计和现场生成的硅结构，检查参数量与训练损失反传。运行示例只需要 CPU。
已有 Python 3.12 和 PyTorch 环境时，也可以运行 `python -m pip install -e .` 安装本仓库及其依赖，再运行 `python scripts/smoke.py`。

## 训练

下面两条命令用自动生成的 ASE 数据和缩小的模型，各跑一次 NC 和 C 的训练更新。

```bash
uv run --locked --extra cpu python scripts/train.py nc --demo --output-dir runs/demo-nc
uv run --locked --extra cpu python scripts/train.py c --demo \
  --c-parent runs/demo-nc/checkpoints/step-00000001.pt --output-dir runs/demo-c
```

用 `--train-db` 指定带能量、力和应力标签的本地 ASE 数据库，即可用原始模型尺寸训练。C 通过 `--c-parent` 加载同一模型尺寸的 NC EMA checkpoint。训练参数见 `python scripts/train.py --help`。[训练入口](scripts/train.py)

## 模型与配置

- [模型构建入口](source/src/orbv3_repro/models.py)组装 NC 和 C。[PET 主干](source/orb-models/orb_models/forcefield/local_recipe_processor.py)实现 E113 的局部消息传递。
- [NC 配置](configs/nc.toml)和 [C 配置](configs/c.toml)保留原始模型配方。`configs/pet-statistics.json` 提供模型使用的固定元素参考能和归一化统计。
- 两个源码包直接取自历史冻结归档（`4c0f21fb2f4aed940721257c95293e0e7ba65691`，归档 SHA-256 为 `5a63d44d471861d14595a61f14ded3321691e2b62dc56a72b214bf327affa249`）。[第三方许可](licenses/README.md)

## 历史性能

原始八卡严格 FP32 采集记录为 NC **998.26 ms/step**、C **1,633.93 ms/step**。重测这些数字需要 OMat24 数据、八张 NVIDIA GPU、Nsight Systems 以及历史 C 初始化权重等输入。[历史复跑说明](docs/reproduce.md) · [原始采集记录](evidence/historical-baseline.json)

## SM120 混合精度与高精度 FP32 推理加速

面向 NVIDIA Blackwell（`sm_120` / Compute Capability `12.0`）的可选零侵入加速模块位于 `e113_sm120/`、`mixprec/` 与 `kernels/`，不修改任何冻结模型源码。在 GPU 环境中使用 `uv sync --locked --extra cu128` 安装依赖并运行 `uv run --locked --extra cu128 python -m e113_sm120 build --jobs 8` 一键编译后，可在 `scripts/train.py` 中附加 `--mixprec {nc-bf16,nc-bf16-all,c-tf32,c-sm120,c-sm120-cudagraph}` 开启训练加速，或在禁用 TF32 且 `model.eval().requires_grad_(False)` 后通过 `e113_sm120.enable_fp32_inference(model)` 开启高精度 FP32 等价推理加速（3×FP16 22-bit 尾数分解 + FP32 累加，E/F/S 最大绝对偏差 `< 2e-6`）。详见 [SM120 加速使用说明与实测效果](docs/SM120_ACCELERATION.md)。
