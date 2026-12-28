# FieldSense E113（约 130M）基线与 Blackwell SM120 训练/推理加速

E113 是一个 **129,664,253 参数**（16 层 PET Transformer）的原子间势模型，包含直接预测力与应力的一阶实现（**NC**）以及由能量对坐标/应变求导得到保守力与应力的二阶实现（**C**）。

本仓库完整收录：
1. **便携原始严格 FP32 基线**（`source/`、`configs/`、`scripts/`）：零外部依赖锁文件，支持 CPU 离线冒烟验证与标准训练入口。
2. **加速路线 A — 无 Padding CSR + SM120 纯 TF32 第二巨核与一脉相承负载均衡栈**（`model-overlay/`、`other-optimization/`、`full-omat24/`、`long-balance/`、`build-kernels.py`）：严格保持 **4 字节 FP32 权重/激活存储（零 FP16/BF16/FP8）**，支持严格 IEEE FP32 与纯 TF32 张量核两种精度契约，覆盖全量 1.0082 亿结构 OMat24 的 50k NC → 30k C 串联长训（纯 TF32 MK2：**NC `254.87 ms/step` · C `296.85 ms/step`**）。
3. **加速路线 B — SM120 多精度混合训练（`FP32 / TF32 / BF16 / SFP16 / MXFP8 QMMA.SF`）与 3×FP16 高精度推理 SDK**（`e113_sm120/`、`mixprec/`、`kernels/`）：零侵入 Python SDK 与 `scripts/train.py --mixprec` 插件式加速，支持 `5.25M → 324.7M → 1.162B` 多尺度模型与 CUDA Graph 捕获回放（130M 8 卡：**NC `nc-bf16` `255 ms/step` / `nc-bf16-all` `226 ms/step` · C `c-sm120` `223.1 ms/step`**），并提供 `< 2e-6` 偏差的 FP32 等价快速推理（`1.5×–2.3×`）。

---

## 1. 快速开始（原始严格 FP32 基线）

在 Linux x86_64 上安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，可一键创建独立的 Python 3.12 环境并在 CPU 上离线验证 NC 与 C 模型：

```bash
git clone https://github.com/zhoushouxin00-aka/filedsense-e113.git
cd filedsense-e113
uv sync --locked --extra cpu
uv run --locked --extra cpu python scripts/smoke.py
```

使用自动生成的 ASE 示例数据各跑一步 NC 与 C 训练更新：

```bash
uv run --locked --extra cpu python scripts/train.py nc --demo --output-dir runs/demo-nc
uv run --locked --extra cpu python scripts/train.py c --demo \\
  --c-parent runs/demo-nc/checkpoints/step-00000001.pt --output-dir runs/demo-c
```

- **核心源码与配置**：[模型构建入口](source/src/orbv3_repro/models.py) · [PET 主干](source/orb-models/orb_models/forcefield/local_recipe_processor.py) · [NC 配置](configs/nc.toml) · [C 配置](configs/c.toml) · [训练入口](scripts/train.py) · [第三方许可](licenses/README.md)
- **原始八卡严格 FP32 基准**：单机 8 × RTX PRO 5000 72GB Blackwell 上 NC **998.26 ms/step**、C **1,633.93 ms/step**（[历史复跑说明](docs/reproduce.md) · [原始采集记录](evidence/historical-baseline.json)，入口 `./run-baseline.sh`）。

---

## 2. 加速路线 A：无 Padding CSR + SM120 纯 FP32 / 纯 TF32 巨核栈（4 字节存储）

在不引入任何低比特（零 BF16/FP16/FP8）的前提下，沿 **T16/T17 负载均衡 → 分桶精确算子 → 无 Padding CSR + `NC → C` 一脉相承负载均衡 → SM120 TF32 Tensor-Core MK1 → 全链路零物化融合 Pure-TF32 MK2** 演进，在单机 8 × RTX PRO 5000 72GB 上实测全量 OMat24（1.0082 亿结构）50,000 步 NC 与 30,000 步 C 全程零尖峰、零回退：

| 阶段 | 精度与配方 | 稳态 `p50` (`ms/step`) | 全局吞吐 (`struct/s`) | 峰值 / 稳态显存 (`GiB`) | 相对原始基线加速 |
| --- | --- | ---: | ---: | ---: | ---: |
| **NC** (`128×1×8`) | 原始严格 FP32 基线 | `955.9 – 998.3` | `~1,026` | `65.6` | `1.00×` |
| **NC** (`128×1×8`) | 严格 FP32 分桶算子（`--stable-1p5x`） | `530.95` | `1,929` | `55.9` | `1.80× – 1.88×` |
| **NC** (`128×1×8`) | 严格 FP32 无 Padding CSR（`--unpadded`） | `492.64` | `2,079` | `46.56` | `1.94× – 2.03×` |
| **NC** (`128×1×8`) | SM120 TF32 CSR 第一巨核（`--unpadded --precision tf32`） | `306.37` | `3,342` | `46.60`（活跃 `41.74`） | `3.12× – 3.26×` |
| **NC** (`128×1×8`) | **SM120 Pure-TF32 第二巨核（`--megakernel2 tier1`）** | **`254.87`** | **`4,018`** | `39.29`（活跃 **`33.11`**） | **`3.75× – 3.92×`**（MFU `42.5%`） |
| **C** (`32×2×8`) | 原始严格 FP32 基线 | `1,602.5 – 1,633.9` | `~313` | `55.3` | `1.00×` |
| **C** (`32×2×8`) | 严格 FP32 分桶二阶算子（`--stable-1p5x`） | `697.60` | `734` | `41.0` | `2.30× – 2.34×` |
| **C** (`32×2×8`) | 严格 FP32 无 Padding CSR（`--mode unpadded`） | `599.94` | `853` | `29.54` | `2.67× – 2.72×` |
| **C** (`32×2×8`) | SM120 TF32 CSR 第一巨核（`--mode unpadded --precision tf32`） | `386.80` | `1,324` | `29.46`（活跃 `23.79`） | `4.14× – 4.22×` |
| **C** (`32×2×8`) | **SM120 Pure-TF32 第二巨核（`--megakernel2 tier1`）** | **`296.85`** | **`1,725`** | `31.50`（活跃 **`19.61`**） | **`5.40× – 5.50×`**（MFU `36.2%`） |

构建与运行入口：

```bash
# 编译 24 个 SM120 原生算子与 CUPTI 采集扩展
python3 -B build-kernels.py all

# T16/T17 八卡算子复跑与算子优化前对照
./run-kernels.sh nc kernels-nc
./run-kernels.sh c kernels-c
./run-before-kernels.sh nc before-nc

# 全量 OMat24 Pure-TF32 MK2 单轮/长训复跑（详见 full-omat24/README.md）
python3 -B full-omat24/replay.py --phase nc --unpadded --precision tf32 --megakernel2 tier1 --output runs/omat24-mk2
```

详见：[NC → C 全量 OMat24 复跑指南](full-omat24/README.md) · [纯 FP32/TF32 算子构建与复跑说明](docs/reproduce-pure-tf32.md) · [E113 架构说明](docs/e113-architecture.md) · [算子选择与消融记录](docs/kernel-selection.md) · [长训实验台账](docs/experiment-ledger.md)。

---

## 3. 加速路线 B：SM120 混合精度训练（`BF16 / SFP16 / MXFP8`）与高精度快速推理 SDK

面向 NVIDIA Blackwell（`sm_120` / `sm_120a`）的可选零侵入加速模块位于 `e113_sm120/`、`mixprec/` 与 `kernels/`（共 22 个便携 CUDA / PTX / Triton 扩展，自动适配 CUDA 12.8 / 13.0 / 13.1），不修改任何冻结模型源码：

- **五级细粒度混合精度训练**：结合 FP32（主权重/AdamW/EMA/物理头/累加器）、3×TF32 & 1×TF32（中心化局部注意力与投影）、BF16（常驻块与 DDP 梯度通信减半）、SFP16（`E8M0-G32` 块缩放激活）与 Blackwell 原生 **OCP MXFP8（`E4M3 + E8M0-G32` `QMMA.SF`）** 二阶 `B2-wgrad` 张量核归约：
  - **129.7M 8 卡实测**：NC `nc-bf16` **`255 ms/step`**（`1.98×`，显存 `−34.8%`，$\kappa_{103}$ `0.3330` vs FP32 `0.3335`）、`nc-bf16-all` **`226 ms/step`**（`2.23×`）；C `c-sm120` 稳态 **`223.1 ms/step`**（20k 全程均值 `226.35 ms/step`，**`2.56×` FP32 / `1.75×` TF32**，显存 `18.10 GiB` `−39.3%`，WBM 收敛率 `99.82%`）。
  - **多尺度扩展（`--any-shape`）**：支持 `5.25M → 324.7M（4.33× 8 卡 FP32）→ 1.162B（打破 FP32/TF32 OOM 墙）`。
- **高精度 FP32 等价推理（`enable_fp32_inference` + `install_fast_graph`）**：禁用 TF32/BF16，采用 **3×FP16 22-bit 尾数分解 + FP32 累加** 与向量化 PBC 建图，获得 **`1.5×–2.3×`** 推理加速且 E/F/S 最大绝对偏差 `< 2e-6`。

构建与运行入口：

```bash
# 1. 安装 CUDA 12.8 环境并一键编译全部 22 个扩展
uv sync --locked --extra cu128
uv run --locked --extra cu128 python -m e113_sm120 build --jobs 8

# 2. 通过 scripts/train.py --mixprec 启用加速（不加 --mixprec 则完全走原版严格 FP32）
python scripts/train.py nc --train-db /path/to/train.db --output-dir runs/nc-bf16 --gpus 8 --mixprec nc-bf16
python scripts/train.py c --train-db /path/to/train.db \\
  --c-parent runs/nc-bf16/checkpoints/step-00050000.pt --output-dir runs/c-sm120 --gpus 8 --mixprec c-sm120
```

详见：[SM120 混合精度与推理加速完整说明及物理评测](docs/SM120_ACCELERATION.md)。
