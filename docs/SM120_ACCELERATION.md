# FieldSense E113 SM120 混合精度训练与高精度 FP32 推理加速

本模块在**零侵入冻结模型源码（`source/`、`configs/`）**的前提下，为 FieldSense E113（NC 一阶与 C 二阶保守原子间势）提供面向 **NVIDIA Blackwell（`sm_120` / `sm_120a`）** 的全栈融合训练加速与高精度 FP32 等价推理加速。

---

## 一、使用说明

### 1. 环境要求与安装

- **操作系统与 Python**：Linux x86_64，Python 3.12（与 `pyproject.toml` 一致）
- **GPU 与工具链**：
  - SM120 训练与高精度 FP32 推理加速：NVIDIA Blackwell GPU（`sm_120a` 要求 Compute Capability `== 12.0`）、CUDA Toolkit `>= 12.8`（推荐 13.0/13.1，`nvcc` 通过 `CUDA_HOME`、`PATH` 或 `/usr/local/cuda` 自动发现）、PyTorch 2.8（CUDA 12.8+）
  - CPU 冒烟与原版基线运行零额外依赖

在 GPU 节点上使用 `cu128` 额外依赖安装并激活环境（CPU 冒烟环境请用 `--extra cpu`）：

```bash
uv sync --locked --extra cu128
```

### 2. 一键编译全部 CUDA/PTX 扩展

在仓库根目录执行（默认并行编译全部 22 个 SM120 / C / NC / Eval 扩展，并自动调用 `cuobjdump` 执行审计：全部 SM120a 核心训练与推理内核强制 `STACK=0` / `LOCAL=0`，9 个 legacy 兼容回退内核汇报为受限栈帧 `max_stack<=48B`、`LOCAL=0`）：

```bash
uv run --locked --extra cu128 python -m e113_sm120 build --jobs 8
```

常用子命令：

```bash
uv run --locked --extra cu128 python -m e113_sm120 info                  # 检查 GPU 架构、Green Context 支持与扩展就绪状态
uv run --locked --extra cu128 python -m e113_sm120 build --sm120-only    # 仅编译 SM120a 核心训练与推理扩展
uv run --locked --extra cu128 python -m e113_sm120 summary               # 打印当前进程的算子命中遥测摘要
```

### 3. CLI 训练（`scripts/train.py`）

不传 `--mixprec` 时，`scripts/train.py` 保持与原版严格 FP32 基线一致。通过 `--mixprec` 按需开启混合精度加速：

```bash
# 一阶 NC 训练（推荐预设：边 + 逆边常驻 BF16，编码器与输出头严守 FP32）
uv run --locked --extra cu128 python scripts/train.py nc --train-db /path/to/train.db \
  --output-dir runs/nc-bf16 --gpus 8 --mixprec nc-bf16

# 一阶 NC 高吞吐预设（边 / 逆边 / 几何 / 注意力常驻 BF16，Node-FFN 保持原版路径，编码器与输出头严守 FP32）
uv run --locked --extra cu128 python scripts/train.py nc --train-db /path/to/train.db \
  --output-dir runs/nc-bf16-all --gpus 8 --mixprec nc-bf16-all

# 二阶 C 旗舰训练（SM120a 全栈融合 + OCP MXFP8 权重梯度 + Green Context + BF16 DDP 通信）
# 注：--c-parent 传入上一步 NC 目录中 checkpoints/last.json 记录的步数化 checkpoint（如 step-00050000.pt）
uv run --locked --extra cu128 python scripts/train.py c --train-db /path/to/train.db \
  --c-parent runs/nc-bf16/checkpoints/step-00050000.pt \
  --output-dir runs/c-sm120 --gpus 8 --mixprec c-sm120

# 二阶 C + 桶化全微批 CUDA Graph 捕获
uv run --locked --extra cu128 python scripts/train.py c --train-db /path/to/train.db \
  --c-parent runs/nc-bf16/checkpoints/step-00050000.pt \
  --output-dir runs/c-sm120-cg --gpus 8 --mixprec c-sm120-cudagraph

# 二阶 C 原生 TF32 基线（同样支持 --mixprec c-tf32）
uv run --locked --extra cu128 python scripts/train.py c --train-db /path/to/train.db \
  --c-parent runs/nc-bf16/checkpoints/step-00050000.pt \
  --output-dir runs/c-tf32 --gpus 8 --mixprec c-tf32
```

自定义多尺度模型（如 324.7M `N=2048, E=512, lat=512`）请通过 `e113_sm120.train_entry` 传入自定义 TOML 配置（`scripts/train.py` 默认固定使用 `configs/c.toml` 的 129.7M 架构）：

```bash
uv run --locked --extra cu128 python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m e113_sm120.train_entry --preset c-sm120 --any-shape -- --config /path/to/custom_320m.toml
```

单机快速 CUDA 冒烟验证：

```bash
uv run --locked --extra cu128 python scripts/train.py nc --demo --device cuda \
  --mixprec nc-bf16 --output-dir runs/demo-nc-cuda
uv run --locked --extra cu128 python scripts/train.py c --demo --device cuda --mixprec c-sm120 \
  --c-parent runs/demo-nc-cuda/checkpoints/step-00000001.pt --output-dir runs/demo-c-cuda
```

### 4. `e113_sm120` Python SDK

一行开启训练加速或使用作用域上下文管理器（退出或调用 `disable()` 时卸载运行时补丁并恢复先前状态）：

```python
import e113_sm120

# 全局启用（预设自动推断阶段：c-sm120 / c-sm120-cudagraph / c-tf32 / nc-bf16 / nc-bf16-all）
e113_sm120.enable("c-sm120", any_shape=False)

# 或作用域启用（支持自定义多尺度模型时传入 any_shape=True）
with e113_sm120.accelerated("c-sm120", any_shape=True):
    ...

# 查询各子系统算子命中与回退计数，并卸载加速钩子
print(e113_sm120.format_summary())
e113_sm120.disable()
```

也可直接调用独立函数式算子（其中 `sm120_swiglu_ffn`、`sm120_silu_mlp` 与 `sm120_local_attention` 支持二阶求导 `create_graph=True`，`sm120_wgrad` 为一阶权重梯度原语，用于二阶反传内部）：

```python
y_ffn = e113_sm120.sm120_swiglu_ffn(x, gamma, w1, b1, w2, b2, mode="auto")
y_mlp = e113_sm120.sm120_silu_mlp(x_silu, w1_silu, b1_silu, w2_silu, b2_silu, mode="act_quant")
csr_meta = e113_sm120.build_csr_meta(senders, n_nodes, log_cutoff)
o = e113_sm120.sm120_local_attention(qkv, log_cutoff, csr_meta, prec_mode="3xtf32")
dw = e113_sm120.sm120_wgrad(grad_out, inp)
```

### 5. 高精度 FP32 等价推理加速与快速周期构图

针对声子热导率（$\kappa_{103}$）、结构弛豫（WBM）等要求高精度 FP32 数值等价的离线评测场景，提供基于 SM120 **3×FP16 22-bit 尾数分解 + FP32 累加**（禁用 TF32/BF16，实测能量/力/应力最大绝对偏差 `< 2e-6`）的推理引擎，以及与原版 `compute_pbc_radius_graph` 边集一致的快速周期邻域构图。调用前需先禁用 PyTorch TF32 并将模型置为冻结推理模式：

```python
import torch
import e113_sm120

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

model.eval().requires_grad_(False)
e113_sm120.enable_fp32_inference(model)

# 可选：开启与原版周期边集完全一致的快速邻域构图
e113_sm120.install_fast_graph()

# 或使用上下文管理器自动还原（内部自动禁用 CPU/CUDA AMP autocast）
with e113_sm120.fast_fp32_inference(model), e113_sm120.fast_graph_context():
    ...
```

### 6. 自包含测试验证

`pytest` 不在主运行依赖中，通过 `uv run --with pytest` 按需拉起即可：

```bash
# CPU 冒烟与单元测试
uv run --locked --extra cpu python scripts/smoke.py
uv run --locked --extra cpu --with pytest python -m pytest -v e113_sm120/tests

# SM120 GPU 完整测试（含 130M/多尺度训练、CUDA Graph CLI 演示与高精度 FP32 推理/快速构图）
uv run --locked --extra cu128 --with pytest python -m pytest -v e113_sm120/tests
```

---

## 二、核心技术与精度安全设计

- **严格精度分区**：编码器边支路、输出适配器与全部 5 个物理/置信度输出头（能量、参考能、力、应力、置信度）始终严守 FP32；二阶保守训练中，前向与一阶求力（`Fwd`/`B1`）保持高精度（TF32 / 3×TF32 注意力与均值居中防相消，投影残差 RMSNorm 防止高共线相消），仅在二阶权重梯度（`B2-wgrad`）及块缩放保护的中间激活（`SFP16-E8M0-G32` / `OCP MXFP8`）使用低精度 Tensor Core。
- **SM120a 零溢出定制内核栈**：采用 TMA 2D 异步加载、手写 PTX `mma.sync` / `QMMA.SF`、双阶段微重算（`bf16_dh`）、预排序 CSR 逆边散射、任务级 `beta=1` 权重梯度直加与 CUDA Green Context SM 分区重叠调度；`cuobjdump` 构建审计在 CUDA 12.8 / 13.0 / 13.1 上对全部 457 个 `sm_120a` 核心及推理内核强制零栈帧零溢出（`STACK=0, LOCAL=0`），并对 9 个旧版 `sm_120` NVRTC 流式回退内核执行有界栈帧检查（`STACK<=48B, LOCAL=0`）。
- **多尺度架构家族支持**：SM120 注意力、FFN、逆边融合与几何融合内核覆盖已验证的多尺度宽度/头数/深度家族（`L = 2..16`、`E = 96..768`、`N = 384..3072`、`Dh ∈ {12, 16, 18, 24, 32, 48, 64}`），并在启用 `--any-shape` 时激活多尺度配置兼容守卫与可选动态 EMA 预热（`c_ema_warmup`）。

---

## 三、实现效果

所有训练与离线评测均在 **NVIDIA RTX PRO 5000 72GB Blackwell（`sm_120`）** 节点上实测，所有离线物理评测（$\kappa_{103}$ 与 WBM 12,848 结构）均在**禁用 TF32/BF16 的严格 FP32 推理模式**下执行。

### 1. 标准 129.7M 模型 8 卡训练吞吐、显存与物理评测闭环

| 阶段 | 配置 | 8 卡端到端提速 | 8 卡单步 / 全程耗时 | 峰值显存变化 | 严格 FP32 离线物理评测（$\kappa_{103}$ / WBM） |
|---|---|---:|---:|---:|---|
| **NC 一阶** | 严格 FP32 基线 | `1.00×` | `0.505 s/step` (`6.9 h`) | `63.5 GiB` | $\kappa_{103}$ `0.3335` · WBM F1 `0.5305` · RMSD `0.0732 Å` |
| **NC 一阶** | **`nc-bf16`（推荐）** | **`1.98×`** | **`0.255 s/step` (`3.5 h`)** | **`41.4 GiB` (`−34.8%`)** | $\kappa_{103}$ **`0.3330`** · WBM F1 **`0.5300`** · RMSD **`0.0727 Å`** |
| **NC 一阶** | **`nc-bf16-all`** | **`2.23×`** | **`0.226 s/step`** | **`36.1 GiB` (`−43.1%`)** | 高吞吐选项（Node-FFN 保持原版路径），按需选用 |
| **C 二阶** | 严格 FP32 基线 | `1.00×` | `~11,582 s` (`3.22 h` / 20k) | `29.82 GiB` | $\kappa_{103}$ `0.1837` · WBM F1 `0.5494` · RMSD `0.0697 Å` |
| **C 二阶** | 原生 TF32 (`c-tf32`) | `1.46×` FP32 | `7,912 s` (`2.20 h` / 20k) | `29.82 GiB` | $\kappa_{103}$ `0.1759` · WBM DAF `3.5817` · F1 `0.5586` · RMSD `0.0696 Å` |
| **C 二阶** | **`c-sm120`（旗舰）** | **`2.56×` FP32**<br>**`1.75×` TF32** | **`4,527 s` (`1.26 h` / 20k，全程均摊 `226.35 ms/step`)**<br>*(稳态单步：4 卡 `218.8 ms`，8 卡 `223.1 ms`)* | **`18.10 GiB` (`−39.3%`)** | $\kappa_{103}$ **`0.1751`** (`n_imag=2`) · WBM DAF **`3.6235`** · F1 `0.5319` · RMSD `0.0706 Å` · 收敛率 `99.82%`（20k 步 0 NaN / 0 回退） |

### 2. 多尺度保守模型（`5.25M → 324.7M → 1.162B`）端到端加速与显存压缩

单卡与 8 卡 DDP 实测（`c-sm120` vs 严格 FP32 / 原生 TF32；表中 `Batch (×GA)` 为单卡微批 × 梯度累积步数，8 卡全局批大小为单卡 `× 8`）：

| 参数量（`L·N·E·H·Dh·lat`） | 单卡 Batch（`×GA`） | 单卡稳态中位耗时（ms）<br>`FP32 / TF32 / c-sm120` | 单卡端到端提速<br>`vs FP32` / `vs TF32` | 单卡峰值分配显存（GiB）<br>`FP32 → c-sm120` | 8 卡 DDP 实测（等单卡批大小） |
|---|---|---:|---:|---:|---|
| **`5.25M`** (`4·384·96·8·12·184`) | `32×2` | `149.8 / 131.7 /` **`72.3`** | **`2.07×`** / `1.82×` | `5.83 → 2.83` (`−51.5%`) | — |
| **`21.15M`** (`8·576·144·8·18·184`) | `32×2` | `365.9 / 317.9 /` **`115.2`** | **`3.18×`** / `2.76×` | `15.51 → 7.66` (`−50.6%`) | — |
| **`36.98M`** (`8·768·192·8·24·184`) | `32×2` | `460.6 / 369.4 /` **`124.8`** | **`3.69×`** / `2.96×` | `19.86 → 8.60` (`−56.7%`) | — |
| **`65.08M`** (`8·1024·256·8·32·184`) | `32×2` | `336.7 / 241.5 /` **`118.3`** | **`2.85×`** / `2.04×` | `19.15 → 9.64` (`−49.7%`) | — |
| **`129.66M`** (`16·1024·256·8·32·184`) | `32×2` | `620.8 / 421.5 /` **`230.7`** | **`2.69×`** / `1.83×` | `33.88 → 19.24` (`−43.2%`) | 8 卡 `223.1 ms/step`（512 struct/step，独立 8 卡实测；`2,295 struct/s`） |
| **`324.66M`** (`10·2048·512·8·64·512`) | `32×2` | `1892.9 / 1375.4 /` **`447.4`** | **`4.23×`** / `3.07×` | `65.62 → 25.35` (`−61.4%`) | **`1,004.3 struct/s`**（512 struct/step，`4.33×` 同批 8 卡 FP32；单卡 `143.0 struct/s` → 8 卡 `87.8%` 扩展效率） |
| **`1.162B`** (`16·3072·768·12·64·512`) | `8×2` / `16×2` | `1281.2 / 825.2 /` **`396.6`** *(b8)*<br>`OOM / OOM /` **`621.9`** *(b16)* | **`3.23×`** / `2.08×` *(b8)*<br>**突破 FP32/TF32 OOM 墙** *(b16)* | `64.06 → 37.36` (`−41.7%`)<br>`OOM → 46.84` *(b16)* | **`195.8 struct/s`**（`42.3 GiB`，0 回退 / 0 NaN） |

### 3. 高精度 FP32 等价推理与快速周期构图效果

在**禁用 TF32、禁用 BF16、22-bit 尾数分解 + FP32 累加**约束下（实测能量/力/应力最大绝对偏差均 `< 2e-6`，声子 $\kappa_{103}$ 与 WBM 弛豫轨迹精度完全对齐）：

| 评测维度 | 核心机制 | 实测效果 |
|---|---|---|
| **SM120 高精度 FP32 推理引擎**（`e113_sm120.enable_fp32_inference`） | 3×FP16 22-bit 尾数预分解 + FP32 累加 SGEMM、融合 RMSNorm/SwiGLU/SiLU 尾声、跳过未读末层边计算 | 单步前向+求力提速 **`1.5×–2.3×`**（`324.7M` 实测 $\Delta F = 8.4\times 10^{-7}$ eV/Å、$\Delta E = 1.7\times 10^{-6}$ eV/atom、$\Delta S = 1.5\times 10^{-7}$） |
| **快速周期邻域构图**（`e113_sm120.install_fast_graph`） | 向量化周期晶格缓存与批量旋转图构造（边集合与原版 `compute_pbc_radius_graph` 完全一致，自动禁用 AMP autocast） | 消除 CPU 构图瓶颈，支持单结构与 42 旋转批量构图，与 SM120 高精度 FP32 推理无缝叠加 |
