# FieldSense E113 训练性能（约 131M）

单机 8 张 RTX PRO 5000 72 GB，严格 FP32，模型实际为 **129,664,253 参数**。`main` 依次保存三个可检出的版本。

| 标签 | 版本 | 复跑入口 |
| --- | --- | --- |
| `original-baseline-130m` | 历史原始训练。原生 ORB 建图、默认 DDP | 检出该标签后运行 `./run-baseline.sh` |
| `baseline-before-kernels` | T16/T17 分批、绑核、通信与运行时优化 | `./run-baseline.sh` |
| `stable-kernels` | T16/T17 上复验过的 NC R131、C R123/R132 算子组合 | `./run-kernels.sh` |

## 全量 OMat24 无 Padding CSR + SM120 纯 TF32 全链路第二巨核配方（`--unpadded --precision tf32 --megakernel2 tier1`：NC `254.87 ms/step` · C `296.85 ms/step`）

在 SM120 TF32 Tensor-Core 无填充第一巨核配方（`b5c00fb`）之上，严格保持 **100% 纯 TF32 张量核计算 + 4 字节 FP32 存储（零 FP16/BF16）** 与冻结的局部注意力核心不变，引入 **SM120 三级异步流水纯 TF32 零物化序言/尾声融合张量核库**（`sm120_fused_linear_tf32.cuh`，`100% STACK: 0`）、阶段二零拼接虚拟寻址 `RMSNorm-Join QKV` 与拆分边残差尾声、阶段三对偶 `(Owner, Mate)` 1 KB 片上交换反向边巨核、阶段四零 $\widehat{X}$ 物化双流 SwiGLU 前馈巨核、C 阶段单节点槽位 $\beta=1$ 原位汇合与全模块 `dW` 非抢占双流重叠、64 流隔离 `cuBLASLt` 工作区与流守卫草稿池、零同步 `FastValidLabelsTailNode` Huber Loss/Metrics 核、单遍无分块 FP64 梯度范数，以及单遍 16 元素预取融合 `AdamW + EMA`（`1,128 GB/s`）与前瞻递归锁页异步 DMA 流水线（`--megakernel2 tier1`，向后 100% 兼容 `--megakernel2 none` 与 `--precision fp32`）：

| 阶段 | 对照版本 | 稳态 `p50` (`ms/step`) | 全局吞吐 (`structures/s`) | Canonical TF32 MFU（规格 `1,032T` / 实测 GEMM 峰 `984.8T`） | 稳态最重卡 `allocated p50` / 峰值 `reserved` (`GiB`) | 等长长训 Loss 对齐与数值稳定性 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **NC** (`128×1×8`) | `Before TF32` (`04ffe2f`, `--before --precision tf32`) | `598.79` | `1,710` | `18.09%` / `18.96%` | `50.39` / `57.14` | 完整 `1 → 50,000` 步零尖峰，与严格 FP32 `Before` 均值差 `-0.076%` |
| **NC** (`128×1×8`) | `Unpadded TF32 MK1` (`b5c00fb`, `--unpadded --precision tf32`) | `306.37`（`p10–p90`: `292.1–323.1`） | `3,342` | `35.36%` / `37.05%` | `41.74` / `46.60` | 完整 `1 → 50,000` 步零尖峰、`0` 回退，与严格 FP32 `Before` 均值差 `+0.048%` |
| **NC** (`128×1×8`) | **`Pure-TF32 MK2`** (`--unpadded --precision tf32 --megakernel2 tier1`) | **`254.87`**（`p10–p90`: `243.8–270.1`） | **`4,018`** | **`42.50%` / `44.54%`** | **`33.11` / `39.29`**（活跃显存较 `MK1` **`-8.63 GiB`**） | **完整 `1 → 50,000` 步零尖峰、`0` 回退**；较 `MK1 TF32` 快 **`51.50 ms/step`（`1.202×`）**，较 `Before TF32` 加速 **`2.35×`**（较 `Before FP32` **`3.14×`**、较 `Original` **`3.75×`**）；与 `Before FP32` 全程均值差 **`-0.058%`**（与 `Before TF32` **`+0.018%`**、与 `MK1` **`-0.106%`**） |
| **C** (`32×2×8`) | `Before TF32` (`04ffe2f`, `--mode before --precision tf32`) | `848.00` | `604` | `12.68%` / `13.28%` | `36.67` / `45.69` | 完整 `1 → 30,000` 步零尖峰，与严格 FP32 `Before` 均值差 `-0.82%` |
| **C** (`32×2×8`) | `Unpadded TF32 MK1` (`b5c00fb`, `--mode unpadded --precision tf32`) | `386.80`（`p10–p90`: `360.2–414.8`） | `1,324` | `27.79%` / `29.13%` | `23.79` / `29.46` | 完整 `1 → 30,000` 步零尖峰、`0` 回退，末 5k 均值 `1.0129×10⁻³` |
| **C** (`32×2×8`) | **`Pure-TF32 MK2`** (`--mode unpadded --precision tf32 --megakernel2 tier1`) | **`296.85`**（`p10–p90`: `277.2–317.4`） | **`1,725`** | **`36.22%` / `37.95%`** | **`19.61` / `31.50`**（活跃显存较 `MK1` **`-4.18 GiB`**） | **自身 NC-50k EMA 串联完整 `1 → 30,000` 步零尖峰、`0` 回退**；较 `MK1 TF32` 快 **`89.95 ms/step`（`1.303×`）**，较 `Before TF32` 加速 **`2.86×`**（较 `Before FP32` **`3.62×`**、较 `Original` **`5.40×`**）；与 `MK1 TF32` 全程均值差 **`+0.102%`**，末 5k 均值 **`1.0038×10⁻³`** |

## 全量 OMat24 无 Padding CSR 计算与一脉相承负载均衡配方（`--unpadded` 严格 FP32：NC `492.6 ms/step` · C `599.3 ms/step`）

在 `--stable-1p5x` 分桶配方之上，将 16 层 PET Transformer 的 `bucket32` 填充张量（`[B_j, W_j, 256]`）重构为**完全无 Padding 的紧凑 CSR 计算流**（`[N, 1024]` / `[N, 256]` 节点 token + `[E, 256]` 有向边 token + `int32` CSR 邻域索引，`24` 个 SM120 原生扩展库），并设计了 **`NC → C` 一脉相承（`UnpaddedCPlanner(UnpaddedNCPlanner)`）的无 Padding 负载均衡器**：

1. **一脉相承的 `NC → C` 无 Padding 负载均衡谱系**（`long-balance/plans/unpadded_balance.py`）：
   - **`UnpaddedNCPlanner`（一阶基类）**：基于无填充精确加性图代价基 $(n_s, E_s, Q_{\text{tile32},s}, Q_{\text{csr},s})$（$R^2 = 0.9480$），执行 1,024 构型单点 LPT 贪心装箱 + 向量化多轮 2-opt min-max `pack_wave` 求解 + 反单调物理卡位映射，将 8 卡单步前向纯计算跨卡极差从旧 T16 的 `6.68 ms` 压降至 **`4.13 ms`（`-38.2%`）**。
   - **`UnpaddedCPlanner(UnpaddedNCPlanner)`（继承扩展子类）**：直接复用 `NC` 的 `pack_wave` 求解器内核，叠加 `F + B1 + B2` 二阶导标定权重（$R^2 = 0.9860$）、单波激活显存护栏、双波 `W1 + W2` 反单调互补配对与联合双波累计极差微调，将 Wave-1 `F+B1+B2` 跨卡极差从旧 T17 的 `20.71 ms` 压降至 **`8.14–8.28 ms`（`-60.7%`）**（双波累计极差 `25.34 → 10.90 ms`，`-57.0%`）。
2. **SM120 无 Padding CSR 算子与纯 C++ `CompositeImplicitAutograd` 残差旁路融合**：
   - **NC 阶段（`e113_unpadded_nc`）**：按度数四级自适应调度（`W32`/`W64`/`W128` 单 CTA 寄存器/SRAM 融合核 + `>128` 流式核）与 C++ `Function<T>` 整层注意力融合，8 卡稳态端到端步时降至 **`492.64 ms/step`**（`1 → 50,000` 全程长训中位 `503.72 ms/step`；相对 `Before` 加速 **`1.623×`**，相对全量 `Original` **`1.941×`** / 1M 基线 **`2.026×`**，**Canonical MFU `43.64%`** / Unpadded MFU `40.40%`），峰值 `reserved` 显存降至 **`46.56 GiB`**（较 `Before` 省 **`19.00 GiB`**）。
   - **C 阶段（`e113_unpadded_c` + `e113_c_rms_input_exact`）**：全层级 `F + B1 + B2` 无填充注意力、15 层分组几何融合、纯 C++ `CompositeImplicitAutograd` 节点（零 Python GIL 穿越）、`c_col_sum_fp32` 偏置归约，以及 Attention 节点/边与 FFN 节点/边四路残差旁路的寄存器级 / cuBLAS `beta=1` 融合；30,000 步长训稳态端到端步时降至 **`599.34 ms/step`**（同机 200 步基准 `601.78 ms`；相对 `Before` 加速 **`1.792×`**，相对全量 `Original` **`2.674×`** / 1M 基线 **`2.726×`**，**Canonical MFU `35.60%`** / Unpadded MFU `33.08%`），峰值 `reserved` 显存降至 **`29.54 GiB`**（较 `c8cf2d6` 再省 **`11.45 GiB`**、较 `Before` 省 **`25.80 GiB`**）。
   - **等长完整无断点长程 Loss 贴合验收**：`NC` 完整 `1 → 50,000` 步与 `Before` 全程均值差仅 **`+0.055%`**（末 5,000 步 **`-0.004%`**，全程零尖峰、算子 `0` 回退）；`C` 从 `Before` NC-50k EMA 起跑完整 `1 → 30,000` 步与 `Before` 全程均值差 **`+0.928%`**（前 15,000 步 **`-0.351%`**、末 2,000 步 **`-0.779%`**，全程 `960,000` 次注意力调用 `0` 回退）。

## 全量 OMat24 稳定分桶加速配方（`--stable-1p5x`：NC `531 ms/step` · C `≤ 700 ms/step`）

针对全量 OMat24（1.008 亿样本）严格 FP32 两阶段长训中的 **Loss 突变**与**端到端吞吐**两类核心问题，`--stable-1p5x`（及 C 阶段独立启动器 `full-omat24/launch_c_from_nc_checkpoint.py`）已完成根治与双机 8×RTX PRO 5000 长程配对验收：

1. **NC 阶段（`1 → 50,000` 步，稳态 `530.95 ms/step`，`1.503×`）**：定位并消除 `ragged_attention` 前向 CUTLASS `OpMultiplyAddFastF32` 与反传 Triton IEEE FP32 非自伴随漂移及末层 `1Q/64Q` 填充不一致，将 32 批 × 8 卡全局梯度相对 L2 误差从 **`1.15e-3` 降至 `9.19e-7`**。
2. **C 保守力阶段（`1 → 30,000` 步 + `55k` 尖峰区复验，稳态 `697.6 ms/step`，`1.532×`）**：
   - **消除 `Before` 无算子基线尖峰**：将从 NC `50,000` 步成熟 EMA 主干热启动的峰值学习率校准为 `1.0e-4`（`configs/c.toml`），彻底根除原冷启动 `4.0e-4` 配方在 `55,080` 步爆发的跨数量级尖峰（`1.594`）。
   - **消除 `After` 算子二阶导（B2）局部尖峰与早发散**：修正 `reverse_neighborhood` 反传扇入累加序为 `(residual_grad + direct) + reflected`（`0` ULP）与 `c_dense_w32` 真实 32 槽位填充 + `tl.div_rn` 精确缩放（`< 3.2e-7`），16 步 × 1.297 亿参数全局二阶梯度相对 L2 误差收敛至 **`5.28e-6`**（单步 Loss 最大相对误差 `3.55e-7`）。
   - **SM120 严格 FP32 C++ 算子与无同步图裁剪（`22` 个原生动态库）**：新增单趟 `c-rms-input-exact-sm120.so`（B1/B2/末层 VJP `0` 误差，单卡稳态显存从 `~58 GiB` 直降至 **`~43 GiB`**）、`float4` 向量化 `c-pointwise-exact-sm120.so`（FFN Gate/SiLU F+B1+B2 与单趟分桶打包/解包）、V4 二维寄存器分块 `c-attention-exact-sm120.so`（`W=33..160` F+B1+B2，配合零同步 `c_dense_w32`）、第 16 层 1-Query 保守力中心注意力与未读边分支裁剪，以及双微批无阻塞异步校验。

| 全量 OMat24 严格 FP32 验收项 | `Before` 对照 | `--stable-1p5x` 最终配方 | 结论 |
| --- | ---: | ---: | --- |
| **NC** `1 → 50,000` 步有序样本与稳定性 | `400,000` 批记录，零尖峰 | `400,000 / 400,000` 零偏差，**全程零尖峰**，均值差 **`-0.111%`** | Loss 曲线全程紧密贴合 |
| **NC** 热机稳态 8 卡端到端步时 (`p50` / `mean`) | `797.94` / `809.46 ms/step` | **`530.95` / `532.87 ms/step`**（GPU 活跃 `94.92%`） | **`1.503×` / `1.519×`**（`≥ 1.50×`） |
| **C** `1 → 30,000` 步各自 NC-50k 起跑配对长训 | `240,000` 批记录，**零尖峰** | `240,000 / 240,000` 零偏差，**全程零尖峰**（算子 `0` 回退），累计均值差 **`-0.328%`** | 彻底消除 `0–14k` 局部尖峰与 `16k–30k` 发散 |
| **C** `1 → 10,000` 步同源 NC-50k 纯算子等价对照 | `80,000` 批记录，**零尖峰** | 前 `1,000` 步均值差 **`0.000%`**，末段 `-0.18%`，累计 **`-0.314%`** | 同起点双反向轨迹严格贴合 |
| **C** 长程稳态 8 卡端到端步时 (`[5,001..30,000]` `p50`) | `1,068.9 ms/step` | **`697.6 ms/step`**（无 I/O 抖动 `697.2 ms`，同源热缓存 `697.1 ms`） | **`1.532×`**（相对原始基线 `1,633.9 ms` **`2.342×`**） |
| **C** 三代表窗口 8 卡端到端步时 (`1..35` / `7.9k` / `55k`) | `1,058.8 – 1,095.5 ms/step` | **`679.9` / `693.6` / `698.0 ms/step`**（`55,080` 尖峰区零尖峰） | **`1.53× – 1.58×`**（全部 **`≤ 700 ms/step`**） |

全量代码演进、5 个命名 Worktree 职责、仓库外实验目录映射与完整验收台账见 [代码演进与实验总台账](docs/experiment-ledger.md)，全量单轮启动与续训命令见 [NC → C 全量复跑](full-omat24/README.md)。

## 1M 子集算子版历史实测

下表为 CUPTI 主窗 optimizer step **26–45** 和留出窗 **66–85**。同阶段的入选配置保持对应基线的精度、批量和逐 rank 样本顺序。

| 阶段 | 主窗 ms/step | 留出窗 ms/step | 主窗 MFU | 峰值 allocated |
| --- | ---: | ---: | ---: | ---: |
| NC，R131 和 R146 对照 | 587.95–589.60 | 595.93–616.70 | **36.46%–36.57%** | 44.03 GiB |
| C，R123 和 R132 | 778.89–782.80 | 799.88–801.75 | **27.26%–27.39%** | 32.17 GiB |

NC 的最后一项门控与 bias 梯度融合通过了八卡逐位审计。C 的 W32 四 warp 路径在同机换序的两个窗口均有整步收益，训练状态差值在 `1e-6` 内。C 两轮的峰值 allocated 都比各自对照低约 0.22 GiB，第二轮的峰值 reserved 比对照高 20 MiB。 [选择依据、shape 守卫和数值审计](docs/kernel-selection.md)

## 两个 baseline 的历史实测

同为 Nsight Systems、optimizer step **8–14** 的端到端实测。GPU 计算占比取 rank 0 非 NCCL kernel 区间并集除以八卡整步墙钟。墙钟按每步最早开始到最晚结束计算，两个阶段分别比较。

| 阶段 | 历史原始基线 ms/step | 算子优化前基线 ms/step | GPU 计算占比变化 | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| NC | 998.26 | **780.36** | 76.97% → **94.27%** | **1.279×** |
| C | 1,633.93 | **1,065.56** | 68.21% → **87.94%** | **1.533×** |

C 的历史原始基线来自另一台同规格实例。以同机原始复测的 **1,620.79 ms/step** 为分母，C 加速 **1.521×**。加速比来自相同统计窗口，反映从原始训练流程到推荐组合的整体收益。 [原始吞吐对照](other-optimization/throughput-comparison.md)

后续算子实验用 **CUPTI、optimizer step 26–45** 单独重采同配置的对照组。该轮 NC 为 **824.22 ms/step，MFU 26.08%**，C 为 **1,080.60 ms/step，MFU 19.75%**。算子收益以各阶段这轮的配对墙钟为分母。MFU 用同窗模型逻辑 FLOP 除以八卡严格 FP32 理论峰值与端到端时间的乘积。 [基线数据与采集索引](evidence/baseline-results.json)

## 基线设置

两阶段均为 16 个消息传递 block，节点与边宽度分别为 1024 和 256，使用 ORB 图。训练采集不启用 AMP 或 TF32。

| 设置 | NC 精简组合 | C 吞吐组合 |
| --- | --- | --- |
| 模型和初始化 | 直接头，从头训练 | 保守头，从同规模 NC 第 15 步的 EMA 权重初始化 |
| 每卡微批 × 累积次数 | 128 × 1 | 32 × 2 |
| 每个 optimizer step 的全局体系数 | 1,024 | 512 |
| 冻结分批计划 | T16 | T17 |
| 通信 | NCCL 高优先级流 | 两组 FP64 MIN/MAX 校验与计算重叠 |
| 局部执行优化 | 直接 FP64 梯度范数、FFN 双流、部分 attention 分桶并行 | 直接 FP64 梯度范数、S/D 布局预计算、指标校验合批、FFN 双流、部分 attention 分桶并行、AdamW/EMA 更新流、反边融合里的 LayerNorm 二阶反传融合 |

两组共同启用 CPU 绑核、诊断和指标读回合批、共享梯度范数与 EMA 计数缓存。NC 用原生算子。C 的 LayerNorm 融合已包含在 `271bd14`。八卡确定性审计核对了前 15 步逐卡 loss，以及第 1、8、15 步的模型、优化器、EMA 等状态，均逐位一致。 [NC 审计](other-optimization/nc-typed-norm-parallel-buckets-deterministic-equivalence.json) · [C 审计](other-optimization/c-update-fusion-deterministic-equivalence.json)

## 复跑与溯源

全量 OMat24 的单轮训练见 [NC → C 全量复跑](full-omat24/README.md)。

在具备下述环境和原始输入的节点上，先从源码构建选中阶段的扩展和 CUPTI 采集库，再启动复跑。

```bash
python_bin=${FIELDSENSE_E113_PYTHON:-python3}
"$python_bin" -B build-kernels.py all
./run-kernels.sh nc kernels-nc
./run-kernels.sh c kernels-c
```

对照可以运行相同入口并追加 `--predecessor`。它移去 NC 的末项门控 bias 融合或 C 的 W32 四 warp 路径，两侧保留同一运行时。 [构建、复跑和结果读取](docs/reproduce.md#复跑算子版)

算子优化前的 Nsight 对照仍可运行。

```bash
./run-baseline.sh nc baseline-nc
./run-baseline.sh c baseline-c
```

在独占八卡节点上依次运行。C 先按说明编译扩展。复跑从团队归档读取冻结模型源码、数据和历史样本记录，C 还读取原 NC EMA checkpoint。 [环境与复跑说明](docs/reproduce.md)

[NC 实测配置](configs/nc.toml) · [C 实测配置](configs/c.toml) · [NC 采集核验](evidence/nc-profile-model.json) · [C 采集核验](evidence/c-profile-model.json)

第一阶段来自原始 baseline 快照 `ef2018f`。第二阶段的训练与测量代码来自 `271bd14`，汇报材料来自 `15c0d90`。第三阶段的历史实测随 [证据索引](evidence/kernel-selection.json) 保存。
