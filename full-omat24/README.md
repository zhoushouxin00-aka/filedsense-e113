# E113 全量 OMat24 单轮复跑

算子优化前版基于 `5ca689a`，算子版基于 `ec9d44c`。两版共用一份全量数据清单和两份按阶段生成的 rank 归属表。每版从头跑 NC，C 用同版 NC 的最终 EMA 开始新的 optimizer。使用八卡严格 FP32，沿用各版的批量、梯度累积、模型和算子。

| 阶段 | 每轮样本 | 优化器更新 |
| --- | ---: | ---: |
| NC | 100,824,585 | 98,462 |
| C | 100,824,585 | 196,924 |

**NC 使用 T16 的整批放置原则。** 每波先根据 ORB 图形状等额装批并做有界换对，再用冻结的历史卡速模型筛选同机整批排列。

**C 使用 T17 的第一波放置原则。** 每波先根据 ORB 图形状等额装批，T2 式第二波互补先完成，再固定第二波。第一波只试同机两卡的整批换位。历史 T1 的同批残差用于拟合图形状模型，供全量新批预测，几何估时和含残差的估时都通过约束才换位。

从首批到尾批，每次更新都按同一套收益和约束筛选整批换位。完整微批保留原相邻对和各卡配额，尾批接受不等额配额并保留原 C 两次累积。候选换位的预测收益未达要求时保留图代价排布。配置加载失败或全量 rank 表缺失会终止启动。

## 离线准备和复跑

先在共享存储上为原始样本 ID 生成一次 epoch 0 的 ORB 图特征，再用冻结校准生成两阶段布局。每个布局只保存每个全局位置属于哪个 rank，并用清单和布局摘要校验。按 [历史复跑说明](../docs/reproduce.md)准备各版本的 native 扩展。

```bash
runtime=${FIELDSENSE_E113_PYTHON:-python3}
features=/absolute/path/to/shared-epoch0-features
layout=/absolute/path/to/shared-rank-layout
calibration=long-balance/plans/t16_t17_calibration.json
"$runtime" -B full-omat24/build-costs.py --output "$features" --workers 32
for phase in nc c; do
    "$runtime" -B full-omat24/prepare_layout.py --phase "$phase" --features "$features" \
        --calibration "$calibration" --output "$layout/$phase" --workers 16
done
"$runtime" -B full-omat24/replay.py --check-only --layout "$layout" --stable-1p5x
"$runtime" -B full-omat24/replay.py --layout "$layout" --output /absolute/path/to/new-run --stable-1p5x
```

追加 `--stable-1p5x` 即同时为 **NC 与 C 两阶段**启用经过全量 OMat24 严格 FP32 长训对齐与端到端测速验收的稳定加速配方：
- **NC 阶段（稳态 `p50 = 530.95 ms/step`，`1.503×`）**：自伴随 `Core32` varlen ghost CUTLASS 反传、全桶宽 1-query 末层注意力、单趟 2D-split FP32 `RMSNorm` B1 + `col_sum_fp32` + 零原子 `injective_gather_w256`、单趟持久化 `paired_backward`、分组 `geometry_group`、`ffn_rms_residual`、`reverse_silu_bias`、`nc_live_output`、`fused_adamw_ema`、DataLoader worker 并发分片预热与拓扑预计算，以及无阻塞步内校验 `nc_async_step_checks` + `single_metric_collective`。可配合 `full-omat24/fork_nc_from_checkpoint.py --stable-1p5x` 从指定检查点分叉续训。
- **C 保守力阶段（稳态 `p50 = 697.6 ms/step` `≤ 700 ms/step`，`1.532×`）**：热启动稳定学习率 `1.0e-4`（`configs/c.toml`）、精确扇入累加序 `reverse_neighborhood` + 精确 32 槽位填充 `c_dense_w32`（零主机同步构造）、3 个 SM120 `--fmad=false --ftz=false` CUDA C++ 扩展（`c-rms-input-exact-sm120.so`、`c-pointwise-exact-sm120.so`、V4 寄存器分块 `c-attention-exact-sm120.so`）、第 16 层 1-Query 保守力末层注意力与未读边分支裁剪（`final_c_center_attention` + `final_edge_tail`）、`c-edge-readout` 及双微批异步步内校验。若需直接从已有 NC EMA 检查点独立启动 `Before` 或 `Kernels` 保守力训练，可使用 `full-omat24/launch_c_from_nc_checkpoint.py --mode {before,kernels}`。

- **无 Padding CSR + 一脉相承负载均衡配方（`--unpadded` / `--mode unpadded`，支持 `--precision {fp32,tf32}`）**：使用 `full-omat24/prepare_unpadded_layout.py --calibration long-balance/plans/unpadded_lineage_calibration.json` 生成 `NC → C` 一脉相承的全量无填充布局，再通过 `full-omat24/fork_nc_from_checkpoint.py --unpadded [--precision {fp32,tf32}]` 与 `full-omat24/launch_c_from_nc_checkpoint.py --mode unpadded [--precision {fp32,tf32}]`（或 `full-omat24/replay.py --unpadded [--precision {fp32,tf32}]`）启动无填充训练：
  - 默认 `--precision fp32`（`strict-fp32-v1`）：NC 稳态 `492.64 ms/step` / Canonical MFU `43.64%` / 峰值 `reserved` `46.56 GiB`；C 30k 长程稳态 `599.34 ms/step` / Canonical MFU `35.60%` / 峰值 `reserved` `29.54 GiB`。
  - 开启 `--precision tf32`（`cuda-tf32-v1`，SM120 Tensor-Core `m16n8k8` 无填充 CSR 注意力 + 在线 FP32 Softmax / 严格 FP32 归一化与门控归约；无算子基线对照可搭配 `--before --precision tf32` / `--mode before --precision tf32`，自动启用 `before_tf32_guard` 稳定性保护）：NC 50k 长程稳态 `306.37 ms/step`，C 30k 长程稳态 `386.80 ms/step`。
  - 开启 `--precision tf32 --megakernel2 tier1`（**SM120 纯 TF32 全链路第二巨核推荐默认高性能配方**，三级异步流水纯 TF32 零物化序言/尾声融合张量核、虚拟拼接 `RMSNorm-Join QKV`、对偶 `(Owner, Mate)` 1 KB 片上交换反向边巨核、C 阶段单节点槽位 $\beta=1$ 原位汇合与全模块 `dW` 非抢占双流重叠、全步零同步 `FastValidLabelsTailNode` Huber Loss/Metrics 核、单遍无分块 FP64 梯度范数与单遍 16 元素预取融合 `AdamW + EMA` 前瞻锁页流水线）：NC 50k 长程稳态 **`254.87 ms/step`**（较 `MK1 TF32` 快 **`51.50 ms/step`、`1.202×`**，较 `Before TF32` 加速 **`2.35×`**、较 `Before FP32` **`3.14×`**、较 `Original` **`3.75×`**，稳态最重卡 `allocated` **`33.11 GiB`**、峰值 `reserved` **`39.29 GiB`**，全程零尖峰、`0` 回退，与 `Before FP32` 均值差 **`-0.058%`**）；C 30k 长程稳态 **`296.85 ms/step`**（较 `MK1 TF32` 快 **`89.95 ms/step`、`1.303×`**，较 `Before TF32` 加速 **`2.86×`**、较 `Before FP32` **`3.62×`**、较 `Original` **`5.40×`**，稳态最重卡 `allocated` **`19.61 GiB`**、峰值 `reserved` **`31.50 GiB`**，全程零尖峰、`0` 回退，与 `MK1 TF32` 均值差 **`+0.102%`**）。

全程保存逐 rank 的真实有序样本指纹、原有归约 loss 和每步墙钟。长跑每 5,000 步保存一次 checkpoint。进程中断时可在同一布局下追加 `--resume`，每个阶段的历史配置和完成状态会被核对。短同机对照可用 `--pilot-phase` 和 `--pilot-steps`，`--atoms-control` 仅在该模式可显式启用。

试跑可用 `--pilot-source-first-step 1001` 从原始 epoch 0 的第 1,001 个完整窗口取样，默认从第 1 个窗口开始。两边均从同一初始模型和新的 optimizer 开始。计时文件按试跑步数从 1 编号，逐 rank 的 JSON 记录 `source_first_step`，用来对应全量布局位置。

```bash
"$runtime" -B full-omat24/timing_report.py BEFORE_RUN KERNELS_RUN \
    --layout-nc "$layout/nc" --layout-c "$layout/c" --history \
    --artifacts /absolute/path/to/report --output /absolute/path/to/report/timing.json
```

报告先核对采样清单及原始数据指纹，再利用不含运行目录路径的清单指纹和有序样本指纹验证配对，输出 loss 曲线和逐步 CSV。旧 1M 子集的计时使用同一墙钟定义和历史窗口，数据指纹不同的记录按各自样本分布展示。
