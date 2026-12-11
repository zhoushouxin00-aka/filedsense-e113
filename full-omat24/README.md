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

追加 `--stable-1p5x` 即启用经过全量 OMat24 严格 FP32 `1 → 50,000` 步对齐长训与热机 `≥1.50x` 验收的稳定加速配方（包含自伴随 `Core32` varlen ghost CUTLASS 反传、全桶宽 1-query 末层注意力、单趟 2D-split FP32 `RMSNorm` B1 + `col_sum_fp32` + 零原子 `injective_gather_w256`、单趟持久化 `paired_backward`、分组 `geometry_group`、`ffn_rms_residual`、`reverse_silu_bias`、`nc_live_output`、`fused_adamw_ema`、DataLoader worker 并发 LMDB 句柄预热与拓扑预计算，以及无阻塞步内校验 `nc_async_step_checks` + `single_metric_collective`）。若需从指定检查点分叉续训并自动对账 `Before` 参考轨迹，可使用 `full-omat24/fork_nc_from_checkpoint.py --stable-1p5x`。

全程保存逐 rank 的真实有序样本指纹、原有归约 loss 和每步墙钟。长跑每 5,000 步保存一次 checkpoint。进程中断时可在同一布局下追加 `--resume`，每个阶段的历史配置和完成状态会被核对。短同机对照可用 `--pilot-phase` 和 `--pilot-steps`，`--atoms-control` 仅在该模式可显式启用。

试跑可用 `--pilot-source-first-step 1001` 从原始 epoch 0 的第 1,001 个完整窗口取样，默认从第 1 个窗口开始。两边均从同一初始模型和新的 optimizer 开始。计时文件按试跑步数从 1 编号，逐 rank 的 JSON 记录 `source_first_step`，用来对应全量布局位置。

```bash
"$runtime" -B full-omat24/timing_report.py BEFORE_RUN KERNELS_RUN \
    --layout-nc "$layout/nc" --layout-c "$layout/c" --history \
    --artifacts /absolute/path/to/report --output /absolute/path/to/report/timing.json
```

报告先核对采样清单及原始数据指纹，再利用不含运行目录路径的清单指纹和有序样本指纹验证配对，输出 loss 曲线和逐步 CSV。旧 1M 子集的计时使用同一墙钟定义和历史窗口，数据指纹不同的记录按各自样本分布展示。
