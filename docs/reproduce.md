# 历史原始基线的复跑与来源

本文记录首次提交的八卡性能采集流程。原始模型和 CPU 示例的独立安装方法见[仓库首页](../README.md)。本页列出的归档路径仅供核对历史采集。

启动脚本调用两次历史采集各自使用的原始 runner。NC 使用 `runner/capture`，C 使用 `runner/capture-recovery`。C 的 recovery worker 增加 OOM 退出诊断，训练计算仍走原始代码。复跑使用历史成功采集的固定微批和模型规模。C 原始采集前曾尝试微批 64 和 48，均因显存不足退出。

| 阶段 | 历史采集 | 启动与核验 |
| --- | --- | --- |
| NC | `130m-nc-m128.Txxo6e` | 每卡 128，累积 1 次。历史原流程还对照了同批形状的 5M NC 采集，56 个 rank-step 的有序样本一致。 |
| C | `130m-c-m32.7KOVLh` | 每卡 32，累积 2 次。加载同规模原始 NC 第 15 步的 EMA checkpoint，校验 SHA-256。 |

两个阶段统一预热 6 步、采集 8 步。原始统计剔除采集启动边界的第 7 步，分析第 8–14 步。第 15 步用于完成采集退场；NC 的第 15 步 EMA 来自原始归档。保留 `global_permutation` 采样、原有 ORB 图和 DDP。`balanced_batching=false`，精度契约为 `strict-fp32-v1`。

[NC 采集元数据](../evidence/nc-capture.json) · [C 采集元数据](../evidence/c-capture.json) · [NC 核验](../evidence/nc-profile-model.json) · [C 核验](../evidence/c-profile-model.json)

## 环境与归档

历史环境为 Python 3.12、PyTorch 2.11.0+cu128、CUDA 12.8、Nsight Systems 2026.1。用空闲的同规格八卡节点运行，确保其本地 `/tmp` 有足够空间写 timeline 和 SQLite。节点的通信与进程调度使用原生配置。

| 环境变量 | 默认路径或作用 |
| --- | --- |
| `FIELDSENSE_HANDOFF_ROOT` | `/home/tione/notebook/home/zhoushouxin/mlip/fieldsense/20261124`。含 `train.py`、`source.tar` 与 `handoff/inputs/`，数据路径来自清单。 |
| `FIELDSENSE_E113_PYTHON` | `/home/tione/notebook/share/checkpoint/pet/maoruicong/operations/p0109/runtime-a02/bin/python`。 |
| `FIELDSENSE_NSYS` | 开发机的 Nsight Systems 2026.1.3，也支持指定本机可执行文件。 |
| `FIELDSENSE_E113_NC_REFERENCE` | `/home/tione/notebook/home/zhoushouxin/fieldsense-precision-20261125/profiles/fp32/nc/attempt.OaQczLUf/capture`，用于 NC 逐卡样本核对。 |
| `FIELDSENSE_E113_C_PARENT` | `/home/tione/notebook/home/zhoushouxin/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt`。 |

冻结模型源码提交为 `4c0f21fb2f4aed940721257c95293e0e7ba65691`，归档 SHA-256 为 `5a63d44d471861d14595a61f14ded3321691e2b62dc56a72b214bf327affa249`。C 父权重 SHA-256 为 `0b98085c71c2c08e47a725ba690aa3ac5f6a1132a679581fc8f7aa40d8e0d615`。冻结源码、数据、权重与大型 trace 由原归档提供。

## 检查输出

新采集写入 `runs/<phase>-<name>/`。`configs/` 保存历史原样快照，浏览运行参数可直接打开；复跑会为新输出路径重新生成 `profile.toml`。`profile-model.json` 记录参数量、精度和每步微批。NC 的 `same_rank_local_sample_ids_as_baseline` 应为 `true`；C 沿用历史采集设置，该项为 `null`。

使用原始分析脚本从本次的 SQLite 与逐卡计时复算汇报口径。以下命令分析 `./run-baseline.sh nc original-nc` 生成的采集。

```bash
python3 -B runner/analysis/analyze_scaling_trace.py runs/nc-original-nc \
  --model 130m --phase nc --steps 8 14 --out runs/nc-original-nc/analysis.json
```

C 对应使用 `runs/c-original-c` 和 `--phase c`。历史仓库中的采集目录见[汇报数据](../evidence/historical-baseline.json)。
