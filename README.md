# FieldSense E113 训练性能基线（约 131M）

**算子优化的对照组固定在 `271bd14`（`before kernel optimization`）**。单机 8 张 RTX PRO 5000 72 GB，严格 FP32，模型实际为 **129,664,253 参数**。NC 和 C 各有一套对照配置，均沿用已验证的负载均衡和通信设置。

## 汇报结果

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

```bash
./run-baseline.sh nc baseline-nc
./run-baseline.sh c baseline-c
```

在独占八卡节点上依次运行。C 先按说明编译扩展。复跑从团队归档读取冻结模型源码、数据和历史样本记录，C 还读取原 NC EMA checkpoint。 [环境与复跑说明](docs/reproduce.md)

[NC 实测配置](configs/nc.toml) · [C 实测配置](configs/c.toml) · [NC 采集核验](evidence/nc-profile-model.json) · [C 采集核验](evidence/c-profile-model.json)

标签 `baseline-before-kernels` 指向本仓库的第二次提交。训练与测量代码来自原始 `271bd14d10cc57e70e96207dd5e62c0a156b1a3b`，汇报材料来自 `15c0d90b8d1eb44be2461373cb5bf0a625c439ca`。根目录启动脚本为它定位原始归档。
