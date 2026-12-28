# 复跑 E113 算子优化前基线

从仓库根目录使用 `run-baseline.sh`。它将 NC 映射到 `typed-norm-parallel-buckets`，将 C 映射到 `layout-norm-metric-parallel-buckets-update-stream-exact-reverse-norm`，再调用 `271bd14` 的原始启动器。启动器载入 T16/T17 计划，预热 6 步并采集 79 步。报告窗口为 optimizer step 8–14、26–45 和 66–85，均包含首尾。

## 运行环境与输入

已实测环境为 8 张 NVIDIA RTX PRO 5000 72 GB（SM 120）、Python 3.12、PyTorch 2.11.0+cu128、CUDA 12.8、Nsight Systems 2026.1。节点须分配到完整八张空卡，进程 CPU 亲和性需覆盖编号 0–255，以沿用每 rank 32 核的配置。原启动器会在节点的 `/tmp` 暂存时间线、SQLite 和逐卡记录，启动前确认有数 GiB 可用空间。

| 环境变量 | 默认取值或内容 |
| --- | --- |
| `FIELDSENSE_HANDOFF_ROOT` | 开发机的 `<handoff-root>`，含 `train.py`、`source.tar`、`handoff/inputs/`。数据路径来自其中的清单。 |
| `FIELDSENSE_E113_REFERENCE_ROOT` | `<experiments>/fieldsense/fieldsense-balance-20261202/long-balance/runs`。保留 T16 与 T17 的 `<trial>/8-<phase>/steps-rank-{0..7}.jsonl`。 |
| `FIELDSENSE_E113_C_PARENT` | `<experiments>/fieldsense/fieldsense-scaling-20261201/attempts/130m-nc-m128.Txxo6e/capture/nc/checkpoints/ema/step-00000015.pt`。 |
| `FIELDSENSE_E113_PYTHON` | 既有 `python3`。 |
| `FIELDSENSE_NSYS` | 原启动器使用开发机的 Nsight Systems，也支持指定本机可执行文件。 |

冻结模型源码提交为 `4c0f21fb2f4aed940721257c95293e0e7ba65691`，`source.tar` SHA-256 为 `5a63d44d471861d14595a61f14ded3321691e2b62dc56a72b214bf327affa249`。C 的父权重 SHA-256 为 `0b98085c71c2c08e47a725ba690aa3ac5f6a1132a679581fc8f7aa40d8e0d615`。启动时会校验归档和 C 父权重。分批计划在仓库内，模型源码归档、数据、checkpoint、逐卡记录和大型 trace 由原环境提供。

## 编译 C 的 LayerNorm 扩展

在同一 PyTorch 2.11.0+cu128、CUDA 12.8 环境下编译一次，使用支持 CUDA 的 C++ 编译器与 Ninja。从仓库根目录运行。

```bash
python_bin=${FIELDSENSE_E113_PYTHON:-python3}
mkdir -p other-optimization/build-reverse-norm-v211
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8} TORCH_CUDA_ARCH_LIST=12.0 "$python_bin" -B \
  other-optimization/reverse_norm_exact.py --build-dir other-optimization/build-reverse-norm-v211
```

编译结果位于 `other-optimization/build-reverse-norm-v211/e113_reverse_norm_exact.so`。Git 交付包含 C++/CUDA 源码，检出到新目录时按上面的命令编译。

## 启动及检查

```bash
./run-before-kernels.sh nc baseline-nc
./run-before-kernels.sh c baseline-c
```

每次使用新的名字。结果目录为 `other-optimization/captures/<phase>-<name>/`。其中：

- `profile.toml` 记录本次生成的实际配置。`configs/` 中两份文件是原 Nsight 采集的配置快照，供阅读和比对。
- `profile-model.json` 记录精度、参数量、微批结构和逐 rank 有序样本是否与 T16/T17 参考一致。原推荐采集每组核对了第 8–85 步的 624 个 rank-step。
- `rank0.nsys-rep` 是 rank 0 的原始时间线。`steps-rank-*.jsonl` 记录八个 rank 的整步边界。`summary.json` 概括采集窗口，[汇报数据](../evidence/baseline-results.json)给出所选子窗口的计算结果和原始采集目录。

## 复跑算子版

用上面的数据、模型归档、固定分批计划和 C 父权重。算子编译和 GC 设置使用历史环境的 CPython 3.12、PyTorch 2.11.0+cu128（源码提交 `70d99e998b4955e0049d13a98d77ae1b14db1f45`）和 CUDA 12.8 工具链。需要 Ninja、C++ 编译器和 CUPTI 开发文件。原生扩展针对 SM 120，默认 `CUDA_HOME=/usr/local/cuda-12.8`。构建在本检出的忽略目录里生成动态库，第一次运行由 Triton 编译所需的形状。可用 `TRITON_CACHE_DIR` 指定本机可写缓存。

```bash
python_bin=${FIELDSENSE_E113_PYTHON:-python3}
MAX_JOBS=2 "$python_bin" -B build-kernels.py nc
MAX_JOBS=2 "$python_bin" -B build-kernels.py c
./run-kernels.sh nc kernels-nc
./run-kernels.sh c kernels-c
```

两个阶段各自使用独占八卡并顺序运行。采集预热 6 步，保存随后的 79 步，目录为 `other-optimization/captures/<phase>-<name>/`。`capture.json` 记录运行时与 kernel 配方，`profile-model.json` 核对与归档逐 rank 样本的顺序。rank 0 的 CUPTI 活动与八张卡的墙钟边界使用单机单调时钟。主窗为 optimizer step 26–45，留出窗为 66–85，均包含首尾和全部慢步。

复现每个阶段最后一项算子的配对实验时，用同一节点分别运行正常入口和下列入口。换序复跑要另取采集名。C 两侧均启用初始化对象冻结和 GC 观测，这两项设置来自原 R123/R132 采集。

```bash
./run-kernels.sh nc nc-predecessor --predecessor
./run-kernels.sh c c-predecessor --predecessor
```

从一次完整采集读取墙钟、MFU、峰值显存和 rank 0 非 NCCL GPU 时间。

```bash
"$python_bin" -B other-optimization/summarize_kernel_capture.py other-optimization/captures/nc-kernels-nc
"$python_bin" -B other-optimization/summarize_kernel_capture.py other-optimization/captures/c-kernels-c
```

[算子选择及已完成的八卡验证](kernel-selection.md)
