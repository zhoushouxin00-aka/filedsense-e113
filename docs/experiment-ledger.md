# FieldSense E113 代码演进、分支与实验目录总台账

本文件将 `filedsense-e113`（含同级拼写修正软链 `fieldsense-e113`）内的 Git 分支/里程碑提交与仓库外实验存储目录（统一位于 `<experiments>/fieldsense/`）建立一一映射。所有冗余子工作树已清理，仅保留单一干净根检出。

## 1. 仓库分支与里程碑标签布局

| 分支 / 标签 | 基线谱系 | 核心定位 |
| --- | --- | --- |
| `full-omat24-kernels`（当前默认检出） / `stable-full-omat24-1p5x` | `ec9d44c → b5c00fb → HEAD` | 全量 OMat24 无填充 CSR + SM120 纯 TF32 全链路第二巨核终版配方（`--unpadded --precision tf32 --megakernel2 tier1`，NC `254.87 ms/step` · C `296.85 ms/step`，向下兼容 `--precision fp32` 与 `--stable-1p5x`） |
| `full-omat24-before-kernels` | `5ca689a → 04ffe2f` | 全量 OMat24 `Before` 对照基线（T16/T17 分卡、绑核与运行时优化，无自定义算子） |
| `main` / `stable-kernels` | `ec9d44c` | 1M 子集短窗复验过的 NC R131（`~588–590 ms/step`）、C R123/R132（`~779–783 ms/step`）算子基线 |
| `baseline-before-kernels` | `5ca689a` | 1M 子集 T16/T17 分卡与运行时优化基线（NC `~780 ms/step`，C `~1,066 ms/step`） |
| `original-baseline-130m` | `9939060` | 原始 8 卡严格 FP32 训练基线（NC `998.26 ms/step`，C `1,633.93 ms/step`） |
| `public-original-baseline` | `9939060 → 0266ce5` | 基于 `9939060` 打包的便携公开原始基线（内置冻结源码、`pet-statistics.json`、`uv.lock`、脱敏配置及离线 CPU/GPU `smoke.py`/`train.py` 入口） |
| `standalone` | `ce85de1 → 1a59cce` | 独立 `uv` 锁定环境的 E113 1% OMat24 两阶段训练、模型导出、评测与 ASE 弛豫推理工程 |

清理前包含过程排障分支与未入选实验算子草稿的完整历史快照已封存于 `<experiments>/fieldsense/filedsense-e113-pre-cleanup-20261211.bundle`。

## 2. 里程碑提交演进表

| 提交 | 解决的问题 | 做法与实测结果 |
| --- | --- | --- |
| `9939060` | 原始八卡训练速度基线 | 固定原始 ORB 建图与默认 DDP 基线：NC `998.26 ms/step`，C `1,633.93 ms/step` |
| `0266ce5` (`public-original-baseline`) | 原始基线外部便携复现 | 内置冻结模型源码与 `pet-statistics.json`、`uv.lock` 依赖锁、路径脱敏及 `scripts/{smoke,train}.py` 独立入口 |
| `5ca689a` | 分卡、绑核与通信收益 | 封存 T16/T17 与运行时优化（Before kernel）：NC `~780 ms/step`，C `~1,066 ms/step` |
| `ec9d44c` | 自定义算子短窗加速收益 | 封存 NC R131、C R123/R132（After kernel）：短窗 NC `~588–590 ms/step`，C `~779–783 ms/step` |
| `3b78f21` / `a23998d` | 扩展至全量 OMat24 单轮入口 | 新增 `full-omat24/`，按 NC `98,462` 步 → C `196,924` 步执行 |
| `99599da` / `5cbde78` | Before/After 共用全量分卡 | 生成两版共享的全量 rank 归属表，扩展 T16/T17 原则 |
| `d492e76` / `be2bfb5` | 第 1,001 步后与尾批分卡一致性 | 统一步级分配规则并核验第 1、50、1000、1001 步与尾批配额 |
| `e87406c` / `525d4ad` | 后段样本逐卡读取校验 | 八卡后段短测核验原始布局第 `8,193–8,195` 步 |
| `e47c528` / `566a01e` | 跨运行目录数据指纹配对 | 改为规范化分片信息指纹，消除运行目录路径差异 |
| `7c9beca` / `fbb09e2` | 中断续跑与逐卡计时完整性 | 仅从八卡计时均完整的 checkpoint 恢复并续写后缀 |
| `690ddc2` / `72d542c` | Triton 远程缓存引发慢步空窗 | 切换至节点本地 `/tmp` Triton 缓存，代表慢步 GPU 空窗降至 `~1 ms` |
| `04ffe2f` / `b3a728e` | 全量正式长跑对账封存 | Before 中位 `797 ms/step`（稳定跑至 `64,320` 步）；初版 After 中位 `601 ms/step`，`22,772` 步起出现 Loss 突变 |
| `25b25fe` (`stable-full-omat24-1p5x`) | 根治全量 NC Loss 突变并达成热机 `≥1.50×` 端到端加速 | 修复非自伴随 Attention F/B1 与末层 1Q/64Q 梯度漂移（全局梯度相对 L2 漂移从 `1.15e-3` 降至 `9.19e-7`），叠加严格 FP32 CUDA 融合算子、DataLoader 并发分片预热与无阻塞步内校验（`--stable-1p5x`），完成 `1→50,000` 步零尖峰贴合长训，热机稳态 8 卡步时 **`p50 = 530.95 ms`（`1.503×`）、`mean = 532.87 ms`（`1.519×`）** |
| `c8cf2d6` | 根治全量 C 阶段 `Before`/`After` Loss 尖峰并将分桶版 `After` 推进至 **`≤ 700 ms/step`** (`1.532×`) | 校准 NC-50k 热启动 C 学习率至 `1.0e-4` 建立无尖峰 `Before` 基线（消除 `55,080` 步 `1.594` 尖峰）；修复 `reverse_neighborhood` 与 `c_dense_w32` 二阶导误差（全局 B2 梯度相对 L2 误差 `5.28e-6`）；新增 3 个 SM120 严格 FP32 C++ 扩展（`c-rms-input-exact`、`c-pointwise-exact`、V4 `c-attention-exact`，总计 `22` 个原生库）与第 16 层保守力裁剪；双机 `1→30,000` 步配对长训 `0` 尖峰、均值差 `-0.328%`、稳态 **`p50 = 697.6 ms/step`（`1.532×`）** |
| `74ac389` / `133608f` (`full-omat24-kernels` 无 Padding CSR 严格 FP32) | 全量无 Padding CSR 计算重构与 `NC → C` 一脉相承负载均衡（NC **`492.6 ms/step`** · C **`599.3 ms/step`**） | 移除 `bucket32` 填充张量，新增 `e113_unpadded_nc` 与 `e113_unpadded_c` 四级自适应 CSR CUDA 核（总计 `24` 个原生库）、纯 C++ `CompositeImplicitAutograd` 图节点及四路残差旁路融合，并建立 `UnpaddedNCPlanner → UnpaddedCPlanner(UnpaddedNCPlanner)` 一脉相承全量均衡布局（跨卡纯计算极差 NC `-38.2%`、C `-60.7%`）；NC 稳态 **`492.64 ms/step`**（**`1.623×` vs `Before`**，Canonical MFU **`43.64%`**，`reserved` `46.56 GiB`，完整 `1→50,000` 步均值差 **`+0.055%`**、末 5k 步 `-0.004%`），C 30k 长程稳态 **`599.34 ms/step`**（**`1.792×` vs `Before`**，Canonical MFU **`35.60%`**，`reserved` `29.54 GiB`，完整 `1→30,000` 步均值差 `+0.928%`、前 15k 步 `-0.351%`、末 2k 步 `-0.779%`） |
| `b5c00fb` (`full-omat24-kernels` SM120 TF32 Tensor-Core MK1) | 全量 `NC → C` SM120 TF32 Tensor-Core 无填充算子加速（NC **`306.37 ms/step`** · C **`386.80 ms/step`**） | 新增 `--precision {fp32,tf32}` 运行时契约、SM120 PTX `mma.sync.aligned.m16n8k8.f32.tf32.tf32.f32` 无填充 CSR 注意力 `NC (F+B1)` / `C (F+B1+B2, 47.7 KB 2-CTA/SM Key-Owner B2)` 与 `cuBLASLt` TF32 几何融合；NC `1→50,000` 步稳态 **`306.37 ms/step`**（`reserved` `46.60 GiB`，与严格 FP32 `Before` 均值差 `+0.048%`），C `1→30,000` 步稳态 **`386.80 ms/step`**（`reserved` `29.46 GiB`，零尖峰、`0` 回退） |
| `HEAD` (`full-omat24-kernels` SM120 纯 TF32 全链路第二巨核) | 全量 `NC → C` 纯 TF32 全链路第二巨核片上序言/尾声融合、单节点双流二阶微分与零同步更新流水线（NC **`254.87 ms/step`** · C **`296.85 ms/step`**） | 在严格保持 100% 纯 TF32 张量核计算 + 4 字节 FP32 存储（零 FP16/BF16）与冻结第一巨核局部注意力核心下，新增 `sm120_fused_linear_tf32.cuh` 三级异步流水纯 TF32 零物化序言/尾声融合核（`100% STACK: 0`）、虚拟拼接 `RMSNorm-Join QKV` 与拆分边残差尾声、对偶 `(Owner, Mate)` 1 KB 片上交换反向边巨核、零 $\widehat{X}$ 物化双流 SwiGLU 前馈巨核、C 阶段单节点槽位 $\beta=1$ 原位汇合与全模块 `dW` 非抢占双流重叠、64 流物理隔离 `cuBLASLt` 工作区与流守卫草稿池、单遍无分块 FP64 梯度范数以及单遍 16 元素预取融合 `AdamW + EMA`（`1,128 GB/s`）与前瞻锁页流水线；**NC `1→50,000` 步**稳态 **`254.87 ms/step`**（较 `MK1 TF32` 快 **`51.50 ms/step`、`1.202×`**，较 `Before TF32` 加速 **`2.35×`**、较 `Before FP32` **`3.14×`**、较 `Original` **`3.75×`**，TF32 MFU **`42.50%`/`44.54%`**，稳态最重卡 `allocated` **`33.11 GiB`**、峰值 `reserved` **`39.29 GiB`**，与 `Before FP32` 全程均值差 **`-0.058%`**，零尖峰、`0` 回退），**C `1→30,000` 步**（自身 NC-50k EMA 顺序接续）稳态 **`296.85 ms/step`**（较 `MK1 TF32` 快 **`89.95 ms/step`、`1.303×`**，较 `Before TF32` 加速 **`2.86×`**、较 `Before FP32` **`3.62×`**、较 `Original` **`5.40×`**，TF32 MFU **`36.22%`/`37.95%`**，稳态最重卡 `allocated` **`19.61 GiB`**、峰值 `reserved` **`31.50 GiB`**，跨卡 Wave-1 纯计算极差降至 **`4.28 ms`**，与 `MK1 TF32` 全程均值差 **`+0.102%`**，全程零尖峰、`0` 回退） |

## 3. 全量 NC Loss 突变根因与 `--stable-1p5x` 最终验收摘要

### 3.1 突变根因（`diagnostics/nc_spike/gradient_drift_probe.py` 32 批 × 8 卡实测）
1. **主因（Attention 前向/反传非自伴随梯度漂移）**：旧加速版 `ragged_attention` 前向走 CUTLASS `OpMultiplyAddFastF32` SIMT FMHA，而反传走 Triton IEEE FP32 `_ghost_backward`（且 `3a35aed` 的 `ragged-nc-dense` 反传走 PyTorch CUTLASS B1，与前向的 exp2/log2 softmax 路径同样不自伴随），单步造成全局梯度相对 L2 误差 **`1.15e-3`**，经 2 万余步累积将深层注意力与门控权重推入病态尖峰区。改用与前向严格同源的 CUTLASS `Core32` 自伴随 varlen ghost 反传（`ghost_cutlass_b1.cu`）后，单步梯度误差直降 3 个数量级。
2. **次因（末层 `final_center_attention` 1-Query 与 64-Query 填充路径偏差）**：旧版 `final-center-nc` 对 `W32/W64` 使用 1-query kernel，对 `W96..W256` 回退 64-query 填充 FMHA。开启 `nc-center-1q-all-widths` 统一全桶宽精确 1-query 路径并恢复 `edge-gate-bias-exact`（`--fmad=false --ftz=false`）后，32 批全局梯度相对 L2 误差降至 **`9.191e-7`（`< 1e-6`）**，单步 Loss 相对误差 **`7.88e-8`**。

### 3.2 全量 OMat24 严格 FP32 长训贴合与热机 `≥1.50x` 测速记录（`e113-full-t16-t17-20261208/runs-formal-orb-t16-guarded/`）

| 运行目录 | 步数区间 | 有序样本指纹核验 | 相对 `Before` (`04ffe2f`) Loss 贴合度 | 热机稳态 8 卡端到端步时与加速比 |
| --- | --- | --- | --- | --- |
| `kernels-stable-1p5x-fresh-20k` | `1 → 20,000`（从头初始化） | `160,000 / 160,000` 零偏差 | 整体均值差 **`-0.12%`**（后 5k 步 `+0.23%`），20k 参数 L2 偏移 `0.2962`（优于 `b3a7` `0.3944`） | 保存 `5k/10k/15k/20k` 检查点 |
| `kernels-stable-1p5x-from-before20k` | `20,001 → 45,000`（跨越全部 7 个历史尖峰点） | `200,000 / 200,000` 零偏差 | **全程零尖峰**；整体均值差 `< 0.1%`，逐步中位相对差 `3.75%`，45k 末步 `2.154e-4` vs `2.101e-4` | 保存 `25k/30k/35k/40k/45k` 检查点（旧同步版 `532.84 ms`，`1.495x`） |
| `kernels-stable-1p5x-45k-to-50k` | `45,001 → 50,000`（45k 续训） | `40,000 / 40,000` 零偏差 | **全程零尖峰**；逐步中位相对差收敛至 **`2.46%`**（均值 `3.32%`），50k 末步 `1.761e-4` vs `1.845e-4` | 保存 `50k` 检查点（冷页预热轮） |
| `kernels-stable-1p5x-warm-45k-to-47k` | `45,001 → 47,000`（`--stable-1p5x` 同口径热缓存正式验收） | `16,000 / 16,000` 零偏差 | 逐步中位相对差 **`2.79%`**，末步 `1.8476e-4` vs `1.8431e-4`（`+0.24%`） | 稳态 1,800 步 **`p50 = 530.95 ms` vs `797.94 ms`（`1.5029x`）**；**`mean = 532.87 ms` vs `809.46 ms`（`1.5191x`）**；全 2,000 步 `p50 = 530.44 ms`（**`1.5050x`**） |
| `kernels-stable-1p5x-warm-20k-to-23k` | `20,001 → 23,000`（跨 `21,253` 与 `22,772` 尖峰区复验） | `24,000 / 24,000` 零偏差 | **全程零尖峰**；逐步中位相对差 `4.72%` | `8gpu-host-a` 稳态 `p50 = 535.22 ms`，`p10 = 509.24 ms` |

Nsight Systems 8 卡稳态剖析（`diagnostics/nsys-nc-20261211/nsys-stable-1p5x-final.json`）：`data_wait = 0.32 ms/step`，GPU 活跃占比 **`94.92%`**（纯计算占比 **`94.14%`**），暴露非重叠 NCCL 通信仅 **`4.12 ms/step`**。

### 3.3 全量 OMat24 C（保守力）阶段根因修复与 `≤ 700 ms/step` 验收记录

1. **基线与二阶导（B2）精度根因**：
   - **`Before` 尖峰根因**：历史 `c-before-from-nc50k` 沿用面向 NC 第 15 步冷启动的 `learning_rate = 4.0e-4`，在从 NC 第 `50,000` 步成熟 EMA 热启动时于第 `55,080` 步（`LR = 3.55e-4`）触发 `1.594` 跨数量级尖峰；将 `configs/c.toml` 校准为 `learning_rate = 1.0e-4` 后彻底根除。
   - **`After / Kernels` 局部尖峰与早发散根因**：`reverse_neighborhood/triton_impl.py` 反传扇入累加序与原生 `(residual_grad + direct) + reflected` 不一致、`c_dense_w32` 虚拟填充 `log(32 - count)` 及 `0.176776695` 近似引入二阶导漂移；修复后 16 步 × 1.297 亿参数全局 B2 梯度相对 L2 误差降至 **`5.28e-6`**（单步 Loss 最大相对误差 `3.55e-7`）。
2. **`≤ 700 ms/step` 严格 FP32 加速组件（`build-kernels.py` 核验 `22` 个原生库）**：
   - 3 个 SM120 `--fmad=false --ftz=false` CUDA C++ 扩展：`c-rms-input-exact-sm120.so`（单趟 RMSNorm B1/B2/末层 VJP `0` 误差，单卡稳态显存从 `~58 GiB` 降至 **`~43 GiB`**）、`c-pointwise-exact-sm120.so`（`float4` FFN Gate/SiLU F+B1+B2 与单趟 `bucket_pack_d256` / `bucket_unpack_edges_d256`）、V4 二维寄存器分块 `c-attention-exact-sm120.so`（`W=33..160` F+B1+B2，配合零同步 `c_dense_w32`）。
   - 第 16 层保守力 1-Query 末层注意力与未读边分支裁剪（`final_c_center_attention` + `final_edge_tail`）、`c-edge-readout`、`bucket_ragged.py` 消除每步 4 次 `nonzero()` 主机流同步，以及双微批 `nc_async_step_checks` + `batch-normalizer-readback` + `worker_topology` + `prefetch=12`。

| C 阶段运行目录 | 步数区间与父权重 | 有序样本指纹核验 | Loss 稳定性与贴合度 | 稳态 8 卡端到端步时与加速比 |
| --- | --- | --- | --- | --- |
| `c-before-stable-lr1e4` | `1 → 30,000`（`before` NC-50k EMA） | `240,000 / 240,000` 零偏差 | **全程零尖峰**（`loss` 从 `0.00141` 平滑降至 `~0.00101`） | `[5,001..30,000]` **`p50 = 1,068.9 ms`**（无抖动 `1,068.4 ms`） |
| `c-kernels-stable-700ms-lr1e4` | `1 → 30,000`（`kernels` NC-50k EMA） | `240,000 / 240,000` 零偏差 | **全程零尖峰**（`2,288` 万分桶 `0` 回退）；与 `Before` `1..30k` 累计均值差 **`-0.328%`**（逐步中位相对差 `2.01%`） | `[5,001..30,000]` **`p50 = 697.6 ms`**（无抖动 **`697.2 ms`**，`16k–18k` **`695.3 ms`**），**`1.532×`** |
| `c-kernels-same-parent-10k` | `1 → 10,000`（同源 `before` NC-50k EMA） | `80,000 / 80,000` 零偏差 | **全程零尖峰**；前 `1,000` 步均值差 **`0.000%`**，`[8.5k..10k]` `-0.18%..-0.35%`，累计 **`-0.314%`** | 热缓存 `[5,001..10,000]` **`p50 = 697.1 ms`**（末千步 **`695.5 ms`**），**`1.533×`** |
| 三代表审计窗口 (`1..35` / `7,861..7,940` / `55,001..55,100`) | 覆盖首窗、`7,898` 旧局部尖峰窗、`55,080` 旧 `1.594` 尖峰窗 | 逐秩样本 `100%` 匹配 | 三窗均**零尖峰**且与 `Before@1e-4` 紧贴重合 | **`p50 = 679.9` / `693.6` / `698.0 ms/step`**（**`1.53× – 1.58×`**，均 **`≤ 700 ms/step`**） |

## 4. 仓库外实验记录目录索引（`~/mlip/experiments/fieldsense/`）

| 实验目录 | 对应阶段与保存产物 |
| --- | --- |
| `fieldsense-scaling-20261201` | 12/01 不同参数规模对比与 131M E113 原始 NC/C 性能采集（含 C 短测父权重 `step-00000015.pt`） |
| `fieldsense-balance-20261202` | 12/02 T1–T30 千步负载均衡搜索、T16/T17 参考轨迹及早期算子探索记录（原家目录迁入，已封存未提交补丁） |
| `fieldsense-e113-original-baseline` / `fieldsense-e113-baseline` | 12/04 导入主仓库前两版里程碑提交的早期归档包与 `.bundle` |
| `fieldsense-e113-alignment-20261204` / `fieldsense-e113-alignment-131m-20261204` | 12/04 1M 子集 26M 与 131M Before/After 训练对齐记录 |
| `fieldsense-e113-c-ema7888-gpu-20261207` | 12/07 C 阶段从第 7,888 步 EMA 同序 T17 样本复跑对照（短测 `1,060 → 818 ms`） |
| `fieldsense-e113-nc10-c5-20261208` / `fieldsense-e113-native-nc10-c5-20261208` | 12/08 1M 子集 NC 10 轮 / C 5 轮长训适配与原生策略重跑（后者已从家目录迁入统一归档） |
| `e113-full-t16-t17-20261208` | 12/08–12/10 全量 OMat24 T16/T17 正式对照、各轮突变前/后封存 checkpoint（`preserved-*`）与审计 JSON |
| `e113-kda-spot-20261209` | 12/09–12/10 竞价节点逐算子精度/SASS 审计、全量 shape 守卫核验与单卡 Nsight 剖析（脚本与报告已合入 `diagnostics/operator_audit/`） |
| `e113-standalone-20261210` | 12/10 独立打包复现工程原始运行目录（Git 历史已完整导入本仓库 `standalone` 分支与 `.worktrees/standalone`） |
| `e113-unpadded-20261214` | 12/14 全量 OMat24 无 Padding CSR 算子栈与 `NC → C` 一脉相承均衡布局（`layouts-unpadded-lineage`）、完整无断点 NC `1→50,000` 长训（`1→3k` + `3k→20k` + `20k→40k` + `40k→50k`）、完整无断点 C `1→30,000` 长训、8 卡峰值显存探针及四版本对标图表产物 |
| `e113-tf32-20261214` | 12/14–12/16 全量 OMat24 `Before (TF32)` 与 `After (SM120 TF32 CSR MK1)` 双机 8 卡端到端 `NC (1→50,000) → C (1→30,000)` 串联长训、健康父权重 `Before (TF32)` C `1→30,000` 纯净对照、同机 200 步测速与 `50:160` 显存探针、全量逐卡纯计算极差遥测及汇总 JSON/图表（`report/tf32_end_to_end_summary.json`） |
| `e113-megakernel2-20261216` | 12/16–12/21 全量 OMat24 修复后无尖峰 `Before TF32`（`run-nc-before-tf32-fixed-50k` / `run-c-before-tf32-fixed-30k`）与 **纯 TF32 全链路第二巨核（Megakernel #2）**（`run-nc-pure-tf32-mk2-final-50k` 50,000 步 `254.87 ms/step` / `33.11 GiB` → 串联 `run-c-pure-tf32-mk2-final-30k` 30,000 步 `296.85 ms/step` / `19.61 GiB`，全程零尖峰、`0` 回退）8 卡长训、逐卡计算极差遥测、显存采集及终版汇总（`report/pure_tf32_megakernel2_summary.json`、`report/e113_pure_tf32_megakernel2_summary.png`） |
