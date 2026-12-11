# FieldSense E113 after kernel 自定义算子说明

这里的 **after kernel** 是 `ec9d44c439fbde2148675072387845375155dc0e`（`stable-kernels`），父提交是 `5ca689a`（`baseline-before-kernels`）。下文以这次提交的默认入口实际安装的模型计算为准。NC 对应 R131，C 对应 R123/R132。训练模型是同一份冻结源码的 129,664,253 参数模型，含 16 个消息传递块。两阶段均为八卡严格 FP32，NC 每卡 128 个体系、累积 1 次，C 每卡 32 个体系、累积 2 次。父提交的 C 已经带有一版反边 LayerNorm 二阶扩展，文中会指明它与原生 PyTorch 及本提交新版的关系。 [版本与运行环境](reproduce.md) · [算子选型](kernel-selection.md) · [接入入口](../model-overlay/orb_models/forcefield/kernels/integration.py#L181) · [原会话：解释 t16/t17 的 1000 步设计](codex://threads/01a25595-4064-7872-8980-9ad56b9f7b88?hostId=remote-ssh-codex-managed%3Aee9a7131-30d8-4730-bc3e-cacb6a1fdf22)

## 提交包含什么

模型交替跑 `S–F–R` 和 `D–F–R`。S 按发端、D 按收端组织边邻域，F 更新节点和边，R 融合周期反边。第 2 至 16 块入口都有 G，把初始边特征重新拼到上一块的消息上。末块为 `D–F`。

| 计算位置 | NC R131 | C R123/R132 |
| --- | --- | --- |
| S/D 邻域注意力 | Triton 桶打包、跨桶输入梯度合并、边输出写回。保留 PyTorch SDPA，W32/W64 命中时用 Triton 紧凑反传，部分桶走紧凑 QKV 与 PyTorch efficient attention。QKV 拆分改用 `unbind` | S/D 桶内输入梯度合并、QKV `unbind`。W32 用 Triton 稠密输入输出和四 warp 二阶，其余按条件走 Triton 中宽 attention 或原生 BMM + softmax 二阶融合 |
| F 点式 FFN | Triton sigmoid 门控，符合条件的边 FFN 用 CUDA C++ 门控与第一层 bias 归约，边残差用 Triton | Triton sigmoid 门控与直接项、力路径的门控输入梯度累加 |
| R 反边融合 | Triton 反边准备作为回退。主路径用 CUDA C++ 配对前向、仿射梯度归约和去打包，加 Triton 配对输入梯度 | Triton 反边准备。CUDA C++ 反边 LayerNorm 嵌套二阶逐行融合和直接项仿射归约，R 中 SiLU 用 Triton 反传 |
| G 几何回注 | PyTorch 原路径 | PyTorch 自定义 autograd 重接拼接的伴随，G 中 SiLU 用 Triton 反传 |
| RMSNorm | PyTorch 原路径 | 原生 ATen 前向和内层一阶，裁剪无用内层仿射输出，Triton 嵌套二阶，CUDA C++ 直接项仿射归约 |
| 第 16 个 D–F 块 | 训练时裁掉没有下游监督的边输出，符合条件的注意力只算中心 query | 保持原输出范围 |

QKV 拆分、G 拼接的伴随和末块裁剪属于调用图改写。它们用 PyTorch 原语和已有 GPU 实现。C 的 GC 冻结、GC 观察、CUPTI 采集、已有的双流调度和 T16/T17 分卡属于运行时或采集。编译目录里还有对照、回退与未选中的实验代码，例如反边 MLP 的 Linear+SiLU epilogue 和边 FFN 的 W1 GEMM+门控前向融合。默认接入的门控扩展仍调用原生 `at::linear`。 [NC 模式](../configs/kernels-nc.mode) · [C 模式](../configs/kernels-c.mode) · [启动与对照开关](../run-kernels.sh) · [C/NC 路由](../model-overlay/orb_models/forcefield/kernels/integration.py#L188)

## 每个算子三阶段用的是哪种实现

本表按 `ec9d44c` 的 NC R131 和 C R123/R132 训练入口，列出每条路径满足形状、精度和布局条件时的实际实现。某行标为「未启用」时，同一个计算位置可能会走表中的另一条路径。超出守卫时走该算子文中注明的回退。

- **原生**表示调用 PyTorch 或 ATen 自带实现，即使外面有自定义 autograd 包装。
- **改图**表示换了调用范围、视图或梯度接线，实际计算仍使用 PyTorch 原语。**Triton / CUDA C++** 表示项目编写的 GPU kernel。原生运算和自定义 kernel 都参与时写为 **混合**。
- NC 的 B1 是训练的一阶反传，默认训练全程无 B2。C 的 B2 列主要说明对 B1 求导的嵌套二阶，直接损失经过该算子时还会执行一阶 VJP。与 C 的 B1 实现有差异的直接项在表内点出。

| 算子或路径 | NC 前向 | NC 反向 1 | NC 反向 2 | C 前向 | C 反向 1 | C 反向 2 |
| --- | --- | --- | --- | --- | --- | --- |
| 普通 Attention 回退 | 原生 SDPA | 原生 SDPA | 不执行 | 原生 BMM + softmax | 原生 autograd | 原生 autograd。满足 softmax 专用守卫时见下行 |
| C 原生 Attention 的 softmax 二阶 | 未启用 | 未启用 | 不执行 | 原生 BMM + softmax | 原生 softmax 反传 | 混合。Triton 计算对概率的嵌套二阶梯度，其余及直接项用原生 |
| NC W32/W64，稠密 SDPA + 紧凑反传 | 原生 SDPA | 混合。Triton 紧凑反传 + 原生归约 | 不执行 | 未启用 | 未启用 | 未启用 |
| NC W32/W64，ghost 压缩 | 混合。Triton 布局与写回，原生 Linear 和 efficient SDPA | Triton 紧凑反传，外层 Linear 用原生 | 不执行 | 未启用 | 未启用 | 未启用 |
| C W32，稠密四 warp 路径 | 未启用 | 未启用 | 不执行 | Triton 稠密读写 | 混合。Triton 反传 + 原生归约 | 混合。Triton 四 warp 嵌套反传 + 原生归约。直接项复用一阶路径 |
| C W32，紧凑路径回退 | 未启用 | 未启用 | 不执行 | 混合。Triton attention + 原生取行和散写 | 混合。Triton 反传 + 原生布局变换和归约 | 混合。Triton 紧凑嵌套反传 + 原生布局变换和归约。直接项复用一阶路径 |
| C W62–64，`manual-deep` | 未启用 | 未启用 | 不执行 | Triton Attention | 混合。Triton 反传 + 原生 cutoff 偏置梯度归约 | 混合。Triton 二阶 + 原生归约及概率回传。直接项通常复用一阶路径 |
| S/D 单桶输入打包 | Triton | Triton | 不执行 | 原生取行、填充和拼接。合格桶的梯度接线见 C 桶内输入伴随 | 原生。合格桶见 C 桶内输入伴随 | 原生。合格桶见 C 桶内输入伴随 |
| NC 跨桶输入梯度合并 | 混合。沿用 Triton 打包与原生残差视图 | 混合。Triton 写回边梯度，中心梯度用 PyTorch 取槽 | 不执行 | 未启用 | 未启用 | 未启用 |
| S/D 注意力边写回 | Triton。节点读出用原生 | Triton。节点读出用原生 | 不执行 | 原生 | 原生 | 原生 |
| C 桶内输入伴随 | 未启用 | 未启用 | 不执行 | 原生填充和拼接，改图接回紧凑边输入 | 改图。PyTorch 直接选中心和真边 | Triton 将两个梯度方向写回一个桶 |
| QKV 拆分 | 改图。PyTorch `unbind` | 改图。PyTorch `stack` | 不执行 | 改图。PyTorch `unbind` | 改图。PyTorch `stack` | 改图。原生 `stack` 的反传按页取回 |
| 末 D 仅保留中心 query | 改图。原生 SDPA + Linear | 改图。原生 SDPA + Linear 反传 | 不执行 | 未裁剪，运行完整查询 | 随所选 C Attention 路径 | 随所选 C Attention 路径 |
| 末 F 边分支与边输出裁剪 | 改图。跳过未读边输出 | 保留节点路径，裁掉的边分支无反传 | 不执行 | 未裁剪，执行完整边分支 | 随 C 的 FFN / RMSNorm 路径 | 随 C 的 FFN / RMSNorm 路径 |
| F 基础 sigmoid 门控 | Triton，边 FFN 专用路径见下行 | Triton，边 FFN 专用路径见下行 | 不执行 | Triton | Triton | Triton 嵌套反传。两路梯度同到时用 Triton 合并直接项与力路径项 |
| NC 边 FFN 门控 + 第一层 bias | 混合。原生 Linear + CUDA C++ 门控 | 混合。CUDA C++ 联合门控和 bias 归约，输入/权重梯度用原生 Linear | 不执行 | 未启用，走 C 基础门控 | 未启用，走 C 基础门控 | 未启用，走 C 基础门控 |
| F 边残差 scale-add | Triton | 原生乘法和恒等梯度 | 不执行 | 原生乘加 | 原生 | 原生 |
| R 反边准备，包括独立反边打包回退 | 配对路径见下行。未走配对时，合格布局用 Triton | 配对路径见下行。未走配对时，合格布局用 Triton | 不执行 | Triton 融合准备 | Triton | Triton 前向映射复用作嵌套反传，直接项沿用一阶路径 |
| R 反边 LayerNorm | CUDA C++ 配对前向。回退可用原生 LayerNorm | 混合。Triton 配对输入梯度 + CUDA C++ 仿射部分和 + 原生求和 | 不执行 | 原生 ATen | 原生 ATen，C++ 包装接入二阶 | 嵌套项用 CUDA C++ 融合行归约。直接项是原生输入梯度 + 合格布局的 CUDA C++ 仿射归约 |
| R / G 的 SiLU | 原生 | 原生 | 不执行 | 原生 `F.silu` | Triton | 嵌套项用 Triton。直接项用原生 SiLU 反传 |
| G 拼接 | 原生 `cat` | 原生 | 不执行 | 原生 `cat`，Python 包装接线 | 改图。PyTorch `split` | 改图。PyTorch `split` 的反传一次拼回 |
| RMSNorm | 原生 | 原生 | 不执行 | 原生 ATen | 原生 ATen。合格大张量按反传任务跳过未请求的权重梯度 | 混合。Triton 嵌套反传 + 原生列归约。直接项是原生输入梯度 + 合格布局的 CUDA C++ 权重归约 |

独立桶输出伴随与紧凑输出 Linear 保留在源码中供实验。C 默认训练仅在桶内**输入**伴随的 B2 复用前者的 Triton 转置，其他中心和边读出继续走原生。Attention 和 FFN 的 Linear 计算仍调用原生实现，专用算子分别优化投影前后的布局、门控或 bias 梯度。 [算子入口](../model-overlay/orb_models/forcefield/kernels/integration.py#L181) · [Attention 分流](../model-overlay/orb_models/forcefield/kernels/bucket_ragged.py#L150) · [桶输入、边写回和末块入口](../other-optimization/runtime.py#L197)

## 三个阶段和张量记法

- **F（前向）**从节点、边特征和图布局求出局部输出。C 的能量由保守头给出，力、应力和旋转相关量随后从能量导出。NC 的力等预测由直接头给出。
- **B1（反向 1）**是局部算子的向量–雅可比乘积（VJP）。在 C 的内层，它对应对位置、形变、旋转生成元执行 `autograd.grad(..., create_graph=True)` 时经过该算子的输入反传。NC 使用同一种一阶导数求训练参数梯度，发生在常规 loss backward 中，训练没有独立的求力反传。
- **B2（反向 2）**是 C 外层的 loss backward。它既包括对内层 B1 的**嵌套二阶**，也包括从能量等直接损失经过原前向图的**直接一阶**，例如外层的直接仿射梯度。算子表中写“嵌套 B2”时，求的是 `J_B1ᵀ · U`，对 B1 的前向原量和上游梯度分别返回伴随。NC 中列出的嵌套 B2 是数学接口、回退或独立验证，默认训练只执行 F 和一阶反传。 [保守力和应力](../../20261124/source/orb-models/orb_models/forcefield/forcefield_utils.py#L426) · [外层训练反传](../../20261124/source/src/orbv3_repro/training/trainer.py#L1013)

| 符号 | 每一维的含义 |
| --- | --- |
| `N`, `E` | 同一个 rank 的一个微批内，所有体系合计的原子数、带周期镜像身份的有向边数。通常每个微批不同 |
| `Dn=1024`, `De=256` | 每原子节点特征宽度、每有向边特征宽度。骨干前后的 latent 宽为 184 |
| `B`, `W`, `T` | 一个 attention 桶里的中心原子数、每个中心的稠密槽位数（slot 0 是中心，后面是真实边或 padding）、紧凑布局中的槽位总数（实际保留哪些槽由该路径决定）。`B` 是桶内邻域数 |
| `H=8`, `Dh=32` | attention 头数、单头通道数。 `H×Dh=256` |
| `R`, `D` | 点算子的行数、最后一维通道数。边 `R=E`，节点 `R=N`，桶张量的行数为 `B×W` |
| `g_y`, `u_x` | `g_y` 是前向输出 `y` 的上游梯度，形状同 `y`。`u_x` 是 B2 传给 B1 输出 `g_x` 的方向，形状同 `g_x` |

特征、投影、浮点梯度为 FP32。图索引一般为 `int64`，守卫路径可能把 GPU 紧凑元数据转成 `int32`。布尔掩码或索引属于控制输入。下文的乘法和除法在同形状下都是逐元素，显式写出的矩阵乘和归约除外。表中的公式和 PyTorch 写法给出参考计算，原生 CUDA 与融合实现的舍入由实际对照数据核实。 [模型配置](../configs/nc.toml) · [冻结骨干的 S/D、F、R 与 G](../../20261124/source/orb-models/orb_models/forcefield/local_recipe_processor.py#L16)

## S/D 注意力核心

### 注意力核心的 PyTorch 基线

一个桶含 `B` 个中心原子对应的局部邻域，每个邻域有 `W` 个 token 槽位。槽位 0 是中心原子，经 Linear 从节点宽度 1024 映射至 256，后面是真实边 token 和补齐槽。注意力子层用 `H=8` 个头、每头 `Dh=32` 通道，故 `H×Dh=256`。归一化后的 token 为 `[B,W,256]`，原生 `Linear(256,768)` 产生 `[B,W,3,H,Dh]`，第三维按 Q、K、V 排列。分离后 `Q[B,H,W_q,Dh]`、`K,V[B,H,W_k,Dh]`，基线的 `W_q=W_k=W`。下面的 `G` 是 output Linear 之前的注意力输出上游梯度。 [冻结 S/D 调用](../../20261124/source/orb-models/orb_models/forcefield/local_recipe_processor.py#L30) · [冻结 AttentionBlock](../../20261124/source/orb-models/orb_models/forcefield/_pet_transformer.py#L103) · [源码归档与版本](reproduce.md#L11)

| 阶段 | 原始 PyTorch 实现与 I/O |
| --- | --- |
| 前向 | `b=log(clamp(cutoff,1e-15))`。`cutoff[B,W]` 表示每个邻域的每个 key 的截断权重，含中心权重 1 与补齐权重 0。NC 将 `b` 广播为 `[B,1,1,W_k]`，调用 `F.scaled_dot_product_attention(Q,K,V,attn_mask=b,scale=1/sqrt(32))`。C 将同一个 key bias 显式扩为 `[B,1,W_q,W_k]`，调用 `S=Q@Kᵀ`、`L=S/sqrt(32)+b`、`P=softmax(L, dim=-1)`、`Y=P@V`。`S,L,P[B,H,W_q,W_k]` 的最后两维是 query 和 key，`Y[B,H,W_q,Dh]`，转置并合并头后进入原生 output Linear。 |
| 反向 1 | 输入 `G[B,H,W_q,Dh]` 与前向状态。数学等价式为 `dP=G@Vᵀ`、`dL=J(P,dP)`、`dS=dL/sqrt(32)`，其中 `J(P,X)=P*(X-sum(P*X, key, keepdim=True))`。输出 `dQ=dS@K`、`dK=dSᵀ@Q`、`dV=Pᵀ@G` 和 `db=sum_to_size(dL,b.shape)`。NC 走 PyTorch SDPA 后端的一阶 CUDA 伴随。C 的 PyTorch autograd 记录 BMM、softmax backward、广播梯度与归约。C 的 bias 从共享 key 权重扩出，外层 expand 的反传再沿 query 维求和。 |
| 反向 2 | C 对反向 1 的 `dQ,dK,dV,db` 使用同形状外层梯度 `U_Q,U_K,U_V,U_b`，用 autograd 对内积 `<dQ,U_Q>+<dK,U_K>+<dV,U_V>+<db,U_b>` 关于 `Q,K,V,b,G` 求导，输出与五个输入同形状。嵌套项包括沿 B1 所保存的前向概率 `P` 回传的梯度。沿原前向链回传的直接项会再次调用普通一阶伴随。NC 直接预测力和应力，训练只执行一阶。C 为保守力和应力的训练显式选择支持二阶的 manual attention。 |

若展开 C 嵌套 B2，取 `α=1/sqrt(32)`，先算 `A=α*(U_Q@Kᵀ+Q@U_Kᵀ)+broadcast(U_b)` 与 `J_A=J(P,A)`，形状都为 `[B,H,W_q,W_k]`。记 `row_sum` 是沿 key 求和并保留维度。对保存概率的梯度是 `R=(dP*A-row_sum(P*dP)*A)-dP*row_sum(P*A)+G@U_Vᵀ`，再经 softmax 得到 `Z=J(P,R)`。五个输出依次为 `α*Z@K+dS@U_K`、`α*Zᵀ@Q+dSᵀ@U_Q`、`J_Aᵀ@G`、`sum_to_size(Z,b.shape)`、`J_A@V+P@U_V`。缺失的方向可视为零。

C 前向将二次体积 `B×H×W²` 的 logits 和概率在 BMM、缩放、bias 和 softmax 之间写回与重读。反向 1 除 4 个矩阵乘外还有 softmax 的逐行乘、求和与缩放。反向 2 要读写更多同尺寸中间量和两套 softmax 求和。NC 的原生 SDPA 已融合 attention，但 QKV 投影和 attention 仍处理稠密补齐槽。后续训练消费者只使用真实中心和边，补齐 query 对 loss 的上游梯度为零。 [原生 manual 实现的等价副本](../model-overlay/orb_models/forcefield/kernels/c_manual_attention/ops.py#L12) · [NC 配置](../configs/nc.toml#L8) · [C 配置](../configs/c.toml#L8)

### NC W32/W64 紧凑反传与 ghost 投影

`T=sum(lengths)` 是桶内真实 token 总数。`lengths,offsets,row_ids[B]` 为 CUDA int32，分别是每个邻域的真实前缀长度、在紧凑布局的起始行、批内邻域编号。`live[T]` 为 int64，由 `b*W+t` 构成，将每个真实 token 对应到稠密槽。补齐 token 的输入为零，经归一化和带偏置投影后有相同 K/V。`padding[2,H,Dh]` 直接取输入 Linear 的 K/V 偏置，第一维以 K、V 排列。如果某邻域有 `m=W-lengths[b]` 个补齐键，保留一个 K/V 并给其 logit 加 `log(m)` 即可表达相同的归一化注意力。虚拟 token 的查询梯度和补齐 cutoff 的梯度为零。 [元数据和模型调用](../model-overlay/orb_models/forcefield/kernels/bucket_ragged.py#L38) · [Triton 一阶计算](../model-overlay/orb_models/forcefield/kernels/ragged_attention/triton_backward.py#L25)

#### 稠密 SDPA 前向加紧凑反传

| 阶段 | `dense_sdpa_compact_adjoint` 的实现与 I/O |
| --- | --- |
| 前向 | 输入 `qkv[B*W,3,H,Dh]`、每 key 的 `bias[B,W]`、共享 `padding[2,H,Dh]` 和整数元数据。FP32 网络张量走原生 PyTorch SDPA，输出 `Y[B,W,H,Dh]`，仍接原生 Linear。 |
| 反向 1 | 保存前向输入，接收 `G[B,W,H,Dh]`。NC 终止反传走 Triton，每个 CUDA block 处理一个邻域×头，在真实 query/K/V 和一个合并的补齐 key 上重算概率、计算三个 QKV 梯度。写出 `dqkv[B*W,3,H,Dh]`，补齐槽为零。对 query 与头求和得到 `dbias[B,W]`，对批内邻域求和得到 `dpad[2,H,Dh]`。共享偏置梯度沿独立 `padding` 输入返回。 |
| 反向 2 | NC 训练无此调用。若用 `create_graph=True` 请求反向 1，包装器取 `qkv_live[T,3,H,Dh]` 与 `G_live[T,H,Dh]`，调用紧凑 Triton 一阶并将 `dqkv_live` 散写到稠密梯度。其嵌套反向接收 `U_qkv[T,3,H,Dh]`、`U_bias[B,W]`、`U_pad[2,H,Dh]`，输出关于这三个前向可微输入与 `G_live[T,H,Dh]` 的同形状梯度，外层 gather/scatter 自动恢复稠密布局。W32 使用单阶段 Triton。W64 将中间矩阵分阶段写入 `[4,B,H,W,W]` 临时区，供 Q/K 和 V/G 两组计算。再要求建立更高阶计算图时，以 PyTorch 重建稠密概率并执行两次 autograd。 |

两个宽度的固定 Triton tile 分别为 32、64，收益来自减少补齐参与、避免分离的伴随中间量和写回。预设中 W32/W64 之外回到原始模型路径。真实 NC 桶回放中，同一稠密前向的时间几乎相同，W32 的 718/873 个邻域的一阶分别为 **0.861→0.219 ms（3.93×）**、**1.060→0.263 ms（4.03×）**，W64 的 1,137/1,267 个邻域分别为 **2.237→1.390 ms（1.61×）**、**2.503→1.539 ms（1.63×）**。回放对照为原生 SDPA。R7 八卡主窗 **721.41→684.22 ms/step**，对照已启用旧 ragged 混合实现。 [autograd 包装器](../model-overlay/orb_models/forcefield/kernels/ragged_attention/ops.py#L110) · [紧凑二阶](../model-overlay/orb_models/forcefield/kernels/ragged_attention/triton_double_backward.py#L104) · [真实 CUDA 回放](../../../../fieldsense-balance-20261202/other-optimization/captures/ragged-attention-nc-dense-b1-r7.jsonl) · [R7 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-kernel-r7-ragged-dense/comparison.json)

#### Ghost 压缩分支

W64 在 `T/(B*W)≤80%` 时尝试启用，W32 要求 `B≥512` 且 `T/(B*W)≤82%`。两者都要求 cutoff 不需要梯度、memory-efficient SDPA 已开启、FP32、匹配的 torch 构建与有效索引。设 `S=T+非满邻域数`。固定容量取 `T+B`，末尾 `T+B-S` 行不参与 SDPA 序列。 [路由和阈值](../model-overlay/orb_models/forcefield/kernels/bucket_ragged.py#L38) · [Ghost 计划](../model-overlay/orb_models/forcefield/kernels/ragged_attention/efficient_ghost.py#L48)

| 阶段 | Ghost 的实现与 I/O |
| --- | --- |
| 前向 | `input_rows[T+B]` int64 将紧凑投影行映射回稠密 token，`inverse[B*W]` int32 只给真实 query 记录紧凑行号，补齐 query 为 −1。`starts[B+1]` int32 给出序列前缀和。Triton 写计划与 FP32 `bias_table[B,ceil((W+1)/8)*8]`，为补齐代表项加 `log(m)`。RMSNorm 仍处理 `[B,W,256]`，随后 gather `[T+B,256]` 并用原生 Linear 生成 `qkv[T+B,3,H,Dh]`。PyTorch ATen `_efficient_attention_forward` 以 `starts` 为 Q/K 的变长边界，Triton 恢复 `[B*W,256]` 的输出并给补齐 query 写零，然后接原生 output Linear。 |
| 反向 1 | 输入 `G[B*W,256]`、`qkv[T+B,3,H,Dh]` 与计划。Triton 仅用真实 query 上游，重算概率后把 Q/K/V 梯度写成 `[T+B,3,H,Dh]`，ghost 行写 K/V 梯度、Q 梯度置零，容量尾部全零。梯度回到 packed Linear，key bias 和整数元数据无梯度。 |
| 反向 2 | NC 实际训练不调用。若显式记录 B1 计算图，`_higher_adjoint` 用 PyTorch 从紧凑 QKV 重建 `[B,W,3,H,Dh]`，为各补齐槽重复同一个 ghost，掩去补齐 query 的 `G`，以 `autograd.grad(...,create_graph=True)` 计算一阶。二阶接收 `U_qkv[T+B,3,H,Dh]`，PyTorch 返回对 packed QKV 和稠密上游 `G[B*W,256]` 的梯度。 |

Ghost 减少 QKV Linear 处理的行数，也让注意力前向按变长序列计算。匹配原投影与上游的回放中，两个 W32 桶（稠密 22,976/27,936 行，真实 17,793/22,350 行）相对 stock 的速度为前向 **1.05–1.06×**、反向 1 **1.13–1.16×**。两个 W64 桶（稠密 72,768/81,088 行，真实 54,241/56,548 行）为前向 **1.03–1.07×**、反向 1 **1.13–1.19×**。这些回放包括 QKV 投影。R15 八卡从当时的稠密路由换入 W64 ghost，主窗与留出窗配对中位数分别快 **2.95** 和 **6.84 ms/step**。 [回放数据](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-ghost-qkv-matched-r19.jsonl) · [R15 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-kernel-r15-ghost-nospecialize/comparison.json) · [前向和反传代码](../model-overlay/orb_models/forcefield/kernels/ragged_attention/efficient_ghost.py#L113)

### C 宽度 32 的紧凑路径与稠密 Triton 4-warp 路径

原始 C 用上面的稠密 PyTorch manual attention。中间版本 `ragged32` 先从稠密 QKV 取真实行，只为这些 query 做 attention，然后填零并散写回稠密输出，反向沿布局变换再次取行并散写。当前 C 先尝试 `dense-w32-four-warps-c`，保持 `[B*32,3,8,32]` 原生 Linear 布局。Triton 按 `lengths[B]` 限定真实前缀、压缩补齐键，补齐 query 输出和补齐 QKV 梯度直接写为 0。整条路径在原生 input/output Linear 之间，需要 SM 120 和严格 FP32 等训练守卫。密集路径回退后走 `ragged32`，后者不满足守卫时走等价 PyTorch compact attention。 [C 路由](../model-overlay/orb_models/forcefield/kernels/bucket_ragged.py#L184) · [内核守卫](../model-overlay/orb_models/forcefield/kernels/c_dense_w32/ops.py#L90)

| 阶段 | W32 的实现与 I/O |
| --- | --- |
| 前向 | 稠密输入 `qkv[B*32,3,8,32]`、`bias[B,32]`（每 key）、`padding[2,8,32]`（共享 K/V）、`lengths,offsets,row_ids[B]` int32、`live[T]` int64。一个 Triton program 对应一个邻域×头，计算 IEEE FP32 点积、稳定 softmax 与 `P@V`，得到 `Y[B*32,8,32]`，再进入 Linear。紧凑分支只物化 `qkv_live[T,3,8,32]` 和 `Y_live[T,8,32]`，由外层还原稠密输出。 |
| 反向 1 | 输入 `G[B*32,8,32]` 与保存的前向值，在 Triton tile 内重算概率及 VJP，返回 `dQKV[B*32,3,8,32]`、`dbias[B,32]`、`dpad[2,8,32]`。部分和为 `[B,8,32]`（含头轴的 bias）与 `[B,2,8,32]`（含邻域轴的共享 padding），最后由 PyTorch 沿对应维度求和。紧凑分支将 `B*32` 换成 `T`，外层还原。 |
| 反向 2 | 嵌套 B2 同时输入与 `dQKV,dbias,dpad` 同形状的方向 `U_qkv,U_bias,U_pad`。每个邻域×头用 4 个 warp 计算 softmax 方向及其外层伴随、Q/K/V/G 的乘积，返回对 `qkv,bias,padding,G` 的 4 个同形状梯度。直接项再次用一阶 kernel。如果继续记录 B2 以建立更高阶计算图，用原生 PyTorch compact reference 重算。 |

相对原版的分离 PyTorch 算子，Triton 将计算留在 tile 中，并把旧紧凑路径外围的取行、填零和散写收到原布局读写。R4 在两个真实 W32 桶和各两套上游上的回放中，原生参考到旧紧凑版的耗时比为前向 **5.46–6.19×**、反向 1 **3.25–3.60×**、反向 2 **4.66–4.95×**。当前稠密版与旧紧凑版的独立回放中，213/228 邻域的前向 **0.052–0.054→0.026–0.028 ms**、反向 1 **0.169–0.172→0.103–0.106 ms**、嵌套反向 2 **0.213–0.244→0.180–0.198 ms**。两次回放都用记录的一阶 VJP 作为二阶方向。 [R4 紧凑回放](../../../../fieldsense-balance-20261202/other-optimization/captures/ragged-attention-registered-w32-r4.jsonl) · [R101 稠密回放](../../../../fieldsense-balance-20261202/other-optimization/captures/c-dense-w32-vm16-gpu2-r101-warp4.jsonl) · [三阶段内核](../model-overlay/orb_models/forcefield/kernels/c_dense_w32/ops.py#L24)

八卡 R123 主窗 **800.19→778.89 ms/step**，留出窗 **813.93→801.75**。R132 换序后 **810.53→782.80**、**801.68→799.88**。两侧统一开启 GC 冻结和记录，只开关 W32 路径。两轮在主窗的配对中位数分别快 **7.54** 和 **0.91 ms/step**，最大 allocated 约 **32.38→32.17 GiB**。 [八卡配对及数值审计](kernel-selection.md#L34)

### C 中宽注意力融合 `manual-deep`

C 只在 `W∈{62,63,64}`、`B≥90`、严格 FP32、原生交错 QKV stride 与连续 `bias[B,1,W,W]` 的桶选择这条路线。`Q/K/V[B,8,W,32]` 的 stride 为 `[768*W,32,768,1]`，仍是同一个原生 Linear 输出的分量视图。原始 PyTorch 对照见本节之前的注意力基线。 [路由](../model-overlay/orb_models/forcefield/kernels/c_manual_attention/strict_simt_training.py#L164) · [布置守卫](../model-overlay/orb_models/forcefield/kernels/c_manual_attention/strict_simt_forward.py#L53)

| 阶段 | Triton SIMT 自定义实现与 I/O |
| --- | --- |
| 前向 | 输入 `Q,K,V[B,8,W,32]`、`b[B,1,W,W]`、温度 1。一个邻域×头的 Triton program 融合 `QKᵀ / sqrt(32) + b`、softmax 和 `P@V`。输出 `Y[B,8,W,32]` 给下游，并保存 `P[B,8,W,W]` 给 autograd。 |
| 反向 1 | 输入 `G,Q,K,V[B,8,W,32]` 和 `P[B,8,W,W]`。Triton 在 tile 内计算 `dP`、`dL`、`dS` 和四个 BMM，写 `dQ,dV[B,8,W,32]`、`dKᵀ[B,8,32,W]` 和三个 `[B,8,W,W]` 中间量。包装器将 `dKᵀ` 转置回原形状，把 `dL` 沿头归约成 `db[B,1,W,W]`。 |
| 反向 2 | 接收同形状的 `U_Q,U_Kᵀ,U_V,U_L` 与保存的 `G,Q,K,V,P,dP,dS`。两组 Triton kernel 先生成 logits 组合方向与 softmax 方向，再按 Q/K、G、V/P 三支写结果。两项校正乘积的最后维归约交由 PyTorch。返回对 `G,Q,K,V[B,8,W,32]` 以及 `P[B,8,W,W]` 的梯度。概率梯度沿前向 op 回去，再用原生 BMM/softmax 一阶公式得到对 `Q,K,V,b` 的补充梯度。缺方向、形状不合或要求更高阶图时使用代码内的 PyTorch 公式。 |

真实桶 `[255,8,62,32]` 回放，前向 **0.248→0.139 ms（1.78×）**，反向 1 **0.316→0.268 ms（1.18×）**，反向 2 **1.408→1.031 ms（1.37×）**。四个桶、每桶两个样本分别为 **1.78–2.04×、1.18–1.42×、1.25–1.50×**。二阶方向以记录到的一阶梯度代理。R5 整步主窗 **938.68→909.58 ms** 同时切换 W32 ragged 与中宽 B2，反映两条路由的组合。 [中宽 CUDA 回放](../../../../fieldsense-balance-20261202/other-optimization/captures/c-manual-attention-cuda-deep-8warps-r3.jsonl) · [R5 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/c-kernel-r5-ragged-deep/comparison.json) · [二阶 kernel](../model-overlay/orb_models/forcefield/kernels/c_manual_attention/strict_simt_second.py#L131)

### C 原生 manual 分支的 softmax 二阶 `softmax-double-c`

其余 C manual 桶在 `32≤W<128`、严格 CUDA FP32、QKV 原生交错 stride、连续 bias 且匹配指定 PyTorch commit 时，可以替换 softmax 的终止二阶子项。若 W32 或 W62–64 桶未命中自己的专用路径，仍按这里的守卫决定是否启用。 [入口与 guard](../model-overlay/orb_models/forcefield/kernels/c_softmax_double/install.py#L13)

| 阶段 | 原生实现及替换边界 |
| --- | --- |
| 前向 | `L[B,8,W_q,W_k]` 经原生 `aten._softmax` 输出同形状的 `P`。整个注意力的两次 BMM、bias 和 scale 也是原生 PyTorch。 |
| 反向 1 | 输入 `g=dP` 和 `P`，二者为 `[B,8,W_q,W_k]`，由原生 `aten._softmax_backward_data` 返回同形状 `dL=J(P,g)`，autograd 包装记录 B2 的接入点。 |
| 反向 2 | 输入同形状的外层 `U`。对 `g` 的 VJP 仍调用 PyTorch `J(P,U)`。计算对 `P` 的 VJP 时，原生路径分别做 `sum(P*g,key)`、`sum(P*U,key)` 与逐点 `(g*U - sum(P*g)*U) - g*sum(P*U)`。此提交把这两个归约和逐点计算融合在一个 Triton kernel，输出 `dP_outer[B,8,W_q,W_k]`。每个 program 展开四行，各行使用 32 lane 复制 ATen 的归约树和减法顺序。沿前向链的直接项照旧走 ATen，更高阶和不符合连续行布局的输入也走原生运算。 |

R49 的七个真实桶回放使用实际的一阶上游与二阶方向，probability 子项自身从 **0.051–0.615 ms** 降至 **0.021–0.250 ms**，逐样本 **2.38–3.45×**。最终注意力前向、反向 1、反向 2 对照均逐位一致。只切换这个算子的同机 R51/R53/R57，主窗墙钟配对中位数分别快 **8.95、10.53、14.67 ms/step**，主窗非 NCCL GPU 计算区间缩短 **9.51、6.93、11.82 ms/step**。R51 的整步均值受慢步影响由 798.37 升至 825.32 ms。 [R49 子项回放](../../../../fieldsense-balance-20261202/other-optimization/captures/c-softmax-double-vm16-gpu2-r49.jsonl) · [R51 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/c-kernel-r51-softmax-double-first/comparison.json) · [R53 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/c-kernel-r53-softmax-double-after/comparison.json) · [R57 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/c-kernel-r57-softmax-double-first/comparison.json) · [Triton 行算子](../model-overlay/orb_models/forcefield/kernels/c_softmax_double/rows.py#L19)

## 注意力输入、输出和末块裁剪

以下各节用 `N` 表示一张卡的一个微批中全部原子，`E` 表示该微批的有向边数，`D=256` 表示边或 token 特征通道数。一个 S 或 D 桶有 `B` 个中心节点、每个中心 `W` 个槽位、`L` 条实际边。每行槽 0 是中心，其余槽位是相应 S（按发端）或 D（按收端）分组的边及 padding。桶的 `ids[L]` 是原边表的行号，`pos[L]` 是展平后 `b*W+s` 的槽号，`centers[B]` 是原节点表的行号。三个索引均为整数拓扑元数据。不同桶的 `ids` 分割整个原边表。以下涉及固定索引的映射都是线性的，B2 返回对 B1 上游梯度的伴随，不产生关于输入特征值本身的局部二阶项。把它们接在非线性网络中，整网的二阶梯度仍可非零。

### NC 单桶输入打包 `pack`

数学边界的输入是中心投影 `C[B,D]`、原编号边特征 `X[E,D]` 和 `ids[L], pos[L]`。中心投影在算子外，由 `nodes[N,1024].index_select(0, centers)` 接原生 Linear (1024 到 256) 得到。输出 `T[B,W,D]` 的轴依次是中心、中心的槽、通道。

| 阶段 | 原始 PyTorch | 提交中的实现 |
| --- | --- | --- |
| F | `X.index_select(0, ids)[L,D]`，把它 `index_copy` 到平铺零缓冲区 `[B*W,D]`，reshape 后取 `[:,1:]`，再与 `C[:,None]` 做 `cat`。因此 `T[:,0]=C`、`flat(T)[pos]=X[ids]`，其他槽为零。 | Python `torch.library.custom_op` 加 Triton。元数据计划含 `slot_to_edge[B*W]`、`edge_to_slot[E]`，缺项为 `-1`。前向直接按槽选择中心、实际边或零，一次写满 `T[B,W,D]`。 |
| B1 | 上游 `U[B,W,D]`。中心梯度 `dC[B,D]=U[:,0]`。边路径经过 cat/slice 的转置和 `index_copy`、`index_select` 的转置，得到 `dX[E,D]`，其中 `dX[ids]=flat(U)[pos]`，其他边在此桶的梯度为零。 | Triton 按逆映射写出紧凑 `dC[B,D]` 和 `dX[E,D]`，省去 slice 反传和多级索引中间缓冲区。普通单桶路径仍由外层 autograd 汇合各桶的边梯度。 |
| B2 | 输入 `V_C[B,D], V_X[E,D]`，按原 F 映射打包为 `dU[B,W,D]`，缺失方向视为零。 | 常规 B2 调用同一 Triton 打包函数，继续记录更高阶梯度时走 PyTorch 表达式。NC 训练只跑 B1。 |

原始前向在每个 S/D 块对同一数据执行取行、填零、散写和拷贝，算术很少，成本主要是显存流量。历史六份 NC 单卡真实桶回放，F 与 B1 几何平均分别 **2.833×** 和 **2.070×**，计入摊销计划的 F+B1 为 **2.177×**。同一单桶方案在 C 的 20 个梯度上下文合计只有 **0.951×**，C 配方使用单独的输入伴随。NC 多桶合并接管符合条件的调用，首块的共享输入及末块中心专用路径用单桶打包。 [提交源码](../model-overlay/orb_models/forcefield/kernels/attention_pack/ops.py#L14) · [单卡测量说明](../../../../fieldsense-balance-20261202/model-overlay/orb_models/forcefield/kernels/attention_pack/README.md)

### NC 跨桶边输入梯度合并 `joint-input-pack`

这项优化的边界跨一个完整 S/D 块。输入是私有边表 `X[E,D]` 和每个桶独立的中心投影 `C_j[B_j,D]`。输出是供下游注意力的各桶 `T_j[B_j,W_j,D]` 以及给边读出的残差视图 `R[E,D]=X`。计划存 `edge_bucket[E]` 和 `edge_offset[E]`，指向每条边唯一所属的桶和槽。Triton 加 Python 自定义 autograd 节点利用这一映射合并梯度。

| 阶段 | 原始 PyTorch | 提交中的实现 |
| --- | --- | --- |
| F | 每桶独立构造 `T_j`，`X` 同时传给边残差。 | 各桶仍在原调度位置用 Triton 打包，残差输出是 `X` 的视图。辅助视图只建立梯度连接，前向直接从原边表取数。 |
| B1 | 输入各桶上游 `U_j[B_j,W_j,D]` 及残差上游 `U_R[E,D]`。每桶生成一份 `[E,D]` 的边梯度，autograd 再加到一起。中心梯度为 `U_j[:,0]`。 | 桶侧返回 `dC_j[B_j,D]` 与连接用的 `U_j`。汇合节点对每条边只读其对应的 `U_j`，按原加法规则与 `U_R` 合成一份 `dX[E,D]`。普通 CUDA B1 走 Triton 一次写回。 |
| B2 | 输入 `V_X[E,D]` 与各 `V_Cj[B_j,D]`，分别按 pack 映射生成 `dU_j[B_j,W_j,D]`，并沿恒等残差返回 `dU_R=V_X`。 | 记录 B1 计算图时用可微 PyTorch gather/写回与加法表达相同线性转置，回放验证了线性双反传。 |

第一个块的边表还被后续几何重注入及反边残差共享，后续块才可使用私有输入路径。计划还要求 2–4 个已验证且共同覆盖原边表的桶，以及连续、严格 FP32 的原边表。原路径显存和 kernel 开销来自每桶写同尺寸的 `[E,D]` 再累加。两份三桶单卡真实回放，F+B1 分别 **1.475 → 0.573 ms（2.57×）**、**1.534 → 0.589 ms（2.60×）**。八卡 R20 主窗 **657.89 → 640.98 ms/step**，留出窗 **709.06 → 651.48 ms/step**，配对中位数各节省 **10.10 / 13.42 ms**。 [提交源码](../model-overlay/orb_models/forcefield/kernels/joint_bucket_input/ops.py#L104) · [单卡回放](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-joint-bucket-input-cuda-vm16-gpu3-r1.json) · [R20 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-kernel-r20-joint-input/comparison.json)

### NC S/D 注意力边写回 `edge-readout`

输入为 `X[E,D]`（残差）、不可训练的标量 `scale[]`（PET 中为 1）、所有稠密桶投影 `O_j[B_j,W_j,D]` 与各桶的整数映射。输出 `Y[E,D]` 的第一维仍是原编号边。节点侧另外取各 `O_j[:,0][B_j,D]`，拼接并用 `centers` 散写到 `[N,D]`，接扩展 Linear 得到 `[N,1024]` 残差增量。节点侧聚合仍用原生 PyTorch，末块只取中心路径见后文。

| 阶段 | 原始 PyTorch | 提交中的实现 |
| --- | --- | --- |
| F | 在每桶以 `pos_j` gather 出 `[L_j,D]`，拼成 `[E,D]` 后用原边编号 `index_copy`，再做 `Y = X + scale * delta`。 | Python `autograd.Function` 加 Triton，每桶按计划直接读 `O_j` 真边槽和残差，乘完再加，写入 `Y[ids_j]`。 |
| B1 | 输入 `U[E,D]`，输出 `dX=U` 和各 `dO_j[B_j,W_j,D]`。梯度经过原散写和 gather 的转置，`flat(dO_j)[pos_j]=scale*U[ids_j]`，中心与 padding 为零。 | 残差直接传回 `U`，Triton 将缩放、按边索引读取和写全桶合在一起。若同一 `O_j` 同时被节点分支使用，外层 autograd 再合并节点梯度。 |
| B2 | 输入残差方向 `V_X[E,D]` 与各 `V_Oj[B_j,W_j,D]`，输出 `dU[E,D]`。其 `ids_j` 位置为 `V_X[ids_j] + scale*flat(V_Oj)[pos_j]`。 | 边增量分支用 Triton 做反向槽映射，残差方向仍经恒等分支汇合。继续记录更高阶梯度时用 PyTorch 转置。 |

原实现需要为 16 个注意力块重复做边 gather、拼接、散写和残差，访存和临时分配占用可观。两份完整 NC CUDA 布局（95,874 和 100,740 边）的 F+B1 分别 **1.832 → 0.473 ms**、**1.944 → 0.502 ms**，约 **3.88×**。R10 八卡同配置开关对比，主窗 **684.22 → 668.07 ms/step**，留出窗 **691.37 → 675.17 ms/step**（均约 **1.024×**），allocated 峰值少 **1.57 GiB**。C 有原型回放，但 R123/R132 配置的边输出走原生路径。 [提交源码](../model-overlay/orb_models/forcefield/kernels/attention_edge_readout/ops.py#L11) · [CUDA 回放](../../../../fieldsense-balance-20261202/model-overlay/orb_models/forcefield/kernels/attention_edge_readout/README.md) · [R10 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-kernel-r10-edge-readout/comparison.json)

### NC 最后一个 D 块只计算中心 query `final-center-nc`

最后一个 D 的节点结果供监督头读取。输入为 `T[B,W,256]` 与 cutoff 权重 `weights[B,W]`。对外的有效结果为中心增量 `Y_c[B,256]`。两侧先由 RMSNorm 和 input Linear 得到 `projection[B,W,768]`，拆成 `Q,K,V[B,8,W,32]`，轴是中心、head、槽位和 head 通道。key 偏置 `A[B,1,1,W]=log(clamp(weights[:,None,None,:], eps))`。

| 阶段 | 原始 PyTorch | 提交中的实现 |
| --- | --- | --- |
| F | 全部 `W` 个 query 与所有 `W` 个 key 交互，打分逻辑形状 `[B,8,W,W]`，attention context 和 output Linear 都覆盖 `B*W` 行。最后从 `[B,W,256]` 中取 `[:,0]`。 | Python 改写调用边界，用原生 SDPA 计算 `Q[:,:,0:1]` 对全部 K/V。分数逻辑形状是 `[B,8,1,W]`，context `[B,8,1,32]`，output Linear 只接 `[B,256]`。输入侧 RMSNorm 和 QKV Linear 继续覆盖全部槽。 |
| B1 | 有效上游 `U_c[B,256]` 经中心切片的转置嵌入 `[B,W,256]`，其他 query 行为零，再走全尺寸 output Linear 和 SDPA 的反传。输出对整个 `T[B,W,256]` 的梯度及各层原形状参数梯度。 | `U_c` 直接走紧凑 output Linear 和原生单 query SDPA B1，中心 `dQ_c[B,8,1,32]` 由 PyTorch 沿槽维放回，`dK,dV[B,8,W,32]` 仍覆盖全部槽，梯度再经原稠密 QKV Linear 和 RMSNorm。 |
| B2 | 数学上可对 B1 再求 VJP，输入是 `dT` 与各被请求参数梯度的同形方向，需返回对 `U_c` 与原输入和参数的梯度。 | NC 不运行 B2，此实现沿用 PyTorch SDPA 的实际后端求导能力，原生 efficient SDPA 路径没有可用于 C 训练的 B2。没有发布 NC 的二阶 CUDA 实现或计时。 |

B1 被节省的部分包括原输出投影的空梯度行和所有无用边 query。守卫只在已验证的节点监督范围内、严格 FP32 且 W=64 时启用单 query。其他桶还会执行稠密计算后取中心，节点专用调用跳过整个末 D 边写回。两份 W64 单卡回放从同一稠密 QKV 投影起算，至中心输出结束，F+B1 为 **2.640 → 2.172 ms（1.216×）**、**2.893 → 2.418 ms（1.196×）**。R37 在双方都裁剪最后边分支时，追加中心路径的八卡主窗 **633.12 → 627.41 ms/step**、留出窗 **631.55 → 630.07 ms/step**。后续 W97–128 扩围未入选。 [提交源码](../model-overlay/orb_models/forcefield/kernels/final_center_attention/ops.py#L19) · [W64 CUDA 回放](../../../../fieldsense-balance-20261202/model-overlay/orb_models/forcefield/kernels/final_center_attention/README.md) · [R37 单项配对](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-kernel-r37-final-center/comparison-tail-only.json)

### NC 最后一个 F 块的边分支裁剪 `final-edge-tail`

这是 Python 拓扑裁剪。输入节点 `z[N,1024]`、边 `e[E,256]`、每条边 cutoff `[E]`。原始前向对节点和边各做 `residual + scale*FFN(RMSNorm(x))`。末端对更新的边按 cutoff 掩码，再用原生 `edge_out` 投影。处理器返回节点 `[N,184]` 和边 `[E,184]`，184 是 backbone latent width。末端监督头只用节点，一阶上游实际只有 `U_z[N,184]`，因此原边尾部没有损失梯度。冻结参数也不参与训练。节点 B1 返回 `dz[N,1024]` 和节点 FFN、节点投影等的参数梯度。若数学上再对该 B1 求 VJP，输入是这些梯度同形方向，输出对应 `U_z`、节点输入及参数的梯度，空闲边尾部没有局部损失伴随，前序经注意力影响节点的边梯度仍然存在。

改动在验证过的训练 `LossModule.forward` 内只执行原生节点 FFN 和节点投影，回传节点 `[N,184]` 与 `None`。因此节点 F/B1 和上述节点二阶计算表达式相同，NC 实际只执行 F/B1。直接调用模型或预测、带边消费者或相关 hook、末端边参数解冻时，守卫选择完整原路径。

原边尾部的 NC GPU 区间并集为 **4.10 ms/step**，其中 **2.92 ms/step** 未与其他 GPU 计算重叠。只启用裁剪的 R34 主窗 **620.91 → 637.13 ms/step**、留出窗 **633.23 → 629.79 ms/step**，单项墙钟方向不一致。它与中心 query 一起启用时，换序 R40 两窗 **628.59 → 623.68**、**636.24 → 622.50 ms/step**，分别 **1.008× / 1.022×**。 [提交源码](../model-overlay/orb_models/forcefield/kernels/final_edge_tail/install.py#L42) · [原 GPU 预算](../../../../fieldsense-balance-20261202/model-overlay/orb_models/forcefield/kernels/final_edge_tail/README.md) · [R34 单项配对](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-kernel-r34-final-tail/comparison.json) · [R40 组合配对](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-kernel-r40-final-center-after/comparison.json)

### C 桶内输入伴随 `c-input-adjoint`

该边界在原边表 gather 之后。输入是中心投影 `C[B,256]`、紧凑边 `X_c[L,256]=X[ids]`、`pos[L]`，以及前向已写好的 padding 表 `P[B,W,256]`。输出 `T[B,W,256]`。实现由 Python 嵌套 autograd 节点和 Triton 构成。

| 阶段 | 原始 PyTorch | 提交中的实现 |
| --- | --- | --- |
| F | 将紧凑边填入 `P`，再 `torch.cat((C[:,None],P[:,1:]),dim=1)`。 | 保持原生 padding、中心投影、拼接及提交次序。把已构造的 `P` 以 detached view 交给自定义节点，梯度则直接接回 `X_c`。 |
| B1 | 输入 `U[B,W,256]`，输出 `dC[B,256]=U[:,0]`、`dX_c[L,256]=flat(U)[pos]`。原链路先把 `[:,1:]` 的梯度重新填成稠密张量，再从中读取真边。 | 用 `_JointBucketReadout` 直接取两个结果，保持原 PyTorch 版本的中心梯度 stride。上游 `X[ids]` 的原生反传照常把 `dX_c` 路由到原边表。 |
| B2 | 输入 `V_C[B,256],V_Xc[L,256]`，输出 `dU[B,W,256]`，槽 0 填 `V_C`，真边槽填 `V_Xc`，padding 写零。原生逆向索引和 slice 路径会分配多份稠密梯度。 | `_ReadoutAdjoint` 的 Triton 核按槽一次写出中心、真边或零。未提供的方向按零处理，超出布局守卫时使用 PyTorch。 |

C R15 历史归因中，原始输入侧 B1 slice 转置的 GPU 并集 **1.482 ms/step**，B2 的逆散写和切片 **5.499 ms/step**。W32/W64/W80 的六份真实单桶回放，F+B1+B2 合计少 **15–36 μs/桶**，约 **1.12–1.25×**。R22 主窗/留出窗 **830.00 → 820.38**、**835.31 → 821.56 ms/step**。换序 R24 **813.91 → 800.84**、**837.11 → 817.66 ms/step**（**1.016× / 1.024×**）。 [提交源码](../model-overlay/orb_models/forcefield/kernels/bucket_input_adjoint/ops.py#L40) · [真实桶回放](../../../../fieldsense-balance-20261202/model-overlay/orb_models/forcefield/kernels/bucket_input_adjoint/README.md) · [R24 换序配对](../../../../fieldsense-balance-20261202/other-optimization/captures/c-kernel-r24-c-input-adjoint-first/comparison.json)

源码同时保留了独立的桶内输出伴随原型 `joint_bucket_readout`。F 输入投影输出 `O[B,W,256]`，输出 `O[:,0][B,256]` 与 `flat(O)[pos][L,256]`，和原生选槽一致。原生 B1 先分别散写中心、紧凑边两个同形稠密缓冲区，再相加。原型 B1 将两路直接写到同一 `[B,W,256]`，B2 从该方向张量再选回中心和真边两个同形方向。独立输出路由在 W32/W64/W80 回放中变慢，发布版只在 C **输入侧**复用它的转置作为 B2，C 前向中心与边读出保持原生。`compact_projection`、`live_projection` 和 `nc_live_output` 也有提交内源码，发布入口的输出投影仍循稠密布局（NC 的 W64 末块单中心投影除外）。 [输出伴随原型及转置](../model-overlay/orb_models/forcefield/kernels/joint_bucket_readout/ops.py#L108) · [输入、输出边界配对](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L175)

### NC/C QKV 视图拆分 `qkv-unbind-nc` / `qkv-unbind`

输入 `A[3,B,8,W,32]` 是 `input_linear(T)[B,W,768]` 的 reshape 和 permute 视图。轴依次是 Q/K/V 三路、中心、head、槽和 head 通道，输出 `Q,K,V` 各为 `[B,8,W,32]`。

| 阶段 | 原始 PyTorch | 提交中的实现 |
| --- | --- | --- |
| F | 三次取视图 `A[0], A[1], A[2]`，各自产生 autograd 节点。 | Python 调用一个原生 PyTorch `A.unbind(0)`，三路的 shape、stride 和 offset 一致。 |
| B1 | 输入 `U_Q,U_K,U_V[B,8,W,32]`。每个 select 的反传分配全 `[3,B,8,W,32]` 零张量并回填一页，autograd 再累加三份。 | 一次 stack 得 `dA[3,B,8,W,32]`，有缺失梯度时相应页补零。主要收益是省去整张量填零和引擎累加。 |
| B2 | 输入 `V_A[3,B,8,W,32]`，按页取出 `dU_Q,dU_K,dU_V[B,8,W,32]`。 | 原生 stack 的反传给同样的三页视图。C 可以继续随注意力的 B2 使用，NC 训练只运行 B1。 |

守卫是严格 FP32 训练的原生 `AttentionBlock.forward`，并区分 NC 的 SDPA 与 C 的 manual 路径。绕过该函数的专用桶实现不重复使用这个视图拆分。C R10 八卡主窗 **866.67 → 823.02 ms/step（1.053×）**，留出窗 **880.44 → 861.59 ms/step（1.022×）**。一份 C W62 的投影加注意力真实回放中，F **0.562 → 0.562 ms**、输入 B1 **1.227 → 0.853 ms**、B2 **3.566 → 3.204 ms**。NC 两份 W87/W89 SDPA 回放的 B1 各缩短 **0.58 / 0.62 ms**，R23 整步还同时启用了 W32 紧凑投影。 [提交源码](../model-overlay/orb_models/forcefield/kernels/qkv_unbind/install.py#L20) · [C CUDA 回放](../../../../fieldsense-balance-20261202/other-optimization/captures/qkv-unbind-cuda-vm16-gpu3-r8.json) · [C R10 配对](../../../../fieldsense-balance-20261202/other-optimization/captures/c-kernel-r10-qkv-unbind/comparison.json) · [NC CUDA 回放](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-qkv-unbind-vm17-gpu0-r19.json)

## F 点式 FFN 与门控

### 基础 sigmoid 门控，以及 C 的两路梯度累加

模型的 F 同时更新节点和边。每一支先对 `x[R,D]` 做 RMSNorm 和第一层 Linear，再将投影 `P[R,2M]` 分成 `v[R,M]` 和 `a[R,M]`，做 `v * sigmoid(a)`。这里 `M=2D`。边支是 `[E,256] → [E,1024] → [E,512] → [E,256]`，节点支是 `[N,1024] → [N,4096] → [N,2048] → [N,1024]`。末尾一箭头是第二层 Linear。两层 Linear 的权重按 `[out_features,in_features]` 排列，bias 是 `[out_features]`。冻结 PET 配方用 sigmoid 门控。 [F 模块](../../20261124/source/orb-models/orb_models/forcefield/local_recipe_processor.py#L67) · [原始 FeedForward](../../20261124/source/orb-models/orb_models/forcefield/_pet_transformer.py#L21)

| 阶段 | 原生 PyTorch、输入 → 输出 | 提交中的实现 |
| --- | --- | --- |
| F | `P[R,2M] → y[R,M]`。 `v,a = P.chunk(2,-1)`，`s=a.sigmoid()`，`y=v*s` | Triton 一次读两半，只写 `y`。C 包装器额外保留一份同形 `P` 的视图给 autograd 接线 |
| B1 | `P[R,2M],g_y[R,M] → g_P[R,2M]`。令 `s1=s*(1-s)`，拼接 `g_v=g_y*s`、`g_a=g_y*v*s1` | Triton 一次写入两半。C 的内层走可微 B1，与第二层 Linear 等上游连接 |
| 嵌套 B2 | `P,g_y,u_P=[u_v,u_a][R,2M] → (b_P[R,2M],b_gy[R,M])`。令 `s2=s1*(1-2*s)`，则 `b_P=cat(u_a*g_y*s1, u_v*g_y*s1 + u_a*g_y*v*s2)`，`b_gy=u_v*s+u_a*v*s1` | Triton 合并逐元素导数。C 的外层若同时收到直接项 `g_y[R,M]` 和力路径已返回的 `b_P[R,2M]`，另用一个 Triton kernel 写出 `B1(P,g_y)+b_P`，省去全尺寸梯度再读写一次。三阶或不支持的布局使用 PyTorch 回退 |

PyTorch 的 `chunk` 本身是视图，主要开销在 sigmoid、乘法、反向梯度拼接和 C 两条梯度路径的全尺寸累加。以实际边投影 95,874×1,024 为例，一个 FP32 投影就约 375 MiB。基础门控的 8 份真实张量相对原生 PyTorch，F/B1/嵌套 B2 几何平均 **1.43× / 1.98× / 3.37×**。C 两路累加的示例 23,526×1,024 中，仅合并边界 **0.467 → 0.293 ms（1.60×）**，合计局部 B2 **0.812 → 0.637 ms（1.27×）**，对照为已有门控的分开累加。C 门控累加与 G 拼接合开时主窗 **823.02 → 806.43 ms/step**、留出窗 **861.59 → 835.16 ms/step**。 [基础门控对照](../../../../fieldsense-balance-20261202/docs/kernel-optimization.md#L43) · [C 门控回放](../../../../fieldsense-balance-20261202/other-optimization/captures/c-ffn-gate-accum-r0.jsonl) · [C 组合消融](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L145) · [基础 Triton](../model-overlay/orb_models/forcefield/kernels/ffn_gate/triton_kernel.py#L15) · [C 梯度累加](../model-overlay/orb_models/forcefield/kernels/ffn_gate_accum/ops.py#L35)

### NC 边 FFN 第一层门控和 bias 归约

这项是 R131 相对 `--predecessor` 的单独开关。外层入口是 `x[E,256], W1[1024,256], b1[1024] → y[E,512]`。在 SM120、连续严格 FP32、`65,536 ≤ E ≤ 131,072` 等守卫满足时，用 C++ autograd 接线和 CUDA kernel。PyTorch 参考仍是 `P=F.linear(x,W1,b1)` 接上面的门控。每一行对应一条有向边，`P` 的两半各 512 通道，参数的 1,024 维按同样的两半排布。 [入口守卫](../model-overlay/orb_models/forcefield/kernels/ffn_gate_bias_exact/runtime.py#L56) · [C++ 接线](../model-overlay/orb_models/forcefield/kernels/ffn_gate_bias_exact/bias_edge.cpp#L87)

| 阶段 | 原生 PyTorch、输入 → 输出 | 提交中的实现 |
| --- | --- | --- |
| F | `x,W1,b1 → P[E,1024] → y[E,512]` | C++ 调同一个原生 `at::linear`，保存 `P` 并走受守卫的 CUDA 门控前向 |
| B1 | `g_y[E,512], P,x,W1 → g_P[E,1024],g_x[E,256],g_W1[1024,256],g_b1[1024]`。 `g_x=g_P@W1`、`g_W1=g_P.T@x`、`g_b1=g_P.sum(0)` | CUDA 生成门控梯度时同时生成按边行归约的 bias 部分和，按原 FP32 加法顺序完成归约，最终 bias 用独立的 4 KiB 存储。输入和权重梯度由原生 Linear 反传生成 |
| 嵌套 B2 | 给 `g_x,g_W1,g_b1` 各自同形的方向 `u_x,u_W1,u_b1`。先得 `u_P=u_x@W1.T+x@u_W1.T+u_b1`（bias 沿边广播），再做上一节的门控 B2。若其结果为 `(b_P,b_gy)`，该联合边界还把 `b_P` 通过 Linear 传给 `x,W1,b1`，并加上 `g_P@u_W1` 对 `x`、`g_P.T@u_x` 对 `W1` 的直接项 | NC 默认训练只跑 F 和一阶。要求记录高阶图时使用可微门控与原生求和路径 |

瓶颈是 PyTorch 已经写出了整个 `g_P`，bias 分支还要把它按边方向再读一遍。R110 两份真实张量的门控与 bias 局部反传 **1.171 → 0.891、1.231 → 0.937 ms（约 1.31×）**。R112 接回完整第一层 Linear 后，F+B1 **5.253 → 4.970、5.652 → 5.349 ms（约 1.06×）**，对照是已有 Triton 门控加原生 bias 归约。R131 八卡相对这个直接前驱，主窗 **594.87 → 589.60 ms/step**，主窗、留出窗逐步配对中位数分别省 **5.02 / 7.49 ms**。R115 主窗均值因候选慢步反向，R122 换序主窗只省 0.78 ms。 [R110/R112 记录](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L450) · [三轮整步数据](kernel-selection.md#nc-r131)

### NC 边 FFN 残差 scale-add

F 的边支末尾输入 `skip[E,256]`（进入 FFN 前的边特征）、`delta[E,256]`（边 FFN 末层输出）、固定 FP32 标量 `s=[]`（PET 配方为 1），输出 `out[E,256]`。

| 阶段 | 原生 PyTorch、输入 → 输出 | 提交中的实现 |
| --- | --- | --- |
| F | `out=skip+s*delta` | Triton 一次计算 scale 与 add，避免把 `s*delta[E,256]` 单独写出。原有边 FFN 及 RMSNorm 在同一边支计算 |
| B1 | `g_out[E,256],s → g_skip=g_out, g_delta=s*g_out`，两输出均 `[E,256]` | 自定义 autograd 调同样的 PyTorch 乘法并直接转交 `g_out` |
| 嵌套 B2 | `u_skip[E,256],u_delta[E,256],s → b_gout=u_skip+s*u_delta[E,256]` | 由 B1 的 PyTorch 运算自动求导。固定 `s` 无参数梯度 |

连续 FP32、`65,536 < E ≤ 131,072` 时进入融合。实测 `[100740,256]` 上，原生两次逐元素运算 **0.458 → 0.272 ms（1.68×）**，另一份真张量为 **0.435 → 0.259 ms**。八卡 R50 主/留出窗配对中位数省 **4.81 / 5.83 ms**，换序复测省 **1.53 / 0.80 ms**。实际可见收益取决于节点和边 FFN 两条流的重叠。 [整步消融](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L257) [原始 F 残差](../../20261124/source/orb-models/orb_models/forcefield/local_recipe_processor.py#L81) · [运行守卫与反传](../model-overlay/orb_models/forcefield/kernels/edge_ffn_residual/ops.py#L19) · [真实边张量 CUDA 测量](../../../../fieldsense-balance-20261202/other-optimization/captures/nc-edge-ffn-residual-vm16-gpu2-r48.jsonl)

## R 反边融合

每条边有起点、终点和周期镜像身份。反边索引 `r[E]`、有效标志 `valid[E]` 标识相反方向、相反周期位移的对应边。真实有效对满足 `r[r[i]]=i`。`cutoff[E]` 在这个边界只比较是否大于零，因此该掩码对 cutoff 的局部梯度为空。R 每个微批执行 15 次。 [冻结 R 和上游掩码](../../20261124/source/orb-models/orb_models/forcefield/local_recipe_processor.py#L171) · [反边配对验证](../model-overlay/orb_models/forcefield/kernels/reverse_edge_pack/ops.py#L22)

### NC/C 的反边准备：cutoff、反边打包、残差

输入 `e[E,256]` 是当前边特征，`base[E,256]` 是块入口保留的边残差，三份图元数据都是 `[E]`。前向得到传给 LayerNorm 的 `P[E,512]`（前半本边、后半反边）和 `res[E,256]`，之后 R 的输出为 `res + MLP(LayerNorm(P))`。

| 阶段 | 原生 PyTorch、输入 → 输出 | 提交中的实现 |
| --- | --- | --- |
| F | `m=where(cutoff[:,None]>0,e,0)`。`P=cat(m,where(valid[:,None],m[r],0),dim=-1)`。`res=base+m` | `reverse_neighborhood` 用 Triton 一次从本边与反边读入，直接写 `P,res`。C 默认使用，NC 也以此作配对路径回退。仅做反边打包的 Triton 版本可作为非融合准备的子路径 |
| B1 | `g_P[E,512],g_res[E,256] → g_e[E,256],g_base[E,256]`。 `g_e=mask*(g_P[:,:256]+scatter_add(g_P[:,256:]*valid[:,None],r)+g_res)`，`g_base=g_res` | Triton 利用有效反边一一成对，直接按 `r` 读取应累到本边的后半梯度，减少 index 反传的全表散写、零初始化和临时张量 |
| 嵌套 B2 | `u_e[E,256],u_base[E,256] → b_gP[E,512],b_gres[E,256]`。令 `mu=mask*u_e`，返回 `cat(mu,where(valid[:,None],mu[r],0))` 与 `mu+u_base`。拓扑固定时无对 `e,base` 的局部二阶项 | 转置节点用同一个 Triton 准备 kernel 打包方向，需要时才写相应输出。更高阶或特殊布局用 PyTorch 组合 |

原生路径要读写数张大边表，模型每块还重复这个过程。独立反边打包相对原生的 F/B1/B2 几何加速 **2.68× / 1.87× / 4.00×**。把 cutoff 和残差也融合后，较已有打包的上一版准备，NC F+B1 **1.765×**，C F+B1+B2 **1.275×**，C 单独 B2 **0.926×**。早期同机整步仅加准备时，NC **753.98 → 751.63**、C **948.75 → 944.52 ms/step**。 [反边打包回放](../../../../fieldsense-balance-20261202/docs/kernel-optimization.md#L46) · [准备融合与八卡消融](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L12) · [Triton 接口与两个伴随](../model-overlay/orb_models/forcefield/kernels/reverse_neighborhood/ops.py#L14)

### NC 配对 LayerNorm、参数归约与去打包

原生链是上节的准备加 `nn.LayerNorm(512)`。输入再多两份可训练参数 `gamma[512],beta[512]`，每个通道各一项。设 `c=P-mean(P,-1)`，`rstd=rsqrt(mean(c*c,-1)+eps)`，`z=c*rstd`，`y=z*gamma+beta`。统计量是每边一个值，逻辑形状为 `[E,1]`，`y[E,512]` 按本边和反边各 256 通道排列。后面原生 R MLP 依次为 `Linear(512,512) → SiLU → Linear(512,256)`。 [原始 R](../../20261124/source/orb-models/orb_models/forcefield/local_recipe_processor.py#L85) · [主路径和回退分派](../model-overlay/orb_models/forcefield/kernels/integration.py#L118)

| 阶段 | 原生 PyTorch、输入 → 输出 | 提交中的实现 |
| --- | --- | --- |
| F | `e[E,256],base[E,256],gamma[512],beta[512],cutoff/r/valid[E] → y[E,512],res[E,256]`。构造 `P` 后调用 LayerNorm | CUDA C++ 配对线程组共享本边/反边读取，按原生归约树生成 `y,res,mean,rstd`。默认 raw 路径保存 `e[E,256]` 供反传，省掉稠密 `P[E,512]` 的存储。满足 SM120、行数 `65,536 < E ≤ 131,072`、对齐和已验证拓扑等守卫时运行 |
| B1 | 给 `g_y[E,512],g_res[E,256]`，令 `a=g_y*gamma`，则 `g_P=rstd*(a-mean(a)-z*mean(a*z))`，均值按 512 通道。 `g_gamma=sum_E(g_y*z)`、`g_beta=sum_E(g_y)` 均 `[512]`。 `g_P,g_res` 再按上节转置得到 `g_e,g_base[E,256]` | Triton 配对 kernel 从原边重建行内数据，在一次过程中算 LayerNorm 输入梯度、反边累加、cutoff 和残差。CUDA C++ 按列生成 `g_gamma,g_beta` 的部分和，最后沿行分片做归约。若普通反传只提供一条上游，或梯度布局不匹配，按需重建 `P` 走回退 |
| 嵌套 B2 | 输入 `u_e,u_base[E,256]` 和仿射方向 `u_gamma,u_beta[512]`。对 `(g_e*u_e).sum()+(g_base*u_base).sum()+(g_gamma*u_gamma).sum()+(g_beta*u_beta).sum()` 关于 `e,gamma,g_y,g_res` 求梯度，分别为 `[E,256],[512],[E,512],[E,256]`。 `base,beta` 对本地 B1 没有直接曲率 | NC 默认训练只使用一阶。raw 配对 B1 对记录高阶图有显式守卫，回退去重建 `P` 并使用可微原生反传/打包节点 |

耗时来自重复搬运 `[E,512]`、反边梯度散写和沿近十万边行的仿射归约。各项回放的对照都标在下表，同一边界的时延不可跨行直接相加。 [配对输入反传](../model-overlay/orb_models/forcefield/kernels/reverse_pair_norm/triton_impl.py#L59) · [raw 前向与回退](../model-overlay/orb_models/forcefield/kernels/reverse_pair_raw/ops.py#L39) · [raw B1 实现](../model-overlay/orb_models/forcefield/kernels/reverse_pair_raw/ops.py#L87)

| 变更 | 真实张量局部收益 | 八卡历史配对 |
| --- | --- | --- |
| 配对输入 B1，仿射仍原生 | 两份完整 B1 **1.893 → 1.509、1.983 → 1.581 ms（约 1.25×）** | R30 主窗 **658.72 → 615.86 ms/step**，含对照长尾，主/留出窗配对中位数省 **2.85 / 1.24 ms** |
| CUDA 配对前向，仍写 `P` | F 省 **0.161 / 0.168 ms**。F+B1 **2.300 → 2.140、2.410 → 2.243 ms** | R77 主/留出窗 **617.69 → 611.94、629.23 → 623.84 ms/step** |
| CUDA 大行数仿射归约 | 相对原生仿射归约 **1.030 → 0.348、1.077 → 0.364 ms（约 2.95×）** | R85 主/留出窗配对中位数省 **11.60 / 11.88 ms** |
| raw 路径，去掉 `P` 存储 | 对照为前两种融合已接入的路径。F 省 **0.194–0.204 ms**，B1 省 **0.076–0.080 ms** | 换序复测主/留出 **597.67 → 595.86、605.52 → 604.51 ms/step**，峰值 allocated **45.50 → 44.03 GiB** |

[配对 B1](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L201) · [CUDA 前向、归约、去打包的原始对照](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L305)

### C 反边 LayerNorm：二阶逐行融合与外层仿射归约

它使用上节相同的 `P[E,512]`、`gamma[512]`、`beta[512]` 与 LayerNorm 数学式。输入是 C 的**稠密反边打包**。优化发生在 LayerNorm 内部，边梯度的本边/反边合并仍由上一节的准备算子处理。

| 阶段 | 原生 PyTorch、输入 → 输出 | 提交中的实现 |
| --- | --- | --- |
| F | `P,gamma,beta,eps → y[E,512]`，保存 `mean,rstd[E,1]` | C++ 调用原生 `at::native_layer_norm` |
| B1 | `P,gamma,g_y[E,512],mean,rstd → g_P[E,512],g_gamma[512],g_beta[512]`，计算同前。用 `create_graph=True` 连接内层梯度 | 一阶数值调用 `at::native_layer_norm_backward`，C++ autograd 节点显式保留二阶连接 |
| 嵌套 B2 | 给 `u_P[E,512]`，可选 `u_gamma,u_beta[512]`。对 `⟨g_P,u_P⟩+⟨g_gamma,u_gamma⟩+⟨g_beta,u_beta⟩` 关于 `P,gamma,g_y` 求梯度，输出依次 `[E,512],[512],[E,512]`。PyTorch 需要逐行中心化、权重乘法、多组沿通道求和和逐元素修正 | 父提交已用扩展融合部分二阶表达式。新 CUDA C++ 把逐行归约也并入，主路径仅收到 `u_P`，并保留最后沿边行归约 `b_gamma`。有仿射方向或不符合布局时走回退 |
| B2 的直接一阶项 | 给 `g_y^{direct}[E,512]`，仍返回一阶的 `g_P,g_gamma,g_beta` | 对连续 FP32 SM120 且 `256 ≤ E ≤ 65,536` 的合格边表，CUDA C++ 专门生成 `g_gamma,g_beta`，`g_P` 继续用原生 ATen |

原生嵌套 B2 多次遍历大矩阵。新版逐行融合相对此前 C LayerNorm 扩展的四次回放 **0.819–0.897 → 0.285–0.307 ms/次（约 2.9×）**，R8 八卡主/留出窗 **909.58 → 899.93、930.19 → 910.69 ms/step**。外层仿射的两份真实张量 **0.140 → 0.046、0.132 → 0.038 ms（约 3.0–3.5×）**，只计仿射输出。R95 换机换序主/留出窗 **796.04 → 795.61、802.02 → 798.92 ms/step**。 [父提交已有扩展的入口](../other-optimization/reverse_norm_exact.py#L25) · [当前 C++ 计算](../other-optimization/kernel-sources/reverse_norm_exact.cpp#L137) · [逐行融合对照](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L101) · [外层仿射对照](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L365)

## C G 层几何重注入拼接 `geometry-cat`

每个后续块进入几何融合前，输入 `initial[E,256]` 是最初的边嵌入，`messages[E,256]` 是上个块传出的消息边特征。边行对应同一原编号。拼接输出 `G[E,512]`，列 0–255 是初始边特征，列 256–511 是消息边特征，供下游原生 Linear（512→256）、SiLU 和 Linear（256→256）使用。

| 阶段 | 原始 PyTorch | 提交中的实现 |
| --- | --- | --- |
| F | `torch.cat((initial,messages),dim=-1)`。 | Python `autograd.Function` 调同一个原生 `torch.cat`。 |
| B1 | 输入 `U[E,512]`，原生 cat 的反传以两次 narrow 得到 `dInitial,dMessages[E,256]`。 | `U.split((256,256),dim=-1)` 一次建两条视图，保留列分区和 stride。 |
| B2 | 输入 `V_initial,V_messages[E,256]`，分开的 slice 转置将两个方向分别填进 `[E,512]` 再相加，得到 `dU[E,512]`。 | 单个 split 的原生反传把两路一次拼回 `dU[E,512]`，减少零填充及梯度累加。 |

真实布局 `E=23,526 / 21,962`、两个梯度上下文各一组，裸拼接 B2 **0.163–0.181 → 0.044–0.046 ms（约 3.7–4.0×）**，F 和 B1 略慢，接完整 G 子图的 B2 **1.081–1.171 → 0.961–1.051 ms**。C R13 与 FFN 门控汇合一起启用，主窗 **823.02 → 806.43 ms/step**，留出窗 **861.59 → 835.16 ms/step**（**1.021× / 1.032×**），两项整步贡献没有独立分解。 [提交源码](../model-overlay/orb_models/forcefield/kernels/geometry_cat_adjoint/ops.py#L6) · [CUDA 回放](../../../../fieldsense-balance-20261202/other-optimization/captures/geometry-cat-adjoint-cuda-vm16-gpu2-r9.json) · [R13 联合配对](../../../../fieldsense-balance-20261202/other-optimization/captures/c-kernel-r13-gate-accum-geometry-cat/comparison.json)

## C 的 SiLU 与 RMSNorm

### R / G 的 SiLU 一阶和二阶

输入和输出均为 `[E,D]`。行是有向边，`D=512` 时是 R 的第一层 Linear 输出，`D=256` 时是 G 的第一层 Linear 输出。两边的第二层 Linear 都产生 `[E,256]`。C 对连续严格 FP32、有可微上游的有效布局启用 Triton。 [R/G 模块定义](../../20261124/source/orb-models/orb_models/forcefield/local_recipe_processor.py#L85) · [安装范围](../model-overlay/orb_models/forcefield/kernels/silu_adjoint/install.py#L33)

| 阶段 | 原生 PyTorch、输入 → 输出 | 提交中的实现 |
| --- | --- | --- |
| F | `x[E,D] → y[E,D]`，`y=F.silu(x)=x*s`，`s=sigmoid(x)` | 前向继续用 PyTorch `F.silu` |
| B1 | `x,g_y[E,D] → g_x[E,D]`，`g_x=g_y*h`，`h=s+x*s*(1-s)` | 记录求力图时用 Triton 一次写出 B1。外层的直接一阶用原生 `aten.silu_backward` |
| 嵌套 B2 | `x,g_y,u_x[E,D] → b_x,b_gy[E,D]`。 `b_x=u_x*g_y*s*(1-s)*(2+x*(1-2*s))`，`b_gy=u_x*h` | Triton 一次读入三个张量并写两个需要的梯度。进一步记录高阶图等情况用 PyTorch |

原生可微导数把 sigmoid、多次乘和加拆成中间张量，大量边使这段受读写和 launch 开销影响。八份 CUDA 回放的 B1、B2 几何平均 **3.10×、4.89×**，前向沿用同一个算子。R9 同机八卡主/留出窗 **899.93 → 866.67、910.69 → 880.44 ms/step**，这是 R、G 一起开时的整步收益。 [逐阶段原始记录](../../../../fieldsense-balance-20261202/other-optimization/captures/silu-adjoint-cuda-r5.jsonl) · [R9 消融](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L119) · [派发与回退](../model-overlay/orb_models/forcefield/kernels/silu_adjoint/ops.py#L37)

### RMSNorm：保留 ATen 前向，融合嵌套二阶和直接项归约

改写 C 的训练态 `nn.RMSNorm`。输入 `x` 的实际形状为节点 FFN `[N,1024])、边 FFN `[E,256])，或 S/D 桶 `[B,W,256]`。权重 `w[D]` 每通道一项，`eps` 是标量。沿末维归一化，输出和上游与 `x` 同形。把前导维压平时记为 `[R,D]`，其中 `R=N,E,` 或 `B×W`。定义 `r=rsqrt(mean_D(x*x)+eps)[R,1]`、`a=g_y*w` 和 `q=sum_D(x*a)[R,1]`。 [原生导数参考](../model-overlay/orb_models/forcefield/kernels/rms_norm/native.py#L7) · [安装边界](../model-overlay/orb_models/forcefield/kernels/integration.py#L241)

| 阶段 | 原生 PyTorch、输入 → 输出 | 提交中的实现 |
| --- | --- | --- |
| F | `x,w,eps → y=x*r*w`，保存每行一个逆 RMS | 调用 PyTorch `aten._fused_rms_norm`，保存同样统计量 |
| B1 | `x,w,g_y,r → g_x[R,D],g_w[D]`，`g_x=r*a-(x*r³/D)*q`、`g_w=sum_R(g_y*x*r)` | 合格路径用 `aten._fused_rms_norm_backward`，Python 自定义 autograd 显式注册 B2。对通道 256、至少 8,000 行的张量，按当前内层 autograd 任务判断是否实际需要 `g_w`，只求力和应力时跳过该归约 |
| 嵌套 B2 | `x,w,g_y,(u_x[R,D],u_w[D]) → (b_x[R,D],b_w[D],b_gy[R,D])`。定义 `s=(u_x*g_x).sum()+(u_w*g_w).sum()`，原生对 `x,w,g_y` 求导，忽略缺省方向，且保留 `r=r(x)` 的导数 | Triton 以行内归约合并导数链，融合了 `q,r` 的 VJP。输入与上游方向直接写出，按需产生逐行权重贡献并用 PyTorch 沿行求和。合格的二维 1024、三维 256 使用一行一 warp |
| B2 的直接一阶项 | 给 `g_y^{direct}`，计算同一阶 | 对通道 256、6,000–65,536 行的合格布局，ATen 继续求 `g_x`。CUDA C++ 单独按列归约直接项 `g_w`，每线程布局适配小行数并保持约定的归约次序 |

瓶颈有两处。B1 如果物化最终不会用到的 `g_w`，要按行再读两张大表。B2 对同样大小的输入做多次逐行归约和逐元素乘加。相对 PyTorch 的早期真实张量回放，基础嵌套 B2 **3.65×**，F+B1+B2 合计 **1.97×**。后来单测可微融合 B1 为 **2.08×**。大张量裁掉 `g_w` 后，典型 B1 **0.14–0.15 → 0.03–0.08 ms/次**，两次八卡主窗 **805.39 → 801.23** 和 **815.20 → 812.26 ms/step**。外层 columns 归约在 4 个宽 256 的真实回放省 **24–86 μs/次**，比较的是直接输入梯度和仿射梯度一起计算。R42/R45 主窗 **803.71 → 796.71** 和 **804.74 → 800.33 ms/step**。 [基础 RMSNorm 两轮回放](../../../../fieldsense-balance-20261202/docs/kernel-optimization.md#L47) · [裁剪与外层归约数据](../../../../fieldsense-balance-20261202/docs/kernel-optimization-40.md#L183) · [RMSNorm 守卫与反传路径](../model-overlay/orb_models/forcefield/kernels/rms_norm_op.py#L65) · [Triton 二阶](../model-overlay/orb_models/forcefield/kernels/rms_norm/triton_impl.py#L9) · [CUDA 仿射归约](../model-overlay/orb_models/forcefield/kernels/rms_norm_columns/columns.cu)

## 八卡整步收益与分母

下表使用 OMat24-1M 的 CUPTI 历史记录，取 optimizer step 26–45 的算术均值，包含所有慢步。两阶段使用相应的 T16/T17 有序样本工作负载。基线取对应的早期 CUPTI 采集，算子版取后续最终入选轮次。总加速比是历史同口径均值之比。单项归因以上文同轮成对控制为准。

| 阶段 | 算子优化前 | after kernel | 整步时延变化 | 模型 MFU | 算子版峰值 allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| NC · R131 / R146 同配置采集 | 824.22 ms/step | 587.95–589.60 ms/step | 约 **1.40×**，少 **28.5%–28.7%** | 26.08% → **36.46%–36.57%** | 44.03 GiB |
| C · R123 / R132 | 1,080.60 ms/step | 778.89–782.80 ms/step | **1.38×–1.39×**，少 **27.6%–27.9%** | 19.75% → **27.26%–27.39%** | 32.17 GiB |

两次 `--predecessor` 对照的含义不同。NC 只去掉边 FFN 的门控与 bias 联合路径，仍有基础 Triton 门控。C 只去掉稠密 W32 四 warp 路径，仍有此前的紧凑 W32 算子，且两侧均启用相同的 GC 设置。因此把这些单项倍率与早期针对纯 PyTorch 做的倍率相乘，会混用不同输入边界、执行依赖和对照。MFU 使用固定的模型逻辑 FLOP 除以八卡严格 FP32 峰值和墙钟。 [基线原始记录](../evidence/baseline-results.json) · [最终配置和留出窗](kernel-selection.md) · [配对证据索引](../evidence/kernel-selection.json)

上述为历史固定样本短跑的性能数据。后续全量 OMat24 复跑是独立实验。历史会话提到的 NC **36.83%**、C **28.43%** 来自带额外候选的试验组合，最终提交的默认配置以表中各轮为准。原始归档给出了局部张量回放和八卡消融的不同测量边界，局部数据只适用于列出的形状和守卫。 [原会话：131M规模-模型加速 (3)](codex://threads/01a2373b-bc63-7613-b86c-61517d6955c5?hostId=remote-ssh-codex-managed%3Aee9a7131-30d8-4730-bc3e-cacb6a1fdf22) · [全量复跑入口](../full-omat24/README.md)
