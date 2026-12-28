# e113 模型架构：PET 算子与交替双侧局域 attention

> **一句话：e113 使用 ORB 建图、PET 风格输入与局域算子，按 AllScAIP 的思路交替组织 source / destination attention，并保留 PET 的反向边融合。**
>
> 用途：架构说明与同事交流。范围：`e0113-s42-r01 / orb-a49`；对照本项目 metatrain PET local、原生 AllScAIP local，不含 global 变体。有效性：已按冻结配置、实际运行记录和源码核对；不据架构推断性能优劣。版本：训练提交 `4c0f21fb2f4aed940721257c95293e0e7ba65691`；[核对证据](<archive>/LAM_understanding/research/experiments/operations/p0127/e113-architecture-20261126/evidence.json)。

## 1. 整体结构

```text
元素种类、原子坐标、周期晶胞
          │
          ▼
ORB 周期邻居图：半径 6 Å，每原子最多 120 个邻居
          │
          ▼
PET 风格初始编码
  node：中心元素 embedding                       → 184 维
  edge：[相对向量 x,y,z + 距离 r] 与邻居元素融合  → 184 维
          │
          ▼
线性适配：node 184→384；edge 184→96
          │
          ▼
 S–F–R → G₂ → D–F–R → G₃ → S–F–R → G₄ → D–F
 └第1层┘      └第2层┘      └第3层┘      └第4层┘
          │
          ▼
node 384→184 → 节点能量 MLP → 汇聚、恢复 scale/reference → 总能量
          ├─ NC：另用直接力、直接应力头
          └─ C ：由总能量求导得到力与应力
```

**这是 4 个小 block、4 次局域 attention（S/D 各两次），不是 4 个完整的双向 AllScAIP block。** 每次 attention 使用独立参数；没有 global attention。

| 关键配置 | e113 的实际值 |
| --- | --- |
| 常驻 node / edge 特征宽度 | **384 / 96**；184 是输入、输出适配维度 |
| 局域 attention | 96 维，8 heads，每 head 12 维；中心 node 临时投影到 96 维，更新再投回 384 维 |
| FFN 隐层 | node 768、edge 192；门控投影同时生成 value 和 gate |
| 归一化与残差 | attention / FFN 使用 Pre-RMSNorm；保留宽 node 残差；残差系数固定为 1 |
| 参数量 | 总参数 **5,254,909**；可训练参数 **4,822,156**，NC/C 相同 |
| 关闭的组件 | global、ZBL、独立逐层重编码、node+edge 并行读出 |

注意：配置中虽保留 `pet_num_neighbors_adaptive=24`，**e113 没有启用 PET adaptive 图**；实际使用 ORB 的 6 Å／cap120 图和距离平滑权重。120 是邻居上限，不是每个原子恰好有 120 条边。

## 2. S、D、F、R、G 分别做什么

| 符号 | 操作 | 直观含义 |
| --- | --- | --- |
| **S：Source attention（源端注意力）** | 按源节点分组（代码中的 `senders`），对中心 node token 和同源 edge tokens 做局域自注意力 | 同一个原子发出的边相互交流 |
| **D：Destination attention（终点注意力）** | 按终点节点分组（代码中的 `receivers`），对中心 node token 和同终点 edge tokens 做局域自注意力 | 指向同一个原子的边相互交流 |
| **F** | node、edge 分别经过自己的 norm、FFN 和残差更新 | 在每次 S 或 D 后加工特征 |
| **R** | 按完整周期边身份找到反向边，拼接后经 LayerNorm、MLP 与残差融合 | 显式交换 `i→j` 与 `j→i` 的边消息 |
| **G₂–G₄** | 当前 edge message 与共享的初始 edge 编码拼接，经各层自己的 MLP 融合 | 在第 2、3、4 层开始前重新提供几何与邻居元素信息 |

**D 与 R 是两种操作。** D 只改变同一批有向边的分组方式，不翻转边向量，也不重新裁剪 incoming degree；R 才显式读取反向边。周期边的配对包含晶胞平移，例如 `(i,j,s)` 配 `(j,i,−s)`；缺少反向边时对应输入置零。

**几何回注共三次，最后一层结束后不再注入。** 初始编码只计算一次，后续三层复用它；这不同于每层独立重新编码坐标和元素。

**末端 R 被省略。** e113 的输出头只读取 node，最后一个 R 只会改变 edge，无法影响输出；最后一层 Edge FFN 和 edge 输出适配也没有监督路径，原实现将其冻结。内部 R 会通过后续 attention 影响 node，仍然保留。

实现细节：这里沿用的 PET `SwiGLU` 名称实际计算 **value × sigmoid(gate)**，不是标准的 value × SiLU(gate)；复现时需要保留此差别。

## 3. 与 PET、AllScAIP 的区别

下表比较项目实际使用的 local 路径；半径、宽度等是对应实验配置，不是整个模型家族的固定常数。

| 比较项 | PET：metatrain local | **e113** | AllScAIP：原生 local |
| --- | --- | --- | --- |
| 建图 | 候选半径图＋自适应截断；本项目常用目标 k=24 | **ORB 6 Å／最多120邻居**，无自适应求解器 | 本项目使用 R8／k24 soft graph |
| 初始编码 | Cartesian 向量、距离、元素 embedding | **PET 风格 Cartesian＋邻居元素**；保留 D184 适配 | 元素、节点方向描述（BOO）、距离／方向展开等专用输入 |
| 局域 attention 组织 | 每层围绕中心原子做一侧局域 attention，层间通过反向边交换消息 | **S→D→S→D 交替**；每次之后都有 F | 每个 block 连续做 **S→D**，再做 node/edge FFN |
| node / edge 宽度 | 可不同，本项目常用 384／96 | **384／96** | 原生方案使用同一 hidden width |
| 层间反向边融合 R | 有 | **有；前三层保留** | 不依赖 PET 这套 R 模块，靠 S/D 重分组传播 |
| 几何注入 | 每个 GNN 层进入 attention 前独立编码几何，并融合消息 | **共享初始编码，在第2–4层前融合消息** | 原方案只在输入环节编码，不逐 block 回注 |
| FFN / 残差配方 | PET 的 norm、门控 FFN 和残差 | **沿用 PET 配方**，每次单侧 attention 后独立 F | 本项目原生 GELU FFN、可学习残差缩放 |
| 能量读出 | node＋edge 两路贡献；末端 edge 有输出路径 | **仅 node：先 MLP 再汇聚**；末端 edge 无输出路径 | 原子 node 经能量 FFN 后汇聚 |

最重要的三点：

1. **相对 PET，e113 改了图、S/D 的组织方式和读出路径。** 它也将逐层独立几何编码改为共享初始编码回注，因此不能把全部差异归因于 D attention。
2. **相对 AllScAIP，e113 借用了双侧分组思路，保留了 PET 算子。** 它仍有 PET 的 R、宽 node／窄 edge、逐层回注和门控 FFN；没有复制原生 AllScAIP 的整套 block。
3. **4 次 attention 不等于精确相同的感受野。** R 的插入位置和图本身也影响信息传播，不能只按“4层”判断与另一模型等价。

## 4. 输出与 NC→C：骨干相同，力的定义不同

- **能量**：逐 node 预测，再汇聚并恢复固定 scale 和元素 reference。代码中先得到平均归一化原子能，恢复总能时乘原子数；等价于逐原子能量相加。
- **NC**：直接力由 node MLP 输出；直接应力保留 ORB 头的“先聚合 node、再 MLP”路径。不能把直接应力头也理解为逐节点预测后求和。
- **C**：从自身 NC 最佳 EMA 迁移骨干、能量头和保留的直接头，**能量头不重置**。主力为 `F=−∂E/∂r`，主应力由能量对形变求导；直接 F/S 头作为训练辅助项保留。

训练使用项目选定的 PET EFS 配方与固定训练集统计，不采用 ORB 在线更新归一化。优化器、loss 与 scale 属于训练配方，不能与上述架构差异混为一项消融。

## 5. 对应代码与复现入口

**实际冻结源码根目录**（下表 `$SOURCE`）：

```text
<shared-archive>/runs/e0113-s42-r01/preparations/a01/e0113-s42-r01/source
```

| 要查看的内容 | 相对于 `$SOURCE` 的文件／函数 |
| --- | --- |
| 实际 S/D/F/R 次序、回注与末端冻结 | `orb-models/orb_models/forcefield/local_recipe_processor.py`：`LocalRecipeProcessor` |
| 初始 Cartesian／元素编码、建图消融开关 | `src/orbv3_repro/foundation.py`：`PETInputEncoder`、`install_foundation_ablation` |
| attention 与门控 FFN 数学实现 | `orb-models/orb_models/forcefield/_pet_transformer.py`：`AttentionBlock`、`FeedForward` |
| 反向周期边配对 | `orb-models/orb_models/forcefield/pet_processor.py`：`reverse_edges` |
| 原生输出头及逐节点能量开关 | `orb-models/orb_models/forcefield/forcefield_heads.py`：`EnergyHead`、`ForceHead`、`StressHead` |
| NC→C 权重迁移 | `src/orbv3_repro/models.py`：`_load_direct_checkpoint_conservative_warmstart` |

配置见[冻结 NC TOML](<archive>/LAM_understanding/research/experiments/e0113/runs/e0113-s42-r01/configs-a01/nc.toml)。完整训练、数据、loss/scale 和评测流程见[可转发的复现说明](<archive>/LAM_understanding/research/experiments/operations/p0127/e113-reproduction-20261124/prompt.md)；本文只解释架构，不替代冻结配置。
