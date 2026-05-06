# RNA–蛋白质复合物结构预测：领域难点与技术栈迁移说明

> 文档角色：项目技术负责人说明文档  
> 目标读者：具备机器学习、深度学习、Python/PyTorch 工程基础的算法团队成员  
> 当前项目定位：基于 Protenix/AlphaFold3 类 baseline 的 RNA–蛋白质复合物结构预测竞赛优化  
> 核心目的：帮助团队理解该任务相较于常规 ML/DL 项目的本质难点，并给出面向现有技术栈的迁移路径

---

## 0. 执行摘要

RNA–蛋白质复合物结构预测不是一个普通的监督学习任务。它的目标不是预测一个类别、一个连续值，或者一条时间序列曲线，而是预测一个生物大分子复合体在三维空间中的原子坐标，并且这些坐标需要同时满足：

1. **几何正确性**：键长、键角、手性、空间排斥、链连接关系不能明显错误；
2. **生物物理合理性**：RNA 与蛋白质之间的界面相互作用需要合理；
3. **全局构象正确性**：多个链之间的相对位置、方向、接触界面要接近真实结构；
4. **评价指标对齐**：提交结果并不只看局部坐标误差，还会关注整体折叠、界面、链间关系和结构相似性；
5. **工程可复现性**：推理输出通常包含多个 seed、多个 sample、多种 confidence 指标，最终提交文件需要严格符合格式。

因此，这类竞赛的可行优化路径通常不是一上来重训大模型，而是先围绕 baseline 做稳定的工程增强：

```text
跑通 baseline
  → 理解输入/输出格式
  → 分析 confidence/ranking 指标
  → 多 sample / 多 seed 选择
  → 提交文件自动化
  → 后处理与质量检查
  → 再考虑 scorer、ensemble、约束、模板、微调
```

对于当前团队而言，第一阶段最优策略是：

- **不改模型主体**；
- **优先改推理结果选择逻辑**；
- **用 ranking_score、confidence、结构质量检查做候选结构筛选**；
- **保持提交格式与 baseline 完全一致**；
- **把项目沉淀为 AI4S 推理 pipeline 优化项目**。

---

## 1. 生物学最小背景：团队成员需要先理解什么

本节不追求完整生物学训练，而是给算法开发者提供足够的任务语义，使后续算法设计不至于脱离领域约束。

---

### 1.1 RNA 是什么

RNA，全称 ribonucleic acid，即核糖核酸。对当前任务来说，可以先把 RNA 理解为由核苷酸组成的链状分子。常见碱基包括：

| 缩写 | 名称 | 说明 |
|---|---|---|
| A | Adenine，腺嘌呤 | RNA 四种常见碱基之一 |
| U | Uracil，尿嘧啶 | RNA 中替代 DNA 里的 T |
| G | Guanine，鸟嘌呤 | RNA 四种常见碱基之一 |
| C | Cytosine，胞嘧啶 | RNA 四种常见碱基之一 |

RNA 不是简单的一维字符串。它会发生碱基配对、局部折叠和全局三维折叠。很多 RNA 的功能依赖它的三维构象，而不是单纯依赖序列本身。

在机器学习视角下：

```text
RNA 序列 ≠ 普通文本序列
RNA 序列 → 局部二级结构 → 三维空间构象 → 功能/相互作用
```

---

### 1.2 蛋白质是什么

蛋白质由氨基酸残基组成。常见蛋白质序列用 20 种标准氨基酸的一字母代码表示，例如：

```text
MKTFFVLLL...
```

蛋白质也不是普通序列分类问题中的字符串。蛋白质的功能通常由三维结构决定。结构层次可以粗略分为：

| 层次 | 含义 | 算法建模含义 |
|---|---|---|
| 一级结构 | 氨基酸序列 | 输入序列 |
| 二级结构 | α-helix、β-sheet 等局部结构 | 局部模式与几何约束 |
| 三级结构 | 单条链的整体三维折叠 | 全局空间预测 |
| 四级结构 | 多条链或多分子复合体 | 链间界面与相互作用预测 |

---

### 1.3 RNA–蛋白质复合物是什么

RNA–蛋白质复合物指 RNA 分子与蛋白质分子结合形成的复合结构。RNA 与蛋白质之间的相互作用参与很多关键生物过程，例如：

- 翻译；
- RNA 剪接；
- 基因表达调控；
- RNA 稳定性调控；
- 一些疾病相关机制。

从算法角度看，RNA–蛋白质复合物预测不只是“预测 RNA 结构”或“预测蛋白结构”，而是预测：

```text
RNA 自身构象
+ 蛋白质自身构象
+ RNA 与蛋白质之间的相对位姿
+ RNA–protein interface 的原子级相互作用
```

这也是该任务比普通蛋白单链预测更困难的核心原因。

---

### 1.4 什么是 residue、chain、atom、interface

在结构预测结果中，常见对象层级如下：

```text
Complex
 ├── Chain A: protein chain
 │    ├── residue 1
 │    │    ├── atom N
 │    │    ├── atom CA
 │    │    ├── atom C
 │    │    └── ...
 │    └── residue 2
 └── Chain B: RNA chain
      ├── nucleotide 1
      │    ├── atom P
      │    ├── atom O5'
      │    ├── atom C1'
      │    └── ...
      └── nucleotide 2
```

其中：

- **chain**：一条分子链，例如一条蛋白链或一条 RNA 链；
- **residue**：蛋白质中的氨基酸残基，或者 RNA 中的核苷酸残基；
- **atom**：结构预测最终需要输出的原子坐标；
- **interface**：RNA 与蛋白质相互接触的区域，是复合物预测中最关键的区域之一。

对于竞赛而言，模型输出的 `.cif` 文件本质上就是这些原子的三维坐标和结构元数据。

---

### 1.5 什么是 mmCIF / CIF 文件

`.cif` 或 mmCIF 是生物大分子结构中常用的结构文件格式。它保存的信息通常包括：

- 原子名称；
- 所属链；
- 所属残基；
- 残基编号；
- 三维坐标 `x, y, z`；
- 元素类型；
- 可能还包含置信度或 B-factor 等字段。

对算法工程来说，`.cif` 文件可以先理解为：

```text
结构预测任务的最终提交物 = 原子级三维坐标表 + 生物结构元数据
```

这和常规机器学习项目输出 CSV 预测值完全不同。一个文件名、链编号、残基编号、坐标顺序或格式错误，都可能导致提交失败或评分异常。

---

## 2. 该任务相较于常规 ML/DL 项目的核心难点

---

### 2.1 预测目标不是标量，而是三维几何对象

常规机器学习项目常见目标：

```text
分类：y ∈ {0, 1, ..., K}
回归：y ∈ R
时间序列预测：y ∈ R^T
检测/分割：mask 或 bounding box
```

RNA–蛋白质结构预测的目标是：

```text
给定序列与上下文信息
预测所有相关原子的三维坐标：
X ∈ R^(N_atoms × 3)
```

更麻烦的是，三维坐标存在刚体变换等价性：

```text
同一个结构整体旋转或平移后，本质上仍然是同一个结构
```

因此模型和评价指标不能简单使用普通 MSE。结构预测需要考虑：

- rotation invariance / equivariance；
- translation invariance / equivariance；
- chain permutation；
- residue correspondence；
- local geometry；
- global topology；
- interface correctness。

---

### 2.2 数据量小、数据偏差大、实验结构稀缺

常规图像或文本任务可以有百万级、十亿级样本。结构生物学中的高质量 RNA–蛋白质复合物实验结构远少于通用图像/文本数据。原因包括：

- RNA 分子柔性强，不容易结晶；
- X-ray crystallography、cryo-EM、NMR 等实验方法成本高；
- RNA–protein complex 的实验解析难度高；
- PDB 中已有结构存在物种、家族、研究热点偏差；
- 真实生物环境中可能存在多构象状态，而实验结构只是某个状态的截面。

这会带来典型机器学习问题的放大版：

```text
训练集偏差
+ 标签稀缺
+ 高维输出
+ 评价复杂
= 泛化非常困难
```

---

### 2.3 输入不是单一张量，而是多源生物信息

在常规深度学习中，我们经常处理：

```text
图像张量
文本 token
表格特征
时间序列窗口
```

结构预测 baseline 的输入通常更复杂，可能包括：

- protein sequence；
- RNA sequence；
- MSA，多序列比对；
- RNA MSA；
- template，模板结构；
- chain/entity 信息；
- residue/token 特征；
- pair 特征；
- 约束信息，例如 contact、pocket 或 interface constraints；
- 化学组件信息。

这类输入更接近一个复杂的结构化数据系统，而不是普通 dataset-loader 即可解决的问题。

---

### 2.4 远距离依赖非常强

在序列上相隔很远的两个残基，在三维空间中可能非常接近。结构预测的核心难点之一就是建立：

```text
序列距离远
但空间距离近
```

的关系。

例如：

- 一个 RNA 的远距离碱基配对；
- 一个蛋白质折叠后远端残基形成疏水核心；
- RNA 和蛋白质表面残基形成 binding interface；
- 多条链之间发生特定接触。

这与时间序列模型中的长程依赖类似，但结构预测的长程依赖还受三维几何和物理约束限制。

---

### 2.5 输出必须满足物理和化学约束

模型不能只输出“看起来数值接近”的坐标。结构还必须尽量满足：

- 原子间不能严重 clash；
- 共价键长度合理；
- 键角合理；
- 手性正确；
- backbone 连续；
- RNA sugar-phosphate backbone 合理；
- protein backbone 合理；
- interface 上的接触距离合理；
- 不能出现明显断链、错链、残基编号混乱。

常规 ML 中，一个预测值偏一点通常只是误差变大；结构预测中，一个局部几何错误可能导致整个结构不可用。

---

### 2.6 多个答案可能都合理

很多生物分子不是刚体。尤其 RNA 和 RNA–protein complex 存在明显柔性。真实结构可能有多个构象状态：

```text
open state
closed state
intermediate state
bound state
unbound state
```

这意味着：

- 单一 ground truth 不一定覆盖所有合理构象；
- 模型生成多个 sample 是有意义的；
- 不能只看一个 prediction；
- candidate selection / reranking 是核心优化点；
- confidence 不确定性非常重要。

这和扩散模型、生成模型中的多样本采样思想相通。

---

### 2.7 评价指标复杂，且未必和训练损失完全一致

常规项目中，评价指标通常简单明确：

- accuracy；
- F1；
- ROC-AUC；
- RMSE；
- MAE。

结构预测常见指标可能包括：

| 指标 | 关注点 | 工程含义 |
|---|---|---|
| RMSD | 坐标均方根偏差 | 对整体对齐敏感 |
| lDDT / pLDDT | 局部距离差异 | 衡量局部结构可信度 |
| TM-score / pTM | 整体拓扑相似性 | 长链结构整体质量 |
| PAE | 两个 token/区域相对位置误差 | 判断域间、链间相对位置是否可信 |
| ipTM | interface 或链间相对结构可信度 | 复合物任务尤其重要 |
| DockQ | 复合物 docking/interface 质量 | 关注界面预测 |
| clash / violation | 结构合理性 | 后处理质量控制 |

竞赛实际评分可能选择其中某种或某几种变体。团队需要注意：模型内部 `ranking_score` 是一个 confidence/ranking 代理指标，不一定等价于最终 leaderboard 指标，但通常是 baseline 中最容易利用的选择信号。

---

## 3. 与你现有技术栈的迁移关系

你目前的技术背景包括 Python、PyTorch、深度学习、工业时间序列、信号处理、RAG、FastAPI/Flask、优化算法、多目标优化与工程化项目经验。该竞赛可以从以下方向迁移。

---

### 3.1 从 PyTorch 模型训练迁移到科学模型推理

你已有能力：

- 构建 Dataset/DataLoader；
- 训练 FCNN/深度学习模型；
- 理解 loss、optimizer、validation；
- 处理大规模时间序列；
- 做模型推理和结果导出。

迁移到本项目：

| 既有能力 | 本项目对应能力 |
|---|---|
| PyTorch tensor shape 调试 | 理解 residue/token/atom 特征维度 |
| 模型推理 | 跑通 Protenix baseline |
| validation 指标 | 理解 pLDDT、pTM、ipTM、ranking_score |
| 数据加载 | 理解 FASTA/JSON/CIF 输入输出 |
| 结果保存 | 自动导出 `.cif` 和 `.zip` |
| 多模型实验 | 多 seed / 多 sample / ensemble |

关键转变：

```text
从“训练一个模型”
转向“稳定复现并优化一个复杂科学推理 pipeline”
```

---

### 3.2 从时间序列建模迁移到序列-结构建模

你之前做局部放电和长时间序列时，核心问题是：

```text
局部波形模式
+ 长时间依赖
+ 噪声
+ 异常片段定位
```

RNA/protein 结构预测中的类比是：

```text
局部 residue/nucleotide 模式
+ 长程序列依赖
+ 三维空间约束
+ interface/contact 定位
```

迁移方式：

- 把 residue/nucleotide 看作特殊 token；
- 把序列窗口理解为局部结构上下文；
- 把 attention/contact map 看作长程依赖建模；
- 把 interface prediction 看作高价值区域定位；
- 把 confidence map 看作不确定性估计。

不同点：

- 时间序列主要是 1D；
- 结构预测本质是 3D；
- 时间序列的邻近通常是时间邻近；
- 分子结构的邻近可能来自空间折叠，而不是序列邻近。

---

### 3.3 从 RAG 迁移到 MSA / template / retrieval 思维

你做过 RAG 系统，所以可以这样理解结构预测中的 MSA 和 template：

| RAG 系统 | 结构预测系统 |
|---|---|
| query | target sequence / complex |
| corpus | sequence database / PDB template database |
| retriever | MSA search / template search |
| retrieved chunks | homologous sequences / template structures |
| reranker | template scoring / confidence head |
| generator | structure predictor / diffusion sampler |
| answer citation | confidence metrics / structure evidence |

MSA 本质上是一种从进化数据库中检索同源序列信息的过程。它提供的不是普通文本证据，而是共进化信号。两个位置如果在进化过程中协同变化，往往暗示它们在三维空间中接近或功能相关。

因此，对你而言，可以把 MSA 看作结构预测中的“领域特定检索增强”。

---

### 3.4 从运筹优化迁移到 candidate selection

你熟悉遗传算法、NSGA-II、多目标优化。结构预测竞赛中也存在类似优化思想：

```text
生成多个候选结构
  → 对每个候选结构打分
  → 按目标函数选择
  → 输出最优候选
```

当前 baseline 后处理逻辑就是最小版本的 candidate selection：

```text
读取 summary_confidence_*.json
  → 取 ranking_score 最大的 sample
  → 复制对应 `.cif`
  → 重命名为提交文件
```

可以逐步扩展为：

```text
单指标选择：max ranking_score
多指标选择：ranking_score + pLDDT + ipTM + clash penalty
约束选择：文件完整、链数正确、残基数正确
ensemble 选择：多个 seed 中选 best-of-N
结构聚类：多候选结构聚类后选 cluster medoid
多目标选择：质量、稳定性、运行成本之间做 trade-off
```

这正是你已有优化背景可以发挥作用的地方。

---

### 3.5 从工程平台迁移到云端推理 pipeline

你已有 Flask/FastAPI/PyQt 项目经验，这使你具备项目结构和工程流程意识。迁移到本竞赛时，应关注：

- 输入样本目录规范；
- 输出目录规范；
- 日志保存；
- 异常处理；
- 断点续跑；
- seed 管理；
- sample 管理；
- submit 文件夹生成；
- zip 结构检查；
- 云电脑长任务运行；
- 本地和远程文件传输。

在竞赛第一阶段，工程稳定性往往比复杂模型创新更重要。

---

## 4. 团队阶段性技术路线建议

---

### 4.1 第一阶段：baseline 复现与提交格式稳定

目标：

- 能稳定跑通官方 baseline；
- 能生成合法提交 zip；
- 能解释每个输出文件来自哪里；
- 能自动检查 submit 格式。

优先事项：

1. 固定目录结构；
2. 保存完整日志；
3. 明确每个样本输出路径；
4. 自动复制/重命名 `.cif`；
5. zip 内部结构与 baseline 一致；
6. 对缺失文件、空文件、JSON 解析失败做异常处理。

---

### 4.2 第二阶段：ranking_score 后处理

目标：

- 从每个样本的多个 sample 中选择 `ranking_score` 最大的结构；
- 保持提交文件名与 baseline 一致；
- 避免人工挑选；
- 确保可复现。

核心逻辑：

```python
for each target:
    read all summary_confidence_*.json
    parse ranking_score
    find best sample_id
    copy target_sample_{sample_id}.cif to submit/{target_id}_pred.cif
```

技术价值：

- 这是 inference-time selection；
- 不改模型，风险低；
- 直接利用 baseline 已经输出的 confidence；
- 对竞赛早期提分最稳健。

---

### 4.3 第三阶段：多 seed 与 best-of-N

如果资源允许，可以增加 sampling budget：

```text
seed_1: sample_0 ... sample_4
seed_2: sample_0 ... sample_4
seed_3: sample_0 ... sample_4
```

然后从所有候选中选择最高分结构：

```text
best = argmax(ranking_score over all seeds and samples)
```

这就是结构预测中的 inference-time scaling。它通常比微调模型更容易落地。

---

### 4.4 第四阶段：结构质量检查

在 ranking_score 之外，增加硬性检查：

- `.cif` 是否存在；
- 文件大小是否正常；
- 是否包含所有 chain；
- residue 数量是否与输入一致；
- atom 数量是否异常；
- 是否存在 NaN 坐标；
- 是否存在明显重复文件；
- 多个 prediction 是否实际不同；
- zip 结构是否正确。

这类检查不一定提高理论性能，但可以显著降低提交失败风险。

---

### 4.5 第五阶段：scorer / reranker

当 baseline 后处理已经稳定后，可以考虑训练或接入轻量 scorer：

输入：

- candidate `.cif`；
- confidence JSON；
- chain 信息；
- interface 特征；
- contact 特征；
- clash/geometry 特征。

输出：

- 预测该候选结构接近 native 的概率或质量分数。

这类方法类似普通机器学习中的 stacking/reranking，但训练数据和标签获取会成为主要瓶颈。

---

## 5. 与常规项目相比，我们应该避免的误区

---

### 5.1 误区一：把结构预测当成普通回归

不能简单认为：

```text
输入序列 → 输出坐标 → MSE 优化
```

因为坐标存在刚体等价性，结构合理性还受几何和物理约束影响。

---

### 5.2 误区二：只看单个 sample

扩散式结构预测模型具有采样性质。单次输出可能不是最优。多 sample / 多 seed 的选择经常比修改模型本身更现实。

---

### 5.3 误区三：盲目微调大模型

在没有足够数据、算力和领域评价能力之前，不建议一开始微调 Protenix/AlphaFold3 类模型。原因：

- 数据准备复杂；
- 显存和时间成本高；
- 评估指标复杂；
- 可能过拟合；
- 复现成本高；
- 竞赛周期内收益不确定。

---

### 5.4 误区四：忽视提交格式

结构预测竞赛的提交格式非常严格。即使模型预测很好，只要：

- 文件名错；
- zip 层级错；
- `.cif` 缺失；
- 样本顺序错；
- chain 编号错；
- 文件为空；

都可能导致得分异常或直接失败。

---

## 6. 对当前成员的学习路线建议

面向具备 Python/PyTorch/工程背景的成员，建议按以下顺序学习：

```text
第 1 层：生物结构文件与基础术语
  - RNA、protein、chain、residue、atom、interface、CIF/mmCIF

第 2 层：结构预测 pipeline
  - input JSON/FASTA
  - MSA/template
  - inference
  - confidence JSON
  - output CIF
  - submit zip

第 3 层：confidence 与评价
  - ranking_score
  - pLDDT
  - PAE
  - pTM
  - ipTM
  - DockQ / RMSD / lDDT 的基本含义

第 4 层：后处理优化
  - best sample selection
  - best seed selection
  - file validation
  - candidate filtering

第 5 层：算法扩展
  - geometric deep learning
  - diffusion model
  - interface scorer
  - ensemble
  - constraint-guided prediction
```

---

## 7. 当前项目的技术定位

建议将本项目在团队内部定位为：

> 基于 Protenix/AlphaFold3 类结构预测 baseline 的 RNA–蛋白质复合物推理 pipeline 优化项目。

不是：

> 从零实现 RNA–蛋白质复合物结构预测模型。

第一种定位合理、可落地、能稳定产出；第二种定位成本过高，不适合作为竞赛早期目标。

---

## 8. 团队决策建议

| 决策项 | 建议 | 理由 |
|---|---|---|
| 是否重训模型 | 暂不建议 | 数据、算力、复现成本高 |
| 是否修改 baseline 主体 | 谨慎 | 容易破坏复杂 pipeline |
| 是否做 ranking_score 选择 | 强烈建议 | 低风险、高确定性 |
| 是否做多 seed | 资源允许则建议 | inference-time scaling 思路直接 |
| 是否做结构检查 | 强烈建议 | 降低提交失败风险 |
| 是否做自定义 scorer | 第二阶段考虑 | 需要标签和验证集 |
| 是否做可视化 | 建议轻量做 | 帮助 debug 和解释 |
| 是否沉淀为简历项目 | 建议 | AI4S + 工程化推理有区分度 |

---

## 9. 参考资料

- Protenix GitHub Repository: https://github.com/bytedance/Protenix
- Protenix-v1 Technical Report: https://www.biorxiv.org/content/10.64898/2026.02.05.703733v3
- AlphaFold 3, Nature 2024: https://www.nature.com/articles/s41586-024-07487-w
- EMBL-EBI AlphaFold 3 tutorial: https://www.ebi.ac.uk/training/online/courses/alphafold/alphafold-3-and-alphafold-server/introducing-alphafold-3/how-does-alphafold-3-work/
- DRPScore, Nature Communications 2023: https://www.nature.com/articles/s41467-023-36720-9
