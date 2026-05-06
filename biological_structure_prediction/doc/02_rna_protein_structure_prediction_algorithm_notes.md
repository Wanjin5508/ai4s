# RNA–蛋白质复合物结构预测算法说明：从 Protenix Baseline 到可扩展算法路线

> 文档角色：项目技术负责人算法决策文档  
> 目标读者：具备机器学习、深度学习、PyTorch、算法工程基础的团队成员  
> 当前项目定位：以 Protenix/AlphaFold3 类 baseline 为基础的竞赛优化  
> 核心目的：解释 baseline 背后的算法机制，并给出可逐步扩展的算法路线图

---

## 0. 执行摘要

当前竞赛最现实的技术路线不是从零训练 RNA–蛋白质复合物结构预测模型，而是围绕 Protenix baseline 做推理 pipeline 优化。Protenix 属于 AlphaFold3 类 all-atom biomolecular structure prediction 模型，其核心范式可以概括为：

```text
输入生物分子序列与辅助信息
  → 特征构建：sequence / MSA / template / pair features
  → 表征学习：token representation + pair representation
  → Pairformer：建模 token-token 关系
  → Diffusion module：从噪声坐标生成 all-atom structure
  → Confidence head：输出 pLDDT / pTM / ipTM / ranking_score 等置信度
  → 多 sample / 多 seed 推理
  → 根据 ranking_score 或自定义策略选择最终 CIF
```

对当前团队而言，算法策略应分为三层：

1. **低风险必做层**：基于 `ranking_score` 的候选结构选择；
2. **中风险增强层**：多 seed、多 sample、confidence 多指标融合、结构合法性检查；
3. **高成本探索层**：自定义 scorer、interface reranker、约束引导、轻量模型微调或蒸馏。

本项目第一阶段建议采用：

```text
Protenix baseline + best-of-N candidate selection + strict submission validation
```

这条路线投入小、风险低、收益确定，适合竞赛早期快速建立有效版本。

---

## 1. Baseline 算法定位：Protenix 属于什么类型的模型

Protenix 是面向 biomolecular structure prediction 的开放模型和工具链。它的目标不是只预测蛋白质单链，而是面向更一般的生物分子体系，包括：

- protein；
- RNA；
- DNA；
- ligand；
- ion；
- 多链复合物；
- 经过修饰的残基或核苷酸。

在本竞赛中，我们关注的是 RNA–protein complex，因此可以把 baseline 看作：

```text
一个多分子、多链、all-atom 结构预测模型
```

其任务形式是：

```text
Input:
    RNA sequence
    Protein sequence
    Chain/entity configuration
    Optional MSA/template/constraints

Output:
    Candidate structures in CIF format
    Confidence summaries in JSON format
```

当前你正在做的优化是：

```text
读取每个样本下多个 summary_confidence_*.json
选择 ranking_score 最大的 candidate
复制对应 sample_x.cif 到 submit/
保持 baseline 提交格式一致
```

这属于标准的 **inference-time candidate selection**。

---

## 2. AlphaFold3 / Protenix 类模型的核心思想

---

### 2.1 从 residue-level 到 all-atom prediction

早期蛋白结构预测模型通常重点预测氨基酸残基或 backbone 结构。AlphaFold3/Protenix 类模型进一步面向更一般的 all-atom 预测。

这意味着模型不是只输出：

```text
每个氨基酸一个 Cα 坐标
```

而是尽量输出：

```text
复合物中所有相关原子的三维坐标
```

对 RNA–protein complex 来说，这非常重要，因为 RNA 与蛋白质的相互作用往往发生在原子级界面上，例如：

- 碱基与氨基酸侧链的接触；
- 磷酸骨架与带正电残基的相互作用；
- 氢键；
- π-π stacking；
- electrostatic interaction；
- shape complementarity。

只预测粗粒度结构不足以精确判断界面质量。

---

### 2.2 Tokenization：把不同分子统一成 token

普通 NLP 中 token 是词或子词。结构预测中 token 可以对应：

- 一个标准氨基酸残基；
- 一个标准核苷酸；
- 一个 ligand atom；
- 一个 ion；
- 一个 modified residue 中的 atom-level token。

对 RNA–protein complex，可先简化理解为：

```text
protein residue token + RNA nucleotide token
```

模型需要学习 token 之间的关系：

```text
token_i 和 token_j 是否接触？
距离大概是多少？
相对方向是什么？
是否属于同一条链？
是否位于 interface？
是否有进化共变信号？
```

这正是 Pairformer / pair representation 要建模的内容。

---

### 2.3 Single representation 与 pair representation

结构预测模型通常维护两类核心表征：

#### 2.3.1 Single representation

表示单个 token 的状态：

```text
s_i ∈ R^d
```

它可以编码：

- 该 token 是氨基酸还是核苷酸；
- residue/nucleotide 类型；
- 所属 chain；
- 位置编码；
- MSA/template 聚合信息；
- 局部上下文。

#### 2.3.2 Pair representation

表示两个 token 之间的关系：

```text
z_ij ∈ R^d_pair
```

它可以编码：

- 两个 token 的序列距离；
- 是否同链；
- 是否可能接触；
- 相对几何；
- MSA 中的共进化信号；
- template 中的已知距离；
- interface 候选关系。

结构预测的关键不是只建模单个 token，而是建模所有 token-pair 的相互关系。

---

### 2.4 MSA：多序列比对为什么重要

MSA，即 multiple sequence alignment，多序列比对。它通过检索同源序列，让模型看到一个蛋白/RNA 家族在进化过程中哪些位置发生了协同变化。

直观理解：

```text
如果位置 i 和位置 j 在进化过程中经常协同突变，
那么它们可能在三维空间中存在接触或功能耦合。
```

在算法上，MSA 提供了类似“进化统计证据”的外部信息。

对你熟悉的 RAG 类比：

```text
target sequence = query
sequence database = corpus
MSA search = retrieval
homologous sequences = retrieved evidence
structure model = generator
```

MSA 对蛋白质结构预测尤其重要。对 RNA 和复合物任务，RNA MSA 与模板信息也可能显著影响预测质量。但 MSA 的问题是：

- 预处理耗时；
- 对低同源目标效果有限；
- 数据库搜索依赖环境；
- MSA 深度不足时信号弱；
- 复合物链间 MSA 配对更困难。

---

### 2.5 Template：模板信息的作用

Template 指已知结构中与目标序列相似的结构片段或同源结构。

如果存在高质量模板，模型可以从模板中获得强先验：

```text
某些残基/核苷酸之间的距离
局部折叠模式
链的相对位置
可能的 binding interface
```

但模板也有风险：

- 模板错误会误导模型；
- 模板和目标可能构象不同；
- RNA–protein interface 可能不是保守的；
- 竞赛目标可能刻意选择低模板覆盖样本。

工程建议：

```text
模板信息应作为辅助先验，而不是完全依赖。
```

---

## 3. Pairformer：为什么需要 token-pair 建模

---

### 3.1 Pairformer 的角色

Pairformer 可以理解为结构预测中的关系建模核心模块。它接收 single representation 和 pair representation，并反复更新它们，使模型逐渐形成对全局结构的判断。

其目标是让模型学习：

```text
哪些 token 应该接近？
哪些 token 应该远离？
哪些局部几何是合理的？
哪些 chain 之间可能形成 interface？
```

---

### 3.2 为什么不能只用普通 Transformer

普通 Transformer 擅长序列 token 的全局注意力，但结构预测需要显式维护 token-token 几何关系。

如果只使用普通 self-attention：

```text
s_i attends to s_j
```

模型虽然知道 token 之间有关系，但不一定显式表示：

```text
distance(i, j)
orientation(i, j)
contact(i, j)
chain_pair(i, j)
interface(i, j)
```

Pair representation 的意义是将“点”和“点之间的边”同时建模，接近图神经网络中的 node feature + edge feature 思想。

可以类比为：

```text
single representation ≈ node feature
pair representation ≈ edge feature
Pairformer ≈ 用 attention/triangle update 等机制更新完全图
```

---

### 3.3 Triangle update / triangle attention 的直觉

结构中的距离关系不是独立的。三个 token 之间需要满足几何一致性。例如：

```text
如果 A 靠近 B
且 B 靠近 C
那么 A 与 C 的关系也受到约束
```

这就是 triangle reasoning 的直觉基础。它类似于在 token 三元组上做几何一致性传播。

对于结构预测，这比单纯 pairwise contact 更强，因为三维结构需要全局一致。

---

## 4. Diffusion module：为什么结构预测使用扩散模型

---

### 4.1 扩散模型的基本思想

扩散模型的训练过程可以概括为：

```text
真实结构坐标 x_0
  → 加噪得到 x_t
  → 模型学习从 x_t 还原 x_0
```

推理过程则相反：

```text
随机噪声坐标
  → 多步去噪
  → 生成合理结构坐标
```

在 RNA–protein complex 中，模型学习的是：

```text
在给定序列、MSA、template、pair representation 的条件下，
如何从噪声原子坐标生成一个合理的复合物三维结构。
```

因此它属于 conditional generative model。

---

### 4.2 为什么扩散模型适合结构预测

结构预测有一个重要特点：

```text
同一个输入可能对应多个合理构象。
```

传统确定性模型往往输出一个平均结构，但平均结构不一定物理合理。扩散模型可以通过不同随机种子和采样过程生成多个候选：

```text
sample_0
sample_1
sample_2
sample_3
sample_4
```

这使得后处理选择成为核心环节。

---

### 4.3 多 sample 的意义

如果模型一次推理输出 5 个 sample，那么这些 sample 可以理解为模型从条件分布中抽取的 5 个候选结构：

```text
p(structure | sequence, MSA, template)
```

每个候选结构可能在以下方面不同：

- 局部构象；
- 链间相对位姿；
- interface orientation；
- 某些 flexible region 的摆放；
- side chain 或 RNA 局部位置。

因此，不能简单默认 `sample_0` 最好。更合理的做法是读取每个 sample 对应的 confidence summary，并选择 `ranking_score` 最大者。

---

## 5. Confidence head 与 ranking_score

---

### 5.1 Confidence 指标为什么重要

真实竞赛中，我们没有 native structure，因此无法直接计算 RMSD、TM-score 或 DockQ。模型必须给出自评估信号，即 confidence。

常见 confidence 指标包括：

| 指标 | 含义 | 用途 |
|---|---|---|
| pLDDT | 局部原子/残基预测可信度 | 判断局部结构是否可靠 |
| PAE | token 间相对位置误差估计 | 判断域间、链间相对位置 |
| pTM | 整体拓扑质量估计 | 评价整体 fold |
| ipTM | interface 或链间关系质量估计 | 复合物任务关键 |
| ranking_score | baseline 用于排序的综合分数 | 候选结构选择 |

在当前竞赛中，`ranking_score` 的优势是：

- 已由 baseline 输出；
- 不需要额外训练；
- 与模型内部 confidence 设计一致；
- 易于工程实现；
- 可作为第一阶段最稳妥的选择依据。

---

### 5.2 ranking_score 选择的算法形式

当前最简单可靠的后处理算法：

```python
best_score = -inf
best_sample_id = None

for file in summary_confidence_*.json:
    data = json.load(file)
    score = data["ranking_score"]

    if score > best_score:
        best_score = score
        best_sample_id = sample_id_from_filename(file)

copy corresponding target_sample_{best_sample_id}.cif to submit/
```

数学形式：

```text
s* = argmax_s ranking_score(s)
```

其中 `s` 是某个 target 下的候选 sample。

---

### 5.3 ranking_score 的局限性

团队需要明确：`ranking_score` 是代理指标，不一定等于 leaderboard 的真实评分。

潜在问题：

- ranking_score 对某些结构类型可能校准不足；
- high confidence 不一定 high accuracy；
- 某些错误结构可能置信度偏高；
- interface 质量和全局 fold 可能存在 trade-off；
- RNA 部分和 protein 部分的置信度可能不均衡；
- 竞赛评分若更关注 interface，单纯全局 ranking 可能不是最优。

因此，第二阶段可以考虑多指标融合。

---

## 6. 当前推荐的候选选择策略

---

### 6.1 Level 1：单样本目录内选择

适用于 baseline 每个 target 生成固定 5 个 sample 的情况。

```text
target/
 └── seed_1/
      └── predictions/
           ├── summary_confidence_sample_0.json
           ├── summary_confidence_sample_1.json
           ├── summary_confidence_sample_2.json
           ├── summary_confidence_sample_3.json
           ├── summary_confidence_sample_4.json
           ├── target_sample_0.cif
           ├── target_sample_1.cif
           ├── target_sample_2.cif
           ├── target_sample_3.cif
           └── target_sample_4.cif
```

选择：

```text
best_sample = argmax ranking_score(sample_0 ... sample_4)
```

---

### 6.2 Level 2：跨 seed 选择

如果每个 target 跑多个 seed：

```text
target/
 ├── seed_1/
 ├── seed_2/
 └── seed_3/
```

则选择：

```text
best = argmax ranking_score(seed_i, sample_j)
```

这就是 best-of-N。

优点：

- 不改模型；
- 容易并行；
- 理论上增加搜索空间；
- 对扩散模型尤其自然。

缺点：

- 推理成本线性增加；
- 如果 ranking_score 校准不佳，可能选错；
- 需要更严格的路径管理和日志记录。

---

### 6.3 Level 3：多指标融合排序

如果 JSON 中包含多个 confidence 指标，可以设计：

```text
score = w1 * ranking_score
      + w2 * ipTM
      + w3 * pTM
      + w4 * mean_pLDDT
      - w5 * clash_penalty
      - w6 * missing_chain_penalty
```

初始阶段不建议过度复杂。可以先采用规则式：

```text
如果 CIF 缺失或 chain 数异常：丢弃
否则按 ranking_score 排序
如果 ranking_score 接近：优先选 ipTM 更高者
如果 ipTM 也接近：优先选 clash 更少者
```

---

### 6.4 Level 4：结构聚类后选择

如果候选结构数量较多，可以做结构聚类：

```text
生成 N 个候选结构
  → 计算候选之间的结构相似度
  → 聚类
  → 找最大 cluster
  → 选择该 cluster 中 ranking_score 最高或 medoid 结构
```

直觉：

```text
如果多个独立 sample 都落在相似构象，说明该构象更稳定。
```

这类似你在多目标优化中用聚类选择代表性解。

风险：

- 结构相似度计算复杂；
- 需要额外工具；
- 对少量 sample 意义有限；
- 可能错过少数但更准确的构象。

---

## 7. 可扩展算法类型

---

## 7.1 传统物理/统计 scoring function

在深度学习兴起之前，RNA–protein complex prediction 常依赖：

- docking；
- molecular dynamics；
- statistical potential；
- energy function；
- force field；
- sampling + scoring。

其基本范式：

```text
生成大量候选 pose
  → 计算能量或统计势
  → 选择能量最低或评分最高者
```

优点：

- 可解释性强；
- 能体现部分物理约束；
- 不一定需要大规模训练数据。

缺点：

- 搜索空间巨大；
- 能量函数近似；
- 对柔性构象处理困难；
- 计算成本高；
- 对 RNA–protein interface 的复杂相互作用建模有限。

在当前项目中，传统 scoring function 更适合做后处理辅助，而不是替代 Protenix 主模型。

---

## 7.2 Template-based / homology modeling

如果目标结构有同源模板，可以根据模板构建结构。

基本思想：

```text
目标序列与已知结构序列相似
  → 认为三维结构也相似
  → 基于模板对齐构建目标结构
```

优点：

- 有高质量模板时效果好；
- 计算成本低；
- 可解释性较强。

缺点：

- 没有模板时效果差；
- 对 complex interface 泛化有限；
- RNA–protein binding pose 可能不保守；
- 模板偏差可能误导预测。

在当前竞赛中，template 可作为 baseline 的输入增强，但不是独立主线。

---

## 7.3 MSA/co-evolution based deep learning

AlphaFold2 时代的成功很大程度来自 MSA 共进化信号。

核心思想：

```text
如果两个位置在进化中协同变化，
它们可能在结构中相互接触。
```

算法过程：

```text
sequence search
  → MSA construction
  → co-evolution feature extraction
  → attention/triangle reasoning
  → distance/contact/structure prediction
```

优点：

- 对同源序列丰富的 protein 效果强；
- 能发现长程接触；
- 可帮助全局 fold 预测。

缺点：

- 对 orphan sequence 效果下降；
- 对 RNA MSA 和 protein-RNA paired MSA 更复杂；
- MSA 搜索耗时；
- 数据库依赖强。

---

## 7.4 Geometric deep learning

几何深度学习关注模型如何处理三维空间中的对象。关键概念：

- SE(3) invariance；
- SE(3) equivariance；
- graph neural network；
- message passing；
- distance/angle/orientation features；
- equivariant transformer。

对结构预测而言，如果输入整体旋转，输出也应该相应旋转，而不是改变结构本身：

```text
rotate(input geometry) → rotate(output geometry)
```

常见思路：

```text
atoms/residues as nodes
bonds/contacts as edges
message passing updates node/edge features
equivariant layers update coordinates
```

优点：

- 与分子几何天然匹配；
- 适合 refinement、scoring、局部结构优化；
- 能显式建模空间关系。

缺点：

- 实现复杂；
- 大规模 complex 上计算成本高；
- 需要高质量结构数据；
- 从零做主模型成本高。

当前团队可用方式：

```text
不要从零实现 equivariant structure predictor；
可以后续考虑用几何特征训练轻量 scorer。
```

---

## 7.5 Diffusion-based structure generation

这是 AlphaFold3/Protenix 类模型的核心范式之一。

基本形式：

```text
condition = sequence + MSA + template + pair representation
x_T = random noise coordinates
for t = T ... 1:
    x_{t-1} = denoise(x_t, condition)
return x_0
```

优点：

- 能生成多样候选；
- 适合多构象问题；
- 可直接生成 all-atom coordinates；
- 与 best-of-N sampling 天然结合。

缺点：

- 推理成本高；
- sample selection 重要；
- confidence calibration 仍然关键；
- 对复杂 interface 可能仍有失败案例。

当前竞赛中的实用策略：

```text
扩大 sample/seed 数量
  → 用 ranking_score 或自定义 scorer 选择
  → 做提交格式与结构合法性检查
```

---

## 7.6 Protein/RNA language model based methods

另一类路线是使用 protein language model 或 biological sequence model，例如 ESM 类模型，直接从大规模序列数据中学习表示。

基本思想：

```text
大规模序列预训练
  → 学到进化和结构相关隐变量
  → 下游用于结构预测或结构评分
```

优点：

- 可减少 MSA 依赖；
- 对低同源序列可能有帮助；
- 推理流程可能更轻；
- 适合 embedding/scoring。

缺点：

- 对复合物 interface 的建模不一定充分；
- RNA-protein joint representation 更困难；
- 单纯序列模型很难保证 all-atom 几何正确；
- 通常仍需结构模块或几何模块。

当前团队可用方式：

```text
短期不建议替代 Protenix；
中期可考虑用 sequence embedding 辅助 scorer 或 target difficulty estimation。
```

---

## 7.7 Interface-specific scorer / reranker

RNA–protein complex 的评分关键在 interface。即使单链结构预测较好，链间摆放错误也会导致复合物失败。

Interface scorer 的输入可以包括：

- RNA–protein 接触图；
- interface residue/nucleotide pair；
- 原子距离统计；
- 电荷/质量/原子类型；
- hydrogen bond 特征；
- clash 特征；
- confidence 指标；
- candidate CIF 结构。

输出：

```text
candidate quality score
```

DRPScore 这类方法展示了一种思路：聚焦 RNA–protein interface，并用深度学习模型评价候选结构是否接近 native-like。

对当前团队而言，interface scorer 是有潜力的第二阶段方向，但需要：

- 有可用于训练/验证的候选结构；
- 有近似标签，例如 RMSD/DockQ/TM-score；
- 能解析 CIF 并提取 interface 特征；
- 有严格的验证机制，避免 leaderboard overfitting。

---

## 8. 从 baseline 到项目优化的算法路线图

---

### 8.1 路线 A：后处理选择，当前最推荐

难度：低  
风险：低  
收益：中等但确定  
适合阶段：立即执行

内容：

```text
读取所有 summary_confidence_*.json
选择 ranking_score 最大的 sample
复制对应 CIF
自动生成 submit zip
```

扩展：

- 处理缺失 JSON；
- 处理缺失 CIF；
- 保存 selection log；
- 输出每个 target 的 best_sample、best_score；
- 检查 zip 格式。

---

### 8.2 路线 B：多 seed best-of-N

难度：中  
风险：中低  
收益：可能明显  
适合阶段：baseline 稳定后

内容：

```text
对每个 target 跑多个 seed
每个 seed 生成多个 sample
从所有候选中选择 ranking_score 最大者
```

注意：

- 控制推理预算；
- 避免文件覆盖；
- 保存 seed/sample metadata；
- 保留每个候选的 JSON 和 CIF；
- 最终 submit 只放被选中的 CIF。

---

### 8.3 路线 C：多指标 confidence reranking

难度：中  
风险：中  
收益：不确定，取决于指标质量  
适合阶段：有验证集或历史提交反馈后

内容：

```text
ranking_score
+ pTM
+ ipTM
+ pLDDT
+ PAE summary
+ structural validation
→ custom score
```

示例规则：

```text
if missing_chain: reject
if atom_count_abnormal: reject
if ranking_score_gap > threshold: use ranking_score
else prefer higher ipTM
```

---

### 8.4 路线 D：结构合法性过滤

难度：中  
风险：低  
收益：降低失败风险  
适合阶段：与路线 A 同步做

检查项：

- CIF 文件存在；
- CIF 非空；
- chain 数正确；
- residue 数正确；
- atom 坐标无 NaN；
- 坐标范围无明显异常；
- 文件名正确；
- zip 层级正确；
- 每个 target 都有输出。

这不是模型算法，但在竞赛中非常关键。

---

### 8.5 路线 E：自定义 scorer

难度：高  
风险：中高  
收益：潜在高  
适合阶段：后期探索

可选模型：

- XGBoost / LightGBM / RandomForest；
- MLP scorer；
- GNN scorer；
- 3D CNN interface scorer；
- equivariant GNN；
- pair-feature reranker。

初期可以先做特征工程 scorer：

```text
features:
    ranking_score
    pTM
    ipTM
    mean_pLDDT
    min_pLDDT
    PAE_interface_mean
    num_interface_contacts
    clash_count
    chain_count_ok
    residue_count_ok

label:
    public validation score / local proxy metric
```

如果没有可靠标签，不建议训练复杂 scorer。

---

## 9. 工程实现中的关键日志与可复现要求

每次推理应保存：

```text
target_id
seed
sample_id
summary_confidence_path
cif_path
ranking_score
selected_or_not
selection_reason
copy_destination
zip_name
timestamp
model_version
script_version
```

建议生成一个 `selection_log.csv`：

| target_id | seed | sample_id | ranking_score | selected | cif_path | output_name |
|---|---:|---:|---:|---|---|---|

这样可以复盘每一次提交结果，也方便后续做 ablation。

---

## 10. 当前项目推荐的最小可行算法方案

第一版应实现：

```text
Algorithm: RankingScoreBestSampleSelector

Input:
    protenix_outputs/
    baseline submit naming rule

For each target:
    1. locate predictions directory
    2. find all summary_confidence_*.json
    3. parse ranking_score
    4. find best sample_id
    5. locate corresponding target_sample_{sample_id}.cif
    6. copy to submit/ with official expected name
    7. write selection log

After all targets:
    8. validate submit directory
    9. zip submit with baseline-compatible structure
```

异常处理：

```text
if no JSON found:
    fallback to baseline default sample or raise clear error

if ranking_score missing:
    skip candidate and log warning

if CIF missing:
    skip candidate and log warning

if all candidates invalid:
    fail fast with target_id
```

---

## 11. 团队算法决策表

| 方案 | 难度 | 算力需求 | 风险 | 预期收益 | 当前建议 |
|---|---:|---:|---:|---:|---|
| ranking_score 选 best sample | 低 | 低 | 低 | 中 | 必做 |
| 多 seed best-of-N | 中 | 中高 | 中低 | 中高 | 资源允许则做 |
| 多指标 rule-based rerank | 中 | 低 | 中 | 不确定 | baseline 稳定后做 |
| 结构合法性过滤 | 中 | 低 | 低 | 稳定性高 | 必做 |
| 自定义 ML scorer | 高 | 中 | 中高 | 潜在高 | 后期探索 |
| 训练/微调 Protenix | 很高 | 很高 | 高 | 不确定 | 暂不建议 |
| 从零实现结构模型 | 极高 | 极高 | 极高 | 不适合竞赛早期 | 不建议 |
| 接入传统 docking/scoring | 中高 | 中 | 中 | 作为辅助可探索 | 后期可试 |
| 结构聚类 selection | 中高 | 中 | 中 | 样本多时有用 | 多 seed 后考虑 |

---

## 12. 最终建议

当前团队最应该做的不是追求复杂模型创新，而是建立一个稳定、可复现、可扩展的结构预测竞赛 pipeline：

```text
Baseline inference
  + confidence-aware candidate selection
  + multi-seed scaling when affordable
  + strict structure/submission validation
  + full selection logging
```

这条路线与团队现有优势高度匹配：

- Python 工程能力；
- PyTorch 推理理解；
- 数据 pipeline 能力；
- RAG 式检索增强思维；
- 运筹优化中的候选解选择思维；
- 云端任务与提交自动化能力。

如果后续要继续深入，推荐优先研究：

1. Protenix/AlphaFold3 的 Pairformer + diffusion 架构；
2. confidence 指标与真实结构指标的关系；
3. RNA–protein interface scoring；
4. 多 seed / 多 sample 的 inference-time scaling；
5. 轻量化 scorer 或 structure quality assessment。

---

## 13. 参考资料

- Protenix GitHub Repository: https://github.com/bytedance/Protenix
- Protenix-v1 Technical Report: https://www.biorxiv.org/content/10.64898/2026.02.05.703733v3
- Protenix-Mini: https://arxiv.org/abs/2507.11839
- AlphaFold 3, Nature 2024: https://www.nature.com/articles/s41586-024-07487-w
- EMBL-EBI AlphaFold 3 tutorial: https://www.ebi.ac.uk/training/online/courses/alphafold/alphafold-3-and-alphafold-server/introducing-alphafold-3/how-does-alphafold-3-work/
- DRPScore, Nature Communications 2023: https://www.nature.com/articles/s41467-023-36720-9
