# 快手 UniMixer-V2：联合扩展特征交互与序列建模，推送场景DAU +0.063%

## 一、引言

推荐精排模型需要综合用户、候选物品、上下文和历史行为，预测点击或留存等目标。其中，特征交互负责捕捉用户与物品等信息之间的关系，序列建模则从历史行为中寻找与当前预测相关的信号。

一种常见做法是先把行为序列压缩成少量表示，再与其他特征一起送入交互网络。但序列压缩发生在交互之前：后续网络无法按当前交互状态重新读取历史，而一次提取出的序列信息也未必适合所有后续层。当模型容量和行为序列长度同时增加时，这种分工会限制两部分能力的协同扩展。

UniMixer-V2 将特征交互与序列读取放进同一个层级反复执行，并设计用户侧计算复用方式，在预测效果和推理成本之间寻找平衡。

## 二、核心方法

模型接收用户、候选物品、上下文特征及多域行为序列，输出相应任务的预测结果。非序列特征先按语义分组，经投影生成多个 **Token**；行为序列一方面通过交叉注意力压缩成序列 Token，另一方面保留投影后的事件表示，供后续层读取。

三个模型的分工是：**nUniMixer** 改进 Token 之间的特征交互；**nUniMixer-Seq** 在每层交互时读取行为序列；**UI-nUniMixer-Seq** 则让同一请求中的多个候选共享用户侧计算。

![图1：nUniMixer-Seq与用户物品解耦架构](https://arxiv.org/html/2612.34300v1/final_n_structure.svg)

### 从Token混合到逐元素全局交互

原版 UniMixer 先在每个 Token 内混合特征，再跨 Token 混合，但其交互结构尚不能实现全局逐元素混合。新的**双轴异构混合器 DAHM** 保留这两个步骤，同时让两个轴都拥有不同的投影参数。

设输入有 $T$ 个 Token、每个 Token 有 $D$ 维。DAHM 先为每个 Token 使用各自的局部矩阵，得到 $H$；再将 $H$ 转置，为每个特征维度使用各自的全局矩阵：

$$
\bm H=
\begin{bmatrix}
\bm z_1W_{\mathrm{Local}}^{(1)}\\
\vdots\\
\bm z_TW_{\mathrm{Local}}^{(T)}
\end{bmatrix},
\quad
\operatorname{DAHM}(\bar{\bm X})=
\begin{bmatrix}
\bar{\bm h}_1W_{\mathrm{Global}}^{(1)}\\
\vdots\\
\bar{\bm h}_DW_{\mathrm{Global}}^{(D)}
\end{bmatrix}^{\mathsf T},
\quad
\bm H^{\mathsf T}=
\begin{bmatrix}
\bar{\bm h}_1\\
\vdots\\
\bar{\bm h}_D
\end{bmatrix}.
$$

这意味着不同 Token 内的元素先被各自组合，再以不同的跨 Token 权重交换信息，而不必构造完整的大型混合矩阵。局部和全局矩阵还可由一组可学习基矩阵组合得到。

![图2：DAHM的全局逐元素混合](https://arxiv.org/html/2612.34300v1/DAHM_X.svg)

为了简化原版 UniMixer 对双随机性和稀疏性的训练约束，nUniMixer 对隐藏状态做 $\ell_2$ 归一化，并用 **BallNorm** 约束投影矩阵：按列检查范数，仅将超过 1 的列缩回单位球内。

归一化后的 DAHM 输出与原状态通过可学习比例 $\alpha_{\mathrm M}$ 合并，再归一化：

$$
\bm O=\operatorname{Norm}\left(
(1-\alpha_{\mathrm M})\bar{\bm X}
+\alpha_{\mathrm M}\operatorname{nDAHM}(\bar{\bm X})
\right).
$$

这个更新让模型学习保留多少原状态、引入多少新交互信息。之后，各 Token 分别经过带归一化的 SwiGLU；也可使用论文提出的逐 Token 混合专家结构。

![图3：归一化DAHM与逐Token混合专家](https://arxiv.org/html/2612.34300v1/nDAHM_npMoe.svg)

### 让每层交互按需读取历史行为

DAHM 的混合矩阵是学习得到的固定参数，同一位置的混合模式不会随样本改变；但不同候选物品可能对应不同的相关历史。nUniMixer-Seq 因此在每层加入交叉注意力：当前 Token 作查询，从投影后的原始多域行为序列中读取信息，再与 Token 间的混合结果结合。

这个过程称为 **MixCross**。设计中保留“隐藏状态之间的交互”和“隐藏状态读取序列”，去掉序列对隐藏状态、序列对序列的更新，以控制计算量。

![图5：MixCross保留隐藏状态交互和序列读取](https://arxiv.org/html/2612.34300v1/full_unimixer_seq.png)

设 $H$ 是局部混合结果，$S$ 是行为序列，$W_{\mathrm{Global}}$ 是全局混合权重，$A$ 是由当前隐藏状态与序列计算出的交叉注意力权重。MixCross 可等价写为：

$$
\operatorname{MixCross}(\bm H,\bm S)=
\frac{W_{\mathrm{Global}}\bm H+\bm A\bm S\tilde W_V}
{\max\!\left(1,\sqrt{
\operatorname{Norm}^{2}(W_{\mathrm{Global}})
+\operatorname{Norm}^{2}(\bm A)}\right)}.
$$

分子分别汇总特征交互和序列读取结果，分母按行控制两组权重的范数；该写法避免显式拼接大型中间矩阵，降低显存压力。

![图6：MixCross的等价计算变换](https://arxiv.org/html/2612.34300v1/nunimixer_seq.svg)

实际的 **nMixCross** 在此基础上使用归一化 DAHM，并对序列及投影做归一化。每层更新后的状态既包含当前特征交互，也包含按该层状态提取的历史信息，最后经过池化和任务预测塔。模型使用带标签的推荐样本进行监督学习，实验中使用 Adam 更新参数。

### 用户侧共享：减少多候选重复计算

同一次请求通常需要给多个候选物品打分。如果每个候选都重复计算用户特征和用户行为，序列建模成本会被放大。UI-nUniMixer-Seq 将 Token 和序列划分为用户侧、物品侧，以换取跨候选的计算复用。

DAHM 的全局混合可以按用户和物品输入拆成两部分，结果相加；其中不依赖候选的用户侧部分可以共享。

![图7：DAHM按用户侧和物品侧拆分](https://arxiv.org/html/2612.34300v1/UI_DAHM.svg)

为了让共享在多层中成立，用户 Token 只与用户 Token 交互；物品 Token 则可以同时使用用户和物品信息。这是有方向的依赖，不是让两侧完全隔离。

![图8：用户侧与物品侧的全局混合范围](https://arxiv.org/html/2612.34300v1/GlobalMixing-OriginalStyle.svg)

序列注意力也采用相同边界：用户查询只读取用户序列，物品查询读取用户和物品序列。用户侧结果因此可在同一请求的多个候选间共享，物品侧仍保留候选相关的计算。

![图9：用户侧与物品侧的序列注意力](https://arxiv.org/html/2612.34300v1/UI_CrossAtt.svg)

## 三、实验

公开数据实验覆盖四个数据集、17 个预测任务，所有模型的输入序列长度固定为 100。以衡量预测排序能力的 **AUC** 为指标，nUniMixer 和 nUniMixer-Seq 分别在 9 个和 4 个任务上取得最高值；这也说明联合序列建模并非在每个任务上都优于基础版。

计算量方面，四个数据集平均下来，nUniMixer-Seq 的骨干网络前向计算量为每批次 53.44 GFLOPs，对比 EST 的 335.00、MixFormer 的 908.44。这是给定实验配置下的计算量比较，并不直接等同于线上延迟。

![图10：各模型的骨干参数量与每批次计算量](https://arxiv.org/html/2612.34300v1/backbone_efficiency_models.svg)

广告留存任务的消融显示，将 DAHM 换回 UniMixing 后，AUC 从 0.750446 降至 0.749208；去掉逐 Token SwiGLU 的 BallNorm 后降至 0.747673。在测试范围内，增加 nUniMixer 的层数，以及增加 nUniMixer-Seq 可读取的原始序列长度，均带来性能提升。参数量或 FLOPs 与相对参考模型的 AUC 增益之间，还观察到近似幂律趋势。

![图11：广告场景下模型计算量与AUC增益的扩展曲线](https://arxiv.org/html/2612.34300v1/scaling_fit_grouped_legend.svg)

推送场景中，使用相同配置的 UI-nUniMixer-Seq 相比 nUniMixer-Seq 有轻微效果下降，但线上推理单机 QPS 高 **45%**。线上 A/B 测试则显示：广告投放场景以 UniMixer 为对照，nUniMixer 在不增加推理 GPU 的情况下，D1—D30 累计活跃天数提升 **4.775%**；推送场景以 TokenMixer-Large 为对照，nUniMixer-Seq 的日活跃用户数提升 **0.063%**，推理资源消耗增加 **9%**。

**论文标题**：UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders

欢迎投稿！欢迎合作！