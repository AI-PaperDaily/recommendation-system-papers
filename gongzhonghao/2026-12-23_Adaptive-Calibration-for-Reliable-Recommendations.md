# 悉尼科技大学 CARE：自适应校准推荐集合，Book-Crossing 覆盖率达0.908

## 一、引言

推荐模型通常用历史交互离线训练，再以固定参数服务一段时间。即使平台定期刷新模型，用户偏好也可能在两次更新之间变化，使原先合适的推荐阈值逐渐失效，推荐质量随之下降。

![图1：Gowalla 上周期性更新的 SASRec 模型在更新间隔内的 NDCG@10 变化](https://arxiv.org/html/2612.38501v1/x1.png)

图1展示了这一现象：Gowalla 上的 SASRec 周期性刷新后，NDCG@10 仍可能在下一次刷新前下降。如何在模型参数不变时，根据新反馈调整推荐结果，并对质量给出可量化的约束？

**CARE**将这个问题转化为推荐集合的校准：不固定每次推荐的物品数量，而是根据近期表现调整入选阈值，再结合多个模型的结果，兼顾推荐风险与集合大小。

## 二、核心方法

CARE 接收用户交互历史和离线训练好的推荐模型分数，输出一个**大小可变的推荐集合**。每轮推荐后，它利用新反馈判断模型表现是否发生变化，选择用于校准的历史片段，更新各模型阈值；与此同时，根据各模型产生的集合大小调整聚合权重。

![图2：CARE 的候选集合聚合、变化监测与在线校准流程](https://arxiv.org/html/2612.38501v1/x2.svg)

图2中，多模型集合先经过加权投票得到最终推荐；反馈则分别用于定位行为变化、调整阈值和更新聚合权重。整个过程不要求在线重新训练骨干模型。

### 用推荐效用定义风险

对于单个模型，CARE 保留分数不低于当前阈值 $\lambda^t$ 的物品：

$$
\mathcal{C}_{\lambda^{t}}^{t+1}(\mathcal{H}_{u})
=\bigl\{i\in\mathcal{I}\mid
\mathcal{M}(i\mid\mathcal{H}_{u})\geq\lambda^{t}\bigr\}.
$$

阈值降低时，更多物品进入集合；阈值升高时，集合通常收缩。

集合不能只追求小，还要保留用户真正感兴趣的物品。CARE 用推荐效用定义损失，并以用户上的期望损失作为风险。这里 $U_{\text{metric}}$ 可以是 Recall、NDCG 等指标，$i_{\mathrm{rel}}^{t+1}$ 是下一次相关交互：

$$
\mathcal{L}_{u}(\mathcal{C}_{\lambda^{t}})
=1-U_{\text{metric}}\bigl(i_{\mathrm{rel}}^{t+1},\mathcal{C}_{\lambda^{t}}\bigr),
\qquad
R(\mathcal{C}_{\lambda^{t}})
=\mathbb{E}_{u\sim\mathcal{U}}
\left[\mathcal{L}_{u}(\mathcal{C}_{\lambda^{t}})\right].
$$

效用越高，损失越低；方法希望将风险控制在预设水平 $\alpha$ 附近。**风险控制针对期望损失，不等于保证每个用户、每一次推荐都达到目标。**如果使用 NDCG 等排序指标，还需要明确集合内的物品排序方式。

### 聚合多个候选集合

单个模型的分数不稳定时，依赖它校准出的阈值也可能波动。CARE 因而使用多个离线训练的基础模型，例如在用户集合的不同自助采样样本上训练模型；每个模型各自生成候选集合，再由加权投票得到最终结果。

对于物品 $i$，各模型的权重 $w_\ell^t$ 相加后，只有支持度超过随机阈值才会入选。$k(t)$ 从 $[0,1]$ 均匀采样：

$$
\mathcal{C}_{\boldsymbol{\lambda}^{t}}^{t+1,\mathrm{agg}}
=
\left\{i\in\mathcal{I}\;\middle|\;
\sum_{\ell=1}^{L}w_{\ell}^{t}
\mathbf{1}\!\left(i\in\mathcal{C}_{\ell}^{t+1}\right)
>\frac{1+k(t)}{2}\right\}.
$$

这意味着物品需要获得超过一半且随随机阈值变化的加权支持，才会进入最终集合。

为了偏向更紧凑的结果，CARE 记录模型 $\ell$ 截至当前的累计集合大小 $S_\ell^t$，并按指数权重规则更新：

$$
w_{\ell}^{t+1}=
\frac{\exp(-\eta S_{\ell}^{t})}
{\sum_{j=1}^{L}\exp(-\eta S_{j}^{t})}.
$$

累计产生较大集合的模型会受到更重惩罚；参数 $\eta$ 控制权重变化幅度。这个权重更新只直接考虑集合大小，推荐质量主要依赖各模型的阈值校准。

### 根据反馈定位变化并调整阈值

固定长度的历史窗口不一定适合不同的偏好变化速度。CARE 为每个模型维护一个可调整起点的校准片段：如果较早的数据与当前表现差异较大，就倾向于使用较新的片段；如果变化较小，则可以保留更长的历史。

判断变化时，方法使用模型在反馈上的有界预测损失 $L_t(\mathcal{M}^{\ell})$，构造两个量：前者比较该模型与其他模型的相对损失差异如何变化，后者衡量该模型损失相对当时最佳模型损失的大小。$\epsilon>0$ 用于数值稳定：

$$
\begin{aligned}
d_{\ell}^{\mathrm{ldd}}(t,t')
&=\max_{\mathcal{M}'\in\mathbb{M},\,
\mathcal{M}'\neq\mathcal{M}^{\ell}}
\left|\log\left(
\left|
\frac{L_t(\mathcal{M}^{\ell})-L_t(\mathcal{M}')}
{L_{t'}(\mathcal{M}^{\ell})-L_{t'}(\mathcal{M}')+\epsilon}
\right|+\epsilon\right)\right|,\\
d_{\ell}^{\mathrm{con}}(t,t')
&=\log\left(
\frac{L_t(\mathcal{M}^{\ell})+L_{t'}(\mathcal{M}^{\ell})+\epsilon}
{\min_{\mathcal{M}\in\mathbb{M}}L_t(\mathcal{M})
+\min_{\mathcal{M}\in\mathbb{M}}L_{t'}(\mathcal{M})+\epsilon}
\right),\\
d_{\ell}^{\mathrm{pref}}(t,t')
&=d_{\ell}^{\mathrm{ldd}}(t,t')+d_{\ell}^{\mathrm{con}}(t,t').
\end{aligned}
$$

合成后的变化分数用于比较候选片段起点：分数较小的起点更受青睐，同时方法还通过片段长度偏置避免只使用极短历史。

选定片段后，CARE 用其中的平均风险 $\bar R_\ell^t$ 更新模型阈值，$\rho$ 是更新步长：

$$
\lambda_{\ell}^{t+1}
=\lambda_{\ell}^{t}-\rho\bigl(\bar R_{\ell}^{t}-\alpha\bigr).
$$

当近期风险高于目标时，阈值下降、候选集合扩大；风险低于目标时，阈值上升、集合收缩。实际运行需要用已观察反馈估计风险，并等待反馈到达后再更新。

对于理论性质，论文声称聚合集合大小相对最佳基础模型有上界，并给出终点风险不超过 $\alpha$ 加额外误差项的高概率界。后者不是严格的“风险不超过 $\alpha$”，误差项还涉及用户批量、变化检测延迟和时间长度。需要注意，所给材料中的片段后验公式存在符号排版问题，而从单模型校准到加权聚合后的风险控制、以及逐时刻最佳模型的集合大小界，都需要结合完整证明和条件核验；不能仅凭更新规则将其视为无条件保证。展示数量截断也可能改变原集合的风险。

## 三、实验

离线实验使用 Book-Crossing、Last.fm 等五个数据集，以及 NeuMF、CASER、SASRec、FMLP-Rec 四类骨干模型。排序效用对比中，每个用户最多展示15个物品；CARE 超过上限时按骨干分数截断，对照方法则调整到与 CARE 相同的平均展示数量。不同效用指标分别校准。

在 Book-Crossing 上，SASRec 接入 CARE 后，衡量相关物品召回情况的 Recall 从 **0.556** 升至 **0.608**，考虑排序位置的 NDCG 从 **0.329** 升至 **0.354**。该结果说明，在这组匹配平均展示量的离线设置中，动态调整集合带来了排序效用提升，并不代表线上收益。

另一组实验比较相关物品被集合包含的**覆盖率**和平均集合大小，不使用上述15件展示上限。Book-Crossing 上取 $\alpha=0.10$、骨干为 SASRec 时，CARE 的覆盖率为 **0.908**、平均集合大小为 **43**；Online Conformal 分别为 **0.898** 和 **44**。这支持 CARE 在该设置下取得更好的覆盖率与集合大小组合，但覆盖率与 NDCG 等效用风险并非同一指标。

耗时方面，论文在固定骨干分数上额外运行50步在线校准。以 Book-Crossing 的 SASRec 为例，报告时间从 **35.2分钟**增至 **36.5分钟**；这一对比衡量的是所述校准流程的额外耗时，不能单独代表多模型训练和完整线上推理的全部成本。

**论文标题**：Adaptive Calibration for Reliable Recommendations

欢迎投稿！欢迎合作！