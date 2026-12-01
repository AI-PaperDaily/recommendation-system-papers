# 美团MT-STAR：用时空与行为信号优化生成式酒店召回，访客交易转化率+0.26%

## 一、引言

酒店召回不仅要判断用户可能喜欢什么，还要判断候选酒店对当前请求是否合适：用户搜索地标时，酒店应与目的地相关；无关键词浏览时，当前位置则可能成为主要地理锚点。入住时间和历史偏好也会改变选择。

![图1：酒店场景中的地标搜索与无关键词请求](https://arxiv.org/html/2611.36946v1/application_scenarios.png)

生成式召回通常将酒店编码为短的离散标识，再根据请求逐个生成标识中的 token。但酒店向量包含地理信息，不代表离散编码后的前缀仍保留地理和行为关系；而有限宽度的束搜索可能在完整酒店标识生成前，就剪掉正确分支。

MT-STAR 针对这些问题，将酒店的行为与地理关系写入标识，并让生成模型学习请求上下文和候选偏好，最终用于美团酒店业务的召回。

## 二、核心方法

MT-STAR 的输入包括用户画像、历史行为及其上下文，以及当前请求的地点、时间等信息；输出是一组酒店候选。整体过程分为三步：先给酒店构造兼顾行为与地理的标识，再训练模型理解业务 token 和请求，最后针对束搜索产生的候选优化偏好与地理可达性。

![图2：MT-STAR的标识构造、上下文学习与候选优化](https://arxiv.org/html/2611.36946v1/overview.png)

### 让酒店标识同时保留行为与地理关系

**语义标识 SID** 是酒店对应的短 token 序列。MT-STAR 的每个 SID 包含一个城市标记和三个残差量化标记，三个量化层各有 1,024 个码字。解码时，模型逐步选择前缀，因此前几层如何组织酒店，会影响哪些候选能进入后续搜索。

构造 **CoGeo-SID** 时，研究者先用有协同行为关系的酒店对，对文本嵌入模型做对比训练；同时用城市局部坐标、多尺度 Fourier 特征和城市嵌入构造地理向量，使距离更近的酒店向量更相似。两类向量拼接并归一化后，送入残差量化模型。

仅靠重建原向量，仍不能保证酒店之间的关系在量化后保留下来。因此，CoGeo-SID 在较粗的码字层加入两种约束。协同约束用一批行为相关酒店对进行双向对比：匹配酒店的码字应相似，批内其他酒店则作为负例。记第 $l$ 层码字之间的相似度矩阵为 $S^{(l)}$，匹配位置为 $\mathbf t$，其损失为：

$$
\mathcal L_{\mathrm{cf}}
=\frac{1}{2|\mathcal C|}\sum_{l\in\mathcal C}\alpha_l
\left[\operatorname{CE}(S^{(l)},\mathbf t)+
\operatorname{CE}((S^{(l)})^\top,\mathbf t)\right]
$$

它从两个方向拉近有协同行为的酒店，同时借助批内负例区分其他酒店。

地理约束则让附近酒店的码字更接近。对酒店 $v,w$，先根据距离计算权重 $w_{vw}=e^{-d(v,w)/\ell_g}$，再用同一权重既指定相似度目标，也控制该酒店对的影响：

$$
\mathcal L_{\mathrm{geo}}^{(l)}(v,w)
=w_{vw}\left(
\frac{1+\cos(\mathbf c_l(v),\mathbf c_l(w))}{2}
-w_{vw}\right)^2
$$

距离越近，酒店对既有更高的相似度目标，也会对训练产生更大影响。量化模型将两项关系约束与重建、码本及承诺损失联合优化：

$$
\mathcal L_{\mathrm{tok}}
=\mathcal L_{\mathrm{rec}}+\lambda_q\mathcal L_q
+\lambda_{\mathrm{cf}}\mathcal L_{\mathrm{cf}}
+\lambda_{\mathrm{geo}}\mathcal L_{\mathrm{geo}}
$$

这样，粗粒度编码兼顾行为和空间关系，较细层仍用于保留酒店自身的区别。

### 让生成模型理解业务 token 和请求

有了 SID，生成模型还需要学会它们与地点、酒店及用户行为的关系。MT-STAR 使用两阶段训练：先冻结预训练参数，通过酒店描述、地点和请求上下文相关的条件生成任务，训练新业务 token 的表示；再解冻模型，根据真实请求和目标酒店的 SID 进行行为建模。

第二阶段除了预测 SID，还从生成目标 SID 之前的请求状态，预测由目标酒店和请求得到的属性。训练目标为：

$$
\mathcal L_{\mathrm{SFT}}
=\mathcal L_{\mathrm{SID}}+\eta(s)\mathcal L_{\mathrm{aux}}
$$

其中 $\mathcal L_{\mathrm{SID}}$ 是加权的逐 token 预测损失，$\mathcal L_{\mathrm{aux}}$ 是属性预测损失，$\eta(s)$ 随训练逐步引入辅助监督。这使模型不仅记住目标标识，也学习请求中隐含的偏好。

### 按完整候选和搜索分支优化偏好

逐 token 预测不直接对应有限宽度束搜索的结果：正确酒店可能在某一步就被剪掉。**束搜索引导的偏好优化 BGPO** 先用当前模型生成候选，再补入搜索漏掉的真实点击或下单 SID；其余候选称为非正例，并不等同于已确认的真实负反馈。

优化包含两个尺度。完整路径比较要求正例分数 $s(p)$ 高于非正例 $s(n)$；分支比较则将所有正例建成前缀树，找到非正例首次离开正例树的位置，比较错误 token $w$ 和同一前缀下可继续通向正例的 token $c$。记 token 对数概率为 $q$，两种比较分别为：

$$
\mathcal L_{\mathrm{path}}
=\frac{\tau_p}{|\mathcal P_x||\mathcal N_x|}
\sum_{p,n}\operatorname{sp}
\left(\frac{s(n)-s(p)+m_p}{\tau_p}\right)
$$

$$
\mathcal L_{\mathrm{token}}
=\frac{\tau_t}{|\mathcal Q_x|}
\sum_{(u,c,w)\in\mathcal Q_x}\operatorname{sp}
\left(\frac{q(w\mid x,u)-q(c\mid x,u)+m_t}{\tau_t}\right)
$$

其中 $\operatorname{sp}(z)=\log(1+e^z)$，$m$ 是比较间隔，$\tau$ 控制平滑程度；两式分别推动正例完整路径和正确分支获得更高分数。没有有效比较时，对应损失记为零。

这些损失用于产生固定的 token 级信用值：路径信用分配到整个 SID，分支信用只作用于首次偏离的位置。随后，BGPO 用带裁剪的 PPO 目标更新生成模型；$r_t$ 是新旧策略的 token 概率比，$A_t$ 是两类信用之和：

$$
\mathcal L_{\mathrm{clip}}
=-\mathbb E_t\left[
\min\left(r_tA_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t\right)
\right]
$$

该目标按偏好信用调整 token 概率，同时限制单次更新幅度。

地理约束在训练时参与候选优化。系统结合请求锚点到真实正例的距离，以及相似地点、时间和请求类型的历史交互距离，估计请求范围 $R_x$。对于超出范围的非正例，地理损失降低其完整路径概率；真实正例即使较远也不受这项惩罚：

$$
\mathcal L_{\mathrm{GA}}(x)
=\frac{1}{C_x}\sum_{y\in\mathcal G_x}
m_x(y)\left[-\log\left(1-P_\theta(y\mid x)\right)\right]
$$

其中 $m_x(y)$ 只标记超范围非正例，$C_x$ 是有效地理监督的候选数。最终目标还加入正例负对数似然，锚定真实行为：

$$
\mathcal L_{\mathrm{BGPO}}
=\mathcal L_{\mathrm{clip}}
+\lambda_n\mathcal L_{\mathrm{NLL}}
+\lambda_{\mathrm{GA}}\mathcal L_{\mathrm{GA}}
$$

也就是说，偏好比较、正例学习和地理约束共同更新生成模型，而不是只在召回后过滤远距离酒店。

线上使用时，0.5B 参数的生成模型以束宽 100 产生候选。MT-STAR 作为主要召回通道，与少量补充召回结果合并后直接送入精排，跳过粗排；SLM 推理引擎则利用固定长度 SID 编译执行图，并让同一请求的多个束共享提示部分的 KV 状态。

![图4：MT-STAR线上召回与精排架构](https://arxiv.org/html/2611.36946v1/online_architecture.png)

## 三、实验

离线数据来自美团酒店列表页的自然流量：连续八天中，前七天约 1,500 万请求用于训练，第八天约 20 万请求用于测试。**Recall@30** 衡量前 30 个候选覆盖真实行为标签的程度；**NDCG@30** 还考虑标签排位。评估使用束宽 100。

与传统双塔召回 DSSM 相比，MT-STAR 的下单 Recall@30 从 64.96% 提升至 88.21%，相对提升 35.79%；与生成式基线 GeoGR 相比，该指标从 86.67% 提升至 88.21%。这些结果限定在论文的酒店流量数据和评估设置内。

累积消融显示，CoGeo-SID 将下单 Recall@30 从 Vanilla GR 的 85.93% 提升至 87.35%；加入两阶段训练后达到 88.15%。再加入 BGPO 后，召回率为 88.21%，下单 NDCG@30 则从 56.67% 提升至 57.83%，说明其主要收益体现在候选排序。

地理约束的对比中，BGPO 将前 30 个候选的平均超范围比例从 6.43% 降至 2.57%。事后距离过滤也能达到接近的 2.55%，但下单 Recall@30 为 88.13%，略低于地理约束训练的 88.21%。案例图中，MT-STAR 的候选也更集中在地理锚点附近。

![图3：同一请求下MT-STAR与Vanilla GR的候选分布](https://arxiv.org/html/2611.36946v1/case_study.png)

![图5：MT-STAR候选在列表页前五位的曝光与订单占比](https://arxiv.org/html/2611.36946v1/gr_share_top5.png)

线上 A/B 测试中，相比对照组，完成订单数 **OC 相对提升 1.74%**，访客交易转化率 **UV_CTCVR 相对提升 0.26%**，两项均达到 $p<0.05$。列表页前五位中，MT-STAR 召回候选的曝光占比超过 90%，订单占比超过 97%。

**论文标题**：MT-STAR: Spatio-Temporally Aware Generative Recommendation for Meituan's Local-Life Services

欢迎投稿！欢迎合作！