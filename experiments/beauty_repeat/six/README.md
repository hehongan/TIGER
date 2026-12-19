# Beauty 六组模型复评

[完整图册（20 页）](Beauty_six.pdf) · [排序](overview.png) · [训练与验证](curves.png) · [偏差趋势](bias_trends.png) · [四层分桶](test_prefix.png) · [消融](ablation.png) · [历史商品过滤](filtering.png)

## 复现

在项目根目录激活 `tiger` 环境，保留六份日志、对应的验证最优权重和已对齐的 Beauty 数据。以下命令只做推理与统计。临时文件夹保存逐样本结果，脚本运行结束后可清理。仅重绘时只需运行最后一行。

```bash
cd experiments/beauty_repeat
cache=$(mktemp -d)
python six_ranking.py
python six_ablate.py
python six_predict.py "$cache" --splits test valid --batch 80
python six_predict.py "$cache" --splits train --batch 192
python six_bias.py "$cache"
python six_plot.py
```

## 对照设置

| 代号 | 在 TIGER 上做的改动 | 最佳轮次 | 早停轮次 |
|---|---|---:|---:|
| A | 基线 | 150 | 170 |
| F | L1 到 L4 对各层匹配历史前缀的候选统一加分或减分 | 145 | 165 |
| R | F_residual，在 F 上对 L1、L2 每个不同的匹配 Token 加残差 | 215 | 235 |
| R2 | F 加 L2 普通残差 | 210 | 230 |
| N12 | F 加 L1、L2 归一化残差 | 170 | 190 |
| N2 | F 加 L2 归一化残差 | 155 | 175 |

普通残差能同时改变重复集合的概率总和和内部比例。归一化残差仅改变内部比例。这个等式适用于同一权重、同一前缀、同一隐藏状态下开关残差的比较。独立训练后各组主干和前缀修正参数不同。

使用对齐后的 RQ-VAE 编码和种子 2025。训练 batch 为 256，从第 100 轮起每 5 轮验证，连续 4 次验证 NDCG@10 未提升时停止。A 原推理 batch 为 256，其余为 80。统一用 80、beam 30 复评，验证与测试的全部 48 个指标与日志差值均小于 1e-9。概率提取使用独立前向计算，训练集只做诊断，不用于验证选模。

## 读图和数据

- [metrics.csv](metrics.csv) 和 [curves.csv](curves.csv) 为原日志指标。[replay.csv](replay.csv) 是按模型自己生成的路径复评的商品指标。过滤对照从生成后的 30 个候选剔除可见历史中的完整商品，再取前 10。[groups.csv](groups.csv) 只在事后按真实目标分组。
- [paired.csv](paired.csv) 和 [filtered_paired.csv](filtered_paired.csv) 给出同一用户上 model 减 reference 的差值及配对正态近似 95% 区间。[factorial.csv](factorial.csv) 里 normalize 为 ((N12−R)+(N2−R2))/2，remove_L1 为 ((R2−R)+(N2−N12))/2，interaction 为 (N2−R2)−(N12−R)。区间只反映固定权重下用户抽样的不确定性，未校正多重比较，不能量化训练随机性。
- [bias.csv](bias.csv) 中 prefix 在真实父前缀下从历史中选取匹配的 Token，layer 只要求同层。两者的模型概率均以真实父前缀为条件，使用目录过滤前的全词表 softmax。每个样本、每层的不同历史候选各计一次。频次是符合条件的出现次数，距离为最近一次出现与序列末尾之间的商品数，0 表示上一件商品。分母为候选数。observed 为真实命中率，各模型列为预测概率，bias_pp 为预测减真实的百分点，low、high 为按用户聚类的 95% 近似区间。训练集含同一用户的多条前缀，不提供区间。
- [exact.csv](exact.csv) 保留逐个频次与距离的联合统计。[weighted.csv](weighted.csv) 为各桶偏差绝对值的候选数加权均值。*_fixed.png 左侧固定距离 0，右侧固定频次 1。frequency_single 与 frequency_multi 分别限制为一个或多个不同的历史候选。两种分桶是对同一批候选的两个视角，不能相加。
- [within.csv](within.csv) 以预测样本为分母，predicted_mass 为重复集合概率和的均值，repeat_rate 为目标落入集合的比例，mass_brier 是这一二元事件的均方误差。within_top1 和 within_nll 只在有多个候选且目标在集合中时计算，考察组内排序和条件负对数似然。[conservation.csv](conservation.csv) 检查归一化前后重复总概率和集合外单个概率的最大绝对变化。
- [ablation.csv](ablation.csv) 和 [ablation_paired.csv](ablation_paired.csv) 在固定权重下逐次解码。off 关闭 Token 残差且保留 F 的前缀修正。pooled 保留 on 的重复总概率，并采用 off 的组内比例。on 打开完整残差。N12、N2 的 pooled 与 off 在数学上相同。按 off → pooled → on 顺序计算的增益分解依赖该顺序，不能替代单独训练一个只调总量的模型。

## 主要发现

- 测试集 R2 的 NDCG@10 为 0.034718，相对 A、F、R 分别提高 16.37%、4.38%、3.85%。R2 与 R 的差值区间跨零，验证集方向相反。N2 的测试 Recall@10 比 R2 净多命中 3 人，406 人新命中、403 人失去命中。统一过滤历史商品后，R2 相对 A 的测试 NDCG@10 优势缩至 4.35%。
- R2 在测试集上把 L2 距离 0 的偏差从关闭残差时的 −1.78 缩小到 −0.11 个百分点，但出现至少 5 次时从 +11.60 增至 +15.77 个百分点。验证集的距离 0 偏差从 +3.05 增至 +4.26。测试集中的改善无法直接外推。
- R2 的 L2 重复事件 Brier 分数在测试集从 0.06263 降到 0.05410，验证集从 0.05764 降到 0.04960。即使某些桶均值仍偏高，逐样本概率也可能更接近实际结果。F 两项分别为 0.05384、0.04793。R2 同权重下的改善并不代表其跨模型校准优于 F。
- R2 从关闭到完整的 NDCG@10 增益中，仅调总量可以保留测试 91.9%、验证 97.6%。两处再分配的增益区间均包含零。N2 的组内负对数似然从关闭到开启在训练集由 0.546 降至 0.473，在验证集由 0.772 升至 0.802，提示组内修正可能过拟合。只有 5,691 / 131,410 个训练样本能给 L2 归一化残差提供直接交叉熵信号。
- 优先验证 L2 仅调总量的模型。保留 F 的 L1、L3、L4，向 L2 的共享修正加入匹配历史总次数、不同匹配候选数、最近一次匹配距离和最高频次占比。同一设置再加入收缩的组内残差，单独检验额外收益。用相同的多个种子对照 F、R、R2，固定验证选模规则，同时报告原协议和过滤历史商品后的指标。
