# Beauty 的 A、F 和 F_residual 对比

[17 页图册](Beauty_A_F_residual.pdf) 前五页给出推荐结果、偏差曲线、推理消融、训练曲线和加权误差。后十二页分别列出测试、验证和训练集的完整前缀匹配、同层匹配及固定单个变量的对照。

A 为 TIGER，F 为完整前缀共享修正，R 为 F_residual。各组按验证 NDCG@10 选择权重，分别取第 150、145、215 轮。三组均为种子 2025，推理批量为 80，目录约束 beam 为 30。

## 如何复现

在仓库根目录使用 tiger 环境，保留三个训练日志、最优权重及上一轮 frequency_distance/af 的 bias.csv 和 exact.csv。生成图表只需执行最后一行。

```bash
cd experiments/beauty_repeat
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python compare_five.py --residual
python residual_bias.py
python residual_ablate.py
python residual_ablate.py --levels
python plot_residual.py
```

## 如何读表

- metrics.csv 来自原日志。replay.csv 使用自回归搜索复评，filtered 列从各自 30 个候选中删除最近 20 件历史商品后按原序取前 10。paired.csv 和 filtered_paired.csv 的 delta 为 model 减 reference，按用户做配对正态近似，未做多重比较校正。不同种子间的不确定性未计入。
- bias.csv 按分组列出候选数、命中数、真实比例、预测概率和偏差。给定目标真实父前缀，使用全词表 softmax，按每条输入中的不同历史候选去重。prefix 只统计相同父前缀下的历史，layer 统计全部同层历史。候选未经过目录过滤。distance 从最近一件商品的 0 起算，frequency_at_d0 和 distance_at_f1 分别固定距离为 0、频次为 1。exact.csv 保留每个频次与距离的组合。
- A、F、R 和 off 概率取值为 0 到 1。bias_pp 为预测减真实的百分点数，low/high 是按用户聚类的 95% 近似区间。shift 是 R 新增残差的平均 logit，不能直接当成概率差。训练集 A 和 F 的均值复用上次结果，未计算其训练集 Brier 分数。weighted_absolute_bias_pp.csv 对每档平均偏差取绝对值后按候选数量加权。
- within.csv 仅保留至少有两个不同重复候选且目标在其中的样本，比较重复候选内部首选准确率及条件负对数似然。不能与全商品排名指标混用。
- ablation.csv 和 levels.csv 均基于固定 R 权重。off 仅关闭两层新增残差，L1_only 和 L2_only 只打开指定层的新增残差。pooled 在每个解码状态对重复候选统一增加一个常数，该常数为开启与关闭残差后重复集合的 logsumexp 之差，因此保持 R 的重复集合总概率，同时恢复关闭残差时的集合内排序。完整模型的其他参数都保留。这些事后诊断没有参与选取训练轮次。
