# Beauty 同层 Token 重复实验

## Beauty 首层残差消融

在仓库根目录执行 `bash experiments/beauty_repeat/run_l1_features.sh`。服务器 tmux 会话 `tiger_l1_features` 先检查编码、回归测试和显存，再按下表顺序从头训练。沿用下节的四层前缀修正、训练参数和第 130 轮开始的验证方案。

| 模型 | 残差层 | 除 Decoder 隐藏状态外的输入 |
|---|---|---|
| R1-FRP | L1 | 频次、最近距离、平均位置向量 |
| R1-P | L1 | 平均位置向量 |
| R12-FR | L1、L2 | 频次、最近距离 |

使用 `tail -f model/logs/beauty_l1_features.log` 查看队列进度。各组指标和最佳权重分别保存至 `model/logs/beauty_<模型名>.log` 和 `model/ckpt/beauty_<模型名>.pth`。

## Beauty 残差输入与层级消融

在仓库根目录执行 `bash experiments/beauty_repeat/run_feature_levels.sh`。脚本在服务器的 `tiger_feature_levels` tmux 会话中校验对齐后的编码，运行回归测试和五组训练、推理显存试跑，再依次从头训练以下模型。

| 顺序 | 模型 | 额外残差层 | 除当前 Decoder 隐藏状态外的输入 |
|---:|---|---|---|
| 1 | R2-FR | L2 | 频次、最近距离 |
| 2 | R2-P | L2 | 各次出现距离对应的可学习向量的均值 |
| 3 | R123 | L1、L2、L3 | 频次、最近距离 |
| 4 | R1 | L1 | 频次、最近距离 |
| 5 | R3 | L3 | 频次、最近距离 |

所有模型保留 F 的四层前缀修正，使用普通残差。每层有独立的 MLP，仅对父前缀匹配的历史 Token 计算一次修正。频次和最近距离用 log1p 变换，上一个商品距离为 0。R2-P 中出现次数只用于计算向量均值，最近位置只用于去重，不额外拼接这两个标量。

种子 2025，训练 batch 256，推理 batch 80，beam 30，Adam 学习率 0.0001。首次验证在第 130 轮结束时，此后每 5 轮验证，连续 4 次 NDCG@10 未严格提高则早停，最多 300 轮。此前 R2 从第 100 轮开始验证，跨队列对比需注明选模窗口的差异。

队列日志为 `model/logs/beauty_feature_levels.log`。各模型的指标、逐批进度、退出码分别写入 `model/logs/beauty_<模型名>.{log,console,exit}`，最佳权重写入 `model/ckpt/beauty_<模型名>.pth`。单组失败会继续下一组，全部测试成功时 `beauty_feature_levels.exit` 为 0。

## R2、N12、N2 残差消融

在仓库根目录执行 `bash experiments/beauty_repeat/run_r2_n12_n2.sh`。脚本在独立的 `tiger_r2_n12_n2` 会话中检查对齐编码、运行回归测试，再按原 F 日志的配置做显存试跑。试跑通过后三组依次从头训练，沿用 [R 的配置](run_residual.sh) 和 F 的四层共享修正。

| 组别 | L1 额外残差 | L2 额外残差 | 新增参数（相对 F） |
|---|---|---|---:|
| R2 | 无 | 普通 | 5,057 |
| N12 | 归一化 | 归一化 | 9,794 |
| N2 | 无 | 归一化 | 5,057 |

归一化在每个解码状态内独立计算。对历史前缀匹配的候选，从残差中减去加入残差前后集合内 logsumexp 的增量，保持当前模型共享修正后的重复总概率。集合中少于两个候选时不施加残差。L3、L4 只有 F 的共享修正。三组均按验证 NDCG@10 选权重，第 100 轮开始每 5 轮验证，连续 4 次未提高即早停。

队列日志位于 `model/logs/beauty_r2_n12_n2.log`。每组的 `model/logs/beauty_{R2,N12,N2}.log` 记录指标，同名 `.console` 记录逐批进度，`.exit` 为退出码。最佳权重写入 `model/ckpt/beauty_{R2,N12,N2}.pth`。单组训练失败会记录错误并继续下一组。队列退出码为 0 表示三组都完成了测试。

## A、B、C、D、F 五组对比

[六页实验图册](five/Beauty_ABCDF.pdf) 收录[测试集结果](five/overview.png)、[排除历史商品的对照](five/filtering.png)、[验证曲线](five/validation_metrics.png)、[训练损失](five/training_loss.png)、[前缀分组](five/prefix_groups.png)和[验证集消融](five/ablation.png)。所有模型均使用按 ItemID 对齐的 RQ-VAE 编码、种子 2025 和验证集 NDCG@10 最优权重。原日志中 A、B 的推理 batch 为 256，C、D、F 为 80。统一用 80 复评后，验证和测试共 40 项指标与日志的最大绝对差小于 1e-9。

在原评测下，F 的验证集 NDCG@10 最高，测试集 Recall@10 为 0.059742。D 的测试集 NDCG@10 最高，为 0.033436。[用户配对区间](five/paired.csv)只能衡量固定权重下的用户抽样误差。D 与 F 的两项 Top10 指标差异均未排除零。

额外的[排重对照](five/replay.csv)保留每个模型生成的 30 件商品的顺序，剔除用户最近 20 件历史商品后取前 10。验证、测试均未发现目标出现在输入历史中，所有用户排重后都至少还有 10 个候选。测试集 A、D、F 的 Top10 命中人数从 1,227、1,314、1,336 变为 1,334、1,342、1,342。[排重后的配对区间](five/filtered_paired.csv)显示 D 和 F 相对 A 的优势仍有不确定性。这个诊断沿用原权重，无法恢复搜索时被剪掉的商品。

[用户分组](five/groups.csv)中的 `longest_prefix` 是目标与单件历史商品匹配的最大连续前缀长度。[概率诊断](five/gate_stats.csv)给定目标的真实父前缀，用整个词表的概率计算重复概率。三级分支按用户与前三码的组合去重，统计目标前两码下曾出现的分支有多少已无未见商品。以上两项仅用于事后解释。实际排序使用模型自己生成的前缀。[消融](five/valid_ablation.csv)只在验证集推理时关闭指定修正并重新解码。

在仓库根目录的 `tiger` 环境中运行以下命令可以复现分析，已有 CSV 时只需执行最后一行重画图。脚本不会训练或改写模型权重。

```bash
python experiments/beauty_repeat/compare_five.py --device cuda --batch-size 80
python experiments/beauty_repeat/gate_stats_five.py --device cuda
python experiments/beauty_repeat/ablate_prefix.py --device cuda
python experiments/beauty_repeat/plot_five.py
```

## C、D、F 前缀消融

在仓库根目录执行 `bash experiments/beauty_repeat/run_cdf.sh`，脚本先校验对齐后的 SID 文件，再在独立的 `tiger_cdf` 会话中依次从头训练、验证、测试。推理 batch 为 80，训练 batch 为 256，其他设置沿用下方的对齐实验。三组均保留 L1 单标量修正。

| 组别 | 修正方式 | 新增参数 |
|---|---|---:|
| C | L2 区分同前缀和仅跨前缀重复，其他层沿用同层修正 | 645 |
| D | L2、L3 区分同前缀和仅跨前缀重复，其他层沿用同层修正 | 774 |
| F | 每层只修正能与历史商品匹配到当前层的完整前缀 | 516 |

同一候选若在相同和不同父前缀下都出现过，仅用同前缀修正。训练时取真实的已知前缀，推理时取各 beam 已生成的前缀。

用 `tmux attach -t tiger_cdf` 查看进度。总日志为 `model/logs/beauty_cdf.log`，分组日志为 `model/logs/beauty_cdf_{C,D,F}.log`，同名 `.console` 保存逐批输出，`.exit` 保存退出码，0 表示成功。某一组异常退出时仍会继续下一组。最优权重保存在 `model/ckpt/beauty_cdf_{C,D,F}.pth`。

## A、B 对照 · 按 ItemID 对齐后重新训练

在服务器仓库根目录运行 `bash experiments/beauty_repeat/run_tmux.sh`。脚本使用 `~/miniconda3/envs/tiger`，可用 `TIGER_ENV` 指定其他环境。会话 `tiger_aligned` 存在时不会重复启动。脚本检查当前用户的 systemd linger，断开 SSH 后可继续运行。服务器重启会中断训练。

[训练脚本](train.sh) 从原始 SID 和 `item_emb.parquet` 的 ItemID 列生成 `data/Beauty/Beauty_t5_rqvae_aligned.npy`。逐行校验 `aligned[ItemID - 1] == raw[row]`，保留原文件。依次从头训练 TIGER 和四层同层修正模型。两者使用 seed 2025、batch 256、目录约束 beam 30，上限 300 轮。第 100 轮首次验证，此后每 5 轮验证，连续 4 次 NDCG@10 未严格提高就早停。每次选取验证最优权重做最终测试。

- 用 `tmux attach -t tiger_aligned` 查看进度，按 Ctrl+B 再按 D 离开。
- 总日志为 `model/logs/beauty_aligned.log`，结束后 `model/logs/beauty_aligned.exit` 记录退出码，0 表示成功。
- 两组日志分别为 `model/logs/beauty_aligned_baseline.log` 和 `model/logs/beauty_aligned_repeat.log`。同名 `.console` 记录逐批进度，权重在 `model/ckpt/` 下的同名 `.pth`。
- 完成后自动运行 `diagnose.py --aligned` 和 `plot.py --aligned`，结果写入 `experiments/beauty_repeat/aligned/`。当前对齐映射的统计见 [overlap_aligned.csv](overlap_aligned.csv)。

以下内容记录原映射下的历史基线与统计，不能作为对齐后新实验的成绩。

## 原映射的数据与对照

使用本仓库的 Beauty 留一划分，22,363 个用户、12,101 件商品、198,499 条交互。训练集只展开训练序列中的前缀，共 131,410 个样本。验证和测试各有 22,363 个目标。测试目标为每个用户的最后一件商品，输入为之前最近 20 件，左侧补零。逐用户检查过训练、验证、测试三条序列的衔接关系。附件使用了另一份数据和编码，其统计数字不作为本次结果。

主对照采用 [beauty_baseline.log](../../model/logs/beauty_baseline.log) 的最佳权重 `model/ckpt/beauty_sinkhorn_baseline.pth`。原模型在第 166 轮达到最高验证 NDCG@10，随后于第 186 轮早停。按相同的商品目录约束解码，该权重的验证和测试共 8 项指标均复现了原日志。中断的 `beauty_reproduce.log` 未用于模型选择。

## 同层重复是否超出全局流行度的解释范围

对每个用户和层级，统计目标 Token 是否曾在自己历史的同一层出现，每人最多计一次。错配组固定每个目标，遍历其余 22,362 人的历史，合计 500,081,406 个有向配对。用持有每个 Token 的历史用户数减去自身命中数，精确计算错配结果，并用反方向重新计数核验。Lift 为真实重复率除以错配重复率。区间为逐用户删除目标与历史两者的 jackknife 正态近似，未做多重比较校正。

| 层 | 自身命中 | 自身重复率 | 错配重复率 | Lift | 差值及 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|
| L1 | 10,668 | 47.70% | 21.13% | 2.258 | 26.57 [25.92, 27.23] |
| L2 | 1,920 | 8.59% | 3.02% | 2.841 | 5.56 [5.20, 5.93] |
| L3 | 956 | 4.27% | 3.81% | 1.122 | 0.47 [0.20, 0.73] |
| L4 | 723 | 3.23% | 3.20% | 1.011 | 0.04 [−0.19, 0.27] |

完整商品重复人数为零。前三层有超过错配水平的重复，L1 的绝对差最大，L2 的相对倍数最高。L4 的差值区间含零。错配保留了历史长度、目标商品和 Token 的边际分布，仍可能受到时间、人群差异等因素影响。

只统计同层命中且历史中没有任何商品匹配截至该层的完整前缀，L2、L3、L4 的 Lift 分别为 1.210、1.081、1.058。对应差值为 0.51、0.30、0.18 个百分点，最后一个区间包含零。完整前两层匹配的 1,267 人中，有 560 人的最近一次交互属于另一个一级分支。详见 [原始映射统计](overlap_baseline.csv)。

![同层重复率、跨前缀 Lift 与原模型概率偏差](motivation.png)

## 原模型的重复概率偏差

使用真实父前缀做 teacher forcing，取整个词表 softmax 中用户历史同层 Token 的概率之和。测试集四层均值分别为 50.88%、9.22%、5.31%、3.39%，比实际重复率高 3.18、0.63、1.03、0.16 个百分点。验证集也有同向偏差。此处衡量条件概率，不用真实父前缀做推荐排序。[校准数据](calibration.csv) 还给出 10 个等宽分箱的 ECE、Brier 分数，以及在合法子边内重新归一化的辅助诊断。

## 模型与评测

第 k 层历史 Token 集合 Hₖ 只依赖输入历史，忽略 padding，重复出现只记一次。第 1 到 4 层都使用独立标量 gₖ = Wₖhₖ + bₖ。hₖ 为当前解码器最后一层隐藏状态。仅对 Hₖ 中的候选加上 gₖ，允许正负值，无需父前缀匹配。所有新增参数零初始化，模型从 4,590,848 增至 4,591,364 个参数。训练使用原交叉熵，和 T5 一起从头更新。

按完整日志设置种子 2025，Adam 学习率 0.0001，训练和推理 batch 均为 256，beam 为 30。最多 300 轮，新模型从第 100 轮开始每 5 轮验证一次，连续 4 次验证 NDCG@10 未严格提高就早停，只用验证集选择权重。原始 baseline 从第 70 轮起逐轮验证，耐心值为 20。两者的等待跨度均为 20 轮，但候选轮次不同，选择结果可能受影响。两模型的目录约束都在全词表 log-softmax 之后过滤非法路径。加速实现按用户共享编码器注意力的键和值，保留每条 beam 各自的自注意力缓存。对照测试覆盖 Hugging Face 的逐前缀回调及缓存解码。

## 编码与 ItemID 核查

本地 `item_emb.parquet` 有 4,158 行的 ItemID 与从 1 开始的行号不同。用原 Sinkhorn RQ-VAE 权重重新编码，前 3 层按行号匹配 12,101 件，按 ItemID 匹配 7,988 件。主实验沿用已发布在本仓库的原始 SID 映射，两个模型使用完全相同的物品编码。该映射存在语义错位风险，不能把原编码的所有相关性都解释为真实商品语义。原文件未改写。

| 统计所用编码 | L1 Lift | L2 Lift | L3 Lift | L4 Lift |
|---|---:|---:|---:|---:|
| [原 RQ-VAE 映射](overlap_baseline.csv) | 2.258 | 2.841 | 1.122 | 1.011 |
| [按 ItemID 重排 RQ-VAE](overlap_aligned.csv) | 2.626 | 3.300 | 1.197 | 0.984 |
| [本地 RQ-KMeans](overlap_rqkmeans.csv) | 7.727 | 2.111 | 1.498 | 1.042 |

后两行仅用于检验统计现象对编码的敏感性。RQ-KMeans 基于按 ItemID 排序的本地 T5 商品向量，逐层拟合 4 个 256 簇的残差 KMeans，最后一层对同前缀冲突选最近未用码。未使用交互标签或附件中的预生成码。L2 高于 L1 的现象在两种 RQ-VAE 映射中均可见，逐层单调下降仅出现在本次本地 RQ-KMeans 中。
