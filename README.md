# BiDecayRec 复现实验

BiDecayRec 对 TIGER 生成的候选重新排序。当前用户和其他用户各取最近 20 个历史物品，两个距离分别衰减。下文主表和动机图共用五个随机种子生成的候选集。

请从项目根目录运行。项目独立于原工程，不含数据集、候选池、商品编码或模型权重。首次执行会从 Stanford 下载 Amazon 2014 原始文件，从 Hugging Face 获取 sentence-transformers/sentence-t5-base，并在本地训练 RQ-VAE 和 TIGER。复现需要联网、Linux、Python 3.10、Bash、支持 CUDA 12.1 的 NVIDIA 驱动和 GPU、g++（支持 C++17）、curl、gzip、flock 和 fuser。原实验使用 Ubuntu 22.04、RTX 3090 和 g++ 11.4。

## 复现主实验

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available()"
bash src/run.sh all
bash src/run.sh five-seeds
```

第一条脚本命令完成三个数据集的预处理、SID 对齐、种子 2025 的训练、推理和单种子评估。第二条复用 2025 的候选和同一份 SID，补跑 2023、2024、2026、2027，汇总主表、配对检验和 AUC 曲线。只需要单种子结果时运行第一条即可。

已有候选集时，直接运行 `bash src/run.sh evaluate-five`，无需重新训练或推理。每个 `work/data/<域名>/` 下需有 `train.npz`（用户边界 `offsets` 和物品 `items`）、`valid.npz`（`targets`）和 `test_2023.npz` 至 `test_2027.npz`（`beams` 和 `targets`，用户顺序一致）。结果保存在 `reproduced/five_seeds/`，日志在 `work/logs/`。

## 分步运行

以下命令可替代 `bash src/run.sh all`。每条处理全部三个数据集，后续阶段依赖前序产物。

```bash
bash src/run.sh download
bash src/run.sh prepare
bash src/run.sh rqvae
bash src/run.sh align
bash src/run.sh train
bash src/run.sh infer
bash src/run.sh evaluate
```

1. 取 [Amazon Reviews 2014](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/index_2014.html) 的 Beauty、Sports_and_Outdoors、Toys_and_Games。若下载中断，可自行将每个类别的 `reviews_<类别>_5.json.gz` 和 `meta_<类别>.json.gz` 放在 `work/data/`。下载脚本复用已有且通过 gzip 校验的文件。预训练文本模型可预先放到 `~/.cache/torch/sentence_transformers/sentence-transformers_sentence-t5-base/`。
2. 顺序读取每个压缩文件的全部评论，按首次出现顺序为用户和商品从 1 编号。Beauty、Sports、Toys 分别包含 198,502、296,337、167,597 条交互。脚本核对用户数、商品数、交互总数和 5-core 条件。用户内按时间升序，同时间保持原顺序。最后两项分别为验证、测试目标。测试历史含验证项，训练转移索引不含两项。提取标题、价格、销售排名、品牌和类别，编码为 768 维向量。
3. RQ-VAE 使用种子 2024、四层各 256 个码字、批量 1024，训练 3000 轮，每 50 轮检查碰撞率。用碰撞率最低的检查点生成四层 SID，末层用 Sinkhorn 分配并处理残留冲突。通过 ASIN 将每个向量的编码写回 ItemID−1 行，检查唯一性、双向映射和划分连续性。
4. TIGER 采用四层编码器和四层解码器，隐藏维度 128。取最近 20 项，使用所有训练前缀预测下一商品的四个码字。Adam 学习率 0.0001，批量 256，最多 300 轮。从第 100 轮起每 5 轮验证，连续 4 次 NDCG@10 未提升时停止。种子 2025 在 Beauty、Sports、Toys 的最佳轮次依次为 160、175、150，重训按实际验证表现选择。可在 align 后执行 `python src/train.py Toys --smoke` 做单批训练和验证，不保存权重。
5. 以批量 64 生成 30 个有序候选。按完整词表计算对数概率，再用合法 SID 前缀约束解码。每个种子内，所有方法使用同一候选集。原始 TIGER 以外的方法都先屏蔽当前用户最近 20 项中已出现的商品。
6. BiDecayRec 从当前用户**最近 20 个已观察物品**中取源物品，并在每位其他用户**最近 20 个训练物品**中查找从源物品到候选的有向转移。短序列保留全部。测试时当前用户历史可含验证项，其他用户的索引始终排除验证项和测试项。其他用户侧的窗口只限制转移证据，不删除 TIGER 的训练样本。

每条转移的权重为 $\gamma_c^a\gamma_t^b$。为单独比较历史窗口的影响，五个种子沿用原验证设置，当前用户侧 $\gamma_c=0.5$，其他用户侧 $\gamma_t$ 在 Beauty、Sports、Toys 上依次为 0.85、0.85、0.80，融合权重 $\lambda=8$。PAS window 和 PAIR reranker 保留各自的转移统计规则及原融合权重，详见 [方法说明](method.md)。

## AUC 动机实验

交互距离越短，转移次数越能区分真实目标与其他候选吗？我们只考察过滤后真实目标仍在候选集中的用户。固定一侧距离，汇总另一侧窗口内所有距离的转移次数。每次转移计 1 票，不使用衰减、TIGER 排名或重排结果。

- **当前用户侧距离 $a$（0–19）** 为源物品后面已发生的交互数。最近一次交互对应 $a=0$。
- **其他用户侧距离 $b$（0–18）** 为其他用户训练历史中源物品与候选物品之间的交互数。相邻时 $b=0$。两个端点都在 20 项窗口内，最多间隔 18 项。

在距离 $d$ 下，将用户 $u$ 的真实目标与其余 $M_u$ 个候选逐一比较。真实目标票数更高记 1 分，平票记 0.5 分，更低记 0 分。若该距离下所有候选均无转移证据，则全部平票。记胜出和平票次数为 $W_u(d)$ 和 $T_u(d)$，在有效用户集合 $U$ 上等权平均。

$$
\mathrm{AUC}(d)=\frac{1}{|U|}\sum_{u\in U}\frac{W_u(d)+0.5\,T_u(d)}{M_u}
$$

![两侧各取最近 20 项时的用户平均 AUC，左图为当前用户侧距离 0–19，右图为其他用户侧距离 0–18](docs/figures/auc_by_gap.png)

实线为五种子均值，阴影为 ±1 个样本标准差，虚线为随机判别水平 0.5。

三个数据集、五个种子、两个方向共 30 条曲线均在距离 0 达到最高 AUC，随后整体下降。当前用户侧通常下降更快。以 Beauty 为例，距离从 0 增至 5 时，当前用户侧 AUC 从 0.6668 降至 0.5426，其他用户侧从 0.6565 降至 0.5731。这支持为两侧分别设置衰减系数。远距离证据稀疏也会增加平票，仅凭曲线无法确定最优衰减函数。

## 五种子主实验

表中为测试集均值 ± 样本标准差（2023–2027）。相对提升按未舍入的均值计算。

| 方法 | Beauty Recall@10 | Beauty NDCG@10 | Sports Recall@10 | Sports NDCG@10 | Toys Recall@10 | Toys NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TIGER | 0.05703 ± 0.00071 | 0.03097 ± 0.00066 | 0.03399 ± 0.00083 | 0.01758 ± 0.00060 | 0.05166 ± 0.00090 | 0.02770 ± 0.00062 |
| Filtered TIGER | 0.06149 ± 0.00082 | 0.03429 ± 0.00057 | 0.03566 ± 0.00079 | 0.01902 ± 0.00065 | 0.05618 ± 0.00087 | 0.03203 ± 0.00079 |
| PAS window | 0.06904 ± 0.00083 | 0.03998 ± 0.00065 | 0.04223 ± 0.00053 | 0.02435 ± 0.00037 | 0.06577 ± 0.00081 | 0.04100 ± 0.00073 |
| PAIR reranker | 0.06833 ± 0.00096 | 0.04111 ± 0.00067 | 0.03986 ± 0.00087 | 0.02321 ± 0.00051 | 0.06421 ± 0.00123 | 0.04190 ± 0.00093 |
| **BiDecayRec** | **0.07213 ± 0.00120** | **0.04308 ± 0.00084** | **0.04332 ± 0.00074** | **0.02573 ± 0.00051** | **0.06887 ± 0.00145** | **0.04508 ± 0.00099** |
| **相对最强基线提升** | **+4.47%** | **+4.79%** | **+2.57%** | **+5.66%** | **+4.71%** | **+7.59%** |
| **相对 Filtered TIGER 提升** | **+17.29%** | **+25.63%** | **+21.47%** | **+35.28%** | **+22.59%** | **+40.74%** |

## 显著性检验

在每个数据集上，按指标选取五种子均值最高的基线。将同一随机种子下的两种方法配对，进行双侧配对 t 检验（5 对，4 个自由度），再对六项检验统一做 Holm 校正。

| 数据集 | 指标 | 最强基线 | 基线均值 | BiDecayRec 均值 | 相对提升 | p 值 | Holm 校正后 p 值 |
|---|---|---|---:|---:|---:|---:|---:|
| Beauty | Recall@10 | PAS window | 0.06904 | **0.07213** | +4.47% | 0.000190 | 0.000950 |
| Beauty | NDCG@10 | PAIR reranker | 0.04111 | **0.04308** | +4.79% | 0.000795 | 0.002385 |
| Sports | Recall@10 | PAS window | 0.04223 | **0.04332** | +2.57% | 0.008506 | 0.008506 |
| Sports | NDCG@10 | PAS window | 0.02435 | **0.02573** | +5.66% | 0.000271 | 0.001083 |
| Toys | Recall@10 | PAS window | 0.06577 | **0.06887** | +4.71% | 0.002103 | 0.004206 |
| Toys | NDCG@10 | PAIR reranker | 0.04190 | **0.04508** | +7.59% | 0.000059 | 0.000354 |

六项比较中，BiDecayRec 在五个种子下均优于对应的最强基线，Holm 校正后均达到统计显著性（p < 0.01）。

## 五种子消融实验

沿用主实验的候选集和两侧各 20 项的历史窗口，固定当前用户侧衰减系数为 0.5、融合权重为 8，各组不重新调参。表中为测试集 NDCG@10 的五种子均值，提升均相对上一步计算。

| 转移范围与衰减方式 | Beauty | Sports | Toys |
|---|---:|---:|---:|
| ① 仅相邻转移，仅当前用户侧衰减 | 0.040743 | 0.023224 | 0.041988 |
| ② 全部转移，仅当前用户侧衰减 | 0.042740 | 0.025731 | 0.044843 |
| ③ 全部转移，双侧衰减（BiDecayRec） | **0.043082** | **0.025732** | **0.045081** |
| ② 相对 ① 加入非相邻转移 | +4.90% | +10.80% | +6.80% |
| ③ 相对 ② 加入其他用户侧衰减 | +0.80% | +0.004% | +0.53% |

加入非相邻转移后，三个数据集的 15 组实验中 NDCG@10 均有提升。进一步加入其他用户侧衰减后，平均增益较小。双侧与仅当前用户侧衰减的对比中，三个数据集的 Recall@10 和 NDCG@10 共六项配对检验经 Holm 校正后均未达到 0.05 显著性水平。

## 结果核对

[五种子结果](results/window20/five_seeds/)包含[逐种子指标](results/window20/five_seeds/main_seeds.csv)、[均值与标准差](results/window20/five_seeds/main_summary.csv)、[配对检验](results/window20/five_seeds/paired_t.csv)、[逐种子 AUC](results/window20/five_seeds/auc_seeds.csv) 和 [AUC 汇总](results/window20/five_seeds/auc_summary.csv)。运行 `bash src/run.sh check-five` 可与 `reproduced/five_seeds/` 逐项核对。

[种子 2025 的单次运行结果](results/window20/)可用 `bash src/run.sh check` 与 `reproduced/` 核对。

| 文件 | 对应内容 |
|---|---|
| table1_main.csv | 五种方法的测试 Recall@10、NDCG@10，记作 R10、N10 |
| table2_data.csv | 完整数据的用户、商品、交互和同时间戳统计 |
| table3_ablation.csv | 固定融合权重 8 的四组消融 |
| table4_selection.csv | 主方法固定参数和对照方法验证选参结果 |
| paired_ndcg.csv | 与仅保留当前用户侧衰减的方案逐用户比较，区别于上文的五种子检验 |
| validation_grid.csv | 验证集敏感性分析，曲线输出到 `reproduced/figure2.pdf`，不覆盖主表固定参数 |
| test_ranks.npz | 27 组逐用户前十排名，0 表示未命中 |

`paper.pdf`、`latex/` 和 `results/` 根目录的单种子表格及原始日志保留论文归档版本。当前双侧 20 项实验单独保存在 `results/window20/`。训练和评估均不读取归档结果。重新训练可能因浮点计算、聚类初始化、GPU 算子或预训练模型版本产生差异。基线代码许可见 [LICENSE](src/generator/LICENSE)。
