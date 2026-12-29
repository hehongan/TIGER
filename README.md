# BiDecayRec 复现实验

解压后从根目录运行。项目独立于原工程，不含数据集、候选池、商品编码或模型权重。首次执行会从 Stanford 下载 Amazon 2014 原始文件，从 Hugging Face 获取 sentence-transformers/sentence-t5-base，并在本地训练 RQ-VAE 和 TIGER。复现需要联网、Linux、Python 3.10、Bash、支持 CUDA 12.1 的 NVIDIA 驱动和 GPU、g++（支持 C++17）、curl、gzip、flock 和 fuser。原实验使用 Ubuntu 22.04、RTX 3090 和 g++ 11.4。

## 一键运行

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available()"
bash src/run.sh all
```

脚本依次处理 Beauty、Sports、Toys，最后统一在验证集选参，再评估测试集。中间数据和检查点在 `work/data/<域名>/`，日志在 `work/logs/`，新结果在 `reproduced/`。重新运行同一阶段会更新对应输出。已有实验结果在 `results/`，训练和评估均不读取它们。

## 分步运行

以下命令可替代一键运行。每条处理全部三个数据集，后续阶段依赖前序产物。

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
4. TIGER 使用种子 2025、四层编码器和四层解码器、隐藏维度 128。取最近 20 项，使用所有训练前缀预测下一商品的四个码字。Adam 学习率 0.0001，批量 256，最多 300 轮。从第 100 轮起每 5 轮验证，连续 4 次 NDCG@10 未提升时停止。Beauty、Sports、Toys 的最佳轮次依次为 160、175、150，重训按实际验证表现选择。可在 align 后执行 `python src/train.py Toys --smoke` 做单批训练和验证，不保存权重。
5. 加载最佳权重，按完整词表计算对数概率，再约束到有效 SID 前缀。以批量 64 生成每位用户的 30 个有序候选。生成时不依赖评估目标。随后编译 `src/index.cpp`，由 `src/rerank.py` 提取其他用户的有向转移、打分。主方法固定当前侧系数 0.5、融合权重 8，按验证集 NDCG@10 选出的训练侧系数依次为 0.85、0.85、0.80。参数网格和评价见 `src/evaluate.py`，方法和对照说明见 `method.md`。

## AUC 动机实验

交互距离越短，历史转移次数越能区分真实目标与其他候选吗？我们从 TIGER 的 30 个候选中移除用户最近 20 次交互过的商品，仅评估真实目标仍在候选集中的用户。每个候选的分数为其他用户训练历史中从源商品到该候选的有向转移次数，不加衰减，不融合 TIGER 排名，也不重排。

- **当前侧距离 $a$** 为源商品之后已发生的交互数。固定 $a$ 时，统计训练轨迹中所有间隔的转移。
- **训练侧距离 $b$** 为训练轨迹中源商品与候选之间的交互数。固定 $b$ 时，统计当前用户最近 20 项中所有源商品的转移。

对每个距离 $d$，把用户 $u$ 的真实目标与其余 $M_u$ 个候选逐一比较。真实目标的转移次数更高记 1 分，平票记 0.5 分，更低记 0 分。设胜出和平票的次数分别为 $W_u(d)$ 和 $T_u(d)$，在有效用户集合 $U$ 上取平均。

$$
\mathrm{AUC}(d)=\frac{1}{|U|}\sum_{u\in U}\frac{W_u(d)+0.5\,T_u(d)}{M_u}
$$

![Beauty、Sports、Toys 上当前侧和训练侧距离从 0 到 19 的用户平均 AUC 曲线](docs/figures/auc_by_gap.png)

两图均逐点展示距离 0–19。实线为五个随机种子（2023–2027）的均值，阴影为 ±1 个样本标准差，虚线为随机判别水平 0.5。

三个数据集的两个方向均在距离 0 时取得最高 AUC，随后整体下降。当前侧下降更快，例如 Beauty 在距离 5 时，当前侧 AUC 为 0.5410，训练侧仍为 0.5737。这支持为两侧分别设置衰减系数。远距离证据稀疏也会增加平票，使 AUC 趋近 0.5，因此曲线本身无法确定最优衰减函数。

## 结果核对

| 方法（五种子均值 ± 标准差） | Beauty Recall@10 | Beauty NDCG@10 | Sports Recall@10 | Sports NDCG@10 | Toys Recall@10 | Toys NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TIGER | 0.05703 ± 0.00071 | 0.03097 ± 0.00066 | 0.03399 ± 0.00083 | 0.01758 ± 0.00060 | 0.05166 ± 0.00090 | 0.02770 ± 0.00062 |
| Filtered TIGER | 0.06149 ± 0.00082 | 0.03429 ± 0.00057 | 0.03566 ± 0.00079 | 0.01902 ± 0.00065 | 0.05618 ± 0.00087 | 0.03203 ± 0.00079 |
| PAS window | 0.06904 ± 0.00083 | 0.03998 ± 0.00065 | 0.04223 ± 0.00053 | 0.02435 ± 0.00037 | 0.06577 ± 0.00081 | 0.04100 ± 0.00073 |
| PAIR reranker | 0.06833 ± 0.00096 | 0.04111 ± 0.00067 | 0.03986 ± 0.00087 | 0.02321 ± 0.00051 | 0.06421 ± 0.00123 | 0.04190 ± 0.00093 |
| **BiDecayRec** | **0.07182 ± 0.00118** | **0.04280 ± 0.00080** | **0.04335 ± 0.00076** | **0.02568 ± 0.00055** | **0.06921 ± 0.00092** | **0.04524 ± 0.00089** |
| **相对次优提升** | **+4.03%** | **+4.09%** | **+2.65%** | **+5.47%** | **+5.23%** | **+7.96%** |
| **相对 Filtered TIGER 提升** | **+16.80%** | **+24.80%** | **+21.57%** | **+35.03%** | **+23.20%** | **+41.23%** |

**BiDecayRec 与各指标最强基线的双侧配对 t 检验（随机种子 2023–2027）**

| 数据集 | 指标 | 最强基线 | 基线均值 | BiDecayRec 均值 | 相对提升 | p 值 | Holm 校正后 p 值 |
|---|---|---|---:|---:|---:|---:|---:|
| Beauty | Recall@10 | PAS window | 0.06904 | **0.07182** | +4.03% | 0.000575 | 0.002268 |
| Beauty | NDCG@10 | PAIR reranker | 0.04111 | **0.04280** | +4.09% | 0.000567 | 0.002268 |
| Sports | Recall@10 | PAS window | 0.04223 | **0.04335** | +2.65% | 0.003986 | 0.003986 |
| Sports | NDCG@10 | PAS window | 0.02435 | **0.02568** | +5.47% | 0.000749 | 0.002268 |
| Toys | Recall@10 | PAS window | 0.06577 | **0.06921** | +5.23% | 0.000052 | 0.000289 |
| Toys | NDCG@10 | PAIR reranker | 0.04190 | **0.04524** | +7.96% | 0.000048 | 0.000289 |

BiDecayRec 在五个种子下均优于各项指标对应的最强基线，六项提升经 Holm 多重比较校正后仍均达到统计显著性（p < 0.01）。

以下文件位于 `results/`，重新运行后可在 `reproduced/` 查看对应输出。

| 文件 | 对应内容 |
|---|---|
| table1_main.csv | 五种方法的测试 Recall@10、NDCG@10，记作 R10、N10 |
| table2_data.csv | 用户、商品、交互和同时间戳统计 |
| table3_ablation.csv | 固定融合权重 8 的四组消融 |
| table4_selection.csv | 验证选参。PAIR 融合权重为 2、4、4，当前侧单独选参时为 4、8、4。独立训练侧对照的系数为 0.5 |
| paired_ndcg.csv | 相对过滤后基线的增幅及与单独选参的当前侧方案的配对区间 |
| validation_grid.csv | 验证扫描。图 2 由脚本选取 BiDecayRec 且融合权重为 8 的行生成，输出 figure2.pdf |
| test_ranks.npz | 各方法逐用户前十排名，0 表示未命中。Current 为表 3 固定权重对照，Current-side_only 为单独选参的对照 |

可运行 `bash src/run.sh check` 严格比较归档的六份 CSV 和 27 组逐用户排名。该命令仅用于核对。浮点运算、聚类初始化、GPU 算子和预训练文本模型版本的差异可能改变离散 SID 及后续训练轨迹。重新训练不保证逐位一致。可先检查表 2 和 SID 对齐日志，再比较验证曲线及测试指标。`results/logs/` 包含三个数据集的 TIGER 训练日志（`*_A.log`）、数据核对记录（`preprocessing.log`）、Beauty 的验证与测试原始输出以及三域统一复评日志（`valid.log`、`test.log`）。沿用的基线代码许可见 `src/generator/LICENSE`。
