# TIGER
This is an Unofficial Pytorch Implementation for the paper:

>[Recommender Systems with Generative Retrieval](https://arxiv.org/pdf/2305.05065)

# Model Architecture
![Overview of TIGER](image.png "TIGER")

## 复现 TIGER（Beauty）

本分支只使用[物品语义 ID](data/Beauty/Beauty_t5_rqvae.npy)，无需重新训练 RQ-VAE。按下文 Step 1 用 [data/process.ipynb](data/process.ipynb) 生成 `data/Beauty/{train,valid,test}.parquet`，并保持物品编号与随附编码一致。

在 CUDA 环境中从仓库根目录运行：

```bash
python -m pip install -r requirements.txt
cd model
python main.py --num_epochs 300 --early_stop 4 --seed 2025 --beam_size 30 \
  --code_path ../data/Beauty/Beauty_t5_rqvae.npy --infer_size 256 \
  --log_path ./logs/beauty_reproduce.log --save_path ./ckpt/beauty_reproduce.pth
```

从第 100 轮起每 5 轮验证一次，连续 4 次验证（20 轮）NDCG@10 未提升时早停。验证和测试使用无约束的 beam search（beam size 30），最终测试验证集 NDCG@10 最高的模型。验证安排和解码方式与原始日志不同，评估指标和早停轮次可能变化。

如只核对前两轮，在 `model/` 下运行 `python main.py --num_epochs 2 --log_path ./logs/beauty_check.log`。程序会跳过测试。[原始日志](model/logs/beauty_baseline.log)的前两轮 loss 依次为 `6.164806758383369` 和 `5.347186124742263`。

# Data Preprocess

Step 1: Decompress the downloaded 5-core reviews and metadata from [Amazon Review 2014](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html), which are in the format `reviews_Beauty_5.json.gz` and `meta_Beauty.json.gz`. Use the command provided in the `TIGER/data/process.ipynb` file to perform the decompression.

Step 2: Use `main.py` in `TIGER/rqvae` folder to train a rqvae model using semantic embeddings obtained in Step 1.

Step 3: Use `generate_code.py` in `TIGER/rqvae` folder to select the best model to generate discrete code for semantic embeddings in Step 1 and padding at the last position to resolve duplicate codes.

# Train a T5 encoder-decoder model

Use `main.py` in `TIGER/model` folder to train a T5 encoder-decoder model with semantic code.

# Experimental Results
<table>
  <tr>
    <th rowspan="2">Metric</th>
    <th colspan="2">Beauty</th>
    <th colspan="2">Sports</th>
    <th colspan="2">Toys</th>
  </tr>
  <tr>
    <th>Ours</th>
    <th>Paper</th>
    <th>Ours</th>
    <th>Paper</th>
    <th>Ours</th>
    <th>Paper</th>
  </tr>
  <tr>
    <td>Recall@5</td>
    <td>0.0392</td>
    <td>0.0454</td>
    <td>0.0233</td>
    <td>0.0264</td>
    <td>0.0396</td>
    <td>0.0521</td>
  </tr>
  <tr>
    <td>Recall@10</td>
    <td>0.0594</td>
    <td>0.0648</td>
    <td>0.0379</td>
    <td>0.0400</td>
    <td>0.0577</td>
    <td>0.0712</td>
  </tr>
  <tr>
    <td>NDCG@5</td>
    <td>0.0257</td>
    <td>0.0321</td>
    <td>0.0150</td>
    <td>0.0181</td>
    <td>0.0270</td>
    <td>0.0371</td>
  </tr>
  <tr>
    <td>NDCG@10</td>
    <td>0.0321</td>
    <td>0.0384</td>
    <td>0.0197</td>
    <td>0.0225</td>
    <td>0.0328</td>
    <td>0.0432</td>
  </tr>
</table>



# References
[Recommender Systems with Generative Retrieval](https://arxiv.org/pdf/2305.05065)

[Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10597986)
