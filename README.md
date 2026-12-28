# TIGER
## 复现 TIGER（Beauty）

本分支只使用[物品语义 ID](data/Beauty/Beauty_t5_rqvae.npy)，无需重新训练 RQ-VAE。按下文 Step 1 用 [data/process.ipynb](data/process.ipynb) 生成 `data/Beauty/{train,valid,test}.parquet`，并保持物品编号与随附编码一致。
```
Beauty_metadata.json
        ↓ sentence-t5-base
item_emb.parquet
        ↓ RQ-VAE 训练
        ↓ Sinkhorn 冲突重分配
Beauty_t5_rqvae.npy
```

在 CUDA 环境中从仓库根目录运行、让命令在后台运行：

```bash
tmux attach -t tiger
conda activate tiger

cd model
python main.py --num_epochs 300 --early_stop 4 --seed 2025 --beam_size 30 \
  --code_path ../data/Beauty/Beauty_t5_rqvae.npy --infer_size 256 \
  --log_path ./logs/beauty_reproduce.log --save_path ./ckpt/beauty_reproduce.pth
```

从第 100 轮起每 5 轮验证一次，连续 4 次验证（20 轮）NDCG@10 未提升时早停。验证和测试使用无约束的 beam search（beam size 30），最终测试验证集 NDCG@10 最高的模型。验证安排和解码方式与原始日志不同，评估指标和早停轮次可能变化。

TIGER baseline结果(model/logs/beauty_baseline.log)：

| 指标 | 数值 |
| --- | ---: |
| Recall@5 | 0.03626525958055717 |
| Recall@10 | 0.055940616196395836 |
| NDCG@5 | 0.024529433208315125 |
| NDCG@10 | 0.030837866976708594 |

## Beauty 同层 Token 重复修正

[修正 ItemID 映射后的双模型实验](experiments/beauty_repeat/README.md) 在服务器仓库根目录用 `bash experiments/beauty_repeat/run_tmux.sh` 启动。后台会话 `tiger_aligned` 依次训练原 TIGER 和四层修正模型。两者共用修正后的编码和目录约束解码，从第 100 轮起每 5 轮验证，连续 4 次无提升早停。上表为旧映射下的历史成绩。

## TIGER 基线（A）五种子汇总（Mean ± Std）

| 数据集 | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Beauty | 0.03669 ± 0.00049 | 0.02443 ± 0.00072 | 0.05703 ± 0.00071 | 0.03097 ± 0.00066 |
| Sports | 0.02110 ± 0.00061 | 0.01345 ± 0.00054 | 0.03399 ± 0.00083 | 0.01758 ± 0.00060 |
| Toys | 0.03275 ± 0.00099 | 0.02163 ± 0.00071 | 0.05166 ± 0.00090 | 0.02770 ± 0.00062 |
