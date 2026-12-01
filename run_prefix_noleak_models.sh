#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/hha/TIGER
RUN_LOG="$ROOT/all_prefix_noleak_models.log"
RUN_STATUS="$ROOT/all_prefix_noleak_models.status"
STEP="初始化"

echo "RUNNING" > "$RUN_STATUS"
exec > >(tee "$RUN_LOG") 2>&1

finish() {
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "SUCCESS: 全部可见前缀 SID 和滑动窗口模型训练完成" | tee "$RUN_STATUS"
    else
        echo "FAILED: $STEP，退出码 $rc" | tee "$RUN_STATUS"
    fi
}
trap finish EXIT

source /home/hha/miniconda3/etc/profile.d/conda.sh
conda activate tiger

STEP="使用全部可见历史构建 train/valid/test 用户向量"
echo "===== $STEP ====="
cd "$ROOT"
python data/build_user_embeddings.py
echo "DONE: $STEP"

STEP="使用无泄漏的全部训练前缀向量训练用户 RQ-VAE"
echo "===== $STEP ====="
cd "$ROOT/rqvae"
python main.py \
  --data_path ../data/Beauty/user_train_all_prefix_emb.parquet \
  --ckpt_dir ./ckpt/Beauty_user_all_prefix_noleak4 \
  --num_emb_list 256 256 256 256 \
  --sk_epsilons 0 0 0 0
echo "DONE: $STEP"

USER_CKPT=$(find ./ckpt/Beauty_user_all_prefix_noleak4 -name best_loss_model.pth \
  -printf '%T@ %p\n' | sort -nr | sed -n '1{s/^[^ ]* //;p;}')
if [ -z "$USER_CKPT" ]; then
  echo "未找到用户 RQ-VAE checkpoint" >&2
  exit 1
fi
echo "使用用户 RQ-VAE checkpoint: $USER_CKPT"

STEP="用同一冻结 RQ-VAE 编码全部可见前缀"
echo "===== $STEP ====="
python generate_code.py \
  --checkpoint "$USER_CKPT" \
  --data_path ../data/Beauty/user_train_all_prefix_emb.parquet \
  --output_file ../data/Beauty/Beauty_user_train_all_prefix_noleak_rqvae.npy \
  --collision_strategy none
python generate_code.py \
  --checkpoint "$USER_CKPT" \
  --data_path ../data/Beauty/user_valid_all_history_emb.parquet \
  --output_file ../data/Beauty/Beauty_user_valid_all_history_noleak_rqvae.npy \
  --collision_strategy none
python generate_code.py \
  --checkpoint "$USER_CKPT" \
  --data_path ../data/Beauty/user_test_all_history_emb.parquet \
  --output_file ../data/Beauty/Beauty_user_test_all_history_noleak_rqvae.npy \
  --collision_strategy none
echo "DONE: $STEP"

cd "$ROOT/model"
mkdir -p logs ckpt

# STEP="训练滑动窗口 baseline"
# echo "===== $STEP ====="
# python main.py \
#   --code_path ../data/Beauty/Beauty_t5_rqvae.npy \
#   --infer_size 90 \
#   --log_path ./logs/beauty_all_prefix_noleak_baseline.log \
#   --save_path ./ckpt/beauty_all_prefix_noleak_baseline.pth
# echo "DONE: $STEP"

STEP="训练全部可见前缀用户 SID 版本"
echo "===== $STEP ====="
python main.py \
  --code_path ../data/Beauty/Beauty_t5_rqvae.npy \
  --train_user_code_path ../data/Beauty/Beauty_user_train_all_prefix_noleak_rqvae.npy \
  --valid_user_code_path ../data/Beauty/Beauty_user_valid_all_history_noleak_rqvae.npy \
  --test_user_code_path ../data/Beauty/Beauty_user_test_all_history_noleak_rqvae.npy \
  --infer_size 90 \
  --log_path ./logs/beauty_all_prefix_noleak_user_sid.log \
  --save_path ./ckpt/beauty_all_prefix_noleak_user_sid.pth
echo "DONE: $STEP"
