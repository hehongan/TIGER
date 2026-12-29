#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
mkdir -p work/logs reproduced
stage=${1:-all}
case "$stage" in
  all|download|prepare|rqvae|align|train|infer|evaluate|check|five-seeds|evaluate-five|check-five) ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
run_stage() {
  local step=$1 domain=$2 folder="$PWD/work/data/$2"
  case "$step" in
    download) bash src/download.sh "$domain" ;;
    prepare) python -u src/prepare.py "$domain" ;;
    rqvae)
      local run
      run=$(mktemp -d "$folder/rqvae.XXXXXXXX")
      python -u src/rqvae/main.py --data_path "$folder/item_emb.parquet" --ckpt_dir "$run" \
        --epochs 3000 --batch_size 1024 --num_workers 4 --eval_step 50 \
        --num_emb_list 256 256 256 256 --sk_epsilons 0 0 0 0.003
      cp "$run"/*/best_collision_model.pth "$folder/rqvae.pth" ;;
    align) python -u src/align.py "$domain" "$folder/rqvae.pth" ;;
    train) python -u src/train.py "$domain" ;;
    infer)
      python -u src/generate.py "$domain" valid
      python -u src/generate.py "$domain" test ;;
  esac
}
for domain in Beauty Sports Toys; do
  for step in download prepare rqvae align train infer; do
    if [[ $stage == all || $stage == "$step" ]]; then
      run_stage "$step" "$domain" 2>&1 | tee "work/logs/${domain}_$step.log"
    fi
  done
done
if [[ $stage == five-seeds ]]; then
  # Reuse the standard 2025 run, with one shared split and SID mapping.
  for domain in Beauty Sports Toys; do
    cp "work/data/$domain/test.npz" "work/data/$domain/test_2025.npz"
    for seed in 2023 2024 2026 2027; do
      python -u src/train.py "$domain" --seed "$seed" 2>&1 | tee "work/logs/${domain}_train_$seed.log"
      python -u src/generate.py "$domain" test --seed "$seed" 2>&1 | tee "work/logs/${domain}_test_$seed.log"
    done
  done
fi
if [[ $stage == all || $stage == evaluate || $stage == five-seeds || $stage == evaluate-five ]]; then
  g++ -std=c++17 -O3 -shared -fPIC src/index.cpp -o work/index.so
fi
if [[ $stage == five-seeds || $stage == evaluate-five ]]; then
  python -u src/five_seeds.py reproduced/five_seeds "$PWD/work/index.so" | tee work/logs/five_seeds.log
  python src/plot_auc.py reproduced/five_seeds
fi
if [[ $stage == all || $stage == evaluate ]]; then
  for split in valid test; do
    python -u src/evaluate.py "$split" reproduced "$PWD/work/index.so" | tee "work/logs/$split.log"
  done
  python src/plot_training_decay.py reproduced
fi
if [[ $stage == check ]]; then
  python src/check.py reproduced
fi
if [[ $stage == check-five ]]; then
  python src/check.py reproduced --five-seeds
fi
