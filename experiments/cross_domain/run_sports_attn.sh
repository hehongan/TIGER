#!/usr/bin/env bash
# Sports R1 with L1 candidate-masked attention. Run this script to start tmux.
set -euo pipefail
cd "$(dirname "$0")/../.."
session=tiger_sports_attn
name=Sports_R1_attn
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TIGER_ENV="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}"
export PATH="$TIGER_ENV/bin:$PATH"

case "${1:-start}" in
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Already running in $session"
            exit 0
        fi
        mkdir -p model/logs model/ckpt
        tmux new-session -d -s "$session" -c "$PWD" -e "TIGER_ENV=$TIGER_ENV" \
            "bash experiments/cross_domain/run_sports_attn.sh worker"
        echo "Started $session. See $PWD/model/logs/${name}_queue.log"
        exit 0 ;;
    worker) ;;
    *) echo "Usage: bash experiments/cross_domain/run_sports_attn.sh" >&2; exit 2 ;;
esac

cd model
archive="logs/archive_${name}_$(date +%Y%m%d_%H%M%S)"
for file in logs/"$name".{log,console,exit} "logs/${name}_queue.log" "ckpt/$name.pth"; do
    if [[ -f "$file" ]]; then
        mkdir -p "$archive"
        mv "$file" "$archive/"
    fi
done
exec > >(tee "logs/${name}_queue.log") 2>&1
trap 'rc=$?; echo "$rc" > "logs/$name.exit"; echo "$(date -Is) Exit=$rc"' EXIT
echo "$(date -Is) Checking Sports data, mask, decoding and GPU memory"
sha256sum -c ../data/Sports/verified.sha256
python ../experiments/beauty_repeat/test_repeat.py -v
python -u ../experiments/beauty_repeat/check_vram.py --sports_attn

cmd=(python -u main.py --dataset_path ../data/Sports --code_path ../data/Sports/Sports_t5_rqvae_aligned.npy
    --seed 2025 --batch_size 256 --infer_size 80 --beam_size 30 --catalog_beam --lr 0.0001
    --first_validation_epoch 100 --validation_every 5 --early_stop 4 --num_epochs 300
    --log_path "./logs/$name.log" --save_path "./ckpt/$name.pth"
    --repeat_levels 1 2 3 4 --prefix_only --shared_gates all
    --token_residual --residual_levels 1 --residual_features attn)
echo "$(date -Is) Training $name from scratch"
printf '%q ' "${cmd[@]}"; echo
"${cmd[@]}" > "logs/$name.console" 2>&1
[[ $(grep -c 'Test Dataset:' "logs/$name.log") == 2 ]]
tail -2 "logs/$name.log"
