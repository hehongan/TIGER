#!/usr/bin/env bash
# Run from any directory. Use existing verified inputs only. No download or RQ-VAE training.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
logs="$root/model/logs"
session=tiger_sports_toys_f
base="$logs/sports_toys_f"
export PATH="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}/bin:$PATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$logs" model/ckpt
case "${1:-start}" in
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "$session already active"; exit 0
        fi
        if [[ $(loginctl show-user "$(id -un)" -p Linger --value) != yes ]]; then
            loginctl --no-ask-password enable-linger "$(id -un)"
        fi
        tmux new-session -d -s "$session" -c "$root" -e "TIGER_ENV=${TIGER_ENV:-$HOME/miniconda3/envs/tiger}" \
            "bash experiments/cross_domain/run_f.sh worker"
        echo "Started $session. Follow $base.log"
        exit 0 ;;
    worker) ;;
    *) exit 2 ;;
esac

stamp=$(date +%Y%m%d_%H%M%S)
archive="$logs/archive_sports_toys_f_$stamp"
for name in sports_toys_f {Sports,Toys}_F; do
    for file in "$logs/$name".{log,console,exit} "model/ckpt/$name.pth"; do
        if [[ -f "$file" ]]; then
            mkdir -p "$archive"
            mv "$file" "$archive/"
        fi
    done
done
exec > >(tee "$base.log") 2>&1
trap 'rc=$?; echo "$rc" > "$base.exit"; echo "$(date -Is) Queue exit=$rc"' EXIT
echo "$(date -Is) Sports F -> Toys F"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python "$root/experiments/beauty_repeat/test_repeat.py" -v
wait_for_gpu() {
    while (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 5120 )); do
        echo "$(date -Is) Waiting for 5 GiB free GPU memory"
        sleep 60
    done
}

train() {
    local domain=$1 name="${1}_F" data="../data/$1"
    cd "$root/model"
    wait_for_gpu
    sha256sum -c "$data/verified.sha256"
    local cmd=(python -u main.py --dataset_path "$data" --code_path "$data/${domain}_t5_rqvae_aligned.npy"
        --seed 2025 --batch_size 256 --infer_size 80 --beam_size 30 --catalog_beam --lr 0.0001
        --first_validation_epoch 100 --validation_every 5 --early_stop 4 --num_epochs 300
        --log_path "./logs/$name.log" --save_path "./ckpt/$name.pth"
        --repeat_levels 1 2 3 4 --prefix_only)
    echo "$(date -Is) Starting $name"
    printf '%q ' "${cmd[@]}"; echo
    touch "logs/$name.log"
    "${cmd[@]}" > "logs/$name.console" 2>&1 &
    local pid=$! rc=0
    tail --pid="$pid" -n +1 -f "logs/$name.log" &
    local watcher=$!
    wait "$pid" || rc=$?
    wait "$watcher" || true
    if (( rc == 0 )) && [[ $(grep -c 'Test Dataset:' "logs/$name.log") != 2 ]]; then rc=1; fi
    echo "$rc" > "logs/$name.exit"
    echo "$(date -Is) Finished $name exit=$rc"
    return "$rc"
}

# F has no token residual. Never overwrite the A/R1 checkpoints.
failed=0
for domain in Sports Toys; do
    set +e
    (set -e; train "$domain")
    rc=$?
    set -e
    if (( rc )); then
        echo "$rc" > "$logs/${domain}_F.exit"
        echo "$domain F failed with exit $rc. Check the checksum and model log."
        failed=1
    fi
done
exit "$failed"
