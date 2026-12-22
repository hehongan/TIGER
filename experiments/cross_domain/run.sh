#!/usr/bin/env bash
# Run from any directory. Only the dataset preparation and model outputs are local.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
here="$root/experiments/cross_domain"
logs="$root/model/logs"
session=tiger_sports_toys
base="$logs/sports_toys"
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
            "bash experiments/cross_domain/run.sh worker"
        echo "Started $session. Follow $base.log"
        exit 0 ;;
    worker) ;;
    *) exit 2 ;;
esac

stamp=$(date +%Y%m%d_%H%M%S)
archive="$logs/archive_sports_toys_$stamp"
for name in sports_toys {Sports,Toys}_{prepare,rqvae,A,R1}; do
    for file in "$logs/$name".{log,console,exit} "model/ckpt/$name.pth"; do
        if [[ -f "$file" ]]; then
            mkdir -p "$archive"
            mv "$file" "$archive/"
        fi
    done
done
exec > >(tee "$base.log") 2>&1
trap 'rc=$?; echo "$rc" > "$base.exit"; echo "$(date -Is) Queue exit=$rc"' EXIT
echo "$(date -Is) Sports A -> Sports R1 -> Toys A -> Toys R1"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python "$root/experiments/beauty_repeat/test_repeat.py" -v
wait_for_gpu() {
    while (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 5120 )); do
        echo "$(date -Is) Waiting for 5 GiB free GPU memory"
        sleep 60
    done
}

prepare() {
    local domain=$1 data="$root/data/$1" rq="$root/rqvae/ckpt/${1}_item_sinkhorn4/$stamp"
    local sid="$data/${domain}_t5_rqvae_aligned.npy"
    echo "$(date -Is) $domain checking 5-core reviews and metadata"
    bash "$here/download.sh" "$domain"
    wait_for_gpu
    python -u "$here/prepare.py" "$domain"
    echo "$(date -Is) $domain fitting four-level RQ-VAE, log $logs/${domain}_rqvae.log"
    (cd "$root/rqvae"
     python -u main.py --data_path "$data/item_emb.parquet" --ckpt_dir "$rq" \
        --epochs 3000 --batch_size 1024 --num_workers 4 --eval_step 50 \
        --num_emb_list 256 256 256 256 --sk_epsilons 0 0 0 0.003) > "$logs/${domain}_rqvae.log" 2>&1
    tail -2 "$logs/${domain}_rqvae.log"
    python -u "$here/align.py" "$domain" "$rq"/*/best_collision_model.pth
    sha256sum "$sid" "$data"/{train,valid,test}.parquet > "$data/verified.sha256"
    cat "$data/verified.sha256"
}

train() {
    local domain=$1 variant=$2 name="${1}_${2}" data="../data/$1"
    shift 2
    cd "$root/model"
    sha256sum -c "$data/verified.sha256"
    wait_for_gpu
    local cmd=(python -u main.py --dataset_path "$data" --code_path "$data/${domain}_t5_rqvae_aligned.npy"
        --seed 2025 --batch_size 256 --infer_size 80 --beam_size 30 --catalog_beam --lr 0.0001
        --first_validation_epoch 100 --validation_every 5 --early_stop 4 --num_epochs 300
        --log_path "./logs/$name.log" --save_path "./ckpt/$name.pth" "$@")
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

# Keep all GPU jobs sequential. A is plain TIGER. R1 adds the four F gates
# and one unnormalized L1 residual conditioned on decoder state, count and recency.
failed=0
for domain in Sports Toys; do
    # Isolate each preparation in an errexit shell. A failed alignment blocks both runs.
    set +e
    (set -e; prepare "$domain") 2>&1 | tee "$logs/${domain}_prepare.log"
    rc=$?
    set -e
    echo "$rc" > "$logs/${domain}_prepare.exit"
    if (( rc )); then
        echo "$domain preparation failed. Skipping its two experiments."
        failed=1
        continue
    fi
    for variant in A R1; do
        opts=()
        if [[ $variant == R1 ]]; then
            opts=(--repeat_levels 1 2 3 4 --prefix_only --token_residual --residual_levels 1 --residual_features fr)
        fi
        set +e
        (set -e; train "$domain" "$variant" "${opts[@]}")
        rc=$?
        set -e
        if (( rc )); then
            echo "$rc" > "$logs/${domain}_${variant}.exit"
            echo "Check $logs/${domain}_${variant}.console. Continuing with the next run."
            failed=1
        fi
    done
done
exit "$failed"
