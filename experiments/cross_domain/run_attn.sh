#!/usr/bin/env bash
# Run the selected attention variant with its dataset and validation schedule.
set -euo pipefail
cd "$(dirname "$0")/../.."
features=${2:-attn}
case "$features" in
    attn) domains=(Sports Beauty Toys); first_validation=100 ;;
    attn_concat) domains=(Sports Beauty); first_validation=130 ;;
    *) echo "Unsupported attention variant: $features" >&2; exit 2 ;;
esac
session=tiger_${features}_all
queue=R1_${features}_all
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TIGER_ENV="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}"
export PATH="$TIGER_ENV/bin:$PATH"
mkdir -p model/logs model/ckpt
if [[ ${1:-start} == start ]]; then
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "Already running in $session"
        exit 0
    fi
    tmux new-session -d -s "$session" -c "$PWD" -e "TIGER_ENV=$TIGER_ENV" \
        "bash experiments/cross_domain/run_attn.sh worker $features"
    echo "Started $session"
    exit 0
fi
[[ $1 == worker ]]
cd model
exec >> "logs/${queue}_queue.log" 2>&1
trap 'rc=$?; echo "$rc" > "logs/$queue.exit"; echo "$(date -Is) Queue exit=$rc"' EXIT
echo "$(date -Is) $features datasets=${domains[*]} first_validation=$first_validation"
python ../experiments/beauty_repeat/test_repeat.py -v
sha256sum -c ../data/Sports/verified.sha256
if [[ $features == attn ]]; then sha256sum -c ../data/Toys/verified.sha256; fi
echo "aaa691925b3fdfa24aa9e252b04091d873d911edb7c716cf04a2b4e47feb0a8e  ../data/Beauty/Beauty_t5_rqvae_aligned.npy" | sha256sum -c -
if tmux has-session -t =tiger_sports_attn 2>/dev/null; then
    echo "$(date -Is) Waiting for active Sports training. Queue paused."
    while tmux has-session -t =tiger_sports_attn 2>/dev/null; do sleep 15; done
fi

train_domain() {
    local domain=$1 name=${1}_R1_${features} data=../data/$1
    if [[ $domain == Beauty ]]; then name=beauty_R1_${features}; fi
    local archive="logs/archive_${name}_$(date +%Y%m%d_%H%M%S)"
    if [[ -f logs/$name.exit && $(cat "logs/$name.exit") == 0 && -s ckpt/$name.pth ]] &&
        grep -q "'first_validation_epoch': $first_validation," "logs/$name.log" &&
        [[ $(grep -c 'Test Dataset:' "logs/$name.log") == 2 ]]; then
        echo "$(date -Is) $name already completed"
        return 0
    fi
    for file in logs/"$name".{log,console,exit} "ckpt/$name.pth"; do
        if [[ -f $file ]]; then mkdir -p "$archive"; mv "$file" "$archive/"; fi
    done
    while (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 5120 )); do
        echo "$(date -Is) Waiting for GPU memory"
        sleep 60
    done
    echo "$(date -Is) Checking $name"
    python -u ../experiments/beauty_repeat/check_vram.py --attn_domain "$domain" --attn_features "$features"
    local cmd=(python -u main.py --dataset_path "$data" --code_path "$data/${domain}_t5_rqvae_aligned.npy"
        --seed 2025 --batch_size 256 --infer_size 80 --beam_size 30 --catalog_beam --lr 0.0001
        --first_validation_epoch "$first_validation" --validation_every 5 --early_stop 4 --num_epochs 300
        --log_path "./logs/$name.log" --save_path "./ckpt/$name.pth"
        --repeat_levels 1 2 3 4 --prefix_only --shared_gates all
        --token_residual --residual_levels 1 --residual_features "$features")
    printf '%q ' "${cmd[@]}"; echo
    "${cmd[@]}" > "logs/$name.console" 2>&1
    [[ $(grep -c 'Test Dataset:' "logs/$name.log") == 2 ]]
    tail -2 "logs/$name.log"
}
failed=0
for domain in "${domains[@]}"; do
    set +e
    (set -e; train_domain "$domain")
    rc=$?
    set -e
    prefix=$domain
    if [[ $domain == Beauty ]]; then prefix=beauty; fi
    echo "$rc" > "logs/${prefix}_R1_${features}.exit"
    echo "$(date -Is) $domain exit=$rc"
    if (( rc )); then failed=1; fi
done
exit "$failed"
