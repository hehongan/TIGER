#!/usr/bin/env bash
set -euo pipefail
session=tiger_sports_toys_a_seeds
previous=${2:-}
if [[ -n $previous ]]; then
    session=tiger_sports_toys_a_2324
    test -f "$previous/queue.log"
fi
if [[ ${1:-start} == start ]]; then
    cd "$(dirname "$0")/../.."
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "$session already running" >&2
        exit 1
    fi
    export PATH="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}/bin:$PATH"
    mkdir -p model/logs model/ckpt
    run=$(mktemp -d "$PWD/model/logs/sports_toys_A_$(date +%Y%m%d_%H%M%S)_XXXX")
    mkdir "$run/model" "$PWD/model/ckpt/${run##*/}"
    cp model/{main,catalog,repetition,dataloader,dataset}.py "$run/model/"
    cp experiments/cross_domain/run_a_seeds.sh "$run/"
    tmux new-session -d -s "$session" -c "$PWD" -e "PATH=$PATH" "bash '$run/run_a_seeds.sh' worker '$previous'"
    echo "$run"
    exit 0
fi
[[ $1 == worker ]]
run=$(cd "$(dirname "$0")" && pwd)
weights="$PWD/model/ckpt/${run##*/}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec > >(tee "$run/queue.log") 2>&1
trap 'rc=$?; echo "$rc" > "$run/queue.exit"; echo "$(date -Is) queue exit=$rc"' EXIT
seeds=(2026 2027)
if [[ -n $previous ]]; then
    seeds=(2023 2024)
    echo "Sports Toys A ${seeds[*]} waiting for $previous"
    until [[ -s "$previous/queue.exit" ]]; do sleep 15; done
fi
echo "$(date -Is) $(git rev-parse HEAD) Sports/Toys A seeds ${seeds[*]}"
sha256sum -c data/{Sports,Toys}/verified.sha256
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
failed=0
for domain in Sports Toys; do
    data="$PWD/data/$domain"
    for seed in "${seeds[@]}"; do
        name="${domain}_A_s${seed}"
        cmd=(python -u "$run/model/main.py" --dataset_path "$data" --code_path "$data/${domain}_t5_rqvae_aligned.npy"
             --seed "$seed" --batch_size 256 --infer_size 80 --beam_size 30 --catalog_beam
             --lr 0.0001 --num_epochs 300 --first_validation_epoch 100 --validation_every 5 --early_stop 4
             --save_path "$weights/$name.pth" --log_path "$run/$name.log")
        echo "$(date -Is) starting $name"
        printf '%q ' "${cmd[@]}"; printf '\n'
        rc=0
        "${cmd[@]}" > "$run/$name.console" 2>&1 || rc=$?
        if (( rc == 0 )); then
            [[ -s "$weights/$name.pth" && $(grep -c 'Test Dataset:' "$run/$name.log") == 2 ]] || rc=1
        fi
        echo "$rc" > "$run/$name.exit"
        if (( rc )); then
            failed=1
            tail -n 10 "$run/$name.console"
        else
            tail -n 2 "$run/$name.log"
        fi
        echo "$(date -Is) finished $name exit=$rc"
    done
done
exit "$failed"
