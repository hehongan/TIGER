#!/usr/bin/env bash
# Launch C -> D -> F in one detached tmux session from any working directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
session=tiger_cdf
script=experiments/beauty_repeat/run_cdf.sh
base=beauty_cdf
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

if [[ ${1:-start} == start ]]; then
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "Already running in $session"
        exit 0
    fi
    export PATH="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}/bin:$PATH"
    python -c 'import torch, transformers; assert torch.cuda.is_available(), "CUDA required"'
    if [[ $(loginctl show-user "$(id -un)" -p Linger --value) != yes ]]; then
        loginctl --no-ask-password enable-linger "$(id -un)"
    fi
    mkdir -p model/logs model/ckpt
    tmux new-session -d -s "$session" -c "$PWD" -e "PATH=$PATH" "bash $script worker"
    echo "Started $session. Log: $PWD/model/logs/$base.log"
    exit 0
fi
[[ $1 == worker ]] || { echo "Usage: bash $script" >&2; exit 2; }

cd model
# Preserve previous C/D/F runs, including their console output and best weights.
archive="logs/archive_cdf_$(date +%Y%m%d_%H%M%S)"
for file in "logs/$base".* "logs/${base}_"* "ckpt/${base}_"*.pth; do
    if [[ -f "$file" ]]; then
        mkdir -p "$archive"
        mv "$file" "$archive/"
    fi
done
exec > >(tee "logs/$base.log") 2>&1
trap 'echo $? > "logs/$base.exit"' EXIT
sid=../data/Beauty/Beauty_t5_rqvae_aligned.npy
echo "aaa691925b3fdfa24aa9e252b04091d873d911edb7c716cf04a2b4e47feb0a8e  $sid" | sha256sum -c -
common=(--seed 2025 --batch_size 256 --infer_size 80 --beam_size 30 --lr 0.0001
        --first_validation_epoch 100 --validation_every 5 --early_stop 4 --num_epochs 300
        --code_path "$sid" --catalog_beam --repeat_levels 1 2 3 4)

failed=0
run_experiment() {
    local name="${base}_$1" rc=0
    shift
    local log="logs/$name.log"
    local cmd=(python -u main.py "${common[@]}" "$@" --save_path "./ckpt/$name.pth" --log_path "./$log")
    echo "$(date -Is) Starting $name"
    printf '%q ' "${cmd[@]}"; printf '\n'
    touch "$log"
    "${cmd[@]}" > "logs/$name.console" 2>&1 &
    local trainer=$!
    tail --pid="$trainer" -n +1 -f "$log" &
    local watcher=$!
    wait "$trainer" || rc=$?
    wait "$watcher" || true
    if (( rc == 0 )) && [[ $(grep -c 'Test Dataset:' "$log") != 2 ]]; then rc=1; fi
    echo "$rc" > "logs/$name.exit"
    echo "$(date -Is) Finished $name, exit=$rc"
    if (( rc != 0 )); then
        echo "See logs/$name.console for the error"
        failed=1
    fi
}

# Unsplit levels retain the single same-level shift. L1 is always a one-token prefix.
run_experiment C --split_levels 2
run_experiment D --split_levels 2 3
run_experiment F --prefix_only
exit "$failed"
