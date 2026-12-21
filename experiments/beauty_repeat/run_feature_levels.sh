#!/usr/bin/env bash
# Beauty: R2-FR -> R2-P -> R123 -> R1 -> R3. Launch from any directory using bash run_feature_levels.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
session=tiger_feature_levels
base=beauty_feature_levels
here=experiments/beauty_repeat
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PATH="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}/bin:$PATH"

case "${1:-start}" in
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Already running in $session"
            exit 0
        fi
        if [[ $(loginctl show-user "$(id -un)" -p Linger --value) != yes ]]; then
            loginctl --no-ask-password enable-linger "$(id -un)"
        fi
        mkdir -p model/logs model/ckpt
        tmux new-session -d -s "$session" -c "$PWD" -e "TIGER_ENV=${TIGER_ENV:-$HOME/miniconda3/envs/tiger}" \
            "bash $here/run_feature_levels.sh worker"
        echo "Started $session. Log: $PWD/model/logs/$base.log"
        exit 0 ;;
    worker) ;;
    *) echo "Usage: bash $here/run_feature_levels.sh" >&2; exit 2 ;;
esac

cd model
# Keep previous attempts separate from the current logs and checkpoints.
archive="logs/archive_${base}_$(date +%Y%m%d_%H%M%S)"
for name in "$base" beauty_R2-FR beauty_R2-P beauty_R123 beauty_R1 beauty_R3; do
    for file in logs/"$name".{log,console,exit} "ckpt/$name.pth"; do
        if [[ -f "$file" ]]; then
            mkdir -p "$archive"
            mv "$file" "$archive/"
        fi
    done
done
exec > >(tee "logs/$base.log") 2>&1
trap 'rc=$?; echo "$rc" > "logs/$base.exit"; echo "$(date -Is) Queue exit=$rc"' EXIT
echo "$(date -Is) Checking Beauty SID alignment, tests and GPU capacity"
sid=../data/Beauty/Beauty_t5_rqvae_aligned.npy
echo "aaa691925b3fdfa24aa9e252b04091d873d911edb7c716cf04a2b4e47feb0a8e  $sid" | sha256sum -c -
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python "../$here/test_repeat.py" -v
python -u "../$here/check_vram.py" --feature_suite

common=(--dataset_path ../data/Beauty --seed 2025 --batch_size 256 --infer_size 80 --beam_size 30 --lr 0.0001
        --first_validation_epoch 130 --validation_every 5 --early_stop 4 --num_epochs 300
        --code_path "$sid" --catalog_beam --repeat_levels 1 2 3 4 --prefix_only --token_residual)
failed=0
run_experiment() {
    local name="beauty_$1" rc=0
    shift
    local log="logs/$name.log"
    local cmd=(python -u main.py "${common[@]}" "$@" --save_path "./ckpt/$name.pth" --log_path "./$log")
    echo "$(date -Is) Starting $name from scratch"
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
        echo "See logs/$name.console for errors. Continuing the queue."
        failed=1
    fi
}

# All heads also receive the current decoder state. Keep F on all four levels.
run_experiment R2-FR --residual_levels 2     --residual_features fr
run_experiment R2-P  --residual_levels 2     --residual_features p
run_experiment R123  --residual_levels 1 2 3 --residual_features fr
run_experiment R1    --residual_levels 1     --residual_features fr
run_experiment R3    --residual_levels 3     --residual_features fr
exit "$failed"
