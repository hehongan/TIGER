#!/usr/bin/env bash
# 8 experiments: TIGER baseline A and R1 with frequency/recency features,
# each with seeds 2023/2024/2026/2027.
# Run from any directory on the Beauty server.
set -euo pipefail
cd "$(dirname "$0")/../.."
session=tiger_beauty_a_r1_seeds
here=experiments/beauty_repeat
seeds=(2023 2024 2026 2027)
variants=(A R1)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

case "${1:-start}" in
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Already running in $session"
            exit 0
        fi
        export PATH="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}/bin:$PATH"
        if [[ $(loginctl show-user "$(id -un)" -p Linger --value) != yes ]]; then
            loginctl --no-ask-password enable-linger "$(id -un)"
        fi
        mkdir -p model/logs model/ckpt
        tmux new-session -d -s "$session" -c "$PWD" -e "PATH=$PATH" \
            "bash $here/run_f_and_l1residual_seeds.sh worker"
        echo "Started $session. Check $PWD/model/logs/beauty_a_r1_seeds.log for queue progress."
        exit 0 ;;
    worker) ;;
    *) echo "Usage: bash $here/run_f_and_l1residual_seeds.sh" >&2; exit 2 ;;
esac

# Preflight once before the 8-experiment loop.
queue="$PWD/model/logs/beauty_a_r1_seeds"
exec > >(tee -a "$queue.log") 2>&1
trap 'rc=$?; echo "$rc" > "$queue.exit"' EXIT
rm -f "$queue.exit"
echo "$(date -Is) Preflight for A and R1 (seeds: ${seeds[*]})"
echo "aaa691925b3fdfa24aa9e252b04091d873d911edb7c716cf04a2b4e47feb0a8e  data/Beauty/Beauty_t5_rqvae_aligned.npy" | sha256sum -c -
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python "$here/test_repeat.py" -v

failed=0
for variant in "${variants[@]}"; do
    infer_size=256
    if [[ "$variant" == R1 ]]; then infer_size=80; fi
    for seed in "${seeds[@]}"; do
        name="beauty_${variant}_s${seed}"

        # Archive old artifacts for this experiment so we never append or reuse a checkpoint.
        archive="model/logs/archive_${name}_$(date +%Y%m%d_%H%M%S)"
        for file in model/logs/"$name".{log,console,exit} "model/ckpt/$name.pth"; do
            if [[ -f "$file" ]]; then
                mkdir -p "$archive"
                mv "$file" "$archive/"
            fi
        done

        base="$PWD/model/logs/$name"
        echo "$(date -Is) Starting $name from scratch (variant=$variant, seed=$seed)"

        # Run each experiment in its own subshell so redirection + EXIT trap are isolated.
        set +e
        (
            set -e
            exec > >(tee "$base.console") 2>&1
            trap 'rc=$?; echo "$rc" > "$base.exit"; echo "$(date -Is) exit=$rc"' EXIT
            echo "$(date -Is) Preflight for $name"
            cd model
            cmd=(python -u main.py --seed "$seed" --batch_size 256 --infer_size "$infer_size" --beam_size 30
                 --lr 0.0001 --first_validation_epoch 100 --validation_every 5 --early_stop 4
                 --num_epochs 300 --code_path ../data/Beauty/Beauty_t5_rqvae_aligned.npy
                 --catalog_beam
                 --save_path "./ckpt/$name.pth" --log_path "./logs/$name.log")
            if [[ "$variant" == R1 ]]; then
                cmd+=(--repeat_levels 1 2 3 4 --prefix_only
                      --token_residual --residual_levels 1 --residual_features fr)
            fi
            printf '%q ' "${cmd[@]}"; printf '\n'
            "${cmd[@]}"
            [[ $(grep -c 'Test Dataset:' "$base.log") == 2 ]]
            tail -n 2 "$base.log"
        )
        rc=$?
        set -e
        if (( rc )); then
            echo "$name failed with exit $rc. See $base.console."
            failed=1
        fi
    done
done

echo "$(date -Is) All 8 experiments finished (variants: ${variants[*]}, seeds: ${seeds[*]})"
exit "$failed"
