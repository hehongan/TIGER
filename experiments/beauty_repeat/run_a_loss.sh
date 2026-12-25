#!/usr/bin/env bash
# Launch with bash experiments/beauty_repeat/run_a_loss.sh (detached, sequential).
set -euo pipefail
cd "$(dirname "$0")/../.."
variant=${2:-A}
case "$variant" in
    A) extra=() ;;
    F) extra=(--repeat_levels 1 2 3 4 --prefix_only) ;;
    *) echo "Expected A or F" >&2; exit 2 ;;
esac
session=tiger_beauty_${variant,,}_loss
here=experiments/beauty_repeat
export TIGER_ENV="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}"
export PATH="$TIGER_ENV/bin:$PATH" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

case "${1:-start}" in
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Already running: $session"
            exit 0
        fi
        mkdir -p model/logs model/ckpt
        tmux new-session -d -s "$session" -c "$PWD" -e "TIGER_ENV=$TIGER_ENV" \
            "bash $here/run_a_loss.sh worker $variant"
        echo "Started $session. Queue: $PWD/model/logs/beauty_${variant}-Loss_queue.log"
        exit 0 ;;
    worker) ;;
    *) echo "Usage: bash $here/run_a_loss.sh" >&2; exit 2 ;;
esac

cd model
queue=logs/beauty_${variant}-Loss_queue
exec >> "$queue.log" 2>&1
rm -f "$queue.exit"
trap 'rc=$?; echo "$rc" > "$queue.exit"; echo "$(date -Is) Queue exit=$rc"' EXIT
echo "$(date -Is) ${variant}-Loss: CE + lambda * mean(prefix MSE over samples and L1-L4)"
if [[ $variant == F ]] && tmux has-session -t =tiger_beauty_a_loss 2>/dev/null; then
    echo "$(date -Is) Waiting for tiger_beauty_a_loss before F-Loss (0.1, 0.5, 3)"
    while tmux has-session -t =tiger_beauty_a_loss 2>/dev/null; do sleep 15; done
fi
sid=../data/Beauty/Beauty_t5_rqvae_aligned.npy
echo "aaa691925b3fdfa24aa9e252b04091d873d911edb7c716cf04a2b4e47feb0a8e  $sid" | sha256sum -c -
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python "../$here/test_repeat.py" -v

# F uses four shared prefix gates. Both variants train from scratch without token residuals.
common=(--dataset_path ../data/Beauty --code_path "$sid" --seed 2025
        --batch_size 256 --infer_size 80 --beam_size 30 --catalog_beam --lr 0.0001
        --first_validation_epoch 100 --validation_every 5 --early_stop 4 --num_epochs 300)
archive="logs/archive_${variant}-Loss_$(date +%Y%m%d_%H%M%S)"
failed=0
for weight in 0.1 0.5 3; do
    name="beauty_${variant}-Loss_$weight"
    log="logs/$name.log"
    ckpt="ckpt/$name.pth"
    if [[ -s $ckpt && -f logs/$name.exit && $(cat "logs/$name.exit") == 0 ]] &&
       [[ $(grep -c 'Test Dataset:' "$log") == 2 ]]; then
        echo "$(date -Is) $name already completed"
        continue
    fi
    for file in "$log" "$ckpt" "logs/$name.console" "logs/$name.exit"; do
        if [[ -f $file ]]; then
            mkdir -p "$archive"
            mv "$file" "$archive/"
        fi
    done
    while (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 5120 )); do
        echo "$(date -Is) Waiting for 5 GiB free before starting $name"
        sleep 60
    done
    cmd=(python -u main.py "${common[@]}" "${extra[@]}" --repeat_loss_lambda "$weight"
         --log_path "./$log" --save_path "./$ckpt")
    echo "$(date -Is) Starting $name"
    printf '%q ' "${cmd[@]}"; echo
    rc=0
    "${cmd[@]}" > "logs/$name.console" 2>&1 || rc=$?
    if (( rc == 0 )); then
        if [[ -s $ckpt && $(grep -c 'Test Dataset:' "$log") == 2 ]]; then
            tail -2 "$log"
        else
            rc=1
        fi
    fi
    echo "$rc" > "logs/$name.exit"
    echo "$(date -Is) Finished $name exit=$rc"
    if (( rc )); then
        echo "See logs/$name.console"
        failed=1
    fi
done
exit "$failed"
