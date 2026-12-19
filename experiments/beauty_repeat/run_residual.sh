#!/usr/bin/env bash
# F + L1/L2 token residuals. Run from any directory on the Beauty server.
set -euo pipefail
cd "$(dirname "$0")/../.."
session=tiger_f_residual
name=beauty_f_residual
here=experiments/beauty_repeat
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
            "bash $here/run_residual.sh worker"
        echo "Started $session. Check $PWD/model/logs/$name.console for preflight and progress."
        exit 0 ;;
    worker) ;;
    *) echo "Usage: bash $here/run_residual.sh" >&2; exit 2 ;;
esac

# Never append another run to the same log or reuse an old checkpoint.
archive="model/logs/archive_${name}_$(date +%Y%m%d_%H%M%S)"
for file in model/logs/"$name".{log,console,exit} "model/ckpt/$name.pth"; do
    if [[ -f "$file" ]]; then
        mkdir -p "$archive"
        mv "$file" "$archive/"
    fi
done
base="$PWD/model/logs/$name"
exec > >(tee "$base.console") 2>&1
trap 'rc=$?; echo "$rc" > "$base.exit"; echo "$(date -Is) exit=$rc"' EXIT
echo "$(date -Is) Preflight for $name"
echo "aaa691925b3fdfa24aa9e252b04091d873d911edb7c716cf04a2b4e47feb0a8e  data/Beauty/Beauty_t5_rqvae_aligned.npy" | sha256sum -c -
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python "$here/test_repeat.py" -v
python -u "$here/check_vram.py" --token_residual

cd model
cmd=(python -u main.py --seed 2025 --batch_size 256 --infer_size 80 --beam_size 30
     --lr 0.0001 --first_validation_epoch 100 --validation_every 5 --early_stop 4
     --num_epochs 300 --code_path ../data/Beauty/Beauty_t5_rqvae_aligned.npy
     --catalog_beam --repeat_levels 1 2 3 4 --prefix_only --token_residual
     --save_path "./ckpt/$name.pth" --log_path "./logs/$name.log")
echo "$(date -Is) Starting $name from scratch"
printf '%q ' "${cmd[@]}"; printf '\n'
"${cmd[@]}"
[[ $(grep -c 'Test Dataset:' "$base.log") == 2 ]]
tail -n 2 "$base.log"
