#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
session=tiger_aligned
base=model/logs/beauty_aligned
here=experiments/beauty_repeat
case "${1:-start}" in
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Already running in $session. Log: $PWD/${base}.log"
            exit 0
        fi
        # Snap tmux runs inside the per-user systemd manager on this server.
        if [[ $(loginctl show-user "$(id -un)" -p Linger --value) != yes ]]; then
            loginctl --no-ask-password enable-linger "$(id -un)"
        fi
        mkdir -p model/logs model/ckpt
        export PATH="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}/bin:$PATH"
        python -c 'import torch, transformers; assert torch.cuda.is_available(), "CUDA required"'
        tmux new-session -d -s "$session" -c "$PWD" -e "PATH=$PATH" \
            "bash $here/run_tmux.sh worker"
        echo "Started $session. Log: $PWD/${base}.log"
        ;;
    worker)
        archive="model/logs/archive_aligned_$(date +%Y%m%d_%H%M%S)"
        for file in "${base}"* model/ckpt/beauty_aligned_*.pth; do
            if [[ -f "$file" ]]; then
                mkdir -p "$archive"
                mv "$file" "$archive/"
            fi
        done
        trap 'echo $? > "${base}.exit"' EXIT
        touch "${base}_baseline.log" "${base}_repeat.log"
        tail -q -f "${base}_baseline.log" "${base}_repeat.log" &
        bash "$here/train.sh" 2>&1 | tee "${base}.log"
        ;;
    *) echo "Usage: bash $here/run_tmux.sh" >&2; exit 2 ;;
esac
