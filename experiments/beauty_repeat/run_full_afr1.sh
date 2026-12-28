#!/usr/bin/env bash
set -euo pipefail
session=tiger_beauty_full_afr1
if [[ ${1:-start} == start || ${1:-} == append-a ]]; then
    cd "$(dirname "$0")/../.."
    previous=""
    if [[ ${1:-} == append-a ]]; then
        previous=$(realpath "${2:?Pass preceding queue directory}")
        test -f "$previous/queue.log"
        session=tiger_beauty_full_a_2324
    fi
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "$session already running" >&2
        exit 1
    fi
    export PATH="${TIGER_ENV:-$HOME/miniconda3/envs/tiger}/bin:$PATH"
    mkdir -p model/logs model/ckpt
    run=$(mktemp -d "$PWD/model/logs/beauty_full_afr1_$(date +%Y%m%d_%H%M%S)_XXXX")
    mkdir "$run/model" "$run/Beauty" "$PWD/model/ckpt/${run##*/}"
    cp model/{main,catalog,dataset,dataloader,repetition}.py "$run/model/"
    cp experiments/beauty_repeat/run_full_afr1.sh "$run/"
    tmux new-session -d -s "$session" -c "$PWD" -e "PATH=$PATH" \
        "bash '$run/run_full_afr1.sh' worker '$previous'"
    echo "$run"
    exit 0
fi
[[ $1 == worker ]]
run=$(cd "$(dirname "$0")" && pwd)
data="$run/Beauty"
weights="$PWD/model/ckpt/${run##*/}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec > >(tee "$run/queue.log") 2>&1
trap 'rc=$?; echo "$rc" > "$run/queue.exit"; echo "$(date -Is) queue exit=$rc"' EXIT
echo "$(date -Is) $(git rev-parse HEAD) $run"
cp data/Beauty/{Beauty_t5_rqvae_aligned.npy,item_mapping.npy} "$data/"
python -u - "$data" <<'PY'
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

folder = Path(sys.argv[1])
users, items, events = {}, {}, {}
with gzip.open('data/reviews_Beauty_5.json.gz', 'rt') as reviews:
    for line in reviews:
        review = json.loads(line)
        user = users.setdefault(review['reviewerID'], len(users) + 1)
        item = items.setdefault(review['asin'], len(items) + 1)
        events.setdefault(user, []).append((review['unixReviewTime'], item))
assert items == np.load(folder/'item_mapping.npy', allow_pickle=True).item()
codes = np.load(folder/'Beauty_t5_rqvae_aligned.npy')
assert codes.shape == (12101, 4) and len(np.unique(codes, axis=0)) == len(items)
sequences = {user: [item for _, item in sorted(rows, key=lambda row: row[0])]
             for user, rows in events.items()}
assert len(sequences) == 22363 and sum(map(len, sequences.values())) == 198502
for split, end in [('train', -3), ('valid', -2), ('test', -1)]:
    frame = pd.DataFrame([(user, seq[:end], seq[end]) for user, seq in sequences.items()],
                         columns=['user', 'history', 'target'])
    frame.to_parquet(folder / f'{split}.parquet', index=False)
    print(split, len(frame), 'users, interactions including target:', frame.history.str.len().sum()+len(frame))
PY
(
    cd "$data"
    sha256sum -c - <<'HASHES'
aaa691925b3fdfa24aa9e252b04091d873d911edb7c716cf04a2b4e47feb0a8e  Beauty_t5_rqvae_aligned.npy
2298ca8ab54c657c6c5811f7731a099fe5eccbb8d8697102cff16ec7f50f9bf7  item_mapping.npy
4c24f72ed78d70ce5d09514af78acfd88ecfd6c9bf679be97917041dddbf9713  train.parquet
791c70c4ebc4d71b79aeef3e81189aeeaf09dec76d53d40f966c2d0fedbf9cb5  valid.parquet
2d64ab62e63dcc259a17097c11f4eb93e0a8f2ec02b362f969df377b4eaf1a1f  test.parquet
HASHES
)
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python experiments/beauty_repeat/test_repeat.py -v
cd "$run/model"
failed=0
seeds=(2025 2026 2027)
variants=(A F R1)
if [[ -n ${2:-} ]]; then
    seeds=(2023 2024)
    variants=(A)
    echo "$(date -Is) Beauty A seeds 2023 2024 waiting for $2/queue.exit"
    until [[ -s "$2/queue.exit" ]]; do sleep 15; done
    echo "$(date -Is) preceding queue exited with $(cat "$2/queue.exit")"
fi
for seed in "${seeds[@]}"; do
    for variant in "${variants[@]}"; do
        name="beauty_full_${variant}_s${seed}"
        extra=()
        infer=256
        if [[ $variant != A ]]; then
            infer=80
            extra+=(--repeat_levels 1 2 3 4 --prefix_only)
        fi
        if [[ $variant == R1 ]]; then
            extra+=(--token_residual --residual_levels 1 --residual_features fr)
        fi
        cmd=(python -u main.py --dataset_path "$data" --code_path "$data/Beauty_t5_rqvae_aligned.npy"
             --seed "$seed" --batch_size 256 --infer_size "$infer" --beam_size 30 --catalog_beam
             --lr 0.0001 --num_epochs 300 --first_validation_epoch 100 --validation_every 5 --early_stop 4
             --log_path "$run/$name.log" --save_path "$weights/$name.pth" "${extra[@]}")
        echo "$(date -Is) starting $name"
        printf '%q ' "${cmd[@]}"; printf '\n'
        rc=0
        "${cmd[@]}" >"$run/$name.console" 2>&1 || rc=$?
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
