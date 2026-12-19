#!/usr/bin/env bash
# Run from the repository's tiger environment. run_tmux.sh supervises this pipeline.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
here=experiments/beauty_repeat
python -u - <<'PY'
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("data/Beauty")
source = root / "Beauty_t5_rqvae.npy"
destination = root / "Beauty_t5_rqvae_aligned.npy"
# The original codes are in embedding row order. Never reorder an aligned file again.
raw = np.load(source, allow_pickle=False)
ids = pd.read_parquet(root / "item_emb.parquet", columns=["ItemID"]).ItemID.to_numpy()
if not np.array_equal(np.sort(ids), np.arange(1, len(raw) + 1)):
    raise ValueError("Expected exactly one embedding row per 1-based ItemID")
if raw.shape != (len(ids), 4) or len(np.unique(raw, axis=0)) != len(ids):
    raise ValueError("Expected unique, four-token SIDs")
if not np.issubdtype(raw.dtype, np.integer) or raw.min() < 0 or raw.max() >= 256:
    raise ValueError("Invalid codebook indices")
aligned = np.empty_like(raw)
aligned[ids - 1] = raw
for split in ("train", "valid", "test"):
    df = pd.read_parquet(root / f"{split}.parquet")
    values = np.concatenate([np.concatenate(df.history.to_numpy()), df.target.to_numpy()])
    if values.min() < 1 or values.max() > len(ids):
        raise ValueError(f"Unknown ItemID in {split}")
temp = destination.with_suffix(".tmp.npy")
np.save(temp, aligned)
np.testing.assert_array_equal(np.load(temp)[ids - 1], raw)
temp.replace(destination)
print(f"Verified {len(ids)} unique SIDs, {np.any(aligned != raw, axis=1).sum()} reassigned")
print(destination, hashlib.sha256(destination.read_bytes()).hexdigest())
PY

common=(--seed 2025 --batch_size 256 --infer_size 256 --beam_size 30
        --first_validation_epoch 100 --validation_every 5 --early_stop 4 --num_epochs 300
        --code_path ../data/Beauty/Beauty_t5_rqvae_aligned.npy --catalog_beam)
run_experiment() {
    local name="beauty_aligned_$1"
    shift
    echo "$(date -Is) Starting $name"
    (
        cd model
        python -u main.py "${common[@]}" "$@" --save_path "./ckpt/$name.pth" \
            --log_path "./logs/$name.log" > "./logs/$name.console" 2>&1
    )
    echo "$(date -Is) Finished $name"
    grep 'Test Dataset:' "model/logs/$name.log"
}
run_experiment baseline
run_experiment repeat --repeat_levels 1 2 3 4
python -u "$here/diagnose.py" --aligned
python "$here/plot.py" --aligned
