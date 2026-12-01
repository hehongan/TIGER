import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def parse_args():
    data_dir = Path(__file__).resolve().parent / "Beauty"
    parser = argparse.ArgumentParser(
        description="Build leakage-free prefix-level user embeddings"
    )
    parser.add_argument("--train_path", type=Path, default=data_dir / "train.parquet")
    parser.add_argument("--valid_path", type=Path, default=data_dir / "valid.parquet")
    parser.add_argument("--test_path", type=Path, default=data_dir / "test.parquet")
    parser.add_argument("--item_emb_path", type=Path, default=data_dir / "item_emb.parquet")
    parser.add_argument(
        "--train_output", type=Path,
        default=data_dir / "user_train_prefix_emb.parquet",
    )
    parser.add_argument(
        "--valid_output", type=Path,
        default=data_dir / "user_valid_prefix_emb.parquet",
    )
    parser.add_argument(
        "--test_output", type=Path,
        default=data_dir / "user_test_prefix_emb.parquet",
    )
    parser.add_argument("--decay_alpha", type=float, default=0.1)
    parser.add_argument("--max_history_len", type=int, default=20)
    return parser.parse_args()


def build_item_lookup(item_embeddings):
    item_ids = item_embeddings["ItemID"].astype(int).to_numpy()
    embedding_matrix = np.stack(item_embeddings["embedding"].to_numpy()).astype(np.float32)
    return {
        int(item_id): embedding_matrix[row]
        for row, item_id in enumerate(item_ids)
    }


def aggregate_history(history, item_lookup, decay_alpha, max_history_len):
    history = list(history)[-max_history_len:]
    if not history:
        raise ValueError("Visible history must not be empty")
    vectors = np.stack([item_lookup[int(item_id)] for item_id in history])
    positions = np.arange(len(history), dtype=np.float32)
    weights = np.exp(-decay_alpha * (len(history) - 1 - positions))
    weights /= weights.sum()
    return np.average(vectors, axis=0, weights=weights).astype(np.float32)


def validate_user_order(interaction_data):
    user_ids = interaction_data["user"].astype(int).to_numpy()
    expected_ids = np.arange(1, len(user_ids) + 1)
    if not np.array_equal(user_ids, expected_ids):
        raise ValueError("User IDs must be ordered, contiguous, and start from 1")


def build_train_prefix_embeddings(
    train_data, item_lookup, decay_alpha, max_history_len
):
    """Create one user vector for every leakage-free training prefix."""
    validate_user_order(train_data)
    decay = np.exp(-decay_alpha)
    expired_weight = decay ** max_history_len
    records = []

    for row in tqdm(
        train_data.itertuples(index=False),
        total=len(train_data),
        desc="Aggregate training prefixes",
    ):
        sequence = list(row.history) + [row.target]
        weighted_sum = np.zeros_like(next(iter(item_lookup.values())))
        weight_sum = 0.0
        window = deque()

        # Prefix sequence[:i] predicts sequence[i], so the target is excluded.
        for i in range(1, len(sequence)):
            vector = item_lookup[int(sequence[i - 1])]
            weighted_sum = decay * weighted_sum + vector
            weight_sum = decay * weight_sum + 1.0
            window.append(vector)
            if len(window) > max_history_len:
                expired = window.popleft()
                weighted_sum -= expired_weight * expired
                weight_sum -= expired_weight

            records.append({
                "UserID": int(row.user),
                "PrefixLength": i,
                "TargetID": int(sequence[i]),
                "embedding": (weighted_sum / weight_sum).astype(np.float32),
            })

    return pd.DataFrame(records)


def build_evaluation_embeddings(
    interaction_data, item_lookup, decay_alpha, max_history_len
):
    """Create one vector from the history visible before each split target."""
    validate_user_order(interaction_data)

    user_ids = interaction_data["user"].astype(int).to_numpy()
    user_embeddings = []
    for row in tqdm(
        interaction_data.itertuples(index=False),
        total=len(interaction_data),
        desc="Aggregate evaluation histories",
    ):
        user_embeddings.append(
            aggregate_history(
                row.history, item_lookup, decay_alpha, max_history_len
            )
        )

    return pd.DataFrame({"UserID": user_ids, "embedding": user_embeddings})


if __name__ == "__main__":
    args = parse_args()
    item_emb_df = pd.read_parquet(args.item_emb_path)
    item_lookup = build_item_lookup(item_emb_df)

    train_data = pd.read_parquet(args.train_path)
    train_embeddings = build_train_prefix_embeddings(
        train_data, item_lookup, args.decay_alpha, args.max_history_len
    )
    args.train_output.parent.mkdir(parents=True, exist_ok=True)
    train_embeddings.to_parquet(args.train_output, index=False)
    print(
        f"train prefix embeddings saved to {args.train_output}: "
        f"{train_embeddings.shape}"
    )

    for split, input_path, output_path in (
        ("valid", args.valid_path, args.valid_output),
        ("test", args.test_path, args.test_output),
    ):
        split_data = pd.read_parquet(input_path)
        user_emb_df = build_evaluation_embeddings(
            split_data, item_lookup, args.decay_alpha,
            args.max_history_len,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        user_emb_df.to_parquet(output_path, index=False)
        print(
            f"{split} user embeddings saved to {output_path}: "
            f"{user_emb_df.shape}"
        )
