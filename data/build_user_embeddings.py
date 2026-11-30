import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def parse_args():
    data_dir = Path(__file__).resolve().parent / "Beauty"
    parser = argparse.ArgumentParser(description="Build time-decayed user embeddings")
    parser.add_argument("--train_path", type=Path, default=data_dir / "train.parquet")
    parser.add_argument("--valid_path", type=Path, default=data_dir / "valid.parquet")
    parser.add_argument("--test_path", type=Path, default=data_dir / "test.parquet")
    parser.add_argument("--item_emb_path", type=Path, default=data_dir / "item_emb.parquet")
    parser.add_argument("--train_output", type=Path, default=data_dir / "user_train_emb.parquet")
    parser.add_argument("--valid_output", type=Path, default=data_dir / "user_valid_emb.parquet")
    parser.add_argument("--test_output", type=Path, default=data_dir / "user_test_emb.parquet")
    parser.add_argument("--decay_alpha", type=float, default=0.1)
    return parser.parse_args()


def aggregate_users(interaction_data, item_embeddings, decay_alpha):
    item_ids = item_embeddings["ItemID"].astype(int).to_numpy()
    embedding_matrix = np.stack(item_embeddings["embedding"].to_numpy()).astype(np.float32)
    item_to_row = {item_id: row for row, item_id in enumerate(item_ids)}

    interaction_data = interaction_data.sort_values("user")
    user_ids = interaction_data["user"].astype(int).to_numpy()
    expected_ids = np.arange(1, len(user_ids) + 1)
    if not np.array_equal(user_ids, expected_ids):
        raise ValueError("User IDs must be contiguous and start from 1")

    user_embeddings = []
    for row in tqdm(
        interaction_data.itertuples(index=False),
        total=len(interaction_data),
        desc="Aggregate users",
    ):
        # Only interactions visible before the current split target are used.
        history = list(row.history)
        if not history:
            raise ValueError(f"User {row.user} has an empty visible history")
        rows = [item_to_row[int(item_id)] for item_id in history]
        positions = np.arange(len(rows), dtype=np.float32)
        weights = np.exp(-decay_alpha * (len(rows) - 1 - positions))
        weights /= weights.sum()
        embedding = np.average(embedding_matrix[rows], axis=0, weights=weights)
        user_embeddings.append(embedding.astype(np.float32))

    return pd.DataFrame({"UserID": user_ids, "embedding": user_embeddings})


if __name__ == "__main__":
    args = parse_args()
    item_emb_df = pd.read_parquet(args.item_emb_path)
    split_paths = {
        "train": (args.train_path, args.train_output),
        "valid": (args.valid_path, args.valid_output),
        "test": (args.test_path, args.test_output),
    }
    for split, (input_path, output_path) in split_paths.items():
        interactions = pd.read_parquet(input_path)
        user_emb_df = aggregate_users(
            interactions, item_emb_df, args.decay_alpha
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        user_emb_df.to_parquet(output_path, index=False)
        print(
            f"{split} user embeddings saved to {output_path}: "
            f"{user_emb_df.shape}"
        )
