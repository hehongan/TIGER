import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

def process_data(file_path, mode, max_len, PAD_TOKEN=0):
    """
    Process parquet data based on mode ('train' or 'evaluation').

    Args:
        file_path (str): Path to the parquet file.
        mode (str): Mode of operation ('train' or 'evaluation').
        max_len (int): Maximum length for padding or truncation.

    Returns:
        list: Processed data.
    """
    # Load parquet data
    data = pd.read_parquet(file_path)

    # Combine "history" and "target" columns into a single sequence
    # Important: Ensure 'history' is a list and 'target' is appended correctly
    data['sequence'] = data['history'].apply(lambda x: list(x)) + data['target'].apply(lambda x: [x])

    if mode == 'train':
        # Every prefix predicts its next item; no future item enters the input.
        processed_data = []
        for row in data.itertuples(index=False):
            sequence = row.sequence
            for i in range(1, len(sequence)):
                processed_data.append({
                    'user': row.user,
                    'history': sequence[:i],
                    'target': sequence[i]
                })
    elif mode == 'evaluation':
        # Use the last item as target and the rest as history
        processed_data = []
        for row in data.itertuples(index=False):
            sequence = row.sequence
            processed_data.append({
                'user': row.user,
                'history': sequence[:-1],
                'target': sequence[-1]
            })
    else:
        raise ValueError("Mode must be 'train' or 'evaluation'.")

    # Apply padding or truncation
    for item in processed_data:
        item['history'] = pad_or_truncate(item['history'], max_len)

    return processed_data

def pad_or_truncate(sequence, max_len, PAD_TOKEN=0):
    """
    Pad or truncate a sequence to a specified maximum length.

    Args:
        sequence (list): Input sequence.
        max_len (int): Maximum length for the sequence.

    Returns:
        list: Padded or truncated sequence.
    """
    if len(sequence) > max_len:
        # Truncate sequence
        return sequence[-max_len:]
    else:
        # Left pad sequence with PAD_TOKEN
        return [PAD_TOKEN] * (max_len - len(sequence)) + sequence
    
def item2code(code_path, codebook_size=256, token_offset=0):
    """
    Convert itemID to code
    :param code_path: npy file path to store rqvae codes
    :return: dict item_to_code, code_to_item
    """
    data = np.load(code_path, allow_pickle=True)
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"Semantic IDs in {code_path} must have shape (N, 4)")
    if data.min() < 0 or data.max() >= codebook_size:
        raise ValueError(f"Semantic ID values in {code_path} must be in [0, {codebook_size})")
    item_to_code = {}
    code_to_item = {}
    
    # for index, code in enumerate(data):
    #     item_to_code[index + 1] = code
    #     code_to_item[tuple(code)] = index + 1
    for index, code in enumerate(data):
        offsets = [c + i * codebook_size + 1 + token_offset for i,c in enumerate(code)]
        item_to_code[index + 1] = offsets
        code_to_item[tuple(offsets)] = index + 1

    return item_to_code, code_to_item


def load_codes(code_path, codebook_size=256, token_offset=0):
    """Load sample-aligned semantic IDs and convert them to token IDs."""
    data = np.load(code_path, allow_pickle=True)
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"Semantic IDs in {code_path} must have shape (N, 4)")
    if data.min() < 0 or data.max() >= codebook_size:
        raise ValueError(f"Semantic ID values in {code_path} must be in [0, {codebook_size})")
    offsets = np.arange(data.shape[1]) * codebook_size + 1 + token_offset
    return data + offsets

class GenRecDataset(Dataset):
    def __init__(self, dataset_path, code_path, mode, max_len, PAD_TOKEN=0,
                 user_code_path=None, user_token_offset=1024):
        """
        Initialize the GenRecDataset.
        Args:
            dataset_path (str): Path to the dataset file.
            code_path (str): Path to the item-to-code mapping file.
            mode (str): Mode of operation ('train' or 'evaluation').
            max_len (int): Maximum length for padding or truncation.
            PAD_TOKEN (int, optional): Token used for padding. Defaults to 0.
        """
        self.dataset_path = dataset_path
        self.code_path = code_path
        self.mode = mode
        self.max_len = max_len
        self.PAD_TOKEN = PAD_TOKEN
        self.user_code_path = user_code_path
        # Load item-to-code mapping
        self.item_to_code, self.code_to_item = item2code(code_path)
        self.user_codes = None
        if user_code_path:
            self.user_codes = load_codes(
                user_code_path, token_offset=user_token_offset
            )
        # Process the dataset
        self.data = self._prepare_data()
        
    def _prepare_data(self):
        """
        Process the dataset and convert items to codes.
        Returns:
            list: Processed data with items converted to codes.
        """
        # Process the data using the process_data function
        processed_data = process_data(
            self.dataset_path, self.mode, self.max_len, self.PAD_TOKEN
        )
        if self.user_codes is not None:
            if len(self.user_codes) != len(processed_data):
                raise ValueError(
                    f"{self.user_code_path} contains {len(self.user_codes)} SIDs, "
                    f"but {self.dataset_path} produces {len(processed_data)} samples"
                )
        # Convert items to codes
        for sample_index, item in enumerate(processed_data):
            history_ids = item['history']
            pad_count = next(
                (i for i, item_id in enumerate(history_ids) if item_id != self.PAD_TOKEN),
                len(history_ids)
            )
            item['history'] = [self.item_to_code.get(x, np.array([self.PAD_TOKEN]*4)) for x in history_ids]
            item['target'] = self.item_to_code.get(item['target'], np.array([self.PAD_TOKEN]*4))
            if self.user_codes is not None:
                # Each training window receives the SID of exactly its own prefix.
                user_code = self.user_codes[sample_index]
                item['history'].insert(pad_count, user_code)
        return processed_data
    
    def __getitem__(self, index):
        """
        Get a single data item by index.
        Args:
            index (int): Index of the data item.
        Returns:
            dict: A dictionary containing 'history' and 'target'.
        """
        return self.data[index]
    
    def __len__(self):
        """
        Get the total number of data.
        Returns:
            int: Total number of data.
        """
        return len(self.data)
    
if __name__ == "__main__":
    # Example usage
    dataset_path = '../data/Beauty/train.parquet'
    code_path = '../data/Beauty/Beauty_t5_rqvae.npy'
    mode = 'train'  # or 'train'
    max_len = 20

    dataset = GenRecDataset(dataset_path, code_path, mode, max_len)
    print("Number of items in dataset:", len(dataset))

    print("First five items in dataset:", [dataset[i] for i in range(5)])
    
