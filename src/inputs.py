"""Read aligned training trajectories and reconstruct the two chronological queries."""
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent
DOMAINS = ('Beauty', 'Sports', 'Toys')
WINDOW = 20


def read(domain, split):
    return np.load(SOURCE.parent / 'work' / 'data' / domain / f'{split}.npz', allow_pickle=False)


def histories(domain, split):
    with read(domain, 'train') as data:
        offsets, items = data['offsets'], data['items']
    if offsets[0] != 0 or offsets[-1] != len(items) or np.any(np.diff(offsets) < 1):
        raise ValueError('Invalid training offsets')
    history = np.zeros((len(offsets) - 1, WINDOW), dtype=np.int32)
    extra = int(split == 'test')
    if extra:
        with read(domain, 'valid') as data:
            history[:, 0] = data['targets']
    for row, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        recent = items[max(start, stop - WINDOW + extra):stop]
        history[row, extra:extra + len(recent)] = recent[::-1]
    return offsets, items, history
