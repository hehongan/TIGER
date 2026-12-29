"""Training-only evidence, fixed-pool scores and stable evaluation at ten."""
import ctypes
from functools import cached_property

import numpy as np

from inputs import WINDOW, histories, read


def extract_pairs(library, offsets, items, history, beams, *, baseline=False):
    """BiDecayRec and AUC use both suffixes. PAS and PAIR retain their own protocols."""
    if history.shape != (len(beams), WINDOW) or len(offsets) != len(beams) + 1:
        raise ValueError('History and candidate dimensions disagree')
    extract = ctypes.CDLL(str(library)).extract_pairs
    extract.restype = ctypes.c_longlong
    extract.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 5
    arrays = [np.ascontiguousarray(values, dtype=np.int32)
              for values in (offsets, items, history, beams)]
    maximum = max(items.max(), history.max(), beams.max())
    args = [len(beams), int(maximum), WINDOW, beams.shape[1], int(baseline),
            *(values.ctypes.data for values in arrays)]
    records = np.empty((extract(*args, None), 3), dtype=np.int32)
    if extract(*args, records.ctypes.data) != len(records):
        raise RuntimeError('Inconsistent transition count')
    return records.T.copy()


class Pool:
    def __init__(self, domain, split, library, *, seed=None):
        self.library = library
        self.offsets, self.items, self.history = histories(domain, split)
        with read(domain, split if seed is None else f'{split}_{seed}') as data:
            self.beams = data['beams']
            self.targets = data['targets']
        if (self.beams.shape != (len(self.history), 30) or self.items.min() <= 0
                or self.beams.min() <= 0 or self.history.min() < 0
                or np.any(np.diff(np.sort(self.beams, axis=1), axis=1) == 0)):
            raise ValueError('Invalid candidate or training array')
        seen = (self.beams[:, :, None] == self.history[:, None, :]).any(axis=2)
        if (~seen).sum(axis=1).min() < 10:
            raise ValueError('Fewer than ten eligible candidates')
        self.original = np.broadcast_to(-np.log(np.arange(2, 32)), self.beams.shape)
        self.filtered = np.where(seen, -np.inf, self.original)
        self.slots, self.current, self.training = extract_pairs(
            library, self.offsets, self.items, self.history, self.beams)

    def bonus(self, current_decay, training_decay):
        weights = current_decay ** self.current * training_decay ** self.training
        totals = np.bincount(self.slots, weights=weights, minlength=self.beams.size)
        return np.log1p(totals.reshape(self.beams.shape))

    @cached_property
    def baseline_pairs(self):
        return extract_pairs(self.library, self.offsets, self.items, self.history, self.beams,
                             baseline=True)

    def pas(self):
        slots, current, training = self.baseline_pairs
        keep = (current <= training) & (training < 20)
        totals = np.bincount(slots[keep], minlength=self.beams.size)
        return np.log1p(totals.reshape(self.beams.shape))

    def pair(self):
        size = int(max(self.items.max(), self.beams.max(), self.history.max())) + 1
        adjacent = np.ones(len(self.items) - 1, dtype=bool)
        adjacent[self.offsets[1:-1] - 1] = False
        sources = self.items[:-1][adjacent].astype(np.int64)
        destinations = self.items[1:][adjacent].astype(np.int64)
        keys, counts = np.unique(sources * size + destinations, return_counts=True)
        outgoing = np.bincount(sources, minlength=size)
        incoming = np.bincount(destinations, minlength=size)
        smoothing = len(sources) / (size - 1)

        def denom(source, destination):
            return np.sqrt((outgoing[source] + smoothing) * (incoming[destination] + smoothing))

        scale = (counts / denom(keys // size, keys % size)).std()
        slots, current, training = self.baseline_pairs
        keep = (training == 0) & (current < 4)
        slots, gaps = slots[keep], current[keep]
        weights = 0.3 ** gaps / (scale * denom(self.history[slots // 30, gaps], self.beams.ravel()[slots]))
        totals = np.bincount(slots, weights=weights, minlength=self.beams.size)
        return totals.reshape(self.beams.shape) * np.log(2)

    def evaluate(self, scores):
        order = np.argsort(-scores, axis=1, kind='stable')[:, :10]
        top = np.take_along_axis(self.beams, order, axis=1)
        hits = top == self.targets[:, None]
        return np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, 0).astype(np.int8)


def gains(ranks):
    return (ranks > 0) / np.log2(np.maximum(1, ranks.astype(np.int64)) + 1)


def metrics(ranks):
    return dict(R10=(ranks > 0).mean(), N10=gains(ranks).mean())
