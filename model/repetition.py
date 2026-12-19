"""History-token correction for TIGER's four-token semantic IDs."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5ForConditionalGeneration


def masked_history(input_ids, attention_mask):
    return input_ids if attention_mask is None else input_ids.masked_fill(~attention_mask.bool(), 0)


def history_presence(input_ids, vocab_size, attention_mask=None, levels=4):
    """Return [batch, level, vocabulary] presence, excluding padding.

    History consists of complete, flattened SIDs. A duplicated token receives
    exactly the same correction as a token seen once, regardless of its prefix.
    """
    input_ids = masked_history(input_ids, attention_mask)
    ids = input_ids.reshape(len(input_ids), -1, levels).transpose(1, 2)
    seen = ids.new_zeros((len(ids), levels, vocab_size), dtype=torch.bool)
    seen.scatter_(2, ids, True)
    seen[:, :, 0] = False
    return seen


def prefix_tokens(history, path, level):
    """Candidates that extend the current path along a single historical SID.

    path starts with the decoder start token. At one-based level k we can use
    only path[:, 1:k], even when teacher forcing supplies the entire path.
    """
    items = history.reshape(len(history), -1, 4)
    matches = (items[:, :, :level - 1] == path[:, None, 1:level]).all(-1)
    return items[:, :, level - 1].masked_fill(~matches, 0)


def prefix_presence(history, path, level, vocab_size):
    ids = prefix_tokens(history, path, level)
    same = ids.new_zeros((len(ids), vocab_size), dtype=torch.bool)
    same.scatter_(1, ids, True)
    same[:, 0] = False
    return same


class TokenResidual(nn.Module):
    """One signed logit shift per distinct historical prefix at L1 and L2."""

    def __init__(self, d_model, max_len):
        super().__init__()
        self.position = nn.Embedding(max_len, 16)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model + 18, 32), nn.GELU(), nn.Linear(32, 1))
            for _ in range(2)
        ])
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, hidden, history, path, level, vocab_size):
        # Keep unmatched items in place: distance counts all interactions, even
        # when intervening items have another parent. Column zero is newest.
        ids = prefix_tokens(history, path, level).flip(1)
        distance = torch.arange(ids.size(1), device=ids.device)
        # Compare at most 20 history positions, not every vocabulary entry.
        matches = ids[:, :, None] == ids[:, None, :]
        weights = matches.to(hidden.dtype)
        count = weights.sum(-1, keepdim=True)
        mean_pos = (weights @ self.position(distance)) / count
        latest = ids.ne(0) & (weights.argmax(-1) == distance)
        recency = distance.to(hidden.dtype).log1p().view(1, -1, 1).expand_as(count)
        features = torch.cat([hidden[:, None].expand(-1, ids.size(1), -1),
                              count.log1p(), recency, mean_pos], dim=-1)
        shift = self.heads[level - 1](features).squeeze(-1)
        # Only the most recent occurrence writes a nonzero shift for each token.
        out = hidden.new_zeros((len(ids), vocab_size))
        return out.scatter_add_(1, ids, shift.masked_fill(~latest, 0))


class RepeatT5(T5ForConditionalGeneration):
    """Apply a signed, level-specific scalar before cross entropy or beam search."""

    def __init__(self, config, repeat_levels, split_levels=(), prefix_only=False,
                 token_residual=False, max_len=20):
        super().__init__(config)
        if not repeat_levels or not set(repeat_levels) <= {1, 2, 3, 4}:
            raise ValueError("repeat_levels must select levels 1 through 4")
        self.levels = tuple(sorted(set(repeat_levels)))
        self.split_levels = tuple(sorted(set(split_levels)))
        self.prefix_only = prefix_only
        self.needs_prefix = bool(self.split_levels or prefix_only)
        if not set(self.split_levels) <= set(self.levels) - {1}:
            raise ValueError("Only active non-root levels can split same/cross corrections")
        if self.split_levels and prefix_only:
            raise ValueError("split_levels and prefix_only are mutually exclusive")
        # No random draws. The initial function and RNG state match plain T5.
        self.repeat_weight = nn.Parameter(torch.zeros(len(self.levels), config.d_model))
        self.repeat_bias = nn.Parameter(torch.zeros(len(self.levels)))
        if self.split_levels:
            self.cross_weight = nn.Parameter(torch.zeros(len(self.split_levels), config.d_model))
            self.cross_bias = nn.Parameter(torch.zeros(len(self.split_levels)))
        self.residual = None
        if token_residual:
            if not prefix_only or self.levels != (1, 2, 3, 4):
                raise ValueError("Token residuals require F with all four prefix gates")
            # Preserve F's random stream for the rest of training.
            with torch.random.fork_rng(devices=[]):
                self.residual = TokenResidual(config.d_model, max_len)

    def correct(self, logits, hidden, seen, start=0, history=None, path=None):
        """start is the zero-based position of the first non-cached state."""
        if not self.needs_prefix and self.levels == (1, 2, 3, 4):
            span = slice(start, start + hidden.size(1))
            gate = (hidden * self.repeat_weight[span]).sum(-1) + self.repeat_bias[span]
            return logits + gate.unsqueeze(-1) * seen[:, span]
        adjusted = logits.clone()
        for row, level in enumerate(self.levels):
            pos = level - 1 - start
            if 0 <= pos < hidden.size(1):
                gate = (hidden[:, pos] * self.repeat_weight[row]).sum(-1) + self.repeat_bias[row]
                present = seen[:, level - 1]
                if level > 1 and (self.prefix_only or level in self.split_levels):
                    same = prefix_presence(history, path, level, logits.size(-1))
                    if level in self.split_levels:
                        idx = self.split_levels.index(level)
                        cross = (hidden[:, pos] * self.cross_weight[idx]).sum(-1) + self.cross_bias[idx]
                        # A token seen under both kinds of parent gets only the same-prefix shift.
                        adjusted[:, pos] += cross[:, None] * (present & ~same)
                    present = same
                adjusted[:, pos] += gate[:, None] * present
                if self.residual is not None and level <= 2:
                    adjusted[:, pos] += self.residual(hidden[:, pos], history, path,
                                                      level, logits.size(-1))
        return adjusted

    def prepare_inputs_for_generation(self, input_ids, decoder_seen=None, decoder_history=None, **kwargs):
        # HF expands decoder_seen with the beams. All beams of a user share it.
        prepared = super().prepare_inputs_for_generation(input_ids, **kwargs)
        prepared["decoder_seen"] = decoder_seen
        if self.needs_prefix:
            prepared["decoder_history"] = decoder_history
            prepared["decoder_path"] = input_ids  # before cache truncation
        prepared["level_start"] = input_ids.size(1) - prepared["decoder_input_ids"].size(1)
        return prepared

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                decoder_input_ids=None, decoder_seen=None, level_start=0,
                decoder_history=None, decoder_path=None, **kwargs):
        if decoder_seen is None:
            decoder_seen = history_presence(input_ids, self.config.vocab_size, attention_mask)
        if labels is not None and decoder_input_ids is None:
            decoder_input_ids = self._shift_right(labels)
        if self.needs_prefix and decoder_history is None:
            decoder_history = masked_history(input_ids, attention_mask)
        if decoder_path is None:
            decoder_path = decoder_input_ids
        kwargs["output_hidden_states"] = True
        outputs = super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                  decoder_input_ids=decoder_input_ids, **kwargs)
        outputs.logits = self.correct(outputs.logits, outputs.decoder_hidden_states[-1],
                                      decoder_seen, level_start, decoder_history, decoder_path)
        if labels is not None:
            outputs.loss = F.cross_entropy(outputs.logits.flatten(0, 1), labels.flatten())
        return outputs
