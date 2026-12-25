"""History-token correction for TIGER's four-token semantic IDs."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5ForConditionalGeneration


def masked_history(input_ids, attention_mask):
    return input_ids if attention_mask is None else input_ids.masked_fill(~attention_mask.bool(), 0)


def prefix_frequency_mse(logits, input_ids, attention_mask, labels):
    """Per-level MSE of expected vs observed history shares, teacher-forced.

    Each valid historical item contributes once, including duplicate prefixes.
    The denominator stays the whole valid history even at deeper levels.
    """
    history = masked_history(input_ids, attention_mask).reshape(len(labels), -1, 4)
    valid = history.ne(0).all(-1)
    length = valid.sum(1, keepdim=True).clamp_min(1)
    # At step k, only match the preceding k-1 target tokens for prediction.
    matches = (history == labels[:, None, :]).cumprod(dim=-1).bool()
    parents = torch.cat((torch.ones_like(matches[..., :1]), matches[..., :-1]), dim=-1)
    probs = logits.softmax(-1).gather(2, history.transpose(1, 2)).transpose(1, 2)
    predicted = (probs * (valid[..., None] & parents)).sum(1) / length
    observed = (valid[..., None] & matches).sum(1) / length
    return (predicted - observed).square().mean(0)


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


def normalize_repeat_shift(logits, shift, present):
    """Redistribute probability only inside each row's historical prefix set."""
    # The shared F gate cancels in the difference of log-normalizers.
    # Empty/singleton sets must have zero shift. Keep both reductions finite
    # even for empty sets, otherwise backward through logsumexp can yield NaN.
    multiple = present.sum(dim=-1, keepdim=True) > 1
    base = logits.masked_fill(~present, -torch.inf).masked_fill(~multiple, 0.)
    offset = ((base + shift).logsumexp(-1, keepdim=True)
              - base.logsumexp(-1, keepdim=True))
    return (shift - offset).masked_fill(~(present & multiple), 0.)


class CandidateAttention(nn.Module):
    """Pool only the historical items belonging to each candidate L1 token."""

    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden, encoder_hidden, valid):
        # The residual uses newest-first order. Pool each four-token SID first.
        items = encoder_hidden.reshape(len(hidden), -1, 4, hidden.size(-1)).mean(2).flip(1)
        query = self.query(hidden).unsqueeze(1)
        scores = (query * self.key(items)).sum(-1) * hidden.size(-1) ** -0.5
        # A finite sentinel keeps padding-only rows well-defined during backward.
        scores = scores[:, None, :].masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1).masked_fill(~valid, 0.)
        return weights @ self.value(items)


class TokenResidual(nn.Module):
    """One signed logit shift per distinct historical prefix at the selected levels."""

    def __init__(self, d_model, max_len, levels, features):
        super().__init__()
        self.levels = tuple(sorted(levels))
        if not self.levels or not set(self.levels) <= {1, 2, 3} or len(set(levels)) != len(levels):
            raise ValueError("Choose distinct residual levels among L1, L2 and L3")
        if features not in ('fr', 'p', 'frp', 'attn', 'attn_concat'):
            raise ValueError("Residual features must be fr, p, frp, attn or attn_concat")
        use_attention = features in ('attn', 'attn_concat')
        self.concat_hidden = features == 'attn_concat'
        if use_attention and self.levels != (1,):
            raise ValueError("Candidate attention requires --residual_levels 1")
        self.first_level = self.levels[0]  # Used by the original R/R2 analysis.
        self.use_fr = use_attention or features in ('fr', 'frp')
        self.position = nn.Embedding(max_len, 16) if features in ('p', 'frp') else None
        width = d_model + (2 if self.use_fr else 0) + (16 if self.position is not None else 0)
        if self.concat_hidden:
            width += d_model
        # Match each level's initial weights across single- and multi-level runs.
        # Register only active heads, preserving the old R/R2 checkpoint layout.
        heads = [
            nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
            for _ in range(max(self.levels))
        ]
        self.heads = nn.ModuleList(heads[k - 1] for k in self.levels)
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

        self.attention = CandidateAttention(d_model) if use_attention else None

    def forward(self, hidden, history, path, level, vocab_size, encoder_hidden=None):
        # Keep unmatched items in place: distance counts all interactions, even
        # when intervening items have another parent. Column zero is newest.
        ids = prefix_tokens(history, path, level).flip(1)
        distance = torch.arange(ids.size(1), device=ids.device)
        # Compare at most 20 history positions, not every vocabulary entry.
        matches = ids[:, :, None] == ids[:, None, :]
        weights = matches.to(hidden.dtype)
        count = weights.sum(-1, keepdim=True)
        latest = ids.ne(0) & (weights.argmax(-1) == distance)
        parts = []
        if self.attention is None or self.concat_hidden:
            parts.append(hidden[:, None].expand(-1, ids.size(1), -1))
        if self.attention is not None:
            valid = matches & ids[:, None, :].ne(0)
            parts.append(self.attention(hidden, encoder_hidden, valid))
        if self.use_fr:
            recency = distance.to(hidden.dtype).log1p().view(1, -1, 1).expand_as(count)
            parts.extend([count.log1p(), recency])
        if self.position is not None:
            parts.append((weights @ self.position(distance)) / count)
        shift = self.heads[self.levels.index(level)](torch.cat(parts, dim=-1)).squeeze(-1)
        # Only the most recent occurrence writes a nonzero shift for each token.
        out = hidden.new_zeros((len(ids), vocab_size))
        return out.scatter_add_(1, ids, shift.masked_fill(~latest, 0))


class RepeatT5(T5ForConditionalGeneration):
    """Apply a signed, level-specific scalar before cross entropy or beam search."""

    def __init__(self, config, repeat_levels, split_levels=(), prefix_only=False,
                 token_residual=False, max_len=20, residual_l2_only=False, normalize_residual=False,
                 residual_levels=None, residual_features='frp', shared_gates='all'):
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
        if shared_gates != 'all' and not token_residual:
            raise ValueError("Gate ablations require a token residual")
        self.gate_levels = {'all': self.levels, 'deep': (2, 3, 4), 'none': ()}[shared_gates]
        n_gates = len(self.gate_levels)
        self.repeat_weight = nn.Parameter(torch.zeros(n_gates, config.d_model)) if n_gates else None
        self.repeat_bias = nn.Parameter(torch.zeros(n_gates)) if n_gates else None
        if self.split_levels:
            self.cross_weight = nn.Parameter(torch.zeros(len(self.split_levels), config.d_model))
            self.cross_bias = nn.Parameter(torch.zeros(len(self.split_levels)))
        self.residual = None
        self.normalize_residual = normalize_residual
        if token_residual:
            if not prefix_only or self.levels != (1, 2, 3, 4):
                raise ValueError("Token residuals require full prefix matching on all four levels")
            if residual_levels is not None and residual_l2_only:
                raise ValueError("Specify either residual_levels or residual_l2_only")
            if residual_levels is None:
                residual_levels = (2,) if residual_l2_only else (1, 2)
            # Preserve F's random stream for the rest of training.
            with torch.random.fork_rng(devices=[]):
                self.residual = TokenResidual(config.d_model, max_len, residual_levels, residual_features)

    def correct(self, logits, hidden, seen, start=0, history=None, path=None, encoder_hidden=None):
        """start is the zero-based position of the first non-cached state."""
        if not self.needs_prefix and self.levels == (1, 2, 3, 4):
            span = slice(start, start + hidden.size(1))
            gate = (hidden * self.repeat_weight[span]).sum(-1) + self.repeat_bias[span]
            return logits + gate.unsqueeze(-1) * seen[:, span]
        adjusted = logits.clone()
        for level in self.levels:
            pos = level - 1 - start
            if 0 <= pos < hidden.size(1):
                use_gate = level in self.gate_levels
                use_residual = self.residual is not None and level in self.residual.levels
                if not use_gate and not use_residual:
                    continue
                if use_gate:
                    row = self.gate_levels.index(level)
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
                if use_gate:
                    adjusted[:, pos] += gate[:, None] * present
                if use_residual:
                    shift = self.residual(hidden[:, pos], history, path, level, logits.size(-1),
                                          encoder_hidden=encoder_hidden)
                    if self.normalize_residual:
                        shift = normalize_repeat_shift(logits[:, pos], shift, present)
                    adjusted[:, pos] += shift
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
        extra = {}
        if self.residual is not None and self.residual.attention is not None and level_start == 0:
            extra['encoder_hidden'] = outputs.encoder_last_hidden_state
        outputs.logits = self.correct(outputs.logits, outputs.decoder_hidden_states[-1],
                                      decoder_seen, level_start, decoder_history, decoder_path, **extra)
        if labels is not None:
            outputs.loss = F.cross_entropy(outputs.logits.flatten(0, 1), labels.flatten())
        return outputs
