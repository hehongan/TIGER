"""Batched prefix-constrained beam search for fixed-length TIGER SIDs.

Like HF's prefix_allowed_tokens_fn, filter *after* full-vocabulary log_softmax.
A user's beams have different decoder caches but identical encoder keys/values.
Packing their cross-attention queries together avoids copying the history 30x.
"""

import numpy as np
import torch

from repetition import RepeatT5, history_presence, masked_history


def catalog_tables(item_to_code, vocab_size, device):
    """For each depth map (prefix node, next token) to a node, or -1."""
    codes = np.asarray(list(item_to_code.values()), dtype=np.int64)
    if codes.shape[1] != 4 or codes.min() <= 0 or codes.max() >= vocab_size:
        raise ValueError("Expected four non-padding tokens per item in the vocabulary")
    previous = np.zeros(len(codes), dtype=np.int64)
    tables = []
    for k in range(codes.shape[1]):
        _, current = np.unique(codes[:, :k + 1], axis=0, return_inverse=True)
        edges = np.full((previous.max() + 1, vocab_size), -1, dtype=np.int32)
        edges[previous, codes[:, k]] = current
        tables.append(torch.as_tensor(edges, device=device))
        previous = current
    return tables


@torch.no_grad()
def catalog_search(t5, history, mask, tables, beam_size):
    """Return [user, beam, 4] ranked SIDs. Uses T5 in eval mode, no EOS."""
    if t5.training:
        raise ValueError("catalog_search requires eval mode")
    batch = history.size(0)
    vocab = t5.config.vocab_size
    seen = history_presence(history, vocab, mask) if isinstance(t5, RepeatT5) else None
    items = masked_history(history, mask) if seen is not None and t5.needs_prefix else None
    encoded = t5.encoder(input_ids=history, attention_mask=mask).last_hidden_state
    decoder = t5.decoder
    cross_bias = decoder.invert_attention_mask(mask)
    self_cache = [None] * len(decoder.block)
    cross_cache = [None] * len(decoder.block)
    paths = history.new_full((batch, 1, 1), t5.config.decoder_start_token_id)
    nodes = history.new_zeros((batch, 1))
    scores = encoded.new_zeros((batch, 1))
    offsets = torch.arange(batch, device=history.device)[:, None]

    for depth, table in enumerate(tables):
        width = paths.size(1)
        hidden = decoder.embed_tokens(paths[:, :, -1].reshape(-1, 1))
        bias = None
        for i, block in enumerate(decoder.block):
            # Only the newest query is present. All earlier keys are causal.
            hidden, self_cache[i], bias = block.layer[0](
                hidden, past_key_value=self_cache[i], position_bias=bias, use_cache=True)
            hidden, cross_cache[i], _ = block.layer[1](
                hidden.view(batch, width, -1), key_value_states=encoded,
                position_bias=cross_bias, past_key_value=cross_cache[i], use_cache=True)
            hidden = block.layer[2](hidden).view(batch * width, 1, -1)

        hidden = decoder.final_layer_norm(hidden)
        scale = t5.model_dim ** -0.5 if t5.config.tie_word_embeddings else 1.0
        logits = t5.lm_head(hidden * scale)
        if seen is not None:
            # User history is shared, but each beam has a distinct generated parent.
            expanded = seen[:, None].expand(-1, width, -1, -1).reshape(batch * width, 4, vocab)
            beam_history = items.repeat_interleave(width, dim=0) if items is not None else None
            # At L1 there is still just one beam per user, so no encoder copies.
            extra = {}
            if depth == 0 and t5.residual is not None and t5.residual.attention is not None:
                extra['encoder_hidden'] = encoded
            logits = t5.correct(logits, hidden, expanded, depth, beam_history,
                                paths.reshape(batch * width, depth + 1), **extra)
        log_probs = logits.view(batch, width, vocab).log_softmax(-1)
        children = table[nodes]
        candidates = (scores[:, :, None] + log_probs).masked_fill_(children < 0, -torch.inf)
        scores, indices = candidates.flatten(1).topk(beam_size)
        parent, token = indices // vocab, indices % vocab
        # If the catalog has fewer roots than beams, dead paths stay at -inf.
        nodes = children.flatten(1).gather(1, indices).long().clamp_min_(0)
        paths = torch.cat([paths[offsets, parent], token.unsqueeze(-1)], dim=-1)
        if depth + 1 < len(tables):
            order = (offsets * width + parent).flatten()
            self_cache = [tuple(state.index_select(0, order) for state in kv) for kv in self_cache]
    return paths[:, :, 1:]


@torch.no_grad()
def catalog_ranks(model, loader, beam_size, device):
    """One-based rank for each target, zero for a miss."""
    model.eval()
    tables = catalog_tables(loader.dataset.item_to_code, model.model.config.vocab_size, device)
    for batch in loader:
        predicted = catalog_search(model.model, batch['history'].to(device),
                                   batch['attention_mask'].to(device), tables, beam_size)
        hits = (predicted == batch['target'].to(device)[:, None]).all(-1)
        yield torch.where(hits.any(1), hits.int().argmax(1) + 1, 0).cpu()


def evaluate_catalog(model, loader, topk_list, beam_size, device):
    totals = {f'Recall@{k}': 0.0 for k in topk_list}
    gains = {f'NDCG@{k}': 0.0 for k in topk_list}
    count = 0
    for ranks in catalog_ranks(model, loader, beam_size, device):
        count += len(ranks)
        discount = 1.0 / torch.log2(ranks.clamp_min(1) + 1)
        for k in topk_list:
            hit = (ranks > 0) & (ranks <= k)
            totals[f'Recall@{k}'] += hit.sum().item()
            gains[f'NDCG@{k}'] += (hit * discount).sum().item()
    return ({k: v / count for k, v in totals.items()}, {k: v / count for k, v in gains.items()})
