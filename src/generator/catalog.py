"""Batched prefix-constrained beam search for fixed-length TIGER SIDs.

Like HF's prefix_allowed_tokens_fn, filter *after* full-vocabulary log_softmax.
A user's beams have different decoder caches but identical encoder keys/values.
Packing their cross-attention queries together avoids copying the history 30x.
"""

import numpy as np
import torch

def catalog_tables(codes, vocab_size, device):
    """For each depth map (prefix node, next token) to a node, or -1."""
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


