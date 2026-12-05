"""Down-weight attention to one token span (the discussion) from all later positions.

For every query position q >= end, the attention logits to keys in [start, end)
get + log(w) before the softmax, i.e. their unnormalised weight is multiplied
by w. w = 1 leaves the model unchanged; w = 0 hides the span completely while
keeping every token's position. Queries inside or before the span are not
changed. Batch size 1 only; positions are taken as the key index, which holds
for a plain DynamicCache without padding or sliding windows (Qwen2.5/Qwen3).
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

try:  # transformers >= 4.53 builds masks per attention implementation
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
except ImportError:  # pragma: no cover
    AttentionMaskInterface = sdpa_mask = None

NAME = "span_bias_sdpa"
_STATE: dict = {"span": None, "weight": 1.0}


def _span_bias_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    span, weight = _STATE["span"], _STATE["weight"]
    if span is None or weight == 1.0:
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      scaling=scaling, dropout=dropout, **kwargs)
    if query.shape[0] != 1:
        raise ValueError("span attention supports batch size 1 only")
    start, end = span
    q_len, k_len = query.shape[2], key.shape[2]
    device, dtype = query.device, query.dtype
    q_pos = torch.arange(k_len - q_len, k_len, device=device)
    k_pos = torch.arange(k_len, device=device)
    neg = torch.finfo(dtype).min
    mask = torch.zeros(q_len, k_len, device=device, dtype=dtype)
    mask.masked_fill_(k_pos[None, :] > q_pos[:, None], neg)
    biased = (q_pos[:, None] >= end) & (k_pos[None, :] >= start) & (k_pos[None, :] < end)
    mask.masked_fill_(biased, neg if weight == 0 else math.log(weight))
    kwargs.pop("is_causal", None)
    return sdpa_attention_forward(module, query, key, value, mask[None, None],
                                  scaling=scaling, dropout=dropout, is_causal=False, **kwargs)


AttentionInterface.register(NAME, _span_bias_attention)
if AttentionMaskInterface is not None:
    AttentionMaskInterface.register(NAME, sdpa_mask)


@contextmanager
def down_weight(span: tuple[int, int] | None, weight: float):
    """Apply the bias to token span [start, end) inside this block."""
    if span is not None and not (0 <= span[0] < span[1]):
        raise ValueError(f"bad span {span}")
    if not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    previous = dict(_STATE)
    _STATE.update(span=tuple(span) if span else None, weight=float(weight))
    try:
        yield
    finally:
        _STATE.clear()
        _STATE.update(previous)
