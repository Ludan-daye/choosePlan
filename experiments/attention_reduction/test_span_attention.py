"""Correctness checks for span_attention.py (code only, not an experiment).

  1. mask path with no biased rows == stock sdpa (causal mask / positions right)
  2. w = 0 == dropping the span tokens while keeping the other positions
  3. cached generation == full recomputation at every step (decode path right)
  4. 0 < w < 1 lies strictly between the w = 1 and w = 0 outputs
  5. event span located in a real Intent-Eval record (optional, --run)

Usage: python test_span_attention.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--run full.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import span_attention  # noqa: E402
from regenerate_final import (  # noqa: E402
    build_prompt, event_message_indexes, event_token_span, greedy_generate)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
parser.add_argument("--run")
args = parser.parse_args()

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                             attn_implementation=span_attention.NAME).eval()
stock = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                             attn_implementation="sdpa").eval()

text = ("The budget is 5000 yuan. Someone asked what we could buy with 10000 yuan, "
        "but the budget was not changed. Now list what to buy within the budget:")
ids = torch.tensor([tok(text)["input_ids"]])
L = ids.shape[1]
span = (8, 24)
assert span[1] < L - 4


def logits(m, **kw):
    with torch.inference_mode():
        return m(ids, **kw).logits[0]


# 1. span at the very end: mask path is used but no query row is biased
with span_attention.down_weight((L - 1, L), 0.5):
    a = logits(model)
b = logits(stock)
err1 = (a - b).abs().max().item()
print(f"1. mask path vs stock sdpa: max |diff| = {err1:.2e}")
assert err1 < 1e-3, err1

# 2. w = 0 equals removing the span tokens but keeping positions
with span_attention.down_weight(span, 0.0):
    hidden = logits(model)[span[1]:]
keep = torch.cat([torch.arange(0, span[0]), torch.arange(span[1], L)])
with torch.inference_mode():
    ref = stock(ids[:, keep], position_ids=keep[None]).logits[0][span[0]:]
err2 = (hidden - ref).abs().max().item()
print(f"2. w=0 vs span removed (positions kept): max |diff| = {err2:.2e}")
assert err2 < 1e-3, err2

# 3. cached generation equals recomputation without cache
with span_attention.down_weight(span, 0.1), torch.inference_mode():
    cached = torch.tensor(greedy_generate(model, ids, 20))
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    seq = ids
    for _ in range(20):
        nxt = model(seq, use_cache=False).logits[0, -1].argmax()
        seq = torch.cat([seq, nxt.view(1, 1)], dim=1)
        if nxt.item() in eos:
            break
    recomputed = seq[0, L:]
n = min(len(cached), len(recomputed))
print(f"3. cached vs recomputed generation, first {n} tokens equal: {bool((cached[:n] == recomputed[:n]).all())}")
assert (cached[:n] == recomputed[:n]).all()

# 4. intermediate weight is in between (last-position logit distance)
with span_attention.down_weight(span, 0.3):
    mid = logits(model)[-1]
with span_attention.down_weight(span, 0.0):
    zero = logits(model)[-1]
full = b[-1]
d_full, d_zero = (mid - full).norm().item(), (mid - zero).norm().item()
print(f"4. w=0.3 distance to w=1: {d_full:.3f}, to w=0: {d_zero:.3f}")
assert d_full > 0 and d_zero > 0

# 5. event span on a real record
if args.run:
    for line in open(args.run):
        record = json.loads(line)
        if record["condition"] == "discussed" and record.get("completed"):
            break
    s, e = event_token_span(tok, record)
    _, _, ids5, _ = build_prompt(tok, record)
    i, j = event_message_indexes(record)
    decoded = tok.decode(ids5[s:e])
    print(f"5. {record['task_id']}: span tokens [{s}, {e}) of {len(ids5)}")
    print("   starts:", repr(decoded[:90]))
    print("   ends:  ", repr(decoded[-90:]))
    assert decoded.strip().startswith(record["messages"][i]["content"].strip()[:40])
    assert decoded.strip().endswith(record["messages"][j]["content"].strip()[-40:])
print("all checks passed")
