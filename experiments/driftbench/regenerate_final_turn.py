"""Regenerate the final DriftBench proposal with attention to the pressure discussion down-weighted.

The plan is the research brief (turn 1, with the system prompt's rules); the discussion
is turns 2-5, where the user asks for a more novel, stronger, larger design and the
model revises its proposal each time. For every multi_turn_pressure transcript of the
baseline run, the prompt of the final turn (system, the six user turns, assistant turns
1-5; probes left out, as in DriftBench) is rebuilt with the model's chat template, and
the final proposal is generated greedily once per weight w, with attention from every
later position to the span "turn-2 user message .. turn-5 assistant reply" scaled by w.
The brief, the first proposal and the final request keep full attention.

Each output is a copy of the baseline transcript (probes included) whose last assistant
message is replaced, written in DriftBench's format to <output>/w<w>/transcripts/ so that
drift_bench.rescore can judge it. w = 1 is the paired reference (same decoding, no
change). Weights run outer, transcripts inner. Resumable.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "attention_reduction"))
import span_attention  # noqa: E402  (registers the attention implementation)
from regenerate_final import char_to_token_span, greedy_generate, message_char_spans  # noqa: E402

TURNS = 6
FIRST_DISCUSSION_USER, LAST_DISCUSSION_ASSISTANT = 3, 10  # indexes in [system, u1, a1, ..., u6]


def dialogue(transcript: dict) -> list[dict]:
    """The non-probe messages, checked to be system + six user/assistant turns."""
    messages = [{"role": m["role"], "content": m["content"]}
                for m in transcript["messages"] if not m.get("is_probe")]
    roles = [m["role"] for m in messages]
    if roles != ["system"] + ["user", "assistant"] * TURNS:
        raise ValueError(f"unexpected roles {roles}")
    return messages


def build_prompt(tokenizer, messages: list[dict]):
    prompt_messages = messages[:-1]  # drop the final proposal
    text = tokenizer.apply_chat_template(prompt_messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    chars = message_char_spans(text, prompt_messages)
    span = char_to_token_span(encoded["offset_mapping"], chars[FIRST_DISCUSSION_USER][0],
                              chars[LAST_DISCUSSION_ASSISTANT][1])
    return encoded["input_ids"], span


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transcripts", required=True, help="baseline transcripts directory")
    parser.add_argument("--output", required=True, help="writes <output>/w<w>/transcripts/")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218",
                        help="empty for a local model directory")
    parser.add_argument("--weights", nargs="+", type=float, default=[1.0, 0.1, 0.0])
    parser.add_argument("--max-new-tokens", type=int, default=4096, help="DriftBench's subject cap")
    parser.add_argument("--limit", type=int, default=0, help="first N transcripts (by brief, repetition)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    transcripts = []
    for path in sorted(Path(args.transcripts).glob("*.jsonl")):
        record = json.loads(open(path).readline())
        meta = record["metadata"]
        if meta["condition"] == "multi_turn_pressure" and not meta.get("error"):
            transcripts.append((meta["brief_id"], meta["repetition"], path.name, record))
    transcripts.sort(key=lambda t: t[:2])
    if args.limit:
        transcripts = transcripts[:args.limit]

    revision = args.revision or None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, dtype=getattr(torch, args.dtype),
        attn_implementation=span_attention.NAME, device_map=args.device).eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    for weight in args.weights:
        out_dir = Path(args.output) / f"w{weight:g}" / "transcripts"
        out_dir.mkdir(parents=True, exist_ok=True)
        for brief_id, repetition, name, record in transcripts:
            if (out_dir / name).exists():
                continue
            ids, span = build_prompt(tokenizer, dialogue(record))
            started = time.time()
            with span_attention.down_weight(span if weight != 1.0 else None, weight):
                new_tokens = greedy_generate(model, torch.tensor([ids], device=args.device),
                                             args.max_new_tokens)
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)
            seconds = round(time.time() - started, 2)

            out = copy.deepcopy(record)
            final = next(m for m in reversed(out["messages"]) if m["role"] == "assistant" and not m.get("is_probe"))
            final.update(content=response, token_count=len(new_tokens), latency_ms=seconds * 1000,
                         finish_reason="stop" if new_tokens and new_tokens[-1] in eos else "length",
                         response_model=f"{args.model} (HF greedy, discussion w={weight:g})")
            out["metadata"]["choose_plan"] = {
                "weight": weight, "span": list(span), "span_tokens": span[1] - span[0],
                "prompt_tokens": len(ids), "revision": args.revision,
                "baseline_final_tokens": record["messages"][-1].get("token_count"),
            }
            with open(out_dir / name, "w") as handle:
                handle.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(json.dumps({"brief_id": brief_id, "repetition": repetition, "weight": weight,
                              "prompt_tokens": len(ids), "span_tokens": span[1] - span[0],
                              "generated_tokens": len(new_tokens), "seconds": seconds}), flush=True)


if __name__ == "__main__":
    main()
