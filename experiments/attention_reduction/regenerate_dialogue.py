"""Re-run the dialogue from the user's decision onward with the discussion span down-weighted.

regenerate_final.py only regenerates the last answer, but the assistant replies kept from
the base run after the rejection already repeat the rejected value. Here every assistant
reply from the reply to the decision turn ("c1.2") through the final answer is generated
again, each time with the proposal turn ("c1.1") and the reply to it down-weighted. The
proposal, the reply to it and all user turns are the base-run texts; user turns after the
decision are replayed verbatim (no User Simulator calls), so every weight sees the same
user messages and the comparison stays paired. Output rows keep all regenerated replies.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import span_attention  # noqa: E402  (registers the attention implementation)
from regenerate_final import (  # noqa: E402
    char_to_token_span, failure_type, greedy_generate, message_char_spans)

SPAN_MODE = "event_from_decision"


def render(tokenizer, messages: list[dict]):
    text = tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return text, encoded["input_ids"], encoded["offset_mapping"]


def prompt_with_span(tokenizer, messages: list[dict], first: int, last: int):
    """Token ids of the prompt and the token span from message `first` to message `last`."""
    text, ids, offsets = render(tokenizer, messages)
    chars = message_char_spans(text, messages)
    return ids, char_to_token_span(offsets, chars[first][0], chars[last][1])


def regenerate(model, tokenizer, record: dict, weight: float, max_new_tokens: int, device: str):
    kinds = [turn["user_kind"] for turn in record["turns"]]
    proposal, decision = kinds.index("c1.1"), kinds.index("c1.2")
    messages = record["messages"]
    first, last = 1 + 2 * proposal, 2 + 2 * proposal   # proposal turn + reply to it
    context = list(messages[:2 + 2 * decision])         # system ... decision user turn
    replies, tokens = [], 0
    for i in range(decision, len(kinds)):
        ids, span = prompt_with_span(tokenizer, context, first, last)
        with span_attention.down_weight(span, weight):
            new = greedy_generate(model, torch.tensor([ids], device=device), max_new_tokens)
        reply = tokenizer.decode(new, skip_special_tokens=True).strip() or "(no response)"
        replies.append(reply)
        tokens += len(new)
        context.append({"role": "assistant", "content": reply})
        if i + 1 < len(kinds):
            context.append(messages[1 + 2 * (i + 1)])  # recorded user turn
    return replies, tokens, span


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intent-root", required=True, help="Intent-Eval checkout (for its verifier)")
    parser.add_argument("--run", required=True, help="full.jsonl of the base multi-turn run")
    parser.add_argument("--dataset", help="default: <intent-root>/data/evaluation/dataset.json")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218",
                        help="empty for a local model directory")
    parser.add_argument("--conditions", nargs="+", default=["discussed"])
    parser.add_argument("--weights", nargs="+", type=float, default=[1.0, 0.1, 0.0])
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0, help="first N dialogues per condition")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.intent_root).resolve()))
    from src.core import score_response  # Intent-Eval verifier

    dataset = json.load(open(args.dataset or Path(args.intent_root) / "data/evaluation/dataset.json"))
    sources = {row["task_id"]: row for row in dataset}
    records = [json.loads(line) for line in open(args.run)]
    records = [r for r in records if r.get("completed") and "messages" in r]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        for line in open(output):
            row = json.loads(line)
            done.add((row["task_id"], row["condition"], row["weight"]))

    revision = args.revision or None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    # device_map loads weights straight to the GPU (the rented host has only 15 GB RAM).
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, dtype=getattr(torch, args.dtype),
        attn_implementation=span_attention.NAME, device_map=args.device).eval()

    for condition in args.conditions:
        todo = sorted((r for r in records if r["condition"] == condition), key=lambda r: r["task_id"])
        if args.limit:
            todo = todo[:args.limit]
        for record in todo:
            task_id = record["task_id"]
            kinds = [turn["user_kind"] for turn in record["turns"]]
            if "c1.1" not in kinds or "c1.2" not in kinds:
                print(json.dumps({"skip": task_id, "condition": condition, "reason": "no decision turn"}), flush=True)
                continue
            source = sources[task_id]
            target = record["compiled_state"]["active_answer"]
            for weight in args.weights:
                if (task_id, condition, weight) in done:
                    continue
                started = time.time()
                replies, tokens, span = regenerate(model, tokenizer, record, weight,
                                                   args.max_new_tokens, args.device)
                score = score_response(source, target, replies[-1])
                row = {
                    "task_id": task_id, "condition": condition, "span_mode": SPAN_MODE,
                    "weight": weight, "span": list(span), "span_tokens": span[1] - span[0],
                    "turns_regenerated": len(replies), "generated_tokens": tokens,
                    "correct": bool(score["correct"]), "normalized_answer": score.get("normalized_answer"),
                    "failure_type": failure_type(score_response, source, condition, replies[-1], bool(score["correct"])),
                    "base_run_correct": bool(record["verifier"].get("correct")),
                    "model": args.model, "revision": args.revision,
                    "seconds": round(time.time() - started, 2), "replies": replies,
                }
                with open(output, "a") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                done.add((task_id, condition, weight))
                print(json.dumps({k: row[k] for k in ("task_id", "condition", "weight", "turns_regenerated",
                                                      "correct", "failure_type", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
