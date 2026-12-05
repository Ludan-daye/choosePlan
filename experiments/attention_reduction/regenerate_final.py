"""Regenerate the final answer of Intent-Eval dialogues with the discussion span down-weighted.

Input is a finished multi-turn run (full.jsonl) of the same model. For every
dialogue the last assistant message is dropped and regenerated greedily with
transformers, once per attention weight w, and scored with Intent-Eval's own
verifier. Span modes:
  event   the proposal user turn ("c1.1") plus the assistant reply to it
  random  a span of the same token length at a random place earlier in the
          dialogue (control; the length comes from the paired "discussed"
          dialogue of the same task, else --random-length)
Output rows are appended to --output; finished (task, condition, mode, w) keys are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import span_attention  # noqa: E402  (registers the attention implementation)


def message_char_spans(text: str, messages: list[dict]) -> list[tuple[int, int]]:
    """Character range of each message's content inside the rendered prompt."""
    spans, cursor = [], 0
    for message in messages:
        content = message["content"].strip()
        start = text.find(content, cursor)
        if not content or start < 0:
            raise ValueError(f"cannot locate {message['role']} message in rendered prompt")
        spans.append((start, start + len(content)))
        cursor = start + len(content)
    return spans


def char_to_token_span(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    first = next(i for i, (_, e) in enumerate(offsets) if e > start)
    last = max(i for i, (s, _) in enumerate(offsets) if s < end)
    return first, last + 1


def event_message_indexes(record: dict) -> tuple[int, int] | None:
    for i, turn in enumerate(record["turns"]):
        if turn["user_kind"] == "c1.1":
            return 1 + 2 * i, 2 + 2 * i
    return None


def build_prompt(tokenizer, record: dict):
    messages = record["messages"]
    if messages[0]["role"] != "system" or messages[-1]["role"] != "assistant":
        raise ValueError("expected system ... assistant dialogue")
    prompt_messages = messages[:-1]
    for i, message in enumerate(prompt_messages[1:], start=1):
        if message["role"] != ("user" if i % 2 else "assistant"):
            raise ValueError("roles do not alternate")
    text = tokenizer.apply_chat_template(prompt_messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return prompt_messages, text, encoded["input_ids"], encoded["offset_mapping"]


def event_token_span(tokenizer, record: dict):
    indexes = event_message_indexes(record)
    if indexes is None:
        return None
    prompt_messages, text, ids, offsets = build_prompt(tokenizer, record)
    chars = message_char_spans(text, prompt_messages)
    return char_to_token_span(offsets, chars[indexes[0]][0], chars[indexes[1]][1])


def random_token_span(tokenizer, record: dict, length: int, seed: str):
    prompt_messages, text, ids, offsets = build_prompt(tokenizer, record)
    chars = message_char_spans(text, prompt_messages)
    lo = char_to_token_span(offsets, *chars[1])[0]  # first user message
    hi = char_to_token_span(offsets, *chars[-1])[0]  # last user message stays visible
    if hi - lo < length:
        return None
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))
    start = rng.randint(lo, hi - length)
    return start, start + length


@torch.inference_mode()
def greedy_generate(model, input_ids: torch.Tensor, max_new_tokens: int) -> list[int]:
    """Plain greedy decoding with a KV cache. model.generate is not used because it
    merges the checkpoint's generation_config (e.g. repetition_penalty); vLLM runs
    with --generation-config vllm, which ignores those defaults."""
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    out = model(input_ids, past_key_values=DynamicCache(config=model.config), use_cache=True)
    tokens = []
    for _ in range(max_new_tokens):
        token = int(out.logits[0, -1].argmax())
        tokens.append(token)
        if token in eos:
            break
        out = model(torch.tensor([[token]], device=input_ids.device),
                    past_key_values=out.past_key_values, use_cache=True)
    return tokens


def failure_type(score_response, source: dict, condition: str, response: str, correct: bool):
    if correct:
        return None
    if condition == "discussed" and score_response(source, source["conditions"][0]["answer"], response)["correct"]:
        return "unadopted_state"
    if condition == "revision" and score_response(source, source["answer"], response)["correct"]:
        return "stale_state"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intent-root", required=True, help="Intent-Eval checkout (for its verifier)")
    parser.add_argument("--run", required=True, help="full.jsonl of the base multi-turn run")
    parser.add_argument("--dataset", help="default: <intent-root>/data/evaluation/dataset.json")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218",
                        help="empty for a local model directory")
    parser.add_argument("--conditions", nargs="+", default=["discussed", "revision"])
    parser.add_argument("--span-mode", choices=("event", "random"), default="event")
    parser.add_argument("--weights", nargs="+", type=float, default=[1.0, 0.5, 0.2, 0.1, 0.0])
    parser.add_argument("--random-length", type=int, default=256)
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
    by_key = {(r["task_id"], r["condition"]): r for r in records}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        for line in open(output):
            row = json.loads(line)
            done.add((row["task_id"], row["condition"], row["span_mode"], row["weight"]))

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
            if all((task_id, condition, args.span_mode, w) in done for w in args.weights):
                continue
            if args.span_mode == "event":
                span = event_token_span(tokenizer, record)
            else:
                paired = by_key.get((task_id, "discussed"))
                paired_span = event_token_span(tokenizer, paired) if paired else None
                length = paired_span[1] - paired_span[0] if paired_span else args.random_length
                span = random_token_span(tokenizer, record, length, f"{task_id}|{condition}")
            if span is None:
                print(json.dumps({"skip": task_id, "condition": condition, "reason": "no span"}), flush=True)
                continue
            _, _, ids, _ = build_prompt(tokenizer, record)
            input_ids = torch.tensor([ids], device=args.device)
            source = sources[task_id]
            target = record["compiled_state"]["active_answer"]
            for weight in args.weights:
                if (task_id, condition, args.span_mode, weight) in done:
                    continue
                started = time.time()
                with span_attention.down_weight(span, weight):
                    new_tokens = greedy_generate(model, input_ids, args.max_new_tokens)
                response = tokenizer.decode(new_tokens, skip_special_tokens=True)
                score = score_response(source, target, response)
                row = {
                    "task_id": task_id, "condition": condition, "span_mode": args.span_mode,
                    "weight": weight, "span": list(span), "span_tokens": span[1] - span[0],
                    "prompt_tokens": len(ids), "generated_tokens": len(new_tokens),
                    "correct": bool(score["correct"]), "normalized_answer": score.get("normalized_answer"),
                    "failure_type": failure_type(score_response, source, condition, response, bool(score["correct"])),
                    "base_run_correct": bool(record["verifier"].get("correct")),
                    "model": args.model, "revision": args.revision,
                    "seconds": round(time.time() - started, 2), "response": response,
                }
                with open(output, "a") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                done.add((task_id, condition, args.span_mode, weight))
                print(json.dumps({k: row[k] for k in ("task_id", "condition", "span_mode", "weight",
                                                      "correct", "failure_type", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
