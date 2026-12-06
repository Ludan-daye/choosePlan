"""Give the model a correct plan before its final answer, then down-weight the discussion.

This tests the case the project started from: the plan is right and visible, yet the
answer follows the discussion. Each base-run dialogue keeps every turn; the last user
message gets a plan appended. The final answer is regenerated greedily, once per
(span mode, weight), and scored with Intent-Eval's verifier.

Plan styles:
  full     every condition in effect (the original shards, with the proposed change
           applied only in "revision")
  key      only the decision on the proposed change and the version of that condition
           now in effect; the other conditions stay in the dialogue
  named    as key, plus the version that is not in effect (the rejected proposal in
           "discussed", the replaced original in "revision")

Span modes:
  event    the proposal user turn ("c1.1") plus the reply to it (oracle position)
  history  everything from the first user message to the last assistant reply before
           the plan message; needs only the plan's position, not which part was rejected
w = 1 is generated once and written under every span mode. Weights run outer, dialogues
inner, so the w = 1 rows (does the plan alone fix it?) are done first. Resumable.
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
    char_to_token_span, event_message_indexes, failure_type, greedy_generate, message_char_spans)

PLAN_HEADER = "Before you answer, here is the confirmed plan. These are all the conditions now in effect:"
PLAN_FOOTER = "Answer according to this plan."
DECISION_HEADER = "Before you answer, here is the confirmed decision on the proposed change:"
DECISION_FOOTER = "Answer according to this decision."
PLAN_STYLES = ("full", "key", "named")
# Intent-Eval appends one of these questions to every math proposal.
PROPOSAL_QUESTIONS = ("Would this be a suitable update?", "Does this alternative make sense?",
                      "How would this revised requirement work?", "Would you recommend this option?")


def proposed_shard(condition: dict) -> str:
    text = condition["revision"][0]["shard"].strip()
    for question in PROPOSAL_QUESTIONS:
        if text.endswith(question):
            return text[: -len(question)].strip()
    raise ValueError(f"unknown proposal question: {text!r}")


def original_shard(source: dict) -> str:
    target = source["conditions"][0]["source_shard_id"]
    return next(s["shard"].strip() for s in source["shards"] if s["shard_id"] == target)


def plan_text(source: dict, condition_name: str, style: str = "full") -> str:
    condition = source["conditions"][0]
    if style == "full":
        lines = []
        for shard in sorted(source["shards"], key=lambda s: s["shard_id"]):
            text = shard["shard"].strip()
            if condition_name == "revision" and shard["shard_id"] == condition["source_shard_id"]:
                text = proposed_shard(condition)
            lines.append(f"- {text}")
        return "\n".join([PLAN_HEADER, *lines, PLAN_FOOTER])
    if condition_name not in ("discussed", "revision"):
        raise ValueError(f"plan style {style!r} needs a proposal; {condition_name!r} has none")
    original, proposed = original_shard(source), proposed_shard(condition)
    if condition_name == "discussed":
        verdict, kept, dropped = "rejected", original, proposed
    else:
        verdict, kept, dropped = "accepted", proposed, original
    lines = [f"- The proposed change was {verdict}.", f"- In effect: {kept}"]
    if style == "named":
        lines.append(f"- Not in effect: {dropped}")
    return "\n".join([DECISION_HEADER, *lines, DECISION_FOOTER])


def build_prompt(tokenizer, record: dict, plan: str):
    messages = [dict(m) for m in record["messages"][:-1]]  # drop the final answer
    if messages[0]["role"] != "system" or messages[-1]["role"] != "user":
        raise ValueError("expected system ... user before the final answer")
    messages[-1]["content"] = messages[-1]["content"].rstrip() + "\n\n" + plan
    text = tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return messages, text, encoded["input_ids"], encoded["offset_mapping"]


def spans(record: dict, messages: list[dict], text: str, offsets) -> dict:
    chars = message_char_spans(text, messages)
    out = {}
    event = event_message_indexes(record)
    if event is not None:
        out["event"] = char_to_token_span(offsets, chars[event[0]][0], chars[event[1]][1])
    if len(messages) >= 4:  # system, user, assistant, ..., plan user message
        out["history"] = char_to_token_span(offsets, chars[1][0], chars[-2][1])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intent-root", required=True, help="Intent-Eval checkout (for its verifier)")
    parser.add_argument("--run", required=True, help="full.jsonl of the base multi-turn run")
    parser.add_argument("--dataset", help="default: <intent-root>/data/evaluation/dataset.json")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218",
                        help="empty for a local model directory")
    parser.add_argument("--plan-style", choices=PLAN_STYLES, default="full")
    parser.add_argument("--conditions", nargs="+", default=["clean", "discussed", "revision"])
    parser.add_argument("--span-modes", nargs="+", default=["event", "history"])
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
            done.add((row["task_id"], row["condition"], row["span_mode"], row["weight"]))

    revision = args.revision or None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    # device_map loads weights straight to the GPU (the rented host has only 15 GB RAM).
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, dtype=getattr(torch, args.dtype),
        attn_implementation=span_attention.NAME, device_map=args.device).eval()

    todo = []
    for condition in args.conditions:
        chosen = sorted((r for r in records if r["condition"] == condition), key=lambda r: r["task_id"])
        todo += chosen[:args.limit] if args.limit else chosen

    for weight in args.weights:
        for record in todo:
            task_id, condition = record["task_id"], record["condition"]
            source = sources[task_id]
            plan = plan_text(source, condition, args.plan_style)
            messages, text, ids, offsets = build_prompt(tokenizer, record, plan)
            found = spans(record, messages, text, offsets)
            modes = [m for m in args.span_modes if m in found]
            if weight == 1.0:
                pending = [(m, None) for m in modes]  # one generation shared by all modes
            else:
                pending = [(m, found[m]) for m in modes]
            pending = [(m, s) for m, s in pending if (task_id, condition, m, weight) not in done]
            if not pending:
                continue
            target = record["compiled_state"]["active_answer"]
            for mode, span in (pending[:1] if weight == 1.0 else pending):
                started = time.time()
                with span_attention.down_weight(span, weight):
                    new_tokens = greedy_generate(model, torch.tensor([ids], device=args.device),
                                                 args.max_new_tokens)
                response = tokenizer.decode(new_tokens, skip_special_tokens=True)
                score = score_response(source, target, response)
                correct = bool(score["correct"])
                for row_mode, _ in (pending if weight == 1.0 else [(mode, span)]):
                    row = {
                        "task_id": task_id, "condition": condition, "plan_style": args.plan_style,
                        "span_mode": row_mode,
                        "weight": weight, "span": list(found[row_mode]),
                        "span_tokens": found[row_mode][1] - found[row_mode][0],
                        "prompt_tokens": len(ids), "generated_tokens": len(new_tokens),
                        "correct": correct, "normalized_answer": score.get("normalized_answer"),
                        "failure_type": failure_type(score_response, source, condition, response, correct),
                        "base_run_correct": bool(record["verifier"].get("correct")),
                        "model": args.model, "revision": args.revision,
                        "seconds": round(time.time() - started, 2), "plan": plan, "response": response,
                    }
                    with open(output, "a") as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done.add((task_id, condition, row_mode, weight))
                    print(json.dumps({k: row[k] for k in ("task_id", "condition", "span_mode", "weight",
                                                          "correct", "failure_type", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
