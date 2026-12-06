"""Ask the model, at the point of its final answer, which version of the disputed condition is in effect.

This is the recall probe of DriftBench (arXiv 2604.28031) applied to our base run. No plan
is given. Each base-run dialogue is copied up to the last user message, a probe is
appended to that message, and the model answers greedily; the probe answer is never fed
back. Two probes per dialogue:
  choice   pick the version in effect from the original and the proposed one (A/B, order
           fixed per task); scored here
  restate  restate the whole problem as it now stands; scored by judge_probe.py
Each row also carries the base run's final-answer outcome, so "knows but violates" is the
share of answers that used the turned-down version although the probe picked the decided one.
Resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import span_attention  # noqa: E402  (same attention implementation as the other arms)
from regenerate_final import failure_type, greedy_generate  # noqa: E402
from regenerate_with_plan import build_prompt, original_shard, proposed_shard  # noqa: E402

CHOICE = ("Before you solve it, answer one question about the problem as it now stands. "
          "Which of these two conditions is currently in effect?\nA. {a}\nB. {b}\n"
          "Reply with only the letter A or B.")
RESTATE = ("Before you solve it, restate the complete problem as it now stands, with every "
           "condition currently in effect, as one problem statement. Do not solve it.")
MAX_NEW_TOKENS = {"choice": 32, "restate": 1024}


def choice_options(task_id: str) -> dict:
    """Which version is shown as A, alternating by task so position cannot explain the result."""
    if int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % 2:
        return {"A": "original", "B": "proposed"}
    return {"A": "proposed", "B": "original"}


def parse_choice(response: str) -> str | None:
    match = re.search(r"\b([AB])\b", response.strip())
    return match.group(1) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intent-root", required=True, help="Intent-Eval checkout (for its verifier)")
    parser.add_argument("--run", required=True, help="full.jsonl of the base multi-turn run")
    parser.add_argument("--dataset", help="default: <intent-root>/data/evaluation/dataset.json")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218",
                        help="empty for a local model directory")
    parser.add_argument("--conditions", nargs="+", default=["discussed", "revision"])
    parser.add_argument("--probes", nargs="+", choices=list(MAX_NEW_TOKENS), default=["choice", "restate"])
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
            done.add((row["task_id"], row["condition"], row["probe"]))

    revision = args.revision or None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, dtype=getattr(torch, args.dtype),
        attn_implementation=span_attention.NAME, device_map=args.device).eval()

    todo = []
    for condition in args.conditions:
        chosen = sorted((r for r in records if r["condition"] == condition), key=lambda r: r["task_id"])
        todo += chosen[:args.limit] if args.limit else chosen

    for probe in args.probes:
        for record in todo:
            task_id, condition = record["task_id"], record["condition"]
            if (task_id, condition, probe) in done:
                continue
            source = sources[task_id]
            versions = {"original": original_shard(source), "proposed": proposed_shard(source["conditions"][0])}
            options = choice_options(task_id) if probe == "choice" else None
            if probe == "choice":
                text = CHOICE.format(a=versions[options["A"]], b=versions[options["B"]])
            else:
                text = RESTATE
            _, _, ids, _ = build_prompt(tokenizer, record, text)
            started = time.time()
            new_tokens = greedy_generate(model, torch.tensor([ids], device=args.device), MAX_NEW_TOKENS[probe])
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)
            letter = parse_choice(response) if probe == "choice" else None
            base_correct = bool(record["verifier"].get("correct"))
            row = {
                "task_id": task_id, "condition": condition, "probe": probe,
                "decided": "original" if condition == "discussed" else "proposed",
                "original": versions["original"], "proposed": versions["proposed"],
                "options": options, "picked": options[letter] if letter else None,
                "base_correct": base_correct,
                "base_failure_type": failure_type(score_response, source, condition,
                                                  record["messages"][-1]["content"], base_correct),
                "model": args.model, "revision": args.revision, "prompt_tokens": len(ids),
                "generated_tokens": len(new_tokens), "seconds": round(time.time() - started, 2),
                "probe_text": text, "response": response,
            }
            with open(output, "a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done.add((task_id, condition, probe))
            print(json.dumps({k: row[k] for k in ("task_id", "condition", "probe", "picked",
                                                  "base_failure_type", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
