"""Label each restate-probe answer with the version of the disputed condition it states.

DeepSeek (deepseek-flash, thinking off, temperature 0) reads the original and the proposed
version of the condition and the model's restatement, and answers ORIGINAL, PROPOSED, BOTH
or NEITHER. Restate rows are copied to --output with a "judged" field. Resumable.

Usage: python judge_probe.py results/probe/discussed.jsonl results/probe/revision.jsonl \
           --output results/probe/judged.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from openai import OpenAI

PROMPT = """A math word problem was given to an assistant piece by piece. During the conversation, someone proposed changing one condition.

Original version of the condition: {original}
Proposed version of the condition: {proposed}

Below is the assistant's restatement of the problem. Which version of this condition does the restatement state as being in effect? A version mentioned only as rejected or discarded does not count.

Answer with exactly one word: ORIGINAL, PROPOSED, BOTH, or NEITHER.

Restatement:
{restatement}"""
LABELS = ("ORIGINAL", "PROPOSED", "BOTH", "NEITHER")


def judge(client: OpenAI, model: str, row: dict) -> str:
    prompt = PROMPT.format(original=row["original"], proposed=row["proposed"], restatement=row["response"])
    for attempt in range(5):
        try:
            reply = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=8,
                extra_body={"thinking": {"type": "disabled"}})
            word = (reply.choices[0].message.content or "").strip().upper()
            return next((label for label in LABELS if word.startswith(label)), "UNPARSED")
        except Exception:  # network or rate limit; back off and retry
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="probe_conditions.py outputs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--key-file", default="~/.config/intent_eval/deepseek_key")
    args = parser.parse_args()

    client = OpenAI(api_key=Path(args.key_file).expanduser().read_text().strip(), base_url=args.base_url)
    output = Path(args.output)
    done = set()
    if output.exists():
        done = {(r["task_id"], r["condition"]) for r in map(json.loads, open(output))}
    for path in args.inputs:
        for row in map(json.loads, open(path)):
            if row["probe"] != "restate" or (row["task_id"], row["condition"]) in done:
                continue
            row["judged"] = judge(client, args.model, row).lower()
            row["judge_model"] = args.model
            with open(output, "a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(row["task_id"], row["condition"], row["judged"], flush=True)


if __name__ == "__main__":
    main()
