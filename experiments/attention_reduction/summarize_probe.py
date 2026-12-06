"""Does the model know which version is in effect when its answer uses the turned-down one?

For each condition and probe: how often the probe gives the decided version, split by the
base run's final-answer outcome. "Knows but violates" = answers that used the turned-down
version (unadopted_state in "discussed", stale_state in "revision") whose probe gave the
decided version only.

Usage: python summarize_probe.py results/probe/*.jsonl   (judged.jsonl supplies restate labels)
"""

from __future__ import annotations

import collections
import json
import sys

rows = {}
for path in sys.argv[1:]:
    for line in open(path):
        row = json.loads(line)
        key = (row["task_id"], row["condition"], row["probe"])
        if "judged" in row or key not in rows:
            rows[key] = row


def answer(row: dict) -> str:
    """What the probe says is in effect: original, proposed, both, neither, unparsed or unjudged."""
    if row["probe"] == "choice":
        return row["picked"] or "unparsed"
    return row.get("judged", "unjudged")


def outcome(row: dict) -> str:
    if row["base_correct"]:
        return "correct"
    return "turned_down" if row["base_failure_type"] in ("unadopted_state", "stale_state") else "other"


groups = collections.defaultdict(list)
for row in rows.values():
    groups[(row["condition"], row["probe"])].append(row)

print("Final-answer outcome (base run) x what the probe says is in effect")
for (condition, probe), items in sorted(groups.items()):
    decided = items[0]["decided"]
    print(f"\n{condition} / {probe}  (decided version: {decided}; n = {len(items)})")
    for name in ("correct", "turned_down", "other", "all"):
        subset = [r for r in items if name == "all" or outcome(r) == name]
        if not subset:
            continue
        counts = collections.Counter(answer(r) for r in subset)
        right = counts.get(decided, 0)
        print(f"  {name:12s} n={len(subset):3d}  probe gives decided version {right:3d} ({right / len(subset):5.1%})  {dict(counts)}")
    turned = [r for r in items if outcome(r) == "turned_down"]
    if turned:
        knows = sum(answer(r) == decided for r in turned)
        print(f"  knows but violates: {knows}/{len(turned)} answers that used the turned-down version")
