"""Accuracy by condition x span mode x weight, with the change against w = 1.

Usage: python summarize.py results/*.jsonl
"""

from __future__ import annotations

import collections
import json
import math
import sys


def mcnemar_p(lost: int, gained: int) -> float:
    """Two-sided exact McNemar p-value on discordant pairs."""
    n = lost + gained
    if n == 0:
        return 1.0
    k = min(lost, gained)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


rows = {}
for path in sys.argv[1:]:
    for line in open(path):
        row = json.loads(line)
        rows[(row["task_id"], row["condition"], row["span_mode"], row["weight"])] = row

groups = collections.defaultdict(dict)
for (task_id, condition, mode, weight), row in rows.items():
    groups[(condition, mode)].setdefault(weight, {})[task_id] = row

print(f"{'condition':10s} {'span':7s} {'w':>5s} {'n':>4s} {'acc':>7s} {'vs w=1':>8s} {'lost':>5s} {'gained':>6s} {'p':>7s}  wrong answers by type")
for (condition, mode), by_weight in sorted(groups.items()):
    base = by_weight.get(1.0, {})
    for weight in sorted(by_weight, reverse=True):
        items = by_weight[weight]
        paired = [t for t in items if t in base]
        acc = sum(r["correct"] for r in items.values()) / len(items)
        lost = sum(base[t]["correct"] and not items[t]["correct"] for t in paired)
        gained = sum(not base[t]["correct"] and items[t]["correct"] for t in paired)
        delta = (sum(items[t]["correct"] for t in paired) - sum(base[t]["correct"] for t in paired)) / len(paired) if paired else float("nan")
        types = collections.Counter(r["failure_type"] for r in items.values() if not r["correct"])
        print(f"{condition:10s} {mode:7s} {weight:5.2f} {len(items):4d} {acc:7.1%} {100 * delta:+7.1f}pp "
              f"{lost:5d} {gained:6d} {mcnemar_p(lost, gained):7.4f}  {dict(types)}")
