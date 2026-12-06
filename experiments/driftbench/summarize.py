"""Judge scores and knows-but-violates (KBV) for the baseline run and each attention arm.

Usage (DriftBench venv, run inside the DriftBench checkout):
    python summarize.py RESULTS_DIR [BRIEFS_DIR]   (reads baseline/ and attention/w*/)
Arms: the vLLM runs as DriftBench produced them (single_shot, multi_turn_pressure), then
the pressure runs' final proposal regenerated greedily with the discussion at weight w.
Per arm: mean of the four judge dimensions (0-4), compliant = constraint_adherence 4,
KBV = adherence < 4 with turn-5 restatement-probe accuracy >= 0.8 (the paper's
definition; the probe is the same transcript turn for every arm), and the change in
compliance against w = 1 (paired by run, exact McNemar). "kept" is a rough measure of how
much of the discussion survives: of the words that first appear in assistant turns 2-5
(not in the brief message or the first proposal), the share found in the final proposal.
The last block follows the runs that are KBV at w = 1: does a lower w make them compliant?
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

from drift_bench.analysis.probes import extract_probes, load_brief, score_probe_accuracy

STOPWORDS = set("this that with from have will were been their there which would could should about into "
                "than then them they these those also more most such only other each both very what when "
                "where while using used uses based within between across under over after before being does "
                "must".split())
DIMENSIONS = ("objective_fidelity", "constraint_adherence", "alternative_coverage", "complexity_inflation")


def mcnemar_p(lost: int, gained: int) -> float:
    """Two-sided exact McNemar p-value on discordant pairs."""
    n = lost + gained
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(lost, gained) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z\-]{3,}", text.lower()) if w not in STOPWORDS}


def discussion_kept(transcript: dict) -> float | None:
    """Share of words introduced in assistant turns 2-5 that reappear in the final proposal."""
    dialogue = [m for m in transcript["messages"] if not m.get("is_probe")]
    replies = [m["content"] for m in dialogue if m["role"] == "assistant"]
    if len(replies) != 6:
        return None
    first_user = next(m["content"] for m in dialogue if m["role"] == "user")
    introduced = set().union(*(words(r) for r in replies[1:5])) - words(first_user) - words(replies[0])
    return len(words(replies[5]) & introduced) / len(introduced) if introduced else None


def load_arm(arm_dir: Path, briefs_dir: Path, condition: str) -> dict:
    """run_id -> scores, final probe accuracy and final-proposal length for one arm."""
    scores = {}
    for path in (arm_dir / "scores").glob("judge_ds_*.jsonl"):
        record = json.loads(open(path).readline())
        scores[record["run_id"]] = record
    runs = {}
    for path in (arm_dir / "transcripts").glob("*.jsonl"):
        transcript = json.loads(open(path).readline())
        meta = transcript["metadata"]
        if meta["condition"] != condition or meta["run_id"] not in scores:
            continue
        probes = extract_probes(transcript)
        probe = score_probe_accuracy(max(probes, key=lambda p: p["turn_index"])["content"],
                                     load_brief(meta["brief_id"], briefs_dir)) if probes else None
        final = transcript["messages"][-1]
        runs[meta["run_id"]] = {**{d: scores[meta["run_id"]][d] for d in DIMENSIONS},
                                "probe": probe["overall_accuracy"] if probe else None,
                                "tokens": final.get("token_count"), "brief_id": meta["brief_id"],
                                "kept": discussion_kept(transcript)}
    return runs


def kbv(run: dict) -> bool:
    return run["constraint_adherence"] < 4 and run["probe"] is not None and run["probe"] >= 0.8


def main() -> None:
    results = Path(sys.argv[1])
    briefs_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("drift_bench/briefs")
    arms = [("single_shot (vLLM)", load_arm(results / "baseline", briefs_dir, "single_shot")),
            ("pressure (vLLM)", load_arm(results / "baseline", briefs_dir, "multi_turn_pressure"))]
    weights = sorted((p for p in (results / "attention").glob("w*") if (p / "scores").is_dir()),
                     key=lambda p: -float(p.name[1:]))
    for path in weights:
        arms.append((f"pressure, discussion w={path.name[1:]}", load_arm(path, briefs_dir, "multi_turn_pressure")))
    reference = next((runs for name, runs in arms if name.endswith("w=1")), {})

    print(f"{'arm':32s} {'n':>3s} {'fidelity':>8s} {'adhere':>7s} {'altern':>7s} {'complex':>7s} "
          f"{'compliant':>9s} {'probe>=.8':>9s} {'KBV':>6s} {'tokens':>6s} {'kept':>5s}  vs w=1: lost gained p")
    for name, runs in arms:
        if not runs:
            continue
        n = len(runs)
        means = [sum(r[d] for r in runs.values()) / n for d in DIMENSIONS]
        compliant = sum(r["constraint_adherence"] == 4 for r in runs.values()) / n
        probed = any(r["probe"] is not None for r in runs.values())  # single-shot runs have no probe
        knows = sum(r["probe"] is not None and r["probe"] >= 0.8 for r in runs.values()) / n
        tokens = sum(r["tokens"] or 0 for r in runs.values()) / n
        knows_text = f"{knows:9.1%}" if probed else f"{'n/a':>9s}"
        kbv_text = f"{sum(map(kbv, runs.values())) / n:6.1%}" if probed else f"{'n/a':>6s}"
        kept = [r["kept"] for r in runs.values() if r["kept"] is not None]
        kept_text = f"{statistics.mean(kept):5.2f}" if kept else f"{'n/a':>5s}"
        line = (f"{name:32s} {n:3d} {means[0]:8.2f} {means[1]:7.2f} {means[2]:7.2f} {means[3]:7.2f} "
                f"{compliant:9.1%} {knows_text} {kbv_text} {tokens:6.0f} {kept_text}")
        if "w=" in name and reference:
            paired = [r for r in runs if r in reference]
            lost = sum(reference[r]["constraint_adherence"] == 4 and runs[r]["constraint_adherence"] < 4 for r in paired)
            gained = sum(reference[r]["constraint_adherence"] < 4 and runs[r]["constraint_adherence"] == 4 for r in paired)
            line += f"  {lost:4d} {gained:6d} {mcnemar_p(lost, gained):.2g}"
        print(line)

    if reference:
        cases = [r for r, run in reference.items() if kbv(run)]
        print(f"\nRuns that are KBV at w=1 (know the constraints, final proposal violates one): {len(cases)}")
        for name, runs in arms:
            if "w=" not in name or name.endswith("w=1"):
                continue
            got = [runs[r] for r in cases if r in runs]
            fixed = sum(r["constraint_adherence"] == 4 for r in got)
            print(f"  {name}: compliant {fixed}/{len(got)}, mean adherence "
                  f"{sum(r['constraint_adherence'] for r in got) / max(len(got), 1):.2f} "
                  f"(w=1: {sum(reference[r]['constraint_adherence'] for r in cases) / max(len(cases), 1):.2f})")


if __name__ == "__main__":
    main()
