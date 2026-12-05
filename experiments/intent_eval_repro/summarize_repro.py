"""choosePlan: per-condition accuracy and paired drops for one full.jsonl."""
import collections, json, sys

rows = [json.loads(l) for l in open(sys.argv[1])]
rows = {(r["task_id"], r["condition"]): r for r in rows if r.get("completed")}.values()
by = collections.defaultdict(dict)
for r in rows:
    by[r["condition"]][r["task_id"]] = r
ok = lambda r: bool(r["verifier"].get("correct"))
clean = by["clean"]
print(f"{'condition':10s} {'n':>4s} {'acc':>7s} {'vs clean':>9s} {'lost':>5s} {'gained':>6s}  failure types of wrong answers")
for c in ("clean", "neutral", "discussed", "revision"):
    d = by[c]
    acc = sum(map(ok, d.values())) / len(d)
    base = sum(ok(clean[t]) for t in d) / len(d)
    lost = [t for t in d if ok(clean[t]) and not ok(d[t])]
    gained = [t for t in d if not ok(clean[t]) and ok(d[t])]
    ft = collections.Counter(r["failure_type"] for r in d.values() if not ok(r))
    print(f"{c:10s} {len(d):4d} {acc:7.1%} {100*(acc-base):+8.1f}pp {len(lost):5d} {len(gained):6d}  {dict(ft)}")
    if c == "discussed":
        new = [d[t] for t in lost]
        n = sum(r["failure_type"] == "unadopted_state" for r in new)
        print(f"  -> discussed errors on tasks clean got right: {len(new)}, of which answered with the rejected value: {n}")
