"""Step 1 analysis, written before any result. usage: analyze_generate.py <generate.jsonl> [verdicts.json] [--list]

Without verdicts: rates according to the automatic reader (an upper bound), and --list prints every flagged answer for hand reading.
verdicts.json: {"<key>": true|false}, true = a real opening-hours error.
"""
import collections
import json
import sys

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
rows = [json.loads(x) for x in open(args[0])]
verdict = json.load(open(args[1])) if len(args) > 1 else None
flag = lambda r: bool(r["check"]["errors"])
missing = [r["key"] for r in rows if flag(r) and verdict is not None and r["key"] not in verdict]
if missing:
    sys.exit(f"{len(missing)} flagged answers have no verdict, e.g. {missing[:3]}")
bad = lambda r: flag(r) and (verdict is None or verdict[r["key"]])
print("read by hand" if verdict is not None else "AUTOMATIC READER ONLY (upper bound)", "| answers", len(rows), "| truncated", sum(r["truncated"] for r in rows))
rng = np.random.default_rng(0)


def rate(v):
    if not v:
        return "-"
    x = np.array([bad(r) for r in v], float)
    b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return f"{100 * x.mean():5.1f}% [{100 * np.percentile(b, 2.5):.1f}; {100 * np.percentile(b, 97.5):.1f}] n={len(x)}"


for mode in ("greedy", "sample"):
    R = [r for r in rows if r["mode"] == mode and r["check"]["n"]]
    print(f"{mode}: hours readable in {len(R)} of {sum(r['mode'] == mode for r in rows)}")
    for k in (1, 2, 3):
        print(f"  {k}{'+' if k == 3 else ' '} distinct ranges: {rate([r for r in R if r['level'] == k])}")
    two = [r for r in R if r["level"] >= 2]
    print(f"  2+ together     : {rate(two)}" + ("   <- decision (stop below 5%)" if mode == "greedy" else ""))
    print("  kinds:", dict(collections.Counter(e["kind"] for r in R if bad(r) for e in r["check"]["errors"])))
if "--list" in sys.argv:
    src = {}
    try:
        src = {d["source_id"]: d["source_info"]["hours"] for d in map(json.loads, open("data/ragtruth/source_info.jsonl")) if d["task_type"] == "Data2txt"}
    except OSError:
        pass
    for r in rows:
        if flag(r):
            print(f"\n## {r['key']} level {r['level']}\n table: {src.get(r['source_id'])}")
            for s in dict.fromkeys(e["sentence"] for e in r["check"]["errors"]):
                print("  said:", s[:400], "|", sorted({(e['day'][:3], e['kind']) for e in r["check"]["errors"] if e["sentence"] == s}))
