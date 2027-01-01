"""How good is the automatic opening-hours reader? Compare with RAGTruth human labels, on tables without 0:0-0:0."""
import collections
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mvm import data, hours  # noqa: E402

sources, responses = data.load(sys.argv[1] if len(sys.argv) > 1 else "data/ragtruth")
hit = collections.defaultdict(collections.Counter)
extra = []
for r in responses:
    if not data.n_levels(sources[r["source_id"]]):
        continue
    c = hours.check(r["response"], sources[r["source_id"]]["source_info"]["hours"])
    human = any("Conflict" in x["label_type"] and re.search(r"\d\s*(:\d\d)?\s*(am|pm|a\.m|p\.m)|\d:\d\d|monday|tuesday|wednesday|thursday|friday|saturday|sunday|daily|week", x["text"], re.I) for x in r["labels"])
    g = "gpt" if r["model"].startswith("gpt") else "open"
    if not c["n"]:
        hit[g]["no claim read, human error" if human else "no claim read, human ok"] += 1
        continue
    hit[g][("reader error" if c["errors"] else "reader ok") + (", human error" if human else ", human ok")] += 1
    if c["errors"] and not human and g == "gpt":
        extra.append(c["errors"][0])
for g, c in hit.items():
    tp, fp, fn = c["reader error, human error"], c["reader error, human ok"], c["reader ok, human error"]
    print(g, dict(c), f"precision {tp / (tp + fp):.3f} recall {tp / (tp + fn):.3f}")
for e in extra[:: max(1, len(extra) // 25)]:
    print(e["kind"], e["day"], e["said"], e["table"], "|", e["sentence"][:230])
