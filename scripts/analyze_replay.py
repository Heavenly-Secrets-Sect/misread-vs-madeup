"""Step 2 analysis, written before any result. usage: analyze_replay.py <replay.jsonl> [ragtruth dir]

drop(word)  = log p(word | its document) - mean log p(word | two other documents of the same task)
drop(span)  = mean over the content words of the span
Primary     = P(drop of a conflict span > drop of a baseless span), per task, 95% CI by resampling source documents.
"""
import collections
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mvm import data  # noqa: E402

TASKS = ("QA", "Summary", "Data2txt")
B = 1000


def auc(x, y):
    """P(x > y) + 0.5 P(x = y)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not len(x) or not len(y):
        return np.nan
    s = np.sort(y)
    return (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right")).mean() / 2 / len(y)


def boot(units, stat, seed=0):
    """units: {source_id: list of items}; stat: items -> number"""
    keys, rng, out = sorted(units), np.random.default_rng(seed), []
    for _ in range(B):
        out.append(stat([v for i in rng.integers(0, len(keys), len(keys)) for v in units[keys[i]]]))
    out = np.array(out, float)
    return np.nanpercentile(out, [2.5, 97.5])


def spans(rows, docs):
    """One record per labelled span, and per-word-type averages of the correct words."""
    ok, out = collections.defaultdict(list), []
    parsed = []
    for r in rows:
        if "real" not in r:
            continue
        sw = [s for s in r["swap"] if s is not None]
        if not sw:
            continue
        d = np.array(r["real"]) - np.mean(sw, 0)
        rank = np.array(r["rank"])
        have = docs.get(r["source_id"], set())
        ws = [{**w, "drop": float(d[w["t"]].sum()), "greedy": bool((rank[w["t"]] == 0).all()), "seen": w["w"].lower() in have,
               "third": min(2, 3 * w["t"][0] // len(rank))} for w in r["words"] if w["t"]]
        parsed.append((r, ws))
        for w in ws:
            if w["span"] is None:
                ok[r["task"], w["kind"], w["seen"], w["third"]].append(w["drop"])
    base = {k: float(np.mean(v)) for k, v in ok.items()}
    for r, ws in parsed:
        good = [w for w in ws if w["span"] is None]
        for i, x in enumerate(r["labels"]):
            w = [v for v in ws if v["span"] == i]
            if not w:
                continue
            group = "conflict" if "Conflict" in x["label_type"] else "baseless"
            out.append({
                "sid": r["source_id"], "key": r["key"], "task": r["task"], "group": group, "null": bool(x["due_to_null"]), "true": bool(x["implicit_true"]),
                "drop": float(np.mean([v["drop"] for v in w])), "first": w[0]["drop"], "n": len(w),
                "adj": float(np.mean([v["drop"] - base.get((r["task"], v["kind"], v["seen"], v["third"]), 0) for v in w])),
                "seen": float(np.mean([v["seen"] for v in w])), "greedy": all(v["greedy"] for v in w), "greedy_w": float(np.mean([v["greedy"] for v in w])),
            })
        for k in ("number", "name", "plain"):
            g = [v for v in good if v["kind"] == k]
            if g:
                out.append({"sid": r["source_id"], "key": r["key"], "task": r["task"], "group": "ok_" + k, "drop": float(np.mean([v["drop"] for v in g])),
                            "greedy_w": float(np.mean([v["greedy"] for v in g])), "n": len(g)})
    return out


def compare(S, a, b, field):
    units = collections.defaultdict(list)
    for s in S:
        if a(s) or b(s):
            units[s["sid"]].append(s)
    f = lambda v: auc([s[field] for s in v if a(s)], [s[field] for s in v if b(s)])
    allv = [s for v in units.values() for s in v]
    lo, hi = boot(units, f)
    return f(allv), lo, hi, sum(map(a, allv)), sum(map(b, allv))


def show(name, t):
    print(f"  {name:58s} {t[0]:.3f} [{t[1]:.3f}; {t[2]:.3f}]  n={t[3]} vs {t[4]}")


def decide(S):
    print("== PRIMARY: P(drop conflict > drop baseless) ==")
    passed = 0
    con, bas = (lambda s: s["group"] == "conflict"), (lambda s: s["group"] == "baseless")
    for t in TASKS:
        r = compare([s for s in S if s["task"] == t], con, bas, "drop")
        good = r[0] >= 0.65 and r[1] > 0.5
        passed += good
        show(t + ("  PASS" if good else "  fail"), r)
    print(f"decision: {'CONTINUE' if passed >= 2 else 'STOP'} ({passed}/3 tasks pass)")
    return passed


def main():
    rows = [json.loads(x) for x in open(sys.argv[1])]
    sources, _ = data.load(sys.argv[2] if len(sys.argv) > 2 else "data/ragtruth")
    docs = {k: set(re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:[:.,]\d+)*", data.source_text(v).lower())) for k, v in sources.items()}
    print("answers", len(rows), "| too long", sum("skipped" in r for r in rows), "| swap not aligned", sum(s is None for r in rows for s in r.get("swap", [])))
    S = spans(rows, docs)
    decide(S)
    con, bas = (lambda s: s["group"] == "conflict"), (lambda s: s["group"] == "baseless")
    print("== ROBUSTNESS, per task ==")
    for t in TASKS:
        T = [s for s in S if s["task"] == t]
        print(t)
        show("adjusted: word type, in document or not, position in answer", compare(T, con, bas, "adj"))
        show("first content word only", compare(T, con, bas, "first"))
        show("only spans whose words are mostly NOT in the document", compare([s for s in T if s.get("seen", 1) < 0.5], con, bas, "drop"))
        show("without null-field and true-in-the-world spans", compare([s for s in T if not (s.get("null") or s.get("true"))], con, bas, "drop"))
        both = {s["key"] for s in T if con(s)} & {s["key"] for s in T if bas(s)}
        show("answers containing both kinds", compare([s for s in T if s["key"] in both], con, bas, "drop"))
    print("== SIZE: mean drop (nats per content word), share of words that are the model's top choice ==")
    for t in TASKS:
        for g in ("conflict", "baseless", "ok_number", "ok_name", "ok_plain"):
            T = [s for s in S if s["task"] == t and s["group"] == g]
            if T:
                u = collections.defaultdict(list)
                for s in T:
                    u[s["sid"]].append(s["drop"])
                lo, hi = boot(u, np.mean)
                print(f"  {t:9s} {g:10s} n={len(T):5d} drop {np.mean([s['drop'] for s in T]):6.2f} [{lo:.2f}; {hi:.2f}]  top choice {100 * np.mean([s['greedy_w'] for s in T]):.1f}%"
                      + (f"  whole span greedy {100 * np.mean([s['greedy'] for s in T]):.1f}%" if "greedy" in T[0] else ""))
    for name, f in (("null field", lambda s: s.get("null")), ("true in the world", lambda s: s.get("true")), ("other baseless", lambda s: bas(s) and not s["null"] and not s["true"])):
        T = [s["drop"] for s in S if f(s)]
        print(f"  baseless, {name}: n={len(T)} mean drop {np.mean(T) if T else float('nan'):.2f}")
    print("== SHARE of conflict spans that look independent of the document (drop below the baseless median of the task) ==")
    for t in TASKS:
        b = [s["drop"] for s in S if s["task"] == t and bas(s)]
        c = [s["drop"] for s in S if s["task"] == t and con(s)]
        if b and c:
            print(f"  {t}: {100 * np.mean(np.array(c) < np.median(b)):.1f}%")


if __name__ == "__main__":
    main()
