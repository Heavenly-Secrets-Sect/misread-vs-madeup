"""Read a trace run and apply the rules of PREREG-r2.md: python -I scripts/analyze_trace.py <folder with trace.jsonl and npz files>."""
import json
import os
import sys
import zlib

import numpy as np

HEADS, SHARE, LATE_RUN = 10, 0.25, 2


def read(folder, name="trace"):
    with open(os.path.join(folder, name + ".jsonl")) as f:
        rows = [json.loads(x) for x in f]
    for r in rows:
        with np.load(os.path.join(folder, f"{name}_{r['key'].replace('|', '_')}.npz"), allow_pickle=False) as z:
            r["arr"] = {k: z[k].astype(np.float64) for k in z.files}
    return rows


def boot(fn, *samples, n=2000, seed=0):
    """Point estimate and 95% interval, resampling documents. Each sample is a list of (source_id, value)."""
    rng, point = np.random.default_rng(seed), fn(*[np.array([v for _, v in s], float) for s in samples])
    packs = []
    for s in samples:
        by = {}
        for k, v in s:
            by.setdefault(k, []).append(v)
        packs.append([np.array(v, float) for v in by.values()])
    out = []
    for _ in range(n):
        out.append(fn(*[np.concatenate([p[i] for i in rng.integers(0, len(p), len(p))]) for p in packs]))
    return [round(float(x), 3) for x in (point, *np.nanpercentile(out, [2.5, 97.5]))]


def auc(a, b):
    """P(a > b), ties count half."""
    return float(((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])).mean())


def lead(row, which, r):
    """Logit of a column over the mean of the ten digits (digit slot) or right minus wrong (AM/PM slot)."""
    v = dict(zip(r["columns"], row))
    if r["slot"] == "ap":
        return v["right"] - v["wrong"]
    return v[which] - np.mean([v[str(i)] for i in range(10)])


def said(r):
    return "right" if r["claim_kind"] == "right" else "wrong"


def pull(r):
    """How much the cell pushes the token that was written: original document minus document with the edited cell."""
    w = said(r)
    return lead(r["final"], w, r) - lead(r["b_final"], w, r)


def half(r):
    return zlib.crc32(str(r["source_id"]).encode()) % 2


def led_then_lost(r):
    """Some token that lost at the end led the written one for LATE_RUN layers in a row in the second half of the layers."""
    lens = [dict(zip(r["columns"], x)) for x in r["lens"]]
    w, other = said(r), "wrong" if said(r) == "right" else "right"
    run, best = 0, 0
    for x in lens[len(lens) // 2 : -1]:
        run = run + 1 if x[other] > x[w] else 0
        best = max(best, run)
    end = lens[-1]
    return float(best >= LATE_RUN and end[w] > end[other])


def cell_attention(r, heads, now=False):
    """Mean attention of `heads` to the right cell: at the decision token only, or the most at any token of the sentence so far."""
    cols = [3 * d + 1 + r["part"] for d in r["days"]]
    a = (r["arr"]["att"] if now else np.maximum(r["arr"]["att"], r["arr"].get("att_before", 0)))[:, :, cols].sum(-1)
    return float(np.mean([a[l, h] for l, h in heads]))


def need(r):
    """Opening or closing hour, and whether writing it on a 12-hour clock needs a subtraction."""
    return r["part"], r["right"][r["part"]] >= 780


def like(es, controls):
    """Correct claims of the same type as the errors."""
    kinds = {need(r) for r in es}
    return [r for r in controls if need(r) in kinds]


def verdict(share, lo=0.3, hi=0.7):
    return "yes" if share >= hi else "no" if share <= lo else "mixed"


def report(rows):
    out, pairs = {}, lambda xs, f: [(r["source_id"], f(r)) for r in xs]  # noqa: E731
    main = [r for r in rows if r["group"] != "days"]
    ctl = [r for r in main if r["group"] == "right"]
    ok = {s: [r for r in ctl if r["slot"] == s and "b_final" in r] for s in ("digit", "ap")}
    out["n"] = {f"{g}/{s}": sum(r["group"] == g and r["slot"] == s for r in main) for g in ("right", "copied", "other", "ampm") for s in ("digit", "ap")}

    # R0: does the instrument work on correct claims
    cutpull = lambda r: lead(r["cuts"]["later|other"], "right", r) - lead(r["cuts"]["later|cell"], "right", r)  # noqa: E731
    med = lambda a: float(np.median(a))  # noqa: E731
    out["R0"] = {"pull": boot(med, pairs(ok["digit"], pull)), "cut": boot(med, pairs(ok["digit"], cutpull))}
    out["R0"]["valid"] = out["R0"]["pull"][1] > 1 and out["R0"]["cut"][1] > 1

    # R1, R2: is the written wrong hour driven by the right cell
    share = lambda a: float(np.mean(a))  # noqa: E731
    for name, slot in (("copied", "digit"), ("other", "digit"), ("ampm", "ap")):
        es = [r for r in main if r["group"] == name and "b_final" in r]
        if not es:
            continue
        same = like(es, ok[slot])
        if not same:
            continue
        bar = {k: SHARE * med([pull(r) for r in same if need(r) == k] or [pull(r) for r in same]) for k in {need(r) for r in es}}
        got = boot(share, pairs(es, lambda r: float(pull(r) >= bar[need(r)])))
        own = [r for r in es if r["final"][0] >= r["final"][1]]
        out[f"driven by the cell: {name}"] = {"n": len(es), "share": got, "verdict": verdict(got[0]), "median pull": round(med([pull(r) for r in es]), 2),
                                              "median pull, controls": round(med([pull(r) for r in same]), 2), "model itself prefers the right token": len(own)}

    # R3: was the right value ahead and then lost, more often than a wrong value is ahead and then lost in correct claims
    es = [r for r in main if r["group"] in ("copied", "other") and r["final"][1] > r["final"][0]]
    a, b = pairs(es, led_then_lost), pairs(like(es, ok["digit"]), led_then_lost)
    if a and b:
        d = boot(lambda x, y: x.mean() - y.mean(), a, b)
        out["R3 led then lost"] = {"errors": round(share([v for _, v in a]), 3), "controls": round(share([v for _, v in b]), 3), "difference": d, "supported": d[0] >= 0.2 and d[1] > 0}

    # R4: attention to the right cell, heads picked on one half of the controls and compared on the other
    pick, rest = [r for r in ok["digit"] if half(r) == 0], [r for r in ok["digit"] if half(r) == 1]
    if pick and rest:
        cols = lambda r: [3 * d + 1 + r["part"] for d in r["days"]]  # noqa: E731
        mean = np.mean([np.maximum(r["arr"]["att"], r["arr"].get("att_before", 0))[:, :, cols(r)].sum(-1) for r in pick], 0)
        heads = [tuple(int(x) for x in np.unravel_index(i, mean.shape)) for i in np.argsort(-mean, axis=None)[:HEADS]]
        out["R4 heads (layer, head)"] = heads
        for name in ("copied", "other"):
            es = [r for r in main if r["group"] == name]
            same = like(es, rest)
            if es and same:
                v, w = (boot(auc, pairs(same, lambda r: cell_attention(r, heads, now)), pairs(es, lambda r: cell_attention(r, heads, now))) for now in (False, True))
                out[f"R4 controls look more than errors: {name}"] = {"auc": v, "auc at the decision token": w, "supported": v[0] >= 0.65 and v[1] > 0.5}

    # R5: cutting attention to the cell, by where the cut is made and in which layers (change of the written token's lead)
    for name in ("right", "copied", "other"):
        es = [r for r in main if r["group"] == name and r["slot"] == "digit"]
        if es:
            base = lambda r, c: lead(r["cuts"][c], said(r), r) - lead(r["final"], said(r), r)  # noqa: E731
            out[f"R5 cut, {name}"] = {c: round(med([base(r, c) for r in es]), 2) for c in es[0]["cuts"]}
            mm = lambda f: np.round([med([f(r)[i] for r in es]) for i in range(3)], 2).tolist()  # noqa: E731
            thirds = lambda x: [float(np.sum(t)) for t in np.array_split(np.asarray(x), 3)]  # noqa: E731
            out[f"R5 right minus wrong written by heads / MLPs (early, middle, late), {name}"] = [
                mm(lambda r: thirds(r["arr"]["head_margin"].sum(1))), mm(lambda r: thirds(r["mlp_margin"]))]

    # R6: merged days, how much the claim cares about the odd day
    days = [r for r in rows if r["group"] == "days"]
    gain = lambda r, c, sign: sign * (sum(c["logp"]) - sum(r["logp"]))  # noqa: E731
    odd = [(r["source_id"], gain(r, c, 1)) for r in days for c in r["changed"].values() if c["odd"] and c["listed"]]
    gone = [(r["source_id"], gain(r, c, 1)) for r in days for c in r["changed"].values() if c["odd"] and not c["listed"]]
    reg = [(r["source_id"], gain(r, c, -1)) for r in days if r["claim_kind"] == "right" for c in r["changed"].values()]
    if odd and reg:
        a, b = med([v for _, v in odd]), med([v for _, v in reg])
        out["R6 merged days"] = {"gain when the odd day is made regular": boot(med, odd), "loss when a regular day is made odd (correct claims)": boot(med, reg),
                                 "gain when an unlisted day is added": boot(med, gone) if gone else None, "odd day ignored": bool(b > 0 and a <= SHARE * b), "n": [len(odd), len(reg), len(gone)]}
    return out


if __name__ == "__main__":
    for k, v in report(read(sys.argv[1])).items():
        print(k, "|", json.dumps(v))
