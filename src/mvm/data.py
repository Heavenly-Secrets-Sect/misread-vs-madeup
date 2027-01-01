"""RAGTruth loading. Downloaded at run time from a pinned commit (MIT licence); never stored in this repo."""
import json
import os
import random
import urllib.request

COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
URL = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{COMMIT}/dataset/"


def load(root):
    os.makedirs(root, exist_ok=True)
    for name in ("source_info.jsonl", "response.jsonl"):
        path = os.path.join(root, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(URL + name, path + ".part")
            os.replace(path + ".part", path)
    with open(os.path.join(root, "source_info.jsonl")) as f:
        sources = {d["source_id"]: d for d in map(json.loads, f)}
    with open(os.path.join(root, "response.jsonl")) as f:
        responses = [json.loads(line) for line in f]
    return sources, responses


def source_text(source):
    info = source["source_info"]
    return info if isinstance(info, str) else json.dumps(info, ensure_ascii=False)


def n_levels(source):
    """Number of distinct opening-hour ranges in the week, or None when the table is unusable (0:0-0:0 is ambiguous)."""
    if source["task_type"] != "Data2txt":
        return None
    hours = source["source_info"].get("hours")
    if not isinstance(hours, dict) or not hours or "0:0-0:0" in hours.values():
        return None
    return len(set(hours.values()))


def tables(sources, per_level, seed=0):
    """Balanced sample of business tables: groups 1, 2 and 3+ distinct hour ranges. Interleaved, so a cut run stays balanced."""
    groups = {1: [], 2: [], 3: []}
    for sid in sorted(sources):
        k = n_levels(sources[sid])
        if k:
            groups[min(k, 3)].append(sid)
    rng = random.Random(seed)
    picked = {k: rng.sample(v, min(per_level, len(v))) for k, v in groups.items()}
    return [(k, v[i]) for i in range(per_level) for k, v in sorted(picked.items()) if i < len(v)]


def erroneous(sources, responses, model, seed=0):
    """All good-quality answers of `model` with at least one labelled error, shuffled."""
    rows = [r for r in responses if r["model"] == model and r["quality"] == "good" and r["labels"]]
    rows.sort(key=lambda r: int(r["id"]))
    random.Random(seed).shuffle(rows)
    return rows


def other_sources(sources, sid, n, seed=0):
    """`n` different documents of the same task, drawn deterministically per source."""
    task = sources[sid]["task_type"]
    pool = [s for s in sorted(sources) if sources[s]["task_type"] == task and s != sid]
    return random.Random(f"{seed}-{sid}").sample(pool, n)
