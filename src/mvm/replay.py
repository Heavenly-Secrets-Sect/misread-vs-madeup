"""Step 2: replay an answer in the model that wrote it, with its document and with other documents of the same task.

For every answer token: log-probability under each document, rank and entropy under the real one. For every labelled span and for
the correct words of the answer: attention mass on the prompt and on the answer so far, per layer and head.
"""
import os
import re

import numpy as np

from . import data, runio

STOP = set(
    "a an the and or but if of to in on at by for from with as is are was were be been being it its this that these those their his her "
    "they he she you your we our i not no nor so than then there here have has had do does did will would can could may might must shall "
    "should also such which who whom whose what when where while into over under about after before between during both each any all some "
    "more most other very".split()
)
WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+(?:[:.,]\d+)*")


def kind(word, start, text):
    if word[0].isdigit():
        return "number"
    prev = text[:start].rstrip(" \"'(*")
    return "name" if word[0].isupper() and prev and prev[-1] not in ".!?:\n-•" else "plain"


def words(text, labels):
    """Content words with their character range, type, and the index of the labelled span they fall in (None when correct)."""
    out = []
    for m in WORD.finditer(text):
        w = m.group()
        if w.lower() in STOP or (len(w) == 1 and not w.isdigit()):
            continue
        span = next((i for i, x in enumerate(labels) if x["start"] < m.end() and x["end"] > m.start()), None)
        out.append({"w": w, "s": m.start(), "e": m.end(), "kind": kind(w, m.start(), text), "span": span})
    return out


def prefix(prompt):
    return f"[INST] {prompt} [/INST] "  # format stated in the RAGTruth README; BOS comes from the tokenizer


def encode(tok, prompt, answer, device):
    text = prefix(prompt) + answer
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    off, n0 = enc.pop("offset_mapping")[0].tolist(), len(prefix(prompt))
    first = next(i for i, (s, e) in enumerate(off) if e > n0)
    return enc["input_ids"].to(device), first, [(max(0, s - n0), e - n0) for s, e in off[first:]]


class AttentionTap:
    """Keeps, for chosen query positions, attention mass on the prompt (without the first token) and on the answer so far."""

    def __init__(self, model):
        self.groups, self.first, self.out = None, None, {}
        self.handles = [layer.self_attn.register_forward_hook(self._hook(i)) for i, layer in enumerate(model.model.layers)]

    def _hook(self, i):
        def f(_, __, output):
            if self.groups is None or output[1] is None:
                return
            a = output[1][0].float()  # heads, query, key
            self.out[i] = np.stack([
                np.stack([a[:, g, 1 : self.first].sum(-1).mean(1).cpu().numpy(), a[:, g, self.first :].sum(-1).mean(1).cpu().numpy()]) for g in self.groups
            ])
        return f

    def take(self):
        out = np.stack([self.out[i] for i in sorted(self.out)], 1).astype(np.float16)  # group, layer, 2, head
        self.groups, self.out = None, {}
        return out

    def close(self):
        for h in self.handles:
            h.remove()


def score(model, ids, first, full=False):
    import torch

    with torch.inference_mode():
        logits = model(ids, use_cache=False).logits[0, first - 1 : -1].float()
        lp = torch.log_softmax(logits, -1)
        target = ids[0, first:].to(lp.device)
        got = lp.gather(1, target[:, None])[:, 0]
        if not full:
            return got.cpu().numpy(), None, None
        return got.cpu().numpy(), (lp > got[:, None]).sum(-1).cpu().numpy(), (-(lp.exp() * lp).nansum(-1)).cpu().numpy()


def tokens_of(word, offsets):
    return [i for i, (s, e) in enumerate(offsets) if s < word["e"] and e > word["s"]]


def run(job, out, root, clock):
    sources, responses = data.load(root)
    path = os.path.join(out, job["name"] + ".jsonl")
    rows = data.erroneous(sources, responses, job["rag_model"])[: job.get("limit")]
    done = runio.done_keys(path)
    tok, model = runio.load_model(job["model"], job["revision"])
    device = next(model.parameters()).device
    tap, att, part = AttentionTap(model), {}, len([f for f in os.listdir(out) if f.startswith(job["name"] + "_att")])

    def flush():
        nonlocal att, part
        if att:
            np.savez_compressed(os.path.join(out, f"{job['name']}_att{part:03d}.npz"), **att)
            att, part = {}, part + 1

    for n, r in enumerate(rows):
        if r["id"] in done:
            continue
        if clock.left() < 300:
            print("out of time", flush=True)
            flush()
            tap.close()
            return False
        text, ws = r["response"], words(r["response"], r["labels"])
        ids, first, off = encode(tok, sources[r["source_id"]]["prompt"], text, device)
        if ids.shape[1] > job.get("max_tokens", 3000):
            runio.append(path, [{"key": r["id"], "skipped": ids.shape[1]}])
            continue
        for w in ws:
            w["t"] = tokens_of(w, off)
        names, groups = [], []
        for name, sel in [(f"span{i}", [w for w in ws if w["span"] == i]) for i in range(len(r["labels"]))] + [
            (f"ok_{k}", [w for w in ws if w["span"] is None and w["kind"] == k]) for k in ("number", "name", "plain")
        ]:
            pos = sorted({first + t - 1 for w in sel for t in w["t"]})  # the position that predicts the token
            if pos:
                names.append(name)
                groups.append(pos)
        tap.groups, tap.first = groups or None, first
        real, rank, ent = score(model, ids, first, full=True)
        if groups:
            att[r["id"]] = tap.take()
        others, swap = data.other_sources(sources, r["source_id"], 2), []
        for sid in others:
            jds, jf, joff = encode(tok, sources[sid]["prompt"], text, device)
            s = score(model, jds, jf)[0]
            swap.append(s if len(s) == len(real) and joff == off else None)
        runio.append(path, [{
            "key": r["id"], "source_id": r["source_id"], "task": sources[r["source_id"]]["task_type"], "temperature": r["temperature"], "n_prompt": first,
            "labels": [{k: x.get(k) for k in ("start", "end", "label_type", "implicit_true", "due_to_null")} for x in r["labels"]],
            "words": ws, "groups": names, "offsets": off, "others": others,
            "real": _r(real), "rank": rank.tolist(), "entropy": _r(ent), "swap": [None if s is None else _r(s) for s in swap],
        }])
        if n % 20 == 0:
            print(job["name"], n, "/", len(rows), f"left {clock.left() / 60:.0f} min", flush=True)
        if len(att) >= 200:
            flush()
    flush()
    tap.close()
    return True


def _r(a):
    return [round(float(x), 4) for x in a]


def version_check(job, out, root, clock):
    """Which released version wrote the RAGTruth answers? The true source model should give them the highest likelihood."""
    import gc

    import torch

    sources, responses = data.load(root)
    rows = [r for r in responses if r["model"] == job["rag_model"] and r["quality"] == "good" and len(r["response"]) < 2000]
    rows.sort(key=lambda r: int(r["id"]))
    pick = []
    for task in ("QA", "Summary", "Data2txt"):
        pick += [r for r in rows if sources[r["source_id"]]["task_type"] == task][:: max(1, 900 // job["per_task"])][: job["per_task"]]
    for name, rev in job["models"]:
        tok, model = runio.load_model(name, rev)
        device, recs = next(model.parameters()).device, []
        for r in pick:
            ids, first, _ = encode(tok, sources[r["source_id"]]["prompt"], r["response"], device)
            lp, rank, _ = score(model, ids, first, full=True)
            recs.append({"key": f"{name}|{r['id']}", "task": sources[r["source_id"]]["task_type"], "temperature": r["temperature"],
                         "mean_logp": float(lp.mean()), "top1": float((rank == 0).mean()), "n": len(lp)})
        runio.append(os.path.join(out, job["name"] + ".jsonl"), recs)
        print(name, "mean logp", np.mean([x["mean_logp"] for x in recs]), "top1", np.mean([x["top1"] for x in recs]), flush=True)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        runio.free_cache(name)
    return True
