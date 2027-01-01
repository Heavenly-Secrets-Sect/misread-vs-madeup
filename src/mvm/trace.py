"""Round r2: follow the right table cell inside the model, up to the token where the answer leaves (or keeps) the right value.

Four questions per item: do heads look at the right cell; does its value reach the hidden state at the decision position; is it still
there at the last layer; and does cutting the cell change the decision. No training and no generation, only replay of written answers.
"""
import os

import numpy as np

from . import claims_at, data, hours, replay, runio

DIGITS = [str(i) for i in range(10)]
# Read by hand before any run: the reader took the wrong days ("between Monday and Sunday"; "... on Sundays and ... on all other days").
EXCLUDE = {"8768|0|1|ap", "9368|0", "9368|0|days"}


# ---------- items ----------
def hit(offsets, span):
    return [i for i, (s, e) in enumerate(offsets) if s < span[1] and e > span[0] and e > s]


def encode(tok, prompt, answer):
    text = replay.prefix(prompt) + answer
    enc = tok(text, return_offsets_mapping=True)
    return enc["input_ids"], enc["offset_mapping"], len("[INST] "), len(replay.prefix(prompt))


def fork(tok, prompt, answer, item, part, value):
    """Index of the first token that changes when part 0 (opening) or 1 (closing) of the claim is rewritten to `value`, and the new token."""
    start, h, m, ap = item["parts"][part]
    end = start + len(h) + (len(m) + 1 if m else 0)
    new = claims_at.render(value, (h, m, ap), item["twelve"])
    half = (value // 60) >= 12
    tail = answer[end:]
    if item["twelve"] and ap and (ap.lower()[0] == "p") != half:
        i = tail.lower().index(ap.lower()[0])
        tail = tail[:i] + ({"p": "a", "a": "p", "P": "A", "A": "P"}[tail[i]]) + tail[i + 1 :]
    a, b = encode(tok, prompt, answer)[0], encode(tok, prompt, answer[:start] + new + tail)[0]
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return (i, b[i]) if i is not None else (None, None)


def write_cell(prompt, place, days, part, value):
    """Prompt with the opening or closing hour of `days` replaced, in the format of the table (17:0)."""
    for d in sorted(days, key=lambda d: -place[d]["name"][0]):
        s, e = place[d]["open" if part == 0 else "close"]
        prompt = prompt[:s] + f"{value // 60}:{value % 60}" + prompt[e:]
    return prompt


def insert_or_write(prompt, place, d, hours_pair):
    """Set both hours of one day, adding the day when the table does not list it."""
    if d in place:
        return write_cell(write_cell(prompt, place, [d], 1, hours_pair[1]), place, [d], 0, hours_pair[0])
    entry = f"'{claims_at.NAMES[d]}': '{hours_pair[0] // 60}:{hours_pair[0] % 60}-{hours_pair[1] // 60}:{hours_pair[1] % 60}'"
    later = [x for x in sorted(place) if x > d]
    if later:
        at = place[later[0]]["name"][0] - 1
        return prompt[:at] + entry + ", " + prompt[at:]
    at = place[max(place)]["close"][1] + 1
    return prompt[:at] + ", " + entry + prompt[at:]


def copied(value):
    """The hour one gets by keeping the last digit of a 24-hour value instead of subtracting 12 (18:00 -> 8 PM, 21:00 -> 11 PM)."""
    return value + 120 if 13 * 60 <= value < 22 * 60 else None


def edit_value(tok, prompt, answer, item, part, table, place, avoid, index):
    """An hour that is new to the table, keeps every token position, and moves the decision token whether the model converts or copies."""
    right, in_table = item["right"][part], {v for t in table.values() for v in t}
    n = len(encode(tok, prompt, answer)[0])
    for h in sorted(range(24), key=lambda h: (abs(h - right // 60), h)):
        v = h * 60 + right % 60
        if v in in_table or v == item["said"][part]:
            continue
        i, t = fork(tok, prompt, answer, item, part, v)
        if i != index or t in avoid:
            continue
        if item["twelve"] and copied(v) is not None and fork(tok, prompt, answer, item, part, copied(v))[0] != index:
            continue
        if len(encode(tok, write_cell(prompt, place, item["days"], part, v), answer)[0]) == n:
            return v, t
    return None, None


def decision(tok, prompt, answer, it, part, table, place, ids):
    """Decision points of one part of a claim: list of dict(slot, p, right_id, wrong_id, edit, edit_id, copy_id)."""
    said, right = it["said"][part], it["right"][part]
    flip = (right + 720) % 1440
    has_ap = it["twelve"] and (it["parts"][part][3] or "")
    out = []
    if it["kind"] == "wrong":
        i, t = fork(tok, prompt, answer, it, part, right)
        if i is None:
            return []
        if said == flip:
            return [{"slot": "ap", "p": i - 1, "right_id": t, "wrong_id": ids[i], "edit": flip, "edit_id": ids[i], "copy_id": None}]
        v, te = edit_value(tok, prompt, answer, it, part, table, place, {t, ids[i]}, i)
        return [{"slot": "digit", "p": i - 1, "right_id": t, "wrong_id": ids[i], "edit": v, "edit_id": te, "copy_id": _copy(tok, prompt, answer, it, part, i, ids)}]
    for h in sorted(range(24), key=lambda h: (abs(h - right // 60), h)):  # where would a near wrong hour have left the answer
        if h == right // 60:
            continue
        i, _ = fork(tok, prompt, answer, it, part, h * 60 + right % 60)
        if i is None or not tok.convert_ids_to_tokens(ids[i]).isdigit():
            continue
        v, te = edit_value(tok, prompt, answer, it, part, table, place, {ids[i]}, i)
        if v is not None:
            out.append({"slot": "digit", "p": i - 1, "right_id": ids[i], "wrong_id": None, "edit": v, "edit_id": te,
                        "copy_id": _copy(tok, prompt, answer, it, part, i, ids)})
            break
    if has_ap:
        i, t = fork(tok, prompt, answer, it, part, flip)
        if i is not None:
            out.append({"slot": "ap", "p": i - 1, "right_id": ids[i], "wrong_id": t, "edit": flip, "edit_id": t, "copy_id": None})
    return out


def _copy(tok, prompt, answer, it, part, i, ids):
    """Token at the decision position if the last digit of the right 24-hour value were copied; None when that is not a separate option."""
    c = copied(it["right"][part]) if it["twelve"] else None
    if c is None:
        return None
    if c == it["said"][part]:
        return ids[i]
    j, t = fork(tok, prompt, answer, it, part, c)
    return t if j == i else None


def group_of(it):
    """Error group: the said hour is the copied digit (+2 h), the right hour with the wrong half of the day, or something else."""
    if it["kind"] != "wrong":
        return it["kind"]
    d = (it["said"][it["part"]] - it["right"][it["part"]]) % 1440
    return "copied" if d == 120 and it["right"][it["part"]] >= 780 else "ampm" if d == 720 else "other"


def build(tok, source, response):
    """Traceable items of one answer, with token positions."""
    prompt, answer, table = source["prompt"], response["response"], hours.table(source["source_info"]["hours"])
    its, place, block = claims_at.items(prompt, answer, table)
    if not its:
        return []
    ids, off, p0, a0 = encode(tok, prompt, answer)
    first = next(i for i, (s, e) in enumerate(off) if e > a0)
    shift = lambda span: (span[0] + p0, span[1] + p0)  # noqa: E731
    where = {d: {k: hit(off, shift(v)) for k, v in c.items()} for d, c in place.items()}
    after = hit(off, shift((block[1], block[1] + 400)))
    out = []
    for n, it in enumerate(its):
        base = {**it, "source_id": response["source_id"], "id": response["id"], "n": n, "first": first, "where": where, "after": after,
                "levels": data.n_levels(source), "temperature": response["temperature"],
                "sentence": hit(off, (a0 + it["sent"], a0 + it["e"]))}
        if it["kind"] == "merged":
            out.append({**base, "odd": [d for d in it["days"] if d not in it["good"]], "key": f"{response['id']}|{n}"})
            continue
        if it["twelve"] is None:
            continue
        for part in (0, 1):
            if it["kind"] == "wrong" and it["said"][part] == it["right"][part]:
                continue
            for d in decision(tok, prompt, answer, it, part, table, place, ids):
                x = {**base, **d, "part": part, "key": f"{response['id']}|{n}|{part}|{d['slot']}"}
                out.append({**x, "group": group_of(x)})
            if it["kind"] == "wrong":
                break  # after the first wrong part the answer is already off
    return [x for x in out if x["key"] not in EXCLUDE]


def all_items(tok, sources, responses, model):
    rows = [r for r in responses if r["model"] == model and r["quality"] == "good" and data.n_levels(sources[r["source_id"]])]
    rows.sort(key=lambda r: int(r["id"]))
    return [x for r in rows for x in build(tok, sources[r["source_id"]], r)]


# ---------- hooks ----------
class Probe:
    """Reads, at one position: residual after every layer, attention row, head outputs and MLP output. Can cut attention and swap a residual."""

    def __init__(self, model):
        self.m, self.layers = model, model.model.layers
        self.cut, self.swap, self.at, self.rows = None, None, None, None
        self.h = []
        for i, layer in enumerate(self.layers):
            self.h += [layer.self_attn.register_forward_pre_hook(self._mask(i), with_kwargs=True), layer.self_attn.register_forward_hook(self._attn(i)),
                       layer.self_attn.o_proj.register_forward_pre_hook(self._heads(i)), layer.mlp.register_forward_hook(self._mlp(i)),
                       layer.register_forward_hook(self._layer(i))]
        self.clear()

    def clear(self):
        self.res, self.att, self.z, self.mlp = {}, {}, {}, {}

    def _mask(self, i):
        def f(_, args, kw):
            if self.cut is None or i not in self.cut["layers"]:
                return None
            mask = kw["attention_mask"].clone()
            q, k = self.cut["q"].to(mask.device), self.cut["k"].to(mask.device)
            mask[:, :, q[:, None], k[None, :]] = float("-inf") if mask.dtype.is_floating_point else False
            return args, {**kw, "attention_mask": mask}
        return f

    def _attn(self, i):
        def f(_, __, out):
            if self.rows is not None and out[1] is not None:
                self.att[i] = [out[1][0][:, r].float() for r in self.rows]
        return f

    def _heads(self, i):
        def f(_, args):
            if self.at is not None:
                self.z[i] = args[0][0, self.at].clone()
        return f

    def _mlp(self, i):
        def f(_, __, out):
            if self.at is not None:
                self.mlp[i] = out[0, self.at].clone()
        return f

    def _layer(self, i):
        def f(_, __, out):
            x = out[0] if isinstance(out, tuple) else out
            if self.swap is not None and self.swap[0] == i:
                x = x.clone()
                x[0, -1] = self.swap[1].to(x.device, x.dtype)
                return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
            if self.at is not None:
                self.res[i] = x[0, self.at].clone()
        return f

    def close(self):
        for h in self.h:
            h.remove()


def unembed(model, x):
    """Logit lens: final norm and unembedding of one residual vector (float32)."""
    import torch

    norm, head = model.model.norm, model.lm_head
    with torch.inference_mode():
        return head(norm(x.to(norm.weight.device, norm.weight.dtype)).to(head.weight.device, head.weight.dtype)).float()


def direct(model, probe, a, b):
    """Part of logit(a) - logit(b) written directly by each head and each MLP at the probed position, with the final norm scale frozen."""
    import torch

    with torch.no_grad():
        n = len(probe.layers)
        norm, W = model.model.norm, model.lm_head.weight
        last = probe.res[n - 1].to(norm.weight.device).float()
        scale = norm.weight.float() / torch.sqrt(last.pow(2).mean() + norm.variance_epsilon)
        d = (W[a].float() - W[b].float()).to(scale.device) * scale
        heads, mlp = [], []
        for i, layer in enumerate(probe.layers):
            o, z = layer.self_attn.o_proj.weight.float(), probe.z[i].float()
            k = model.config.num_attention_heads
            dd = d.to(o.device)
            heads.append((z.view(k, -1) * (dd @ o).view(k, -1)).sum(-1).cpu().numpy())
            mlp.append(float(probe.mlp[i].float() @ dd.to(probe.mlp[i].device)))
        return np.stack(heads), np.array(mlp)


# ---------- measurements ----------
def _mass(rows, groups):
    """heads x groups, for each query row."""
    import torch

    return torch.stack([torch.stack([r[:, g].sum(-1) for g in groups], -1) for r in rows])


def key_groups(it):
    """Columns of the attention table: 7 days x (name, open, close), then first token, rest of the prompt, answer so far."""
    used, cols = {0}, []
    for d in range(7):
        for k in ("name", "open", "close"):
            g = it["where"].get(d, {}).get(k, [])
            cols.append(g)
            used |= set(g)
    return cols + [[0], [i for i in range(it["first"]) if i not in used], "answer"]


def forward(model, probe, ids, at=None, rows=None, cut=None):
    import torch

    probe.clear()
    probe.at, probe.rows, probe.cut = at, rows, cut
    with torch.inference_mode():
        logits = model(ids, use_cache=False).logits[0]
    probe.cut = None
    return logits


def patch_curve(model, probe, ids, p, donor, tokens):
    """Replace the residual at p after layer l with the donor's and read the logits of `tokens`. One prefix pass, then one token per layer."""
    import torch

    probe.clear()
    probe.at = probe.rows = probe.cut = None
    out = []
    with torch.inference_mode():
        cache = model(ids[:, :p], use_cache=True).past_key_values
        for l in range(len(probe.layers)):
            probe.swap = (l, donor[l])
            out.append(model(ids[:, p : p + 1], past_key_values=cache, use_cache=True).logits[0, -1, tokens].float().cpu().numpy())
            probe.swap = None
            cache.crop(-1)
    return np.stack(out)


def measure(model, probe, tok, source, answer, it):
    import torch

    dev = next(model.parameters()).device
    t = lambda x: torch.tensor(x, device=dev)  # noqa: E731
    prompt, place = source["prompt"], claims_at.cells(source["prompt"])[0]
    ids = t([encode(tok, prompt, answer)[0]])
    p, part = it["p"], ["open", "close"][it["part"]]
    groups = [g if g != "answer" else list(range(it["first"], p + 1)) for g in key_groups(it)]
    L = len(probe.layers)
    digits = [tok.convert_tokens_to_ids(d) for d in DIGITS]

    before = [i - 1 for i in it["sentence"] if i - 1 < p and i - 1 >= it["first"] - 1]
    rows = [p] + before
    logits = forward(model, probe, ids[:, : p + 1], at=p, rows=rows)
    a_res = [probe.res[i] for i in range(L)]
    final = logits[p].float()
    wrong = it["wrong_id"]
    if wrong is None:  # control: the copied digit when that is a real option, otherwise the strongest other digit
        wrong = it["copy_id"] if it["copy_id"] is not None else max((x for x in digits if x not in (it["right_id"], it["edit_id"])), key=lambda x: final[x].item())
    named = {"right": it["right_id"], "wrong": wrong, "edit": it["edit_id"], "copy": it["copy_id"]}
    toks = [it["right_id"], wrong] + [x for x in digits]
    rec = {"key": it["key"], "group": it["group"], "slot": it["slot"], "named": {k: tok.convert_ids_to_tokens(v) if v is not None else None for k, v in named.items()},
           "columns": ["right", "wrong"] + DIGITS}
    lp = torch.log_softmax(final, -1)
    rec["final"], rec["logp"], rec["top"] = [final[x].item() for x in toks], [lp[x].item() for x in toks], tok.convert_ids_to_tokens([final.argmax().item()])[0]
    lens = [unembed(model, r) for r in a_res]
    rec["lens"] = [[x[y].item() for y in toks] for x in lens]
    rec["lens_rank"] = [[int((x > x[y]).sum()) for y in toks[:2]] for x in lens]
    att = [_mass([probe.att[i][0]], groups)[0].cpu().numpy() for i in range(L)]
    arr = {"att": np.stack(att).astype(np.float16)}  # layer, head, group
    if before:
        arr["att_before"] = np.stack([_mass(probe.att[i][1:], groups).amax(0).cpu().numpy() for i in range(L)]).astype(np.float16)
    heads, mlp = direct(model, probe, toks[0], toks[1])
    arr["head_margin"], rec["mlp_margin"] = heads.astype(np.float32), mlp.round(4).tolist()

    right_cell = sorted({i for d in it["days"] for i in it["where"][d][part]})
    other = [i for i in it["after"] if i not in right_cell][: len(right_cell)]
    scopes = {"last": [p], "answer": list(range(it["first"] - 1, p + 1)), "later": list(range(p + 1))}
    thirds = {"early": range(0, L // 3), "middle": range(L // 3, 2 * L // 3), "late": range(2 * L // 3, L)}
    cuts = {}

    def cut(name, q, k, layers):
        q = [x for x in q if x > min(k) and x not in k]  # every later token, also those between two cells; the cell still sees itself
        x = forward(model, probe, ids[:, : p + 1], cut={"q": t(q), "k": t(k), "layers": set(layers)})[p].float()
        cuts[name] = [x[y].item() for y in toks]

    for s, q in scopes.items():
        cut(f"{s}|cell", q, right_cell, range(L))
        cut(f"{s}|other", q, other, range(L))
    for w, layers in thirds.items():
        cut(f"answer|cell|{w}", scopes["answer"], right_cell, layers)
    rec["cuts"] = cuts

    if it["edit"] is not None:
        b_ids = t([encode(tok, write_cell(prompt, place, it["days"], it["part"], it["edit"]), answer)[0]])
        move = b_ids.shape[1] - ids.shape[1]  # only an AM/PM edit may change the length (6:0 -> 18:0)
        assert (move == 0 or it["slot"] == "ap") and torch.equal(b_ids[0, it["first"] + move :], ids[0, it["first"] :])
        b_final = forward(model, probe, b_ids[:, : p + 1 + move], at=p + move)[p + move].float()
        b_res = [probe.res[i] for i in range(L)]
        rec["b_final"] = [b_final[y].item() for y in toks]
        rec["b_lens"] = [[x[y].item() for y in toks] for x in (unembed(model, r) for r in b_res)]
        rec["res_diff"] = [float((a.float() - b.float()).norm() / a.float().norm()) for a, b in zip(a_res, b_res)]
        arr["patch"] = patch_curve(model, probe, ids, p, b_res, toks).astype(np.float32)  # layer, token
    return rec, arr


def measure_merged(model, probe, tok, source, answer, it):
    """Merged days: attention to each day's cell while the claim is written, and how much the claim gains when the odd days are made regular."""
    import torch

    dev = next(model.parameters()).device
    prompt, place = source["prompt"], claims_at.cells(source["prompt"])[0]
    rows = [i - 1 for i in it["sentence"]]
    groups = [g if g != "answer" else list(range(it["first"], rows[-1] + 1)) for g in key_groups(it)]
    L, end = len(probe.layers), it["sentence"][-1] + 1

    def logp(text, rows=None):
        ids = torch.tensor([encode(tok, text, answer)[0]], device=dev)
        move = ids.shape[1] - n
        sel = [i + move for i in it["sentence"]]
        x = torch.log_softmax(forward(model, probe, ids[:, : end + move], rows=rows)[[i - 1 for i in sel]].float(), -1)
        return x.gather(1, ids[0, sel].to(x.device)[:, None])[:, 0].cpu().numpy().astype(float).round(4).tolist()

    n = len(encode(tok, prompt, answer)[0])
    rec = {"key": it["key"], "group": "days", "logp": logp(prompt, rows)}
    arr = {"att_before": np.stack([_mass(probe.att[i], groups).amax(0).cpu().numpy() for i in range(L)]).astype(np.float16)}
    rec["changed"] = {}
    for d in it["days"]:
        odd = it["kind"] == "merged" and d in it["odd"]
        if odd:
            target = it["said"]  # make the odd day agree with the claim
        else:
            target = [it["said"][0], it["said"][1] - 60 if it["said"][1] >= 120 else it["said"][1] + 60]  # make a regular day disagree
        rec["changed"][d] = {"odd": odd, "listed": d in place, "to": target, "logp": logp(insert_or_write(prompt, place, d, target))}
    return rec, arr


def run(job, out, root, clock):
    sources, responses = data.load(root)
    path = os.path.join(out, job["name"] + ".jsonl")
    done = runio.done_keys(path)
    tok, model = runio.load_model(job["model"], job["revision"])
    probe, text = Probe(model), {r["id"]: r["response"] for r in responses}
    items = all_items(tok, sources, responses, job["rag_model"])
    days = [{**x, "key": f"{x['id']}|{x['n']}|days"} for x in items if len(x["days"]) > 1 and (x["kind"] == "merged" or (x["kind"] == "right" and x["part"] == 1 and x["slot"] == "digit"))]
    days = [x for x in days if x["key"] not in EXCLUDE]
    todo = [(measure, x) for x in items if x["kind"] != "merged"] + [(measure_merged, x) for x in days]
    if job.get("limit"):
        kinds = {}
        todo = [(f, x) for f, x in todo if kinds.setdefault((f.__name__, x["kind"]), []).append(0) or len(kinds[f.__name__, x["kind"]]) <= job["limit"]]
    for n, (f, it) in enumerate(todo):
        if it["key"] in done:
            continue
        if clock.left() < 300:
            print("out of time", flush=True)
            probe.close()
            return False
        rec, arr = f(model, probe, tok, sources[it["source_id"]], text[it["id"]], it)
        np.savez_compressed(os.path.join(out, f"{job['name']}_{it['key'].replace('|', '_')}.npz"), **arr)
        keep = ("source_id", "days", "good", "odd", "said", "right", "part", "levels", "temperature", "edit", "twelve", "where", "first", "p")
        runio.append(path, [{**{k: it[k] for k in keep if k in it}, "claim_kind": it["kind"], **rec}])
        if n % 20 == 0:
            print(job["name"], n, "/", len(todo), f"left {clock.left() / 60:.0f} min", flush=True)
    probe.close()
    return True
