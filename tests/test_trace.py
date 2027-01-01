import json
import os

import numpy as np
import pytest

from mvm import claims_at, data, hours, runio, trace

ROOT = "data/ragtruth"
MISTRAL = ("mistralai/Mistral-7B-Instruct-v0.1", "b1e7b9fc50d01ccbe4a30510386aba6f6adb1806")


@pytest.fixture(scope="module")
def world():
    """Real tokenizer and real answers, with a small randomly initialised Mistral (same sliding window as v0.1)."""
    import torch
    from transformers import AutoTokenizer, MistralConfig, MistralForCausalLM

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MISTRAL[0], revision=MISTRAL[1])
    cfg = MistralConfig(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
                        sliding_window=4096, attn_implementation="eager")
    model = MistralForCausalLM(cfg).eval()
    sources, responses = data.load(ROOT)
    items = trace.all_items(tok, sources, responses, "mistral-7B-instruct")
    return tok, model, sources, {r["id"]: r["response"] for r in responses}, items


def test_offsets_agree_with_the_reader():
    _, responses = data.load(ROOT)
    for r in responses[:4000]:
        text = r["response"]
        for c in claims_at.claims_with_offsets(text):
            m = hours._RANGE.match(text, c["s"]) or hours._RANGE.match(text.replace(".m.", "m  "), c["s"])
            assert m and text[c["parts"][0][0] :].startswith(c["parts"][0][1]) and text[c["parts"][1][0] :].startswith(c["parts"][1][1])


def test_render_follows_the_style_of_the_answer():
    assert claims_at.render(1260, ("10", "00", "PM"), True) == "9:00" and claims_at.render(1260, ("10", None, "pm"), True) == "9"
    assert claims_at.render(1230, ("10", None, "pm"), True) == "8:30" and claims_at.render(0, ("11", "00", "PM"), True) == "12:00"
    assert claims_at.render(1020, ("16", "0", None), False) == "17:0" and claims_at.render(540, ("08", "00", None), False) == "09:00"


def test_copied_digit():
    assert [trace.copied(h * 60) for h in (13, 18, 21)] == [15 * 60, 20 * 60, 23 * 60] and trace.copied(9 * 60) is None and trace.copied(22 * 60) is None


def test_items_point_at_the_right_tokens(world):
    tok, _, sources, text, items = world
    groups = {g: [x for x in items if x.get("group", "merged") == g] for g in ("copied", "ampm", "other", "merged", "right")}
    assert all(len(v) > 15 for v in groups.values())
    for x in [y for g in groups.values() for y in g[:25]]:
        src, ans = sources[x["source_id"]], text[x["id"]]
        ids = trace.encode(tok, src["prompt"], ans)[0]
        for d, c in x["where"].items():
            a, b = (tok.decode([ids[i] for i in c[k]]).strip() for k in ("open", "close"))
            assert hours.parse_range(f"{a}-{b}") == hours.table(src["source_info"]["hours"])[d]
        if x["kind"] == "merged":
            continue
        said = x["wrong_id"] if x["kind"] == "wrong" else x["right_id"]
        assert ids[x["p"] + 1] == said and x["right_id"] != x["wrong_id"]
        if x["group"] == "copied":
            assert x["copy_id"] == x["wrong_id"]


def test_measure_invariants(world):
    import torch

    tok, model, sources, text, items = world
    probe = trace.Probe(model)
    chosen = [next(x for x in items if x.get("group") == g and x["edit"] is not None) for g in ("copied", "ampm", "other", "right")]
    for it in chosen:
        src, ans = sources[it["source_id"]], text[it["id"]]
        rec, arr = trace.measure(model, probe, tok, src, ans, it)
        assert np.allclose(rec["lens"][-1], rec["final"], atol=1e-3)  # the lens at the last layer is the model's own output
        assert np.allclose(arr["patch"][-1], rec["b_final"], atol=1e-3)  # after the last layer, the donor's residual gives the donor's output
        assert np.allclose(arr["att"].sum(-1), 1, atol=5e-3)  # the groups cover every key position once
        ids = torch.tensor([trace.encode(tok, src["prompt"], ans)[0]])[:, : it["p"] + 1]
        embed = trace.forward(model, probe, ids, at=it["p"])
        named = [tok.convert_tokens_to_ids(rec["named"][k]) for k in ("right", "wrong")]
        heads, mlp = trace.direct(model, probe, *named)
        norm = model.model.norm
        last = probe.res[len(probe.layers) - 1].float()
        scale = norm.weight.float() / torch.sqrt(last.pow(2).mean() + norm.variance_epsilon)
        w = model.lm_head.weight.float()
        start = float((model.model.embed_tokens.weight[ids[0, -1]].float() * scale) @ (w[named[0]] - w[named[1]]))
        assert np.isclose(heads.sum() + mlp.sum() + start, rec["final"][0] - rec["final"][1], atol=1e-3)  # heads + MLPs + embedding = margin
        assert np.allclose(embed[it["p"]][named].numpy(), rec["final"][:2], atol=1e-3)
    probe.close()


def test_cutting_every_path_hides_the_edit(world):
    """With attention from all later tokens to the cell cut, changing the cell must not move the output. Without the cut it does."""
    import torch

    tok, model, sources, text, items = world
    probe = trace.Probe(model)
    for it in [x for x in items if x.get("slot") == "digit" and x["edit"] is not None and len(x["days"]) > 1][:3]:
        src, ans, part = sources[it["source_id"]], text[it["id"]], ["open", "close"][it["part"]]
        place = claims_at.cells(src["prompt"])[0]
        a = torch.tensor([trace.encode(tok, src["prompt"], ans)[0]])[:, : it["p"] + 1]
        b = torch.tensor([trace.encode(tok, trace.write_cell(src["prompt"], place, it["days"], it["part"], it["edit"]), ans)[0]])[:, : it["p"] + 1]
        cell = sorted(i for d in it["days"] for i in it["where"][d][part])
        q = [i for i in range(it["p"] + 1) if i > min(cell) and i not in cell]
        cut = {"q": torch.tensor(q), "k": torch.tensor(cell), "layers": set(range(6))}
        x, y = (trace.forward(model, probe, z, cut=cut)[it["p"]] for z in (a, b))
        assert (a != b).any() and torch.allclose(x, y, atol=1e-5)
        x, y = (trace.forward(model, probe, z)[it["p"]] for z in (a, b))
        assert not torch.allclose(x, y, atol=1e-5)
    probe.close()


def test_missing_day_is_added_in_week_order():
    prompt = "{'hours': {'Tuesday': '9:0-17:0', 'Thursday': '9:0-17:0'}, 'attributes': {}}"
    place = claims_at.cells(prompt)[0]
    for day, want in ((0, [0, 1, 3]), (2, [1, 2, 3]), (6, [1, 3, 6])):
        new = claims_at.cells(trace.insert_or_write(prompt, place, day, [600, 1200]))[0]
        order = sorted(new, key=lambda d: new[d]["name"][0])
        assert order == want
    assert "'Tuesday': '10:0-20:0'" in trace.insert_or_write(prompt, place, 1, [600, 1200])


def test_merged_record(world):
    tok, model, sources, text, items = world
    probe = trace.Probe(model)
    it = next(x for x in items if x["kind"] == "merged" and any(d not in x["where"] for d in x["odd"]))
    rec, arr = trace.measure_merged(model, probe, tok, sources[it["source_id"]], text[it["id"]], {**it, "key": it["key"] + "|days"})
    assert set(rec["changed"]) == set(it["days"]) and all(len(v["logp"]) == len(rec["logp"]) for v in rec["changed"].values())
    assert arr["att_before"].shape == (6, 4, 24)
    probe.close()


def test_run_is_resumable_and_packs_plain_json(world, tmp_path, monkeypatch):
    tok, model, *_ = world
    monkeypatch.setattr(runio, "load_model", lambda *a: (tok, model))
    job = {"name": "trace", "model": "x", "revision": "y", "rag_model": "mistral-7B-instruct", "limit": 1}
    assert trace.run(job, str(tmp_path), ROOT, runio.Clock(1))
    rows = [json.loads(x) for x in open(tmp_path / "trace.jsonl")]
    assert {r["group"] for r in rows} >= {"right", "days"} and len({r["key"] for r in rows}) == len(rows)
    assert len([f for f in os.listdir(tmp_path) if f.endswith(".npz")]) == len(rows)
    assert trace.run(job, str(tmp_path), ROOT, runio.Clock(1)) and len(list(open(tmp_path / "trace.jsonl"))) == len(rows)
