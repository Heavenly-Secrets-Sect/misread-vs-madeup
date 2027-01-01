import json
import os

import numpy as np
import pytest

from mvm import data, generate, replay, runio

TINY = ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac")
ROOT = "data/ragtruth"


def test_words_and_spans():
    text = "Open from 9:30 am in Paris. The cafe is cheap."
    ws = replay.words(text, [{"start": 10, "end": 14}])
    assert [(w["w"], w["kind"], w["span"]) for w in ws] == [
        ("Open", "plain", None), ("9:30", "number", 0), ("am", "plain", None), ("Paris", "name", None), ("cafe", "plain", None), ("cheap", "plain", None)]


def test_tables_are_balanced_and_deterministic():
    sources, _ = data.load(ROOT)
    a, b = data.tables(sources, 20), data.tables(sources, 20)
    assert a == b and [sum(k == g for k, _ in a) for g in (1, 2, 3)] == [20, 20, 20] and len({s for _, s in a}) == 60


def test_other_sources_same_task():
    sources, _ = data.load(ROOT)
    sid = next(iter(sources))
    got = data.other_sources(sources, sid, 2)
    assert len(set(got)) == 2 and sid not in got and all(sources[s]["task_type"] == sources[sid]["task_type"] for s in got)


@pytest.fixture(scope="module")
def tiny():
    return runio.load_model(*TINY)


def test_scores_match_a_direct_computation_and_alignment(tiny):
    import torch

    tok, model = tiny
    answer = "The cafe opens at 9:30 am."
    ids, first, off = replay.encode(tok, "Describe the cafe.", answer, "cpu")
    assert answer[off[0][0] : off[-1][1]].strip() == answer and len(off) == ids.shape[1] - first
    got, rank, ent = replay.score(model, ids, first, full=True)
    with torch.inference_mode():
        lp = torch.log_softmax(model(ids).logits[0].float(), -1)
    want = [lp[first - 1 + i, ids[0, first + i]].item() for i in range(len(off))]
    assert np.allclose(got, want, atol=1e-4)
    assert all((lp[first - 1 + i].argmax() == ids[0, first + i]).item() == (rank[i] == 0) for i in range(len(off)))
    assert (ent >= 0).all()
    w = next(w for w in replay.words(answer, []) if w["w"] == "9:30")
    t = replay.tokens_of(w, off)
    assert "9:30" in answer[off[t[0]][0] : off[t[-1]][1]]


def test_attention_mass_sums_below_one(tiny):
    tok, model = tiny
    ids, first, off = replay.encode(tok, "Describe the cafe.", "The cafe opens at 9:30 am.", "cpu")
    tap = replay.AttentionTap(model)
    tap.groups, tap.first = [[first, first + 1], [first + 3]], first
    replay.score(model, ids, first)
    a = tap.take()
    tap.close()
    assert a.shape[:3] == (2, model.config.num_hidden_layers, 2) and a.sum(2).max() <= 1.001 and a.min() >= 0


def test_jobs_run_and_resume(tmp_path):
    out = str(tmp_path)
    job = {"name": "r", "model": TINY[0], "revision": TINY[1], "rag_model": "mistral-7B-instruct", "limit": 3}
    for _ in range(2):  # the second call must add nothing
        assert replay.run(job, out, ROOT, runio.Clock(1))
    recs = [json.loads(x) for x in open(tmp_path / "r.jsonl")]
    assert len(recs) == 3 and all(len(r["real"]) == len(r["offsets"]) == len(r["rank"]) for r in recs if "real" in r)
    assert all(s is not None and len(s) == len(r["real"]) for r in recs if "real" in r for s in r["swap"])
    att = np.load(tmp_path / "r_att000.npz")
    assert all(att[r["key"]].shape[0] == len(r["groups"]) for r in recs if "real" in r)
    job = {"name": "g", "model": TINY[0], "revision": TINY[1], "per_level": 1, "batch": 3, "max_new_tokens": 12}
    for _ in range(2):
        assert generate.run(job, out, ROOT, runio.Clock(1))
    recs = [json.loads(x) for x in open(tmp_path / "g.jsonl")]
    assert len(recs) == 6 and {r["mode"] for r in recs} == {"greedy", "sample"}
    assert not generate.run({**job, "per_level": 2}, out, ROOT, runio.Clock(0))  # no time left: reported as incomplete
    target = str(tmp_path / "x" / "z.zip")
    os.makedirs(tmp_path / "x")
    runio.pack(out, target)
    assert os.path.getsize(target) > 0
