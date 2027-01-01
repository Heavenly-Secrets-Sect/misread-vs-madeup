"""Plant one cause at a time and check that the rules name it, and only it."""
import importlib.util
import os

import numpy as np

spec = importlib.util.spec_from_file_location("t", os.path.join(os.path.dirname(__file__), "..", "scripts", "analyze_trace.py"))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
COLS = ["right", "wrong"] + [str(i) for i in range(10)]
LAYERS = 12


def row(rng, i, group, cause):
    """A closing hour of 18:00. Digit 6 is right, 8 is the copied digit, 5 is right after the edit to 17:00."""
    ok = group == "right"
    top = "6" if ok else "8"
    driven = ok or cause != "memory"

    def logits(strength, lead, edited=False):
        v = rng.normal(0, 0.3, 10)
        v[int(lead)] += strength
        if edited and driven:
            v[int(lead)] -= strength
            v[5 if ok else 7] += strength
        return [v[6], v[8], *v]

    lens = [logits(0.5 * k, top) for k in range(LAYERS)]
    if not ok and cause == "lost":
        for k in range(7, 10):
            lens[k] = logits(6, "6")
    final = logits(8, top)
    lens[-1] = final
    look = 0.05 if (not ok and cause == "memory") else 0.3
    att = np.abs(rng.normal(0, 0.01, (LAYERS, 4, 24)))
    att[5:7, :, 14] += look * rng.uniform(0.5, 1.5)
    cut = {f"{s}|{k}": (logits(1, top) if k == "cell" and driven else logits(8, top)) for s in ("last", "answer", "later") for k in ("cell", "other")}
    return {"key": f"{group}{i}", "source_id": f"{group}{i // 2}", "group": group, "claim_kind": "right" if ok else "wrong", "slot": "digit", "part": 1, "days": [4],
            "right": [660, 1080], "said": [660, 1080 if ok else 1200], "columns": COLS, "final": final, "b_final": logits(8, top, True), "lens": lens, "cuts": cut,
            "mlp_margin": [0.0] * LAYERS, "arr": {"att": att, "head_margin": np.zeros((LAYERS, 4))}}


def days(rng, i, kind, notices):
    changed = {str(d): {"odd": kind == "merged" and d == 5, "listed": True, "logp": [-2.0 if kind == "right" else (-0.2 if notices else -1.0)]} for d in range(3, 6)}
    return {"key": f"d{kind}{i}", "source_id": f"d{kind}{i}", "group": "days", "claim_kind": kind, "logp": [-1.0 + rng.normal(0, 0.01)], "changed": changed, "arr": {}}


def make(cause, notices=True):
    rng = np.random.default_rng(1)
    return [row(rng, i, "right", cause) for i in range(120)] + [row(rng, i, "copied", cause) for i in range(30)] + [days(rng, i, k, notices) for k in ("right", "merged") for i in range(40)]


def outcome(cause, **kw):
    out = T.report(make(cause, **kw))
    assert out["R0"]["valid"]
    return (out["driven by the cell: copied"]["verdict"], out["R3 led then lost"]["supported"], out["R4 controls look more than errors: copied"]["supported"], out["R6 merged days"]["odd day ignored"])


def test_each_planted_cause_is_named():
    assert outcome("copy") == ("yes", False, False, False)
    assert outcome("memory") == ("no", False, True, False)
    assert outcome("lost") == ("yes", True, False, False)
    assert outcome("copy", notices=False)[3] is True


def test_broken_instrument_is_reported():
    rows = make("copy")
    for r in rows:
        if r["group"] == "right":
            r["b_final"] = r["final"]
    assert not T.report(rows)["R0"]["valid"]
