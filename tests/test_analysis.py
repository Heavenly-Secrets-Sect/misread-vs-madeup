"""Plant known effects and check the analysis finds them, and finds nothing when there is nothing."""
import importlib.util
import os

import numpy as np

spec = importlib.util.spec_from_file_location("a", os.path.join(os.path.dirname(__file__), "..", "scripts", "analyze_replay.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def fake(effect, n=150, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for t in A.TASKS:
        for i in range(n):
            labels = [{"start": 0, "end": 1, "label_type": "Evident Conflict", "implicit_true": False, "due_to_null": False},
                      {"start": 1, "end": 2, "label_type": "Evident Baseless Info", "implicit_true": False, "due_to_null": False}]
            words = [{"w": f"w{j}", "s": j, "e": j + 1, "kind": "plain", "span": [0, 1, None, None][j], "t": [j]} for j in range(4)]
            drop = rng.normal([effect, 0, effect, effect], 1)
            rows.append({"key": f"{t}{i}", "source_id": f"{t}{i // 2}", "task": t, "labels": labels, "words": words, "real": list(drop - 3.0), "rank": [0, 1, 0, 0], "swap": [[-3.0] * 4, None]})
    return rows


def test_auc():
    assert A.auc([2, 3], [0, 1]) == 1 and A.auc([0], [0]) == 0.5 and A.auc([0, 1], [0, 1]) == 0.5


def test_planted_effect_is_found_and_null_is_not():
    assert A.decide(A.spans(fake(2.0), {})) == 3
    assert A.decide(A.spans(fake(0.0), {})) == 0


def test_drop_uses_real_minus_swap():
    s = [x for x in A.spans(fake(2.0), {}) if x["group"] == "conflict"]
    assert abs(np.mean([x["drop"] for x in s]) - 2.0) < 0.2 and all(x["greedy"] for x in s)
