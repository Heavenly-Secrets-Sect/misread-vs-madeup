"""Run records: append-only JSONL, resumable by key, plus packing of one zip per session."""
import json
import os
import shutil
import time
import zipfile


class Clock:
    def __init__(self, hours):
        self.end = time.time() + hours * 3600

    def left(self):
        return self.end - time.time()


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)["key"] for line in f if line.strip()}


def append(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pack(folder, target):
    """Zip `folder` atomically, so an interrupted pack never replaces a good zip."""
    tmp = target + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(folder):
            for name in files:
                p = os.path.join(base, name)
                z.write(p, os.path.relpath(p, folder))
    os.replace(tmp, target)


def load_model(name, revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.float16 if gpu else torch.float32, device_map="auto" if gpu else None,
        attn_implementation="eager",
    )
    return tok, model.eval()


def free_cache(name):
    """Delete a downloaded model. Only inside a CI session: /kaggle/temp is small, and a developer's own cache must stay."""
    if os.environ.get("CI_SHA") and os.environ.get("HF_HOME", "").startswith("/kaggle/"):
        shutil.rmtree(os.path.join(os.environ["HF_HOME"], "hub", "models--" + name.replace("/", "--")), ignore_errors=True)
