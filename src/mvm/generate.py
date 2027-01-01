"""Step 1: does a current model still write opening hours wrong? Original RAGTruth prompts, greedy and one sample."""
import os

from . import data, hours, runio


def run(job, out, root, clock):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    sources, _ = data.load(root)
    path = os.path.join(out, job["name"] + ".jsonl")
    done = runio.done_keys(path)
    todo = [(mode, k, sid) for mode in ("greedy", "sample") for k, sid in data.tables(sources, job["per_level"])]
    todo = [t for t in todo if f"{t[0]}|{t[2]}" not in done]
    tok = AutoTokenizer.from_pretrained(job["model"], revision=job["revision"], padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        job["model"], revision=job["revision"], dtype=torch.float16 if gpu else torch.float32, device_map="auto" if gpu else None
    ).eval()
    size = job.get("batch", 8)
    eos = model.generation_config.eos_token_id
    stop = torch.tensor(eos if isinstance(eos, (list, tuple)) else [eos], device=model.device)
    for mode in ("greedy", "sample"):
        rows = [t for t in todo if t[0] == mode]
        for i in range(0, len(rows), size):
            if clock.left() < 300:
                print("out of time", flush=True)
                return False
            part = rows[i : i + size]
            texts = [
                tok.apply_chat_template([{"role": "user", "content": sources[sid]["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for _, _, sid in part
            ]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            set_seed(1000 + i)
            how = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None} if mode == "greedy" else {"do_sample": True, "temperature": 0.7, "top_p": 1.0, "top_k": 0}
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=job.get("max_new_tokens", 450), pad_token_id=tok.pad_token_id, **how)
            new = gen[:, enc["input_ids"].shape[1] :]
            recs = []
            for (m, k, sid), ids in zip(part, new):
                text = tok.decode(ids, skip_special_tokens=True).strip()
                ended = bool(torch.isin(ids, stop).any())
                recs.append({"key": f"{m}|{sid}", "mode": m, "level": k, "source_id": sid, "text": text, "truncated": not ended,
                             "check": hours.check(text, sources[sid]["source_info"]["hours"])})
            runio.append(path, recs)
            print(job["name"], mode, min(i + size, len(rows)), "/", len(rows), f"left {clock.left() / 60:.0f} min", flush=True)
    return True

