"""Run one session of a plan. Everything is written under WORK and packed into one zip after every job, and on failure."""
import argparse
import gc
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mvm import generate, replay, runio, trace  # noqa: E402

RUN = {"generate": generate.run, "replay": replay.run, "version_check": replay.version_check, "trace": trace.run}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="experiments/run_plan.json")
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--budget-hours", type=float, default=float(os.environ.get("BUDGET_HOURS", 1)))
    ap.add_argument("--work", default=os.environ.get("MVM_WORK", "outputs/work"))
    a = ap.parse_args()
    with open(a.plan) as f:
        plan = json.load(f)
    jobs = next(s["jobs"] for s in plan["sessions"] if s["session"] == a.session)
    out = os.path.join(a.work, f"{plan['round']}_s{a.session}")
    os.makedirs(out, exist_ok=True)
    target = os.path.join(os.environ.get("CI_OUTPUT_DIR", "outputs"), f"mvm_{plan['round']}_s{a.session}.zip")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    import torch
    import transformers

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print("GPUs:", gpus, "| torch", torch.__version__, "| transformers", transformers.__version__, flush=True)
    if os.environ.get("CI_SHA") and not gpus:
        sys.exit("no GPU in a CI session")
    clock, status = runio.Clock(a.budget_hours), []
    for job in jobs:
        t, ok = time.time(), False
        try:
            ok = RUN[job["type"]](job, out, os.path.join(a.work, "ragtruth"), clock)
        except Exception:
            traceback.print_exc()
        status.append({"job": job["name"], "complete": bool(ok), "minutes": round((time.time() - t) / 60, 1)})
        with open(os.path.join(out, "status.json"), "w") as f:
            json.dump({"sha": os.environ.get("CI_SHA"), "gpus": gpus, "torch": torch.__version__, "transformers": transformers.__version__,
                       "plan": plan, "session": a.session, "jobs": status}, f, indent=1)
        runio.pack(out, target)
        print(status[-1], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        if job.get("model"):
            runio.free_cache(job["model"])
    sys.exit(0 if all(s["complete"] for s in status) else 1)


if __name__ == "__main__":
    main()
