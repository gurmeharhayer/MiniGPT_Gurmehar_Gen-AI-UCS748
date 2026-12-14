"""Experiment 1: does pre-training help? Fine-tuning against training from scratch.

Every setting is run with 3 random seeds. An extra "long" from-scratch run is given many
more updates, so that the comparison is not only about who trained for longer.

    python experiments.py             (uses 2 processes)
    python experiments.py --workers 1
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import torch
from src import data
from src.model import GPT, Config, load, save
from src.trainer import train, evaluate

# (method, share of the Shakespeare training text used, seed, updates)
JOBS = [(m, f, s, 1200) for s in (0, 1, 2) for f in (1.0, 0.1) for m in ("finetuned", "scratch")]
JOBS = [("scratch_long", 1.0, 0, 7200)] + JOBS + [("scratch_long", 0.1, 0, 2400),
                                                  ("finetuned_long", 1.0, 0, 7200), ("finetuned_long", 0.1, 0, 2400)]
# Every finished run is saved here as its own small JSON file.
RUN_DIR = Path("results/runs")


# Train one model for one job and record how well it did.
def run(job):
    method, fraction, seed, iters = job
    # One thread per process, otherwise the workers fight over the CPU.
    torch.set_num_threads(1)
    name = f"{method}_{int(fraction * 100)}_seed{seed}"
    out = RUN_DIR / f"{name}.json"
    if out.exists():  # finished earlier, so a stopped run can be resumed
        return json.loads(out.read_text())
    tr, va, te = data.split(data.encode(data.finetune_text()))
    torch.manual_seed(seed)
    subset = tr[: int(len(tr) * fraction)]
    # Fine-tuning uses a gentler learning rate so it does not wipe out what was learned.
    if method.startswith("finetuned"):
        model, lr = load("checkpoints/pretrained.pt"), 5e-4
    else:
        model, lr = GPT(Config()), 2e-3
    history = train(model, subset, va, iters=iters, lr=lr, seed=seed,
                    eval_every=100 if iters <= 2400 else 300,
                    log=lambda line: print(name, line, flush=True))
    # Report the step that did best on validation, not simply the last one.
    best = min(history, key=lambda h: h["val"])
    result = {"method": method, "fraction": fraction, "seed": seed, "iters": iters,
              "train_chars": len(subset), "best_step": best["step"],
              "val_loss": best["val"], "test_loss": evaluate(model, te), "history": history}
    # These two checkpoints are the ones the demo app loads.
    if seed == 0 and fraction == 1.0 and method in ("finetuned", "scratch"):
        save(model, f"checkpoints/{method}.pt", step=best["step"], val_loss=best["val"])
    out.write_text(json.dumps(result, indent=1))
    print(name, "TEST", result["test_loss"], flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tr, va, te = data.split(data.encode(data.finetune_text()))
    # The pre-trained model before any fine-tuning is our baseline.
    info = {"train_chars": len(tr), "val_chars": len(va), "test_chars": len(te),
            "pretrained_no_finetune_test_loss": evaluate(load("checkpoints/pretrained.pt"), te)}
    with get_context("spawn").Pool(args.workers) as pool:
        runs = pool.map(run, JOBS, chunksize=1)
    Path("results/finetune.json").write_text(json.dumps({**info, "runs": runs}, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
