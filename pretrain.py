"""Stage 1: pre-train the small GPT on English prose.  Usage: python pretrain.py"""
import argparse
import json
import torch
from src import data
from src.model import GPT, Config, load
from src.trainer import train, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--out", default="checkpoints/pretrained.pt")
    args = ap.parse_args()
    # Fixed seed so the run can be repeated.
    torch.manual_seed(0)
    ids = data.encode(data.pretrain_text())
    # The prose set is large, so 2% each is plenty for validation and test.
    tr, va, te = data.split(ids, val=0.02, test=0.02)
    model = GPT(Config())
    print(f"parameters: {model.num_params():,}   train characters: {len(tr):,}")
    history = train(model, tr, va, iters=args.iters, lr=2e-3, eval_every=250, ckpt_path=args.out)
    result = {"params": model.num_params(), "train_chars": len(tr), "val_chars": len(va),
              "test_chars": len(te), "iters": args.iters,
              # Test the best saved checkpoint rather than the final weights.
              "test_loss": evaluate(load(args.out), te), "history": history}
    with open("results/pretrain.json", "w") as f:
        json.dump(result, f, indent=1)
    print("test loss", result["test_loss"])


if __name__ == "__main__":
    main()
