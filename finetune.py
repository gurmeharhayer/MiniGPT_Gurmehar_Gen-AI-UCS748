"""Stage 2: fine-tune the pre-trained model on your own text file.

    python finetune.py --data data/finetune/shakespeare.txt --out checkpoints/my_model.pt
"""
import argparse
from src import data
from src.model import load
from src.trainer import train, evaluate, perplexity


# Take the pre-trained model and teach it the style of a new text file.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(data.FINETUNE_FILE))
    ap.add_argument("--base", default="checkpoints/pretrained.pt")
    ap.add_argument("--out", default="checkpoints/my_model.pt")
    ap.add_argument("--iters", type=int, default=1200)
    args = ap.parse_args()
    tr, va, te = data.split(data.encode(data.finetune_text(args.data)))
    model = load(args.base)
    # Each split must be longer than one context window, or training cannot start.
    if min(len(tr), len(va), len(te)) <= model.cfg.block_size + 1:
        raise SystemExit("The text file is too small. Use at least 5,000 characters.")
    print(f"before fine-tuning: test perplexity {perplexity(evaluate(model, te)):.3f}")
    train(model, tr, va, iters=args.iters, lr=5e-4, ckpt_path=args.out)
    print(f"after fine-tuning:  test perplexity {perplexity(evaluate(model, te)):.3f}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
