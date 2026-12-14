"""Command line demo.

    python demo.py "ROMEO:" --method top_p --temperature 0.8
"""
import argparse
from src.model import load
from src.sampling import generate


# Read the options, load a model and print what it writes.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="ROMEO:")
    ap.add_argument("--model", default="checkpoints/finetuned.pt")
    ap.add_argument("--method", default="top_p", choices=["greedy", "temperature", "top_k", "top_p"])
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--length", type=int, default=400)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    print(generate(load(a.model), a.prompt, length=a.length, seed=a.seed, method=a.method,
                   temperature=a.temperature, top_k=a.top_k, top_p=a.top_p))


if __name__ == "__main__":
    main()
