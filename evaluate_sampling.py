"""Experiment 2: how the sampling method changes the generated text."""
import json
from statistics import mean, stdev
from src import data, metrics
from src.model import load
from src.sampling import generate

# Each entry is one row of the results table.
SETTINGS = [
    ("Greedy", dict(method="greedy")),
    ("Temperature 0.5", dict(method="temperature", temperature=0.5)),
    ("Temperature 0.8", dict(method="temperature", temperature=0.8)),
    ("Temperature 1.0", dict(method="temperature", temperature=1.0)),
    ("Temperature 1.5", dict(method="temperature", temperature=1.5)),
    ("Top-k (k=10)", dict(method="top_k", top_k=10, temperature=1.0)),
    ("Top-p (p=0.9)", dict(method="top_p", top_p=0.9, temperature=1.0)),
]
# All prompts have the same length so that they can be generated in one batch.
NAMES = ["ROMEO:", "JULIET", "KING  ", "QUEEN:", "DUKE: ", "FIRST ", "SECOND", "PRINCE"]
PROMPTS = ["\n\n" + n for n in NAMES]


def main():
    # Gather all the text the model learned from, to judge real words and copying.
    tr, _, _ = data.split(data.encode(data.finetune_text()))
    train_text = data.decode(tr)
    everything = train_text + " " + data.pretrain_text()
    vocabulary = set(metrics.words(everything))
    train_grams = metrics.ngrams(everything)
    model = load("checkpoints/finetuned.pt")
    table, samples = [], {}
    # Run every setting with three seeds so one lucky sample cannot decide it.
    for name, kw in SETTINGS:
        per_seed = []
        for seed in (0, 1, 2):
            outs = generate(model, PROMPTS, length=600, seed=seed, **kw)
            per_seed.append({
                "real_words": mean(metrics.real_word_rate(o, vocabulary) for o in outs),
                "distinct_words": mean(metrics.distinct_word_ratio(o) for o in outs),
                "repeated_4grams": mean(metrics.repeated_4gram_rate(o) for o in outs),
                "copied_8grams": mean(metrics.copied_rate(o, train_grams) for o in outs),
            })
            if seed == 0:
                # Keep one example per setting, without the two leading newlines.
                samples[name] = outs[0][2:]
        row = {"setting": name}
        for key in per_seed[0]:
            values = [r[key] for r in per_seed]
            row[key], row[key + "_std"] = mean(values), stdev(values)
        print(row)
        table.append(row)
    # the same measures on real, unseen Shakespeare, as a reference point
    _, _, te = data.split(data.encode(data.finetune_text()))
    text = data.decode(te)
    chunks = [text[i:i + 600] for i in range(0, len(text) - 600, 600)]
    reference = {
        "real_words": mean(metrics.real_word_rate(c, vocabulary) for c in chunks),
        "distinct_words": mean(metrics.distinct_word_ratio(c) for c in chunks),
        "repeated_4grams": mean(metrics.repeated_4gram_rate(c) for c in chunks),
        "copied_8grams": mean(metrics.copied_rate(c, train_grams) for c in chunks),
    }
    with open("results/sampling.json", "w") as f:
        json.dump({"table": table, "reference": reference, "samples": samples}, f, indent=1)
    print("reference", reference)


if __name__ == "__main__":
    main()
