"""Draws every result figure used in the report from the files in results/."""
import json
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src import data
from src.model import load

OUT = Path("docs/figures")
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
GREY, RED, DARK = "#9a9a9a", "#b02a2f", "#333333"


# Save at print quality and close the figure to free memory.
def save(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pre = json.loads(Path("results/pretrain.json").read_text())
    ft = json.loads(Path("results/finetune.json").read_text())
    sm = json.loads(Path("results/sampling.json").read_text())

    # Figure 1: loss curves during pre-training.
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    h = pre["history"]
    ax.plot([x["step"] for x in h], [x["train"] for x in h], color=GREY, label="training")
    ax.plot([x["step"] for x in h], [x["val"] for x in h], color=RED, label="validation")
    ax.set_xlabel("update"); ax.set_ylabel("loss"); ax.legend(frameon=False)
    save(fig, "pretrain_loss.png")

    # Figure 2: fine-tuned against from-scratch, averaged over the seeds.
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3), sharey=True)
    for ax, fraction, title in zip(axes, (1.0, 0.1), ("All Shakespeare text", "One tenth of the text")):
        for method, color, label in (("finetuned", RED, "fine-tuned"), ("scratch", GREY, "from scratch")):
            runs = [r for r in ft["runs"] if r["method"] == method and r["fraction"] == fraction]
            steps = [x["step"] for x in runs[0]["history"]]
            vals = np.array([[x["val"] for x in r["history"]] for r in runs])
            ax.plot(steps, vals.mean(0), color=color, label=label)
        ax.set_title(title, fontsize=11); ax.set_xlabel("update"); ax.set_ylim(1.2, 3.0)
    axes[0].set_ylabel("validation loss"); axes[0].legend(frameon=False)
    save(fig, "finetune_loss.png")

    # Figure 3: final test perplexity, with error bars where there are several seeds.
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    x = np.arange(2)
    for k, (method, color, label) in enumerate((("finetuned", RED, "fine-tuned"),
                                                ("scratch", GREY, "from scratch"),
                                                ("finetuned_long", "#d99a9d", "fine-tuned, long"),
                                                ("scratch_long", DARK, "from scratch, long"))):
        means, errs = [], []
        for fraction in (1.0, 0.1):
            v = [np.exp(r["test_loss"]) for r in ft["runs"] if r["method"] == method and r["fraction"] == fraction]
            means.append(mean(v)); errs.append(stdev(v) if len(v) > 1 else 0)
        bars = ax.bar(x + (k - 1.5) * 0.21, means, 0.2, yerr=errs, capsize=2, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(x, ["all text", "one tenth"]); ax.set_ylabel("test perplexity (lower is better)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3); ax.legend(frameon=False, fontsize=9)
    save(fig, "perplexity.png")

    # Figure 4: sampling methods. The dashed line marks real Shakespeare.
    names = [r["setting"] for r in sm["table"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6), sharey=True)
    for ax, key, title in zip(axes, ("real_words", "distinct_words"), ("Real word rate", "Distinct word ratio")):
        ax.barh(names, [r[key] for r in sm["table"]], xerr=[r[key + "_std"] for r in sm["table"]], color=RED)
        ax.axvline(sm["reference"][key], color=DARK, ls="--", lw=1)
        ax.set_title(title, fontsize=11); ax.set_xlim(0, 1.05)
    axes[0].invert_yaxis()
    save(fig, "sampling.png")

    # Figure 5: what two attention heads look at.
    model = load("checkpoints/finetuned.pt")
    text = "ROMEO:\nWhat is this"
    model.blocks[1].attn.keep_weights = True
    model(data.encode(text)[None])
    w = model.blocks[1].attn.last_weights[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.9))
    labels = [{"\n": "\\n", " ": "_"}.get(c, c) for c in text]
    for i, ax in enumerate(axes):
        ax.imshow(w[i].numpy(), cmap="Reds")
        ax.set_xticks(range(len(text)), labels, fontsize=7); ax.set_yticks(range(len(text)), labels, fontsize=7)
        ax.set_title(f"Layer 2, head {i + 1}", fontsize=11)
    save(fig, "attention.png")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
