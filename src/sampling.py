"""Ways of choosing the next character from the model's output."""
import torch
from . import data


def next_probs(logits, method="temperature", temperature=1.0, top_k=10, top_p=0.9):
    """Turn a batch of logits (batch, vocab) into the probabilities we sample from."""
    # Greedy: all the probability goes to the single best character.
    if method == "greedy":
        return torch.zeros_like(logits).scatter_(1, logits.argmax(1, keepdim=True), 1.0)
    # Low temperature plays it safe, high temperature takes more risks.
    logits = logits / max(temperature, 1e-5)
    # Top-k: keep only the k most likely characters.
    if method == "top_k":
        kth = torch.topk(logits, top_k, dim=1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = logits.softmax(dim=1)
    if method == "top_p":
        sorted_p, order = probs.sort(dim=1, descending=True)
        # keep the smallest set of characters whose total probability reaches top_p
        drop = sorted_p.cumsum(dim=1) - sorted_p >= top_p
        probs = probs.scatter(1, order, sorted_p.masked_fill(drop, 0.0))
        probs = probs / probs.sum(dim=1, keepdim=True)
    return probs


@torch.no_grad()
def generate(model, prompts, length=300, seed=None, **kw):
    """Continue one prompt (str) or several prompts of equal length (list)."""
    single = isinstance(prompts, str)
    prompts = [prompts] if single else prompts
    # A private random generator, so a seed gives the same text every time.
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)
    else:
        gen.seed()
    idx = torch.stack([data.encode(p) for p in prompts])
    model.eval()
    # Write one character at a time and feed it back in.
    for _ in range(length):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        probs = next_probs(logits[:, -1, :], **kw)
        idx = torch.cat([idx, torch.multinomial(probs, 1, generator=gen)], dim=1)
    out = [data.decode(row) for row in idx]
    return out[0] if single else out
