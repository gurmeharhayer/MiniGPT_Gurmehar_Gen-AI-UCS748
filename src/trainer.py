"""Training loop and loss measurement shared by all experiments."""
import copy
import math
import time
import torch
from .model import save


@torch.no_grad()
def evaluate(model, ids, batch=64):
    """Average next-character loss over every non-overlapping window of ids."""
    model.eval()
    T = model.cfg.block_size
    # Cut the text into full windows. The target is the input shifted by one.
    n = (len(ids) - 1) // T
    x = ids[: n * T].view(n, T)
    y = ids[1: n * T + 1].view(n, T)
    total = 0.0
    for i in range(0, n, batch):
        _, loss = model(x[i:i + batch], y[i:i + batch])
        total += loss.item() * len(x[i:i + batch])
    return total / n


# Roughly, how many characters the model is choosing between.
def perplexity(loss):
    return math.exp(loss)


# The same loss expressed in bits.
def bits_per_char(loss):
    return loss / math.log(2)


def train(model, train_ids, val_ids, iters, lr, batch=32, seed=0, eval_every=100,
          log=print, ckpt_path=None):
    """AdamW with warmup and cosine decay. Keeps the weights with the best validation loss."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    T = model.cfg.block_size
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    # Spend the first 5% of updates easing the learning rate up.
    warmup = max(1, iters // 20)
    history, best, best_state, start = [], float("inf"), None, time.time()

    # Check validation loss, log it, and remember the best weights so far.
    def record(step, train_loss):
        nonlocal best, best_state
        val = evaluate(model, val_ids)
        history.append({"step": step, "train": train_loss, "val": val})
        log(f"step {step:5d}  train {train_loss:.3f}  val {val:.3f}  {time.time() - start:.0f}s")
        if val < best:
            best, best_state = val, copy.deepcopy(model.state_dict())
            if ckpt_path:
                save(model, ckpt_path, step=step, val_loss=val)

    record(0, evaluate(model, train_ids[:20000]))
    running, count = 0.0, 0
    for step in range(1, iters + 1):
        # Warm up in a straight line, then cosine decay down to 10% of the peak.
        if step <= warmup:
            cur = lr * step / warmup
        else:
            cur = lr * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - warmup) / max(1, iters - warmup))))
        for group in opt.param_groups:
            group["lr"] = cur
        # Pick random windows from the training text to form a batch.
        starts = torch.randint(0, len(train_ids) - T - 1, (batch,), generator=gen)
        x = torch.stack([train_ids[s:s + T] for s in starts])
        y = torch.stack([train_ids[s + 1:s + T + 1] for s in starts])
        model.train()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Clip large gradients so one bad batch cannot derail training.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += loss.item()
        count += 1
        if step % eval_every == 0 or step == iters:
            record(step, running / count)
            running, count = 0.0, 0
    # Hand back the best version of the model, not the last.
    model.load_state_dict(best_state)
    model.eval()
    return history
