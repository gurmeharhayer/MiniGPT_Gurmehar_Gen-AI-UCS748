"""Run with:  python -m pytest -v"""
import torch
from src import data, metrics
from src.model import GPT, Config, save, load
from src.sampling import next_probs, generate


# A tiny model keeps the tests fast.
def small_model():
    torch.manual_seed(0)
    return GPT(Config(n_layer=2, n_head=2, n_embd=32, block_size=32)).eval()


# Encoding then decoding should give the same text back.
def test_tokenizer_round_trip():
    text = "To be, or not to be: that is the question!"
    assert data.decode(data.encode(text)) == text


# Nothing outside the vocabulary may survive cleaning.
def test_cleaning_removes_unknown_characters():
    assert set(data.clean("Café [1] _very_ good--yes\r\n")) <= set(data.CHARS)


# The three splits together must rebuild the original, with nothing shared.
def test_split_does_not_overlap():
    tr, va, te = data.split(torch.arange(1000))
    assert torch.equal(torch.cat([tr, va, te]), torch.arange(1000))


# One score per character, for every position in the batch.
def test_output_shape():
    model = small_model()
    logits, loss = model(torch.zeros(3, 16, dtype=torch.long), torch.zeros(3, 16, dtype=torch.long))
    assert logits.shape == (3, 16, data.VOCAB_SIZE) and loss.item() > 0


# Changing later characters must not change earlier predictions.
def test_model_cannot_see_the_future():
    model = small_model()
    a = torch.randint(0, data.VOCAB_SIZE, (1, 20))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % data.VOCAB_SIZE
    assert torch.allclose(model(a)[0][0, :10], model(b)[0][0, :10], atol=1e-6)


# Greedy always chooses the top score.
def test_greedy_picks_the_largest():
    probs = next_probs(torch.tensor([[0.1, 3.0, 0.2]]), method="greedy")
    assert probs.tolist() == [[0.0, 1.0, 0.0]]


# Exactly k characters should be left with any chance.
def test_top_k_keeps_k_choices():
    probs = next_probs(torch.randn(4, 50), method="top_k", top_k=5)
    assert ((probs > 0).sum(dim=1) == 5).all()


# 0.5 + 0.3 already passes 0.7, so only two characters stay.
def test_top_p_keeps_smallest_set():
    logits = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log()
    probs = next_probs(logits, method="top_p", top_p=0.7)
    assert (probs > 0).tolist() == [[True, True, False, False]]
    assert abs(probs.sum().item() - 1) < 1e-6


# Cooling down should make the favourite even more likely.
def test_lower_temperature_is_sharper():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    assert next_probs(logits, temperature=0.5).max() > next_probs(logits, temperature=1.5).max()


# Results must be reproducible.
def test_same_seed_same_text():
    model = small_model()
    assert generate(model, "The ", length=20, seed=5) == generate(model, "The ", length=20, seed=5)


# A reloaded model should behave exactly like the original.
def test_save_and_load(tmp_path):
    model = small_model()
    save(model, tmp_path / "m.pt")
    x = torch.randint(0, data.VOCAB_SIZE, (1, 8))
    assert torch.allclose(model(x)[0], load(tmp_path / "m.pt")(x)[0])


# High for looping text, zero for text that never repeats.
def test_repetition_metric():
    assert metrics.repeated_4gram_rate("the cat sat on " * 5) > 0.5
    assert metrics.repeated_4gram_rate("every one of these words is different from the rest") == 0
