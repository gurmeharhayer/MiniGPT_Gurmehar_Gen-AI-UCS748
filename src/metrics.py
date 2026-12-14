"""Simple automatic measures for generated text."""
import re
from collections import Counter


# Lowercase words only, keeping apostrophes such as don't.
def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def real_word_rate(generated, vocabulary):
    """Share of generated words that appear in the training text."""
    w = words(generated)
    return sum(x in vocabulary for x in w) / max(1, len(w))


def distinct_word_ratio(generated):
    """Different words divided by all words. Low values mean repetitive text."""
    w = words(generated)
    return len(set(w)) / max(1, len(w))


def repeated_4gram_rate(generated):
    """Share of 4-word sequences that already appeared earlier in the same sample."""
    w = words(generated)
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return sum(c - 1 for c in Counter(grams).values()) / max(1, len(grams))


# Every run of n words in the text, stored as a set for quick lookup.
def ngrams(text, n=8):
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def copied_rate(generated, train_grams, n=8):
    """Share of 8-word sequences copied exactly from the training text."""
    w = words(generated)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return sum(g in train_grams for g in grams) / max(1, len(grams))
