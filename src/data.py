"""Loading, cleaning and splitting the text used by the project."""
import re
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
PRETRAIN_DIR = ROOT / "data" / "pretrain"
FINETUNE_FILE = ROOT / "data" / "finetune" / "shakespeare.txt"

# The only characters the model knows. Anything else is removed while cleaning.
CHARS = "\n !\"$&'(),-.0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
# Lookup table from character to number.
STOI = {c: i for i, c in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS)


def clean(text):
    """Make books from different sources look alike."""
    text = text.replace("\r\n", "\n")
    text = text.replace("--", ", ").replace("_", "")
    text = "".join(c for c in text if c in STOI)
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Books are hard wrapped at about 70 columns. Join those lines,
# but keep the blank lines that separate paragraphs.
def unwrap(text):
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


# Text to numbers, skipping unknown characters.
def encode(text):
    return torch.tensor([STOI[c] for c in text if c in STOI], dtype=torch.long)


# Numbers back to text.
def decode(ids):
    return "".join(CHARS[int(i)] for i in ids)


def split(ids, val=0.05, test=0.05):
    """Contiguous train / validation / test split (no shuffling, so no leakage)."""
    n = len(ids)
    a = int(n * (1 - val - test))
    b = int(n * (1 - test))
    return ids[:a], ids[a:b], ids[b:]


# All the prose books joined together, in a fixed order.
def pretrain_text():
    books = sorted(PRETRAIN_DIR.glob("*.txt"))
    return "\n\n".join(unwrap(clean(p.read_text(encoding="latin-1"))) for p in books)


# Shakespeare by default, or any file you point it to.
def finetune_text(path=None):
    path = Path(path) if path else FINETUNE_FILE
    return clean(path.read_text(encoding="utf-8", errors="ignore"))
