# Mini GPT: a small language model built from scratch

Generative AI (UCS748) project by Gurmehar Singh Hayer (102316120).

A character level GPT (819,584 parameters) is pre-trained on English prose, fine-tuned on Shakespeare,
and used to compare sampling methods. Everything runs on a CPU. No API key and no GPU.
The trained weights are included, so the demo works without any training.

## Run the demo (Windows)

1. Install Python 3.10 or newer from python.org and tick "Add python.exe to PATH".
2. Unzip this folder, then double click `setup_windows.bat` (needs internet once).
3. Double click `run_demo_windows.bat`. The app opens at http://localhost:8501.

## Run the demo (Linux or macOS)

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

Command line version: `python demo.py "ROMEO:" --method top_p --temperature 0.8`

## Fine-tune on your own text

```
python finetune.py --data path/to/your.txt --out checkpoints/my_model.pt
python demo.py "Hello" --model checkpoints/my_model.pt
```

## Repeat all experiments

Took about 3 to 4 hours in total on 2 CPU cores.

```
python pretrain.py
```
Then delete the `results/runs` folder (otherwise the saved runs are reused) and run:
```
python experiments.py
python evaluate_sampling.py
python plots.py
```

## Results (test perplexity on Shakespeare, lower is better)

| Model | All text | One tenth |
|---|---|---|
| Fine-tuned, 1,200 updates | 4.73 | 6.15 |
| From scratch, 1,200 updates | 6.68 | 9.72 |
| Fine-tuned, long run | 4.49 | 6.02 |
| From scratch, long run | 4.83 | 9.99 |

Short runs are means of 3 seeds. Long runs (7,200 updates on all text, 2,400 on one tenth) used 1 seed.

## Folders

| Path | Content |
|---|---|
| `src/` | data, model, training loop, sampling, metrics |
| `data/pretrain/` | 11 public domain books (Project Gutenberg selections from NLTK data) |
| `data/finetune/` | tiny Shakespeare (from karpathy/char-rnn) |
| `checkpoints/` | saved weights |
| `results/` | logs and numbers used in the report |
| `tests/` | unit tests |
| `docs/` | report, slides, viva notes, figures |

The design follows the GPT papers listed in the report.
