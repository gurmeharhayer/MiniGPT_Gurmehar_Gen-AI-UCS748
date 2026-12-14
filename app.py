"""Web demo.  Run with:  streamlit run app.py"""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
from src import data
from src.model import load
from src.sampling import generate, next_probs

# The three saved models, so they can be compared side by side in the app.
MODELS = {
    "Pre-trained on prose, then fine-tuned on Shakespeare": "checkpoints/finetuned.pt",
    "Pre-trained on prose only": "checkpoints/pretrained.pt",
    "Trained from scratch on Shakespeare": "checkpoints/scratch.pt",
}
ROOT = Path(__file__).parent


# Streamlit reruns this script on every click, so load each model only once.
@st.cache_resource
def get_model(path):
    return load(ROOT / path)


# A space or a newline is invisible on a chart axis, so spell them out.
def show(c):
    return {"\n": "new line", " ": "space"}.get(c, c)


st.set_page_config(page_title="Mini GPT", layout="centered")
st.title("Mini GPT")
st.caption("A small language model built and trained from scratch")
choice = st.sidebar.selectbox("Model", list(MODELS))
model = get_model(MODELS[choice])
prompt = st.text_area("Start of the text", "ROMEO:\n")
# Silently drop anything the model has never seen (emoji, accents and so on).
prompt = "".join(c for c in prompt if c in data.STOI)

# Friendly names on screen, short names inside the code.
method_names = {"Greedy": "greedy", "Temperature": "temperature", "Top-k": "top_k", "Top-p": "top_p"}
method = method_names[st.sidebar.radio("Sampling method", list(method_names), index=3)]
temperature = st.sidebar.slider("Temperature", 0.1, 2.0, 0.8, 0.1)
top_k = st.sidebar.slider("k (used by Top-k)", 1, 50, 10)
top_p = st.sidebar.slider("p (used by Top-p)", 0.1, 1.0, 0.9, 0.05)
length = st.sidebar.slider("Characters to generate", 50, 800, 300, 50)
settings = dict(method=method, temperature=temperature, top_k=top_k, top_p=top_p)

if not prompt:
    st.info("Type at least one English letter to begin.")
    st.stop()

# Three views: the written text, the next-character odds, and the attention map.
tab1, tab2, tab3 = st.tabs(["Generate", "Next character", "Attention"])
with tab1:
    if st.button("Generate"):
        with st.spinner("Writing"):
            st.text(generate(model, prompt, length=length, **settings))
with tab2:
    st.write("Chance of each character coming next, after your settings are applied.")
    # Only the last block_size characters fit in the model's memory.
    with torch.no_grad():
        logits, _ = model(data.encode(prompt)[None, -model.cfg.block_size:])
    probs = next_probs(logits[:, -1, :], **settings)[0]
    top = probs.topk(10)
    st.bar_chart(pd.DataFrame({"probability": top.values.tolist()},
                              index=[show(data.CHARS[i]) for i in top.indices.tolist()]), color="#b02a2f")
with tab3:
    st.write("Each row shows where the model looks while reading that character. "
             "The upper half is empty because the model cannot see the future.")
    left, right = st.columns(2)
    layer = left.number_input("Layer", 1, model.cfg.n_layer, 1)
    head = right.number_input("Head", 1, model.cfg.n_head, 1)
    # Keep the heatmap readable by showing just the last 30 characters.
    text = prompt[-30:]
    attn = model.blocks[int(layer) - 1].attn
    # Ask this layer to remember its attention weights for one pass.
    attn.keep_weights = True
    with torch.no_grad():
        model(data.encode(text)[None])
    attn.keep_weights = False
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.imshow(attn.last_weights[0, head - 1].numpy(), cmap="Reds")
    labels = [{"\n": "\\n", " ": "_"}.get(c, c) for c in text]
    ax.set_xticks(range(len(text)), labels)
    ax.set_yticks(range(len(text)), labels)
    ax.set_xlabel("looks at")
    ax.set_ylabel("while reading")
    st.pyplot(fig)
    plt.close(fig)
