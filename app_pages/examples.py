"""Example browser page: any test text, its human summary and the summaries of the chosen methods.

Everything this page shows is made in this file, in this order:
  1. Loading the data      data/summaries.parquet, data/texts.parquet
  2. Helpers               which rows compete, showing raw text safely
  3. The page itself
Names shared by all pages come from shared.py.
"""
import html
import os
import random
import re

import pandas as pd
import streamlit as st

from shared import DATASET_NAMES, ERA_TO_GROUP, GROUPS, METHOD_LABELS

# ---------------------------------------------------------------------------------------------------------------
# 1. Loading the data
# ---------------------------------------------------------------------------------------------------------------
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ORACLE, REFERENCE = "Oracle (extractive)", "Reference (human)"


def label(method):
    """The name shown on the site for a method."""
    return METHOD_LABELS.get(method, method)


def add_names(df):
    """Add the method group, the shown name, the dataset name and the group order to a table of results."""
    df = df.copy()
    df["group"] = ["Upper bound" if m == ORACLE else ERA_TO_GROUP.get(e, e) for m, e in zip(df["method"], df["era"])]
    df["label"] = df["method"].map(label)
    df["dataset_name"] = df["dataset"].map(DATASET_NAMES)
    df["group_rank"] = df["group"].map(list(GROUPS).index)
    return df


@st.cache_data
def load_summaries():
    """Every summary of every method for the 1,500 test texts, with its per-text scores."""
    return add_names(pd.read_parquet(os.path.join(DATA, "summaries.parquet")))


@st.cache_data
def load_texts():
    """The 1,500 test texts (500 per dataset) with their human summaries and word counts."""
    return pd.read_parquet(os.path.join(DATA, "texts.parquet"))


# ---------------------------------------------------------------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------------------------------------------------------------
def real_methods(df):
    """Rows of methods that compete (no oracle, no human reference)."""
    return df[~df["method"].isin([ORACLE, REFERENCE])]


def md(text):
    """Make raw text safe for st.markdown / st.info: no LaTeX from dollar signs, no stray formatting, keep line breaks."""
    text = re.sub(r"([\\`*_#\[\]<>|~$])", r"\\\1", str(text))
    return text.replace("\n", "  \n")


def show_plain(text, height=None):
    """Show a source text exactly as written (wrapped, no markdown)."""
    style = "white-space:pre-wrap;font-size:0.95rem;line-height:1.55;margin:0"
    st.html(f"<div style='{style}'>{html.escape(str(text))}</div>")


# ---------------------------------------------------------------------------------------------------------------
# 3. The page
# ---------------------------------------------------------------------------------------------------------------
st.title("Example browser")
st.markdown("Read any of the 1,500 test texts with its human summary and the summaries of every method, "
            "side by side, with their scores.")

s, t = load_summaries(), load_texts()
DEFAULT = ["Lead-k", "Supervised extractive (BERTSum-style)", "BART-large-CNN, ready-made",
           "LED-base, trained by us", "Qwen2.5-7B zero-shot", "Qwen2.5-7B 2-shot"]

if "text_id" not in st.session_state:
    st.session_state.text_id = 0


def pick_random():
    st.session_state.text_id = random.randrange(500)


c1, c2, c3 = st.columns([2, 1, 1])
ds = c1.segmented_control("Dataset", list(DATASET_NAMES), format_func=DATASET_NAMES.get, default="samsum") or "samsum"
c2.number_input("Text number (0–499)", min_value=0, max_value=499, step=1, key="text_id")
c3.write("")
c3.button("Random text", icon=":material/shuffle:", on_click=pick_random, width="stretch")

options = (real_methods(s[s.dataset == ds]).drop_duplicates("method").sort_values("group_rank")["method"].tolist()
           + [ORACLE])
chosen = st.multiselect("Methods", options, default=[m for m in DEFAULT if m in options], format_func=label)

tid = int(st.session_state.text_id)
text = t[(t.dataset == ds) & (t.text_id == tid)].iloc[0]
rows = s[(s.dataset == ds) & (s.text_id == tid)].set_index("method")

left, right = st.columns([1, 1])
with left:
    st.markdown(f"**Source text** · {text.doc_words:,} words")
    with st.container(height=560):
        show_plain(text.doc)
with right:
    st.markdown(f"**Human summary** · {text.ref_words} words")
    st.info(md(text.ref))
    for m in chosen:
        if m not in rows.index:
            continue
        r = rows.loc[m]
        nli = "" if r.isna()["nli"] else f" · NLI {r.nli:.0f}"
        with st.container(border=True):
            st.markdown(f"**{label(m)}** · {r.group}")
            st.caption(f"ROUGE-1 {r.rouge1:.1f} · ROUGE-L {r.rougeLsum:.1f} · BERTScore {r.bertscore:.1f}{nli} · "
                       f"{int(r.words)} words")
            st.markdown(md(r.summary))
st.caption("Scores compare each summary with the human one (ROUGE, BERTScore) or with the source (NLI, on the "
           "first 100 texts; 50 for bills). Texts come from the datasets' test sets and keep their original "
           "licenses; see the About page.")
