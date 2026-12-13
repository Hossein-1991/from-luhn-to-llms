import random

import streamlit as st

from lib import data
from lib.content import DS_NAMES

st.title("Example browser")
st.markdown("Read any of the 1,500 test texts with its human summary and the summaries of every method, "
            "side by side, with their scores.")

s, t = data.summaries(), data.texts()
DEFAULT = ["Lead-k", "Supervised extractive (BERTSum-style)", "BART-large-CNN, ready-made",
           "LED-base, trained by us", "Qwen2.5-7B zero-shot", "Qwen2.5-7B 2-shot"]

if "text_id" not in st.session_state:
    st.session_state.text_id = 0


def pick_random():
    st.session_state.text_id = random.randrange(500)


c1, c2, c3 = st.columns([2, 1, 1])
ds = c1.segmented_control("Dataset", list(DS_NAMES), format_func=DS_NAMES.get, default="samsum") or "samsum"
c2.number_input("Text number (0–499)", min_value=0, max_value=499, step=1, key="text_id")
c3.write("")
c3.button("Random text", icon=":material/shuffle:", on_click=pick_random, width="stretch")

options = (data.real_methods(s[s.dataset == ds]).drop_duplicates("method").sort_values("group_rank")["method"].tolist()
           + [data.ORACLE])
chosen = st.multiselect("Methods", options, default=[m for m in DEFAULT if m in options], format_func=data.label)

tid = int(st.session_state.text_id)
text = t[(t.dataset == ds) & (t.text_id == tid)].iloc[0]
rows = s[(s.dataset == ds) & (s.text_id == tid)].set_index("method")

left, right = st.columns([1, 1])
with left:
    st.markdown(f"**Source text** · {text.doc_words:,} words")
    with st.container(height=560):
        data.show_plain(text.doc)
with right:
    st.markdown(f"**Human summary** · {text.ref_words} words")
    st.info(data.md(text.ref))
    for m in chosen:
        if m not in rows.index:
            continue
        r = rows.loc[m]
        nli = "" if r.isna()["nli"] else f" · NLI {r.nli:.0f}"
        with st.container(border=True):
            st.markdown(f"**{data.label(m)}** · {r.group}")
            st.caption(f"ROUGE-1 {r.rouge1:.1f} · ROUGE-L {r.rougeLsum:.1f} · BERTScore {r.bertscore:.1f}{nli} · "
                       f"{int(r.words)} words")
            st.markdown(data.md(r.summary))
st.caption("Scores compare each summary with the human one (ROUGE, BERTScore) or with the source (NLI, on the "
           "first 100 texts; 50 for bills). Texts come from the datasets' test sets and keep their original "
           "licenses; see the Datasets page.")
