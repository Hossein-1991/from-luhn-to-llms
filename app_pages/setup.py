import pandas as pd
import streamlit as st

from lib.content import METRICS

st.title("Setup and evaluation")

st.subheader("The rule: everything must fit a 16 GB T4")
st.markdown("""
The study was designed for the free tier of Google Colab, whose GPU is an NVIDIA T4 with 16 GB of memory and
no bf16 support. That rules out large models and full-precision 7B models, and shapes every choice below:

- **fp16** everywhere (T5-family models such as LongT5 and PEGASUS-X were left out, because they tend to break
  in fp16).
- **Qwen2.5-7B loaded in 4-bit** (NF4 quantization); Qwen2.5-3B in fp16.
- **LED trained with gradient checkpointing** and small batches with gradient accumulation (16 texts per update).
- The runs themselves used an NVIDIA L4, but every step's peak GPU memory was recorded: the largest needed
  **8.4 GB**, so the whole study fits a T4 (see *Long texts* for the per-step table).
""")

st.subheader("Every method reads every text in full")
st.markdown("""
Long texts were never cut, so the comparison is fair. The table shows each method's reading limit. BART is
the only exception and is kept on purpose, to measure what cutting costs.
""")
limits = pd.DataFrame([
    ("Copying methods (statistical, graph-based)", "no limit", "Work on the list of all sentences"),
    ("Sentence-BERT methods", "256 tokens per sentence", "Longer sentences are embedded in pieces and averaged"),
    ("LED-base", "16,384 tokens", "Longest test text: 4,267 tokens"),
    ("Qwen2.5 3B / 7B", "32,768 tokens", "Longest prompt plus answer: 5,285 tokens"),
    ("BART-base, BART-large-CNN", "1,024 tokens", "Cuts 31% of news articles and 87% of bills"),
], columns=["Methods", "Reading limit", "Note"])
st.dataframe(limits, hide_index=True)

st.subheader("Training and generation settings")
st.dataframe(pd.DataFrame([
    ("Test texts", "500 random texts per dataset (seed 42), identical for every method"),
    ("Sentences picked by copying methods (k)", "3 for news, 2 for chats, 4 for bills (median sentences in the training bill summaries)"),
    ("Fine-tuning data (BART-base and LED-base, identical)", "News: 5,000 articles, 2 epochs · Chats: all 14,686, 3 epochs · Bills: 5,000, 2 epochs"),
    ("Fine-tuning settings", "lr 5e-5, linear schedule, 5% warm-up, 16 texts per update, best epoch by validation loss"),
    ("Generation (BART, LED)", "beam search, 4 beams, no repeated 3-grams, length settings per dataset"),
    ("LLM prompts", "Instruction with a word limit: 60 words (news), 25 (chats), 170 (bills); greedy decoding"),
    ("Few-shot examples", "Two solved training chats, SAMSum only (news and bills are too long)"),
], columns=["Setting", "Value"]), hide_index=True, column_config={"Value": st.column_config.TextColumn(width="large")})

with st.expander("The exact LLM prompts"):
    st.markdown("**System message:** You are an expert at writing concise, faithful summaries.")
    st.markdown("""
| Dataset | Instruction |
|---|---|
| CNN/DailyMail | Summarize the news article below as 3 or 4 short highlight sentences, at most 60 words in total. Put each highlight on its own line. Write only the highlights. |
| SAMSum | Summarize the conversation below in one or two sentences, at most 25 words in total, written in the third person. Write only the summary. |
| BillSum | Summarize the bill below in at most 170 words, describing what the bill does. Write only the summary. |
""")

st.subheader("How summaries are scored")
st.dataframe(pd.DataFrame(list(METRICS.items()), columns=["Metric", "What it measures"]), hide_index=True,
             column_config={"What it measures": st.column_config.TextColumn(width="large")})
st.markdown("""
In addition, **Qwen2.5-7B acted as a judge** and rated 30 summaries per system and dataset from 1 to 5 on the
four SummEval criteria (coherence, consistency, fluency, relevance). **Paired bootstrap tests** (10,000
resamples of the test texts) decide whether a difference between two methods is real or could be luck; try
them on the *Compare two methods* page.
""")
