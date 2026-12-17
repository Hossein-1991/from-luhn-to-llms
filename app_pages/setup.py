"""Setup and evaluation page: the 16 GB rule, reading limits, training settings, LLM prompts and metrics.

Everything this page shows is made in this file: the text about each metric (below) and the tables
(written directly in the page). It reads no data files.
"""
import pandas as pd
import streamlit as st

# What each metric measures (the same descriptions appear in the Leaderboard page's help)
METRICS = {
    "ROUGE-1": "Share of single words in common with the human summary (F1, with stemming). The standard metric.",
    "ROUGE-2": "Share of word pairs in common with the human summary.",
    "ROUGE-L": "Longest common word sequence with the human summary (ROUGE-Lsum, the usual variant for "
               "multi-sentence summaries).",
    "BERTScore": "Similarity of meaning to the human summary, using RoBERTa-large embeddings; rescaled so "
                 "that about 0 means unrelated text. Gives credit for paraphrases that ROUGE misses.",
    "NLI consistency": "A fact-checker model (bart-large-mnli) checks each summary sentence against the source; "
                       "0–100, higher means better supported. Shown only on the Faithfulness page: it needs "
                       "care and is unreliable on chats.",
    "novel bigrams %": "Share of the summary's word pairs that do not appear in the source: how much new "
                       "wording it uses.",
}

st.title("Setup and evaluation")

st.subheader("The rule: everything must fit a 16 GB T4")
st.markdown("""
The study was designed for the free tier of Google Colab, whose GPU is an NVIDIA T4 with 16 GB of memory and
no bf16 support. That rules out large models and full-precision 7B models, and shapes every choice below:

- **fp16** everywhere (T5-family models such as LongT5 and PEGASUS-X were left out, because they tend to break
  in fp16).
- **Qwen2.5-7B loaded in 4-bit** (NF4 quantization); Qwen2.5-3B in fp16.
- **LED trained in a memory-saving way:** it reads only 2 texts at a time (8 for short chats) but adjusts its
  weights only after 16 texts, like BART-base (gradient accumulation), and it recalculates some intermediate
  results instead of storing them (gradient checkpointing).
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
settings = pd.DataFrame([
    ("Test texts", "500 random texts per dataset (seed 42), identical for every method"),
    ("Sentences picked by copying methods (k)", "3 for news, 2 for chats, 4 for bills (median sentences in the training bill summaries)"),
    ("Which models are trained", "Only BART-base and LED-base, one copy per dataset; BART-large-CNN and Qwen: no training"),
    ("Fine-tuning data (BART-base and LED-base, same for both)", "News: 5,000 articles, 2 epochs · Chats: all 14,686, 3 epochs · Bills: 5,000, 2 epochs"),
    ("Fine-tuning settings (BART-base and LED-base)", "lr 5e-5, linear schedule, 5% warm-up, 16 texts per update, best epoch by validation loss"),
    ("Generation (BART, LED)", "beam search, 4 beams, no repeated 3-grams, length settings per dataset"),
    ("LLM prompts (Qwen)", "Instruction with a word limit: 60 words (news), 25 (chats), 170 (bills); greedy decoding"),
    ("Few-shot examples (Qwen 2-shot)", "Two solved chats from the SAMSum training set, shown in the prompt; SAMSum only"),
], columns=["Setting", "Value"])
# Every column is made as wide as its longest text (about 8 pixels per character), so nothing is cut off
widths = {col: 8 * max(len(col), int(settings[col].str.len().max())) + 24 for col in settings.columns}
st.dataframe(settings, hide_index=True,
             column_config={col: st.column_config.TextColumn(width=w) for col, w in widths.items()})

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
metrics_table = pd.DataFrame(list(METRICS.items()), columns=["Metric", "What it measures"])
# Every column is made as wide as its longest text (about 8 pixels per character), so nothing is cut off;
# when the table is wider than the page, it gets a horizontal scroll bar.
widths = {col: 8 * max([len(col)] + metrics_table[col].str.len().tolist()) + 24 for col in metrics_table.columns}
st.dataframe(metrics_table, hide_index=True,
             column_config={col: st.column_config.TextColumn(width=w) for col, w in widths.items()})
st.markdown("""
Two more checks:

- **An LLM as judge.** Qwen2.5-7B read the source text and a summary and gave the summary a mark from 1 to 5
  on four questions from the SummEval benchmark: is it well organized (coherence), is every fact supported by
  the text (consistency), is it grammatical (fluency), and does it keep the important points (relevance).
  To save time it rated only Lead-k, the Qwen summaries and the human summaries, 30 texts each per dataset.
  It gave almost every summary 4 or 5, so it could not tell the methods apart (see the *Faithfulness* page).
- **Is a difference real, or luck?** A method that beats another on our 500 test texts might just have been
  lucky with those particular texts. The paired bootstrap test checks this: it draws 500 texts at random from
  the 500 (some twice, some not at all), compares the two methods on that new set, and repeats this 10,000
  times. If the better method wins in at least 95% of the repeats (p < 0.05), the difference is called real.
  Try it on the *Compare two methods* page.
""")
