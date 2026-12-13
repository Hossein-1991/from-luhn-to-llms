import streamlit as st

import config
from lib import charts, data
from lib.content import DS_NAMES, SUBTITLE, TITLE

res = data.results()
mem = data.table("gpu_memory.csv")

st.title(TITLE)
st.markdown(f"#### {SUBTITLE}")
byline = " · ".join(x for x in [config.AUTHOR, ", ".join(x for x in [config.ROLE, config.AFFILIATION] if x),
                               config.PROJECT_CONTEXT, str(config.YEAR)] if x)
st.caption(byline)

n_systems = data.real_methods(res)["method"].nunique()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Systems compared", n_systems, help="Every method and model configuration, from 1958 to 2024")
c2.metric("Datasets", 3, help="News, chats and US bills")
c3.metric("Test texts", "1,500", help="500 random test texts per dataset, the same for every method")
c4.metric("Peak GPU memory", f"{mem['peak_gb'].max():.1f} GB", help="The largest step of the whole study; a T4 has 16 GB")

st.markdown("""
Automatic summarization has come a long way, from counting repeated words (Luhn, 1958) to large language
models. This project compares **20 systems from every era** on three very different kinds of text
(**news, chats and laws**) under one practical constraint: **everything must run on a single 16 GB T4 GPU**,
the free tier of Google Colab.

The systems fall into two families. **Extractive** methods copy the most important sentences from the
text. **Abstractive** models write a new summary in their own words. Every method reads every text in full,
except BART, which stops after 1,024 tokens and is kept to show what cutting costs.
""")

st.subheader("Research questions")
st.markdown("""
1. How far do classical copying methods get, and when do models that write their own sentences pay off?
2. Does reading the whole text matter for long documents?
3. Can a general-purpose LLM, with no training, compete with small models trained on the task?
""")

st.subheader("Key findings")
st.markdown("""
- **News rewards position.** Taking the first three sentences (Lead-3, 40.3 ROUGE-1) ties the best trained
  extractor and both of our fine-tuned transformers. Only Facebook's BART-large-CNN, trained on all 287,113
  articles, is clearly better (43.8).
- **Chats must be rewritten.** Our fine-tuned BART-base and LED-base reach about 50 ROUGE-1 on SAMSum, above
  even the best possible copied summary (oracle: 46.5). The best copying method reaches 34.4.
- **Reading the whole text matters for long documents.** On BillSum, LED (reads 16,384 tokens) beats the
  otherwise identical BART-base (reads 1,024) by 1.3 ROUGE-L (p = 0.002). On the longest quarter of bills,
  where BART sees only 38% of the text, the gap grows to 2.3 ROUGE-1. On news, reading the end of an article
  does not help.
- **Training on the task beats size.** On chats and bills, models of 140–160M parameters fine-tuned on
  5,000–15,000 examples beat both the 406M-parameter news model and a 7-billion-parameter LLM.
- **LLMs work out of the box but trail fine-tuned models.** Qwen2.5-7B with two examples beats every copying
  method on chats (43.8 vs 34.4 ROUGE-1), yet stays below the fine-tuned models, and on news it scores below
  Lead-3. A bigger model and in-context examples both help.
- **Writing costs faithfulness.** Rewritten summaries are less often supported by the source (NLI consistency
  44–54 for Qwen on bills, against 85–90 for copying methods), and automatic fact-checkers are themselves
  unreliable on chats.
""")

st.subheader("The best method of each group")
st.caption("ROUGE-1 on 500 test texts per dataset. The dashed line is the oracle: the best score any copying "
           "method could reach. Hover over a bar for details.")
best = data.best_per_group(res)
tabs = st.tabs(list(DS_NAMES.values()))
for tab, (ds, name) in zip(tabs, DS_NAMES.items()):
    with tab:
        d = best[best.dataset == ds]
        oracle = res[(res.dataset == ds) & (res.method == data.ORACLE)]["ROUGE-1"].iloc[0]
        charts.show(charts.method_bars(d, "ROUGE-1", "ROUGE-1", upper=oracle, sort_by="group",
                                       tooltip_cols=["ROUGE-2", "ROUGE-L", "BERTScore"]))

st.subheader("Explore")
c1, c2, c3 = st.columns(3)
with c1:
    st.page_link("app_pages/leaderboard.py", label="Full leaderboard", icon=":material/leaderboard:")
    st.page_link("app_pages/methods.py", label="How each method works", icon=":material/account_tree:")
with c2:
    st.page_link("app_pages/long_texts.py", label="Long texts: LED vs BART", icon=":material/article:")
    st.page_link("app_pages/faithfulness.py", label="Faithfulness", icon=":material/fact_check:")
with c3:
    st.page_link("app_pages/examples.py", label="Read the summaries yourself", icon=":material/menu_book:")
    st.page_link("app_pages/about.py", label="Reproduce the study", icon=":material/person:")
