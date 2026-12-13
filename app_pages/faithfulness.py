import pandas as pd
import streamlit as st

from lib import charts, data
from lib.content import DS_NAMES

st.title("Faithfulness: do the summaries make things up?")
st.markdown("""
A copying method cannot invent a fact: every sentence comes from the source. A model that writes its own
sentences can. To measure this, a **fact-checker model** (bart-large-mnli, a natural-language-inference model)
reads the source and estimates, for each summary sentence, the probability that the source supports it.
The score is the average over the summary's sentences, from 0 to 100 (SummaC-style; the source is read in small
windows, so no part of it is skipped).
""")

res = data.results()
ds = st.segmented_control("Dataset", list(DS_NAMES), format_func=DS_NAMES.get, default="billsum") or "billsum"
d = res[res.dataset == ds]
ref = d[d.method == data.REFERENCE]["NLI consistency"].iloc[0]
shown = data.real_methods(d)
charts.show(charts.method_bars(shown, "NLI consistency", "NLI consistency (0–100)",
                               rule=(ref, f"Human summaries: {ref:.1f}"),
                               tooltip_cols=["ROUGE-1", "novel bigrams %"]))
n_checked = 50 if ds == "billsum" else 100
st.caption(f"Measured on the first {n_checked} test texts of {DS_NAMES[ds]}.")

st.subheader("The trade-off: new wording versus faithfulness")
st.markdown("The more a method rewrites (more word pairs that are not in the source), the lower its consistency "
            "score tends to be. Human summaries rewrite a lot and score lower than copying methods too: the "
            "checker is strict with paraphrases and with information combined from several places.")
pts = d[d.method != data.ORACLE]
charts.show(charts.scatter(pts, "novel bigrams %", "NLI consistency", "new word pairs in summary (%)",
                           "NLI consistency (0–100)",
                           label_methods=[data.REFERENCE, "Lead-k", "LED-base, trained by us",
                                          "BART-large-CNN, ready-made", "Qwen2.5-7B zero-shot", "Qwen2.5-3B zero-shot"]))

st.subheader("Two examples worth knowing")
s = data.summaries()
t = data.texts()
c1, c2 = st.columns(2)
with c1:
    st.markdown("**A real made-up fact** (CNN/DailyMail, text 0)")
    ex = s[(s.dataset == "cnn_dailymail") & (s.text_id == 0) & (s.method == "BART-large-CNN, ready-made")].iloc[0]
    st.markdown("Human summary:")
    st.info(data.md(t[(t.dataset == "cnn_dailymail") & (t.text_id == 0)]["ref"].iloc[0]))
    st.markdown(f"BART-large-CNN (NLI {ex.nli:.0f}):")
    st.warning(data.md(ex.summary))
    st.caption("The op-ed is by Dr. Sanjay Gupta, as the human summary says. The model credits it to "
               "\"John Sutter\", a name that appears nowhere in the article: it came from the model's training "
               "data. A copying method cannot make this kind of error.")
with c2:
    st.markdown("**The checker fails on chats** (SAMSum, text 55)")
    ex = s[(s.dataset == "samsum") & (s.text_id == 55) & (s.method == "BART-base, trained by us")].iloc[0]
    with st.container(border=True):
        data.show_plain(t[(t.dataset == "samsum") & (t.text_id == 55)]["doc"].iloc[0])
    st.markdown(f"BART-base summary, **word for word identical to the human summary** (NLI {ex.nli:.1f}):")
    st.success(data.md(ex.summary))
    st.caption("The checker was trained on ordinary sentences and cannot connect a chat line like "
               "\"It's here <file_photo>\" to the conclusion. On SAMSum, treat NLI scores with care.")

st.subheader("An LLM as judge")
judge = data.table("llm_judge.csv")
st.markdown("""
As a second opinion, **Qwen2.5-7B rated 30 summaries per system and dataset** from 1 (worst) to 5 (best) on the
four SummEval criteria: coherence, consistency (is every fact supported?), fluency and relevance.
""")
means = judge.groupby(["dataset", "method"])[["coherence", "consistency", "fluency", "relevance"]].mean().reset_index()
means = means[means.dataset == ds].assign(Method=lambda x: x.method.map(data.label)).drop(columns=["dataset", "method"])
st.dataframe(means[["Method", "coherence", "consistency", "fluency", "relevance"]], hide_index=True,
             column_config={c: st.column_config.NumberColumn(format="%.2f")
                            for c in ["coherence", "consistency", "fluency", "relevance"]})
st.caption("The judge rated Lead-k, the Qwen summaries and the human references (30 texts each); average "
           "ratings from 1 to 5.")
merged = judge.merge(s[["dataset", "method", "text_id", "nli"]], left_on=["dataset", "method", "doc"],
                     right_on=["dataset", "method", "text_id"]).dropna(subset=["nli", "consistency"])
rho = data.spearman(merged["consistency"], merged["nli"])
st.markdown(f"""
The judge gives almost every summary 4 or 5, so it cannot tell the methods apart, and its consistency ratings
do not agree with the NLI checker at all (rank correlation **ρ = {rho:.2f}** over {len(merged)} rated summaries).
Both automatic fact-checks are imperfect; a small human evaluation would be the next step.
""")
