import streamlit as st

from lib import charts, data
from lib.content import DS_NAMES, GROUPS, METRICS

st.title("Leaderboard")
st.markdown("All 20 systems on all three datasets. Choose a dataset and a metric; hover over a bar for the "
            "other scores.")

res = data.results()
c1, c2, c3 = st.columns([2, 2, 3])
ds = c1.segmented_control("Dataset", list(DS_NAMES), format_func=DS_NAMES.get, default="cnn_dailymail")
ds = ds or "cnn_dailymail"
metric = c2.selectbox("Metric", ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore", "NLI consistency"],
                      help="\n\n".join(f"**{k}:** {v}" for k, v in METRICS.items() if k != "novel bigrams %"))
groups = c3.multiselect("Groups", [g for g in GROUPS if g not in ("Human reference", "Upper bound")],
                        default=[g for g in GROUPS if g not in ("Human reference", "Upper bound")])

d = res[(res.dataset == ds)]
oracle = d[d.method == data.ORACLE][metric].iloc[0]
shown = data.real_methods(d)
shown = shown[shown.group.isin(groups)]
if metric == "NLI consistency":
    ref = d[d.method == data.REFERENCE][metric].iloc[0]
    st.caption(f"NLI consistency of the human summaries themselves: {ref:.1f}. Copying methods score high "
               "because they copy; see the Faithfulness page for why this metric needs care.")
    upper = None
else:
    upper = oracle if metric in ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore") else None
if len(shown):
    charts.show(charts.method_bars(shown, metric, metric, upper=upper,
                                   tooltip_cols=[m for m in ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore"] if m != metric]))

st.subheader(f"All scores on {DS_NAMES[ds]}")
cols = ["label", "group", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore", "NLI consistency", "novel bigrams %",
        "words", "sec/text"]
table = d.sort_values(["group_rank", "ROUGE-1"], ascending=[True, False])[cols].rename(
    columns={"label": "Method", "group": "Group", "novel bigrams %": "New word pairs (%)",
             "words": "Summary length (words)", "sec/text": "Seconds per text"})
st.dataframe(table, hide_index=True, column_config={
    **{c: st.column_config.NumberColumn(format="%.1f") for c in table.columns[2:-1]},
    "Seconds per text": st.column_config.NumberColumn(format="%.2f",
                                                      help="Measured on an NVIDIA L4; a T4 is slower")})
st.caption("NLI consistency is measured on the first 100 texts (50 for bills); the other scores on all 500. "
           "The human reference has no ROUGE or BERTScore, because those compare a summary with it.")
st.download_button("Download all results (CSV)", res.drop(columns=["group_rank"]).to_csv(index=False),
                   file_name="summarization_results.csv", mime="text/csv")

st.subheader("Do ROUGE and BERTScore agree?")
pts = data.real_methods(d)
rho = data.spearman(pts["ROUGE-1"], pts["BERTScore"])
st.markdown(f"""
ROUGE counts shared words; BERTScore compares meaning. On {DS_NAMES[ds]} the two rank the {len(pts)} systems
very similarly (rank correlation **ρ = {rho:.2f}**, where 1 means identical rankings). The exception is
**copying versus writing**: at the same ROUGE, methods that write their own sentences (LED, BART, Qwen) get a
clearly higher BERTScore, because their summaries read like summaries.
""")
charts.show(charts.scatter(pts, "ROUGE-1", "BERTScore", "ROUGE-1", "BERTScore (rescaled)",
                           label_methods=["Lead-k", "LED-base, trained by us", "BART-large-CNN, ready-made",
                                          "Qwen2.5-7B zero-shot", "Qwen2.5-7B 2-shot"]))
