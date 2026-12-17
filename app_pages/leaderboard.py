"""Leaderboard page: every method on every dataset, a full score table, and ROUGE versus BERTScore.

Everything this page shows is made in this file, in this order:
  1. Text about each metric
  2. Loading the data      data/results.csv
  3. Calculations          which rows compete, rank correlation
  4. Charts                the bar chart, the scatter plot and the look shared by all charts
  5. The page itself
Names and colours shared by all pages come from shared.py.
"""
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from shared import DATASET_NAMES, ERA_TO_GROUP, GROUPS, METHOD_LABELS

# ---------------------------------------------------------------------------------------------------------------
# 1. Text about each metric
# ---------------------------------------------------------------------------------------------------------------
# What each metric measures, shown in the Metric menu's help (the same text as on the Setup page)
METRICS = {
    "ROUGE-1": "Share of single words in common with the human summary (F1, with stemming). The standard metric.",
    "ROUGE-2": "Share of word pairs in common with the human summary.",
    "ROUGE-L": "Longest common word sequence with the human summary (ROUGE-Lsum, the usual variant for "
               "multi-sentence summaries).",
    "BERTScore": "Similarity of meaning to the human summary, using RoBERTa-large embeddings; rescaled so "
                 "that about 0 means unrelated text. Gives credit for paraphrases that ROUGE misses.",
    "NLI consistency": "A fact-checker model (bart-large-mnli) estimates, for each summary sentence, the "
                       "probability that the source supports it (0–100). Measured on the first 100 texts "
                       "(50 for bills).",
}


# ---------------------------------------------------------------------------------------------------------------
# 2. Loading the data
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
def load_results():
    """One row per dataset and method, with its average scores."""
    return add_names(pd.read_csv(os.path.join(DATA, "results.csv")))


# ---------------------------------------------------------------------------------------------------------------
# 3. Calculations
# ---------------------------------------------------------------------------------------------------------------
def real_methods(df):
    """Rows of methods that compete (no oracle, no human reference)."""
    return df[~df["method"].isin([ORACLE, REFERENCE])]


def spearman(x, y):
    """Rank correlation: 1 means both rank the items in the same order."""
    x, y = pd.Series(x).rank(), pd.Series(y).rank()
    return float(np.corrcoef(x, y)[0, 1])


# ---------------------------------------------------------------------------------------------------------------
# 4. Charts
# ---------------------------------------------------------------------------------------------------------------
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def finish(chart, height=None):
    """The look shared by every chart on the site: fonts, grey axes and grid, legend at the bottom."""
    if height:
        chart = chart.properties(height=height)
    return (chart.properties(background="#ffffff")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK_2, titleColor=INK_2, gridColor=GRID, domainColor=AXIS,
                            tickColor=AXIS, labelFont=FONT, titleFont=FONT, labelFontSize=12, titleFontSize=12,
                            titleFontWeight="normal")
            .configure_legend(labelColor=INK_2, titleColor=INK_2, labelFont=FONT, titleFont=FONT,
                              labelFontSize=12, titleFontSize=12, titleFontWeight="normal", orient="bottom",
                              direction="horizontal", columns=4, symbolSize=120, labelLimit=260)
            .configure_title(font=FONT, color=INK, fontSize=14, fontWeight="normal", anchor="start"))


def show(chart, extra=90):
    """Show a chart at full width. Its height is passed explicitly (otherwise Streamlit may shrink it);
    `extra` leaves room below the plot for the axis and the legend."""
    h = chart.to_dict().get("height") if hasattr(chart, "to_dict") else None
    if isinstance(h, (int, float)):
        st.altair_chart(chart, width="stretch", height=int(h) + extra, theme=None)
    else:
        st.altair_chart(chart, width="stretch", theme=None)


def group_colors(groups):
    """Colour scale: each method group gets its colour from shared.py."""
    present = [g for g in GROUPS if g in set(groups)]
    return alt.Scale(domain=present, range=[GROUPS[g]["color"] for g in present])


def group_shapes(groups):
    """Marker shapes: each method group gets its shape from shared.py."""
    present = [g for g in GROUPS if g in set(groups)]
    return alt.Scale(domain=present, range=[GROUPS[g]["shape"] for g in present])


def method_bars(df, value_col, value_title, upper=None, label_col="label", fmt=".1f", tooltip_cols=(), rule=None,
                sort_by="value"):
    """Horizontal bars, one per method, sorted by value, colored by group; optional dashed reference rule:
    `upper` labels it as the oracle, `rule=(value, text)` labels it freely."""
    if upper is not None and rule is None:
        rule = (upper, f"Oracle (upper bound for copying): {upper:.1f}")
    d = df.rename(columns={value_col: "value"}).copy()
    if sort_by == "group" and "group_rank" in d:
        sort = d.sort_values(["group_rank", "value"], ascending=[True, False])[label_col].tolist()
    else:
        sort = d.sort_values("value", ascending=False)[label_col].tolist()
    y = alt.Y(f"{label_col}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False))
    tips = [alt.Tooltip(f"{label_col}:N", title="Method"), alt.Tooltip("group:N", title="Group"),
            alt.Tooltip("value:Q", title=value_title, format=fmt)] + [alt.Tooltip(c, format=".1f") for c in tooltip_cols]
    vmax = max(d["value"].max(), rule[0] if rule else 0)
    x = alt.X("value:Q", title=value_title, scale=alt.Scale(domain=[min(0, d["value"].min()), vmax * 1.12]),
              axis=alt.Axis(grid=True, tickCount=6))
    bars = alt.Chart(d).mark_bar(size=16, cornerRadiusEnd=4).encode(
        y=y, x=x, color=alt.Color("group:N", scale=group_colors(d["group"]), title="Group"), tooltip=tips)
    text = alt.Chart(d).mark_text(align="left", dx=4, color=INK, font=FONT, fontSize=12).encode(
        y=y, x="value:Q", text=alt.Text("value:Q", format=fmt))
    layers = [bars, text]
    if rule is not None:
        rule_df = pd.DataFrame({"value": [rule[0]], "text": [rule[1]]})
        layers.append(alt.Chart(rule_df).mark_rule(color=INK_2, strokeDash=[4, 4], strokeWidth=1.5).encode(x="value:Q"))
        layers.append(alt.Chart(rule_df).mark_text(align="right", baseline="bottom", dx=-4, dy=-4, color=INK_2,
                                                   font=FONT, fontSize=11).encode(x="value:Q", y=alt.value(0), text="text:N"))
    return finish(alt.layer(*layers), height=26 * len(d) + 30)


def scatter(df, x_col, y_col, x_title, y_title, label_methods=()):
    """One point per method, colored and shaped by group; `label_methods` get their name written next to them."""
    d = df.rename(columns={x_col: "x", y_col: "y"}).copy()
    base = alt.Chart(d)
    pts = base.mark_point(filled=True, size=110, opacity=1, stroke="#ffffff", strokeWidth=1.5).encode(
        x=alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
        y=alt.Y("y:Q", title=y_title, scale=alt.Scale(zero=False)),
        color=alt.Color("group:N", scale=group_colors(d["group"]), title="Group"),
        shape=alt.Shape("group:N", scale=group_shapes(d["group"]), title="Group"),
        tooltip=[alt.Tooltip("label:N", title="Method"), alt.Tooltip("group:N", title="Group"),
                 alt.Tooltip("x:Q", title=x_title, format=".1f"), alt.Tooltip("y:Q", title=y_title, format=".1f")])
    layers = [pts]
    if label_methods:
        lab = d[d["method"].isin(label_methods)]
        layers.append(alt.Chart(lab).mark_text(align="left", dx=8, dy=-6, color=INK_2, font=FONT, fontSize=11)
                      .encode(x="x:Q", y="y:Q", text="label:N"))
    return finish(alt.layer(*layers), height=380)


# ---------------------------------------------------------------------------------------------------------------
# 5. The page
# ---------------------------------------------------------------------------------------------------------------
st.title("Leaderboard")
st.markdown("All 18 systems on all three datasets. Choose a dataset and a metric; hover over a bar for the "
            "other scores.")

res = load_results()
c1, c2, c3 = st.columns([2, 2, 3])
ds = c1.segmented_control("Dataset", list(DATASET_NAMES), format_func=DATASET_NAMES.get, default="cnn_dailymail")
ds = ds or "cnn_dailymail"
metric = c2.selectbox("Metric", ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore", "NLI consistency"],
                      help="\n\n".join(f"**{k}:** {v}" for k, v in METRICS.items()))
groups = c3.multiselect("Groups", [g for g in GROUPS if g not in ("Human reference", "Upper bound")],
                        default=[g for g in GROUPS if g not in ("Human reference", "Upper bound")])

d = res[(res.dataset == ds)]
oracle = d[d.method == ORACLE][metric].iloc[0]
shown = real_methods(d)
shown = shown[shown.group.isin(groups)]
if metric == "NLI consistency":
    ref = d[d.method == REFERENCE][metric].iloc[0]
    st.caption(f"NLI consistency of the human summaries themselves: {ref:.1f}. Copying methods score high "
               "because they copy; see the Faithfulness page for why this metric needs care.")
    upper = None
else:
    upper = oracle if metric in ("ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore") else None
if len(shown):
    show(method_bars(shown, metric, metric, upper=upper,
                     tooltip_cols=[m for m in ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore"] if m != metric]))

st.subheader(f"All scores on {DATASET_NAMES[ds]}")
cols = ["label", "group", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore", "NLI consistency", "novel bigrams %",
        "words", "sec/text"]
table = d.sort_values(["group_rank", "ROUGE-1"], ascending=[True, False])[cols].rename(
    columns={"label": "Method", "group": "Group", "novel bigrams %": "New word pairs (%)",
             "words": "Summary length (words)", "sec/text": "Seconds per text"})
st.dataframe(table, hide_index=True, column_config={
    # Method and Group are made as wide as their longest name (about 8 pixels per character), so no name is cut off
    **{c: st.column_config.TextColumn(width=8 * max([len(c)] + table[c].str.len().tolist()) + 24)
       for c in ["Method", "Group"]},
    **{c: st.column_config.NumberColumn(format="%.1f") for c in table.columns[2:-1]},
    "Seconds per text": st.column_config.NumberColumn(format="%.2f",
                                                      help="Measured on an NVIDIA L4; a T4 is slower")})
st.caption("NLI consistency is measured on the first 100 texts (50 for bills); the other scores on all 500. "
           "The human reference has no ROUGE or BERTScore, because those compare a summary with it.")
st.download_button("Download all results (CSV)", res.drop(columns=["group_rank"]).to_csv(index=False),
                   file_name="summarization_results.csv", mime="text/csv")

st.subheader("Do ROUGE and BERTScore agree?")
pts = real_methods(d)
rho = spearman(pts["ROUGE-1"], pts["BERTScore"])
st.markdown(f"""
ROUGE counts shared words; BERTScore compares meaning. On {DATASET_NAMES[ds]} the two rank the {len(pts)} systems
very similarly (rank correlation **ρ = {rho:.2f}**, where 1 means identical rankings). The exception is
**copying versus writing**: at the same ROUGE, methods that write their own sentences (LED, BART, Qwen) get a
clearly higher BERTScore, because their summaries read like summaries.
""")
show(scatter(pts, "ROUGE-1", "BERTScore", "ROUGE-1", "BERTScore (rescaled)",
             label_methods=["Lead-k", "LED-base, trained by us", "BART-large-CNN, ready-made",
                            "Qwen2.5-7B zero-shot", "Qwen2.5-7B 2-shot"]))
