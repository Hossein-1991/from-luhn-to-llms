"""Faithfulness page: do the summaries make things up? NLI fact-checker scores, two examples, and an LLM judge.

Everything this page shows is made in this file, in this order:
  1. Loading the data      data/results.csv, data/summaries.parquet, data/texts.parquet, data/llm_judge.csv
  2. Calculations          which rows compete, rank correlation
  3. Helpers               showing raw text safely
  4. Charts                the bar chart, the scatter plot and the look shared by all charts
  5. The page itself
Names and colours shared by all pages come from shared.py.
"""
import html
import os
import re

import altair as alt
import numpy as np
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
def load_results():
    """One row per dataset and method, with its average scores."""
    return add_names(pd.read_csv(os.path.join(DATA, "results.csv")))


@st.cache_data
def load_summaries():
    """Every summary of every method for the 1,500 test texts, with its per-text scores."""
    return pd.read_parquet(os.path.join(DATA, "summaries.parquet"))


@st.cache_data
def load_texts():
    """The 1,500 test texts (500 per dataset) with their human summaries and word counts."""
    return pd.read_parquet(os.path.join(DATA, "texts.parquet"))


@st.cache_data
def load_table(name):
    return pd.read_csv(os.path.join(DATA, name))


# ---------------------------------------------------------------------------------------------------------------
# 2. Calculations
# ---------------------------------------------------------------------------------------------------------------
def real_methods(df):
    """Rows of methods that compete (no oracle, no human reference)."""
    return df[~df["method"].isin([ORACLE, REFERENCE])]


def spearman(x, y):
    """Rank correlation: 1 means both rank the items in the same order."""
    x, y = pd.Series(x).rank(), pd.Series(y).rank()
    return float(np.corrcoef(x, y)[0, 1])


# ---------------------------------------------------------------------------------------------------------------
# 3. Helpers
# ---------------------------------------------------------------------------------------------------------------
def md(text):
    """Make raw text safe for st.markdown / st.info: no LaTeX from dollar signs, no stray formatting, keep line breaks."""
    text = re.sub(r"([\\`*_#\[\]<>|~$])", r"\\\1", str(text))
    return text.replace("\n", "  \n")


def show_plain(text, height=None):
    """Show a source text exactly as written (wrapped, no markdown)."""
    style = "white-space:pre-wrap;font-size:0.95rem;line-height:1.55;margin:0"
    st.html(f"<div style='{style}'>{html.escape(str(text))}</div>")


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
st.title("Faithfulness: do the summaries make things up?")
st.markdown("""
A copying method cannot invent a fact: every sentence comes from the source. A model that writes its own
sentences can. ROUGE and BERTScore cannot see this, so a **fact-checker model** is used: bart-large-mnli, a
*natural language inference* (NLI) model, which answers one question: *does this text support this sentence?*

**How the score works:** each sentence of the summary is checked against the source, a few sentences at a
time, and the part of the source that supports it best gives its score (the probability of "supported").
The **NLI consistency** score is the average over the summary's sentences: **100 means every sentence is
backed by the source**, a low score means the summary says things the source does not (SummaC-style).

**Read it with care,** which is why it appears only on this page:
- Copying methods score high almost by design, because they copy sentences.
- Even human summaries score only 61–81, because people combine and rephrase information.
- On **chats** the checker is unreliable: chat lines copied word for word get only 53–67 (see the example below).
""")

res = load_results()
ds = st.segmented_control("Dataset", list(DATASET_NAMES), format_func=DATASET_NAMES.get, default="billsum") or "billsum"
d = res[res.dataset == ds]
ref = d[d.method == REFERENCE]["NLI consistency"].iloc[0]
shown = real_methods(d)
show(method_bars(shown, "NLI consistency", "NLI consistency (0–100)",
                 rule=(ref, f"Human summaries: {ref:.1f}"),
                 tooltip_cols=["ROUGE-1", "novel bigrams %"]))
n_checked = 50 if ds == "billsum" else 100
st.caption(f"Measured on the first {n_checked} test texts of {DATASET_NAMES[ds]}.")

st.subheader("The trade-off: new wording versus faithfulness")
st.markdown("The more a method rewrites (more word pairs that are not in the source), the lower its consistency "
            "score tends to be. Human summaries rewrite a lot and score lower than copying methods too: the "
            "checker is strict with paraphrases and with information combined from several places.")
pts = d[d.method != ORACLE]
show(scatter(pts, "novel bigrams %", "NLI consistency", "new word pairs in summary (%)",
             "NLI consistency (0–100)",
             label_methods=[REFERENCE, "Lead-k", "LED-base, trained by us",
                            "BART-large-CNN, ready-made", "Qwen2.5-7B zero-shot", "Qwen2.5-3B zero-shot"]))

st.subheader("Two examples worth knowing")
s = load_summaries()
t = load_texts()
c1, c2 = st.columns(2)
with c1:
    st.markdown("**A real made-up fact** (CNN/DailyMail, text 0)")
    ex = s[(s.dataset == "cnn_dailymail") & (s.text_id == 0) & (s.method == "BART-large-CNN, ready-made")].iloc[0]
    st.markdown("Human summary:")
    st.info(md(t[(t.dataset == "cnn_dailymail") & (t.text_id == 0)]["ref"].iloc[0]))
    st.markdown(f"BART-large-CNN (NLI {ex.nli:.0f}):")
    st.warning(md(ex.summary))
    st.caption("The op-ed is by Dr. Sanjay Gupta, as the human summary says. The model credits it to "
               "\"John Sutter\", a name that appears nowhere in the article: it came from the model's training "
               "data. A copying method cannot make this kind of error.")
with c2:
    st.markdown("**The checker fails on chats** (SAMSum, text 55)")
    ex = s[(s.dataset == "samsum") & (s.text_id == 55) & (s.method == "BART-base, trained by us")].iloc[0]
    with st.container(border=True):
        show_plain(t[(t.dataset == "samsum") & (t.text_id == 55)]["doc"].iloc[0])
    st.markdown(f"BART-base summary, **word for word identical to the human summary** (NLI {ex.nli:.1f}):")
    st.success(md(ex.summary))
    st.caption("The checker was trained on ordinary sentences and cannot connect a chat line like "
               "\"It's here <file_photo>\" to the conclusion. On SAMSum, treat NLI scores with care.")

st.subheader("An LLM as judge")
judge = load_table("llm_judge.csv")
st.markdown("""
As a second opinion, **Qwen2.5-7B rated summaries** from 1 (worst) to 5 (best) on the four SummEval criteria:
coherence, consistency (is every fact supported?), fluency and relevance. It rated Lead-k, the Qwen summaries
and the human summaries, 30 texts each per dataset.
""")
means = judge.groupby(["dataset", "method"])[["coherence", "consistency", "fluency", "relevance"]].mean().reset_index()
means = means[means.dataset == ds].assign(Method=lambda x: x.method.map(label)).drop(columns=["dataset", "method"])
st.dataframe(means[["Method", "coherence", "consistency", "fluency", "relevance"]], hide_index=True,
             column_config={c: st.column_config.NumberColumn(format="%.2f")
                            for c in ["coherence", "consistency", "fluency", "relevance"]})
st.caption("The judge rated Lead-k, the Qwen summaries and the human references (30 texts each); average "
           "ratings from 1 to 5.")
merged = judge.merge(s[["dataset", "method", "text_id", "nli"]], left_on=["dataset", "method", "doc"],
                     right_on=["dataset", "method", "text_id"]).dropna(subset=["nli", "consistency"])
rho = spearman(merged["consistency"], merged["nli"])
st.markdown(f"""
The judge gives almost every summary 4 or 5, so it cannot tell the methods apart, and its consistency ratings
do not agree with the NLI checker at all (rank correlation **ρ = {rho:.2f}** over {len(merged)} rated summaries).
Both automatic fact-checks are imperfect; a small human evaluation would be the next step.
""")
