"""Home page: what the project is, the research questions, the key findings and the best method of each group.

Everything this page shows is made in this file, in this order:
  1. Loading the data      data/results.csv, data/gpu_memory.csv
  2. Calculations          which method is best in each group
  3. Charts                the bar chart and the look shared by all charts
  4. The page itself
Your name and details come from config.py; names and colours shared by all pages come from shared.py.
"""
import os

import altair as alt
import pandas as pd
import streamlit as st

import config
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
def load_table(name):
    return pd.read_csv(os.path.join(DATA, name))


# ---------------------------------------------------------------------------------------------------------------
# 2. Calculations
# ---------------------------------------------------------------------------------------------------------------
def real_methods(df):
    """Rows of methods that compete (no oracle, no human reference)."""
    return df[~df["method"].isin([ORACLE, REFERENCE])]


def best_per_group(df, metric="ROUGE-1"):
    """The best method of each group on each dataset (Random-k is left out)."""
    d = real_methods(df)
    d = d[d["method"] != "Random-k"]
    idx = d.groupby(["dataset", "group"])[metric].idxmax()
    return d.loc[idx].sort_values(["dataset", "group_rank"])


# ---------------------------------------------------------------------------------------------------------------
# 3. Charts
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


# ---------------------------------------------------------------------------------------------------------------
# 4. The page
# ---------------------------------------------------------------------------------------------------------------
res = load_results()
mem = load_table("gpu_memory.csv")

st.title("From Luhn to LLMs")
st.markdown("#### Text summarization from 1958 to today, compared on three datasets on a single 16 GB GPU")
byline = " · ".join(x for x in [config.AUTHOR, ", ".join(x for x in [config.ROLE, config.AFFILIATION] if x),
                               config.PROJECT_CONTEXT, str(config.YEAR)] if x)
st.caption(byline)

n_systems = real_methods(res)["method"].nunique()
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
best = best_per_group(res)
tabs = st.tabs(list(DATASET_NAMES.values()))
for tab, (ds, name) in zip(tabs, DATASET_NAMES.items()):
    with tab:
        d = best[best.dataset == ds]
        oracle = res[(res.dataset == ds) & (res.method == ORACLE)]["ROUGE-1"].iloc[0]
        show(method_bars(d, "ROUGE-1", "ROUGE-1", upper=oracle, sort_by="group",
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
