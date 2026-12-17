"""Datasets page: the three datasets, how long their texts are, and an example text and summary from each.

Everything this page shows is made in this file, in this order:
  1. Text about each dataset
  2. Loading the data      data/dataset_statistics.csv, data/texts.parquet
  3. Helpers               showing raw text safely
  4. Charts                the text-length histogram and the look shared by all charts
  5. The page itself
Names shared by all pages come from shared.py.
"""
import html
import os
import re

import altair as alt
import pandas as pd
import streamlit as st

from shared import DATASET_NAMES

# ---------------------------------------------------------------------------------------------------------------
# 1. Text about each dataset
# ---------------------------------------------------------------------------------------------------------------
DATASETS = {
    "cnn_dailymail": dict(
        domain="News articles",
        summary_style="3–4 bullet-point highlights",
        who="Journalists at CNN and the Daily Mail",
        citation="Hermann et al. (2015); non-anonymized version by See et al. (2017)",
        hf="https://huggingface.co/datasets/abisee/cnn_dailymail",
        note="News is written as an 'inverted pyramid': the key facts come first. Most highlight words also "
             "appear in the article, so copying methods can do well.",
        example_id=21, example_label="Article",  # the text shown under "What the summaries look like"
    ),
    "samsum": dict(
        domain="Messenger-style chats",
        summary_style="1–2 sentences in the third person",
        who="Linguists hired by Samsung R&D Institute Poland",
        citation="Gliwa et al. (2019)",
        hf="https://huggingface.co/datasets/knkarthick/samsum",
        note="Chats are written in the first person ('I'll bring cookies'), summaries in the third person "
             "('Amanda will bring cookies'), so a good summary must be rewritten, not copied.",
        example_id=0, example_label="Chat",
    ),
    "billsum": dict(
        domain="US Congressional bills",
        summary_style="A paragraph describing what the bill does",
        who="The Congressional Research Service",
        citation="Kornilova & Eidelman (2019)",
        hf="https://huggingface.co/datasets/FiscalNote/billsum",
        note="Bills are long (up to about 3,000 words here) and start with titles and findings; what the "
             "bill actually does is spread across the whole text.",
        example_id=95, example_label="Bill",
    ),
}

# ---------------------------------------------------------------------------------------------------------------
# 2. Loading the data
# ---------------------------------------------------------------------------------------------------------------
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@st.cache_data
def load_table(name):
    return pd.read_csv(os.path.join(DATA, name))


@st.cache_data
def load_texts():
    """The 1,500 test texts (500 per dataset) with their human summaries and word counts."""
    return pd.read_parquet(os.path.join(DATA, "texts.parquet"))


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


def histogram(values, x_title, color="#257de0", bins=30):
    """How many texts have each length: the values are grouped into at most `bins` bars."""
    d = pd.DataFrame({"v": values})
    chart = alt.Chart(d).mark_bar(color=color, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("v:Q", bin=alt.Bin(maxbins=bins), title=x_title, axis=alt.Axis(tickCount=6, labelOverlap="greedy")),
        y=alt.Y("count():Q", title="texts"),
        tooltip=[alt.Tooltip("v:Q", bin=alt.Bin(maxbins=bins), title=x_title), alt.Tooltip("count():Q", title="texts")])
    return finish(chart, height=220)


# ---------------------------------------------------------------------------------------------------------------
# 5. The page
# ---------------------------------------------------------------------------------------------------------------
st.title("Datasets")
st.markdown("""
Three well-known benchmarks, chosen to be as different as possible: **news**, **chats** and **laws**. From each
test set, **500 texts were drawn at random** (seed 42) and every method was run on exactly the same 500.
Texts were used at **full length**: nothing was removed or shortened because it was long. Only 4 empty
SAMSum chats were skipped.
""")

stats = load_table("dataset_statistics.csv")
txt = load_texts()

table = stats.drop(columns=["texts", "compression", "novel unigrams %", "novel bigrams %",
                            "novel trigrams %"]).rename(columns={
    "dataset": "Dataset", "train / val / test size": "Train / validation / test",
    "avg text words": "Average text (words)", "longest text words": "Longest text (words)",
    "avg summary words": "Average summary (words)"})
table["Dataset"] = table["Dataset"].map(DATASET_NAMES)
st.dataframe(table.round(1), hide_index=True)
st.caption("BillSum has no validation split, so 1,000 training bills were set aside for validation. "
           "\"New word pairs\" is the share of the human summary's word pairs that never appear in the text: "
           "the higher it is, the more the human rewrote instead of copying, and the less a copying method "
           "can achieve.")

for ds, info in DATASETS.items():
    st.subheader(DATASET_NAMES[ds])
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"""
- **Domain:** {info['domain']}
- **Summaries:** {info['summary_style']}
- **Written by:** {info['who']}
- **Source:** {info['citation']} · [dataset card]({info['hf']})

{info['note']}
""")
    with right:
        words = txt[txt.dataset == ds]["doc_words"]
        st.caption(f"Length of the 500 test texts (median {int(words.median()):,} words)")
        show(histogram(words, "text length (words)"))

st.subheader("What the summaries look like")
st.caption("One text from each test set, with the summary a person wrote for it. Long texts scroll inside "
           "their box. Browse all 1,500 texts on the Example browser page.")
tabs = st.tabs([DATASET_NAMES[ds] for ds in DATASETS])
for tab, (ds, info) in zip(tabs, DATASETS.items()):
    example = txt[(txt.dataset == ds) & (txt.text_id == info["example_id"])].iloc[0]
    with tab:
        c1, c2 = st.columns(2)
        c1.markdown(f"**{info['example_label']}** ({example['doc_words']:,} words)")
        # Short texts are shown in full; long ones get a box of fixed height that scrolls
        with c1.container(border=True, height=400 if example["doc_words"] > 200 else "content"):
            show_plain(example["doc"])
        c2.markdown(f"**Human summary** ({example['ref_words']:,} words)")
        # Some CNN highlights contain non-breaking spaces, which would wrap one highlight onto two lines
        c2.info(md(example["ref"].replace("\xa0", " ")))
