"""Compare two methods page: is one method really better than another? A paired bootstrap test, text by text.

Everything this page shows is made in this file, in this order:
  1. Loading the data      data/results.csv, data/summaries.parquet
  2. Calculations          per-text scores, the paired bootstrap test
  3. Charts                the look shared by all charts (the scatter plot itself is built in the page)
  4. The page itself
Names shared by all pages come from shared.py.
"""
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from shared import DATASET_NAMES, ERA_TO_GROUP, GROUPS, METHOD_LABELS

# ---------------------------------------------------------------------------------------------------------------
# 1. Loading the data
# ---------------------------------------------------------------------------------------------------------------
# Metric shown on the page -> its column in data/summaries.parquet
METRIC_COLS = {"ROUGE-1": "rouge1", "ROUGE-2": "rouge2", "ROUGE-L": "rougeLsum", "BERTScore": "bertscore",
               "NLI consistency": "nli"}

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


# ---------------------------------------------------------------------------------------------------------------
# 2. Calculations
# ---------------------------------------------------------------------------------------------------------------
def real_methods(df):
    """Rows of methods that compete (no oracle, no human reference)."""
    return df[~df["method"].isin([ORACLE, REFERENCE])]


def per_text(ds, method, col):
    """One method's score on each test text of a dataset, in text order."""
    s = load_summaries()
    return s[(s.dataset == ds) & (s.method == method)].sort_values("text_id")[col].to_numpy(dtype=float)


def paired_bootstrap(a, b, n_boot=10_000, seed=42):
    """How often does A fail to beat B when the test texts are resampled? (Same procedure as the notebooks.)"""
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = a[idx].mean(1) - b[idx].mean(1)
    return dict(n=n, diff=float(a.mean() - b.mean()), lo=float(np.percentile(diffs, 2.5)),
                hi=float(np.percentile(diffs, 97.5)), p=float((diffs <= 0).mean()))


def fmt_p(p):
    """Write a p-value for the page."""
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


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


# ---------------------------------------------------------------------------------------------------------------
# 4. The page
# ---------------------------------------------------------------------------------------------------------------
st.title("Compare two methods")
st.markdown("""
Is one method really better than another, or could the difference be luck? This page runs a **paired bootstrap
test**, the same as in the notebooks: the test texts are resampled 10,000 times, and we count how often method
A fails to beat method B. If that happens in fewer than 5% of the resamples (p < 0.05), the difference is
unlikely to be luck.
""")

res = load_results()
c1, c2, c3, c4 = st.columns(4)
ds = c1.selectbox("Dataset", list(DATASET_NAMES), format_func=DATASET_NAMES.get, index=2)
available = real_methods(res[res.dataset == ds]).sort_values("group_rank")["method"].tolist()
a = c2.selectbox("Method A", available, format_func=label,
                 index=available.index("LED-base, trained by us"))
b = c3.selectbox("Method B", available, format_func=label,
                 index=available.index("BART-base, trained by us"))
metric = c4.selectbox("Metric", list(METRIC_COLS), index=2)

col = METRIC_COLS[metric]
xa, xb = per_text(ds, a, col), per_text(ds, b, col)
if a == b:
    st.info("Choose two different methods.")
    st.stop()
bs = paired_bootstrap(xa, xb)
m1, m2, m3, m4 = st.columns(4)
m1.metric(label(a), f"{xa[~pd.isna(xa)].mean():.2f}")
m2.metric(label(b), f"{xb[~pd.isna(xb)].mean():.2f}")
m3.metric("Difference (A − B)", f"{bs['diff']:+.2f}", help=f"95% interval: [{bs['lo']:.2f}, {bs['hi']:.2f}]")
m4.metric("p (A not better)", fmt_p(bs["p"]))
if bs["lo"] > 0:
    st.success(f"**{label(a)} is better** on {metric}, and the difference is real (95% interval "
               f"[{bs['lo']:.2f}, {bs['hi']:.2f}] excludes 0; {bs['n']} texts).")
elif bs["hi"] < 0:
    st.success(f"**{label(b)} is better** on {metric}, and the difference is real (95% interval "
               f"[{bs['lo']:.2f}, {bs['hi']:.2f}] excludes 0; {bs['n']} texts).")
else:
    st.warning(f"**No real difference** on {metric}: the 95% interval [{bs['lo']:.2f}, {bs['hi']:.2f}] "
               f"includes 0, so the gap could be luck ({bs['n']} texts).")
if metric == "NLI consistency":
    st.caption("NLI consistency exists only for the first 100 texts (50 for bills), so the test uses those.")

st.subheader("Text by text")
st.caption("Each point is one test text. Points above the diagonal are texts where A scored higher.")
d = pd.DataFrame({"A": xa, "B": xb, "text": range(len(xa))}).dropna()
lim = [min(d.A.min(), d.B.min()), max(d.A.max(), d.B.max())]
pts = alt.Chart(d).mark_circle(size=40, opacity=0.55, color="#257de0").encode(
    x=alt.X("B:Q", title=f"{label(b)} ({metric})", scale=alt.Scale(domain=lim)),
    y=alt.Y("A:Q", title=f"{label(a)} ({metric})", scale=alt.Scale(domain=lim)),
    tooltip=[alt.Tooltip("text:Q", title="Text #"), alt.Tooltip("A:Q", format=".1f"), alt.Tooltip("B:Q", format=".1f")])
diag = alt.Chart(pd.DataFrame({"v": lim})).mark_line(color="#c2c2c2", strokeWidth=1).encode(x="v:Q", y="v:Q")
show(finish((diag + pts).properties(height=420)))
wins = (d.A > d.B).mean() * 100
st.caption(f"A scored higher on {wins:.0f}% of the texts, B on {(d.A < d.B).mean() * 100:.0f}%. "
           "Find any text by its number on the Example browser page.")
