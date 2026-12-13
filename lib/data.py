"""Loading the result files (cached) and small statistics helpers."""
import html
import os
import re

import numpy as np
import pandas as pd
import streamlit as st

from lib.content import DS_NAMES, ERA_TO_GROUP, GROUPS, METHODS

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ORACLE, REFERENCE = "Oracle (extractive)", "Reference (human)"
GROUP_ORDER = list(GROUPS)


def label(method):
    return METHODS.get(method, {}).get("label", method)


def group_of(method, era):
    return "Upper bound" if method == ORACLE else ERA_TO_GROUP.get(era, era)


def _add_info(df):
    df = df.copy()
    df["group"] = [group_of(m, e) for m, e in zip(df["method"], df["era"])]
    df["label"] = df["method"].map(label)
    df["dataset_name"] = df["dataset"].map(DS_NAMES)
    df["group_rank"] = df["group"].map(GROUP_ORDER.index)
    return df


@st.cache_data
def results():
    return _add_info(pd.read_csv(os.path.join(DATA, "results.csv")))


@st.cache_data
def summaries():
    return _add_info(pd.read_parquet(os.path.join(DATA, "summaries.parquet")))


@st.cache_data
def texts():
    return pd.read_parquet(os.path.join(DATA, "texts.parquet"))


@st.cache_data
def table(name):
    return pd.read_csv(os.path.join(DATA, name))


def real_methods(df):
    """Rows of methods that compete (no oracle, no human reference)."""
    return df[~df["method"].isin([ORACLE, REFERENCE])]


def best_per_group(df, metric="ROUGE-1"):
    d = real_methods(df)
    d = d[d["method"] != "Random-k"]
    idx = d.groupby(["dataset", "group"])[metric].idxmax()
    return d.loc[idx].sort_values(["dataset", "group_rank"])


def per_text(ds, method, col):
    s = summaries()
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


def spearman(x, y):
    x, y = pd.Series(x).rank(), pd.Series(y).rank()
    return float(np.corrcoef(x, y)[0, 1])


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def md(text):
    """Make raw text safe for st.markdown / st.info: no LaTeX from dollar signs, no stray formatting, keep line breaks."""
    text = re.sub(r"([\\`*_#\[\]<>|~$])", r"\\\1", str(text))
    return text.replace("\n", "  \n")


def show_plain(text, height=None):
    """Show a source text exactly as written (wrapped, no markdown)."""
    style = "white-space:pre-wrap;font-size:0.95rem;line-height:1.55;margin:0"
    st.html(f"<div style='{style}'>{html.escape(str(text))}</div>")
