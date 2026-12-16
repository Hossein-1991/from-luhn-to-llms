"""Long texts page: does reading the whole text help? LED versus BART-base, by text length, training cost
and GPU memory.

Everything this page shows is made in this file, in this order:
  1. Loading the data      data/reading_check.csv, data/summaries.parquet, data/length_tables.csv,
                           data/training_logs.csv, data/gpu_memory.csv
  2. Calculations          per-text scores and the paired bootstrap test
  3. Charts                the line chart, the training curves and the look shared by all charts
  4. The page itself
Names and colours shared by all pages come from shared.py.
"""
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from shared import DATASET_NAMES, GROUPS, METHOD_LABELS

# ---------------------------------------------------------------------------------------------------------------
# 1. Loading the data
# ---------------------------------------------------------------------------------------------------------------
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def label(method):
    """The name shown on the site for a method."""
    return METHOD_LABELS.get(method, method)


@st.cache_data
def load_summaries():
    """Every summary of every method for the 1,500 test texts, with its per-text scores."""
    return pd.read_parquet(os.path.join(DATA, "summaries.parquet"))


@st.cache_data
def load_table(name):
    return pd.read_csv(os.path.join(DATA, name))


# ---------------------------------------------------------------------------------------------------------------
# 2. Calculations
# ---------------------------------------------------------------------------------------------------------------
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


def method_lines(df, x_col, x_title, y_col, y_title, styles, x_order=None, label_expr=None):
    """One line per method. `styles`: method label -> (color, dash list)."""
    d = df.rename(columns={x_col: "x", y_col: "y"}).copy()
    names = [m for m in styles if m in set(d["label"])]
    cscale = alt.Scale(domain=names, range=[styles[m][0] for m in names])
    color = alt.Color("label:N", title="Method", scale=cscale)
    dash = alt.StrokeDash("label:N", title="Method", scale=alt.Scale(domain=names, range=[styles[m][1] for m in names]))
    xenc = alt.X("x:N", title=x_title, sort=x_order, axis=alt.Axis(labelAngle=0, labelExpr=label_expr) if label_expr
                 else alt.Axis(labelAngle=0))
    tips = [alt.Tooltip("label:N", title="Method"), alt.Tooltip("x:N", title=x_title),
            alt.Tooltip("y:Q", title=y_title, format=".1f")]
    line = alt.Chart(d).mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(
        x=xenc, y=alt.Y("y:Q", title=y_title, scale=alt.Scale(zero=False)), color=color, strokeDash=dash, tooltip=tips)
    pts = alt.Chart(d).mark_point(filled=True, size=80, opacity=1, stroke="#ffffff", strokeWidth=2).encode(
        x=xenc, y="y:Q", color=color, tooltip=tips)
    return finish(alt.layer(line, pts), height=360)


# ---------------------------------------------------------------------------------------------------------------
# 4. The page
# ---------------------------------------------------------------------------------------------------------------
LED, BART = "LED-base, trained by us", "BART-base, trained by us"

st.title("Long texts: does reading everything help?")
st.markdown("""
This is the study's controlled experiment. **LED-base** and **BART-base** start from the *same* pre-trained
weights and were fine-tuned on the *same* texts with the *same* settings. The only difference: **LED reads up
to 16,384 tokens, BART stops after 1,024** (about 750 words). If reading the whole text matters, LED should
pull ahead, and more so on longer texts.
""")

st.subheader("How much of each text the models could read")
rc = load_table("reading_check.csv")
rows = []
for ds, name in DATASET_NAMES.items():
    r = rc[rc.dataset == ds]
    bart = r[r.methods.str.startswith("BART")].iloc[0]
    rows.append({"Dataset": name, "Longest test text": bart["longest text"],
                 "BART: texts cut": bart["texts cut"],
                 "LED: texts cut": r[r.methods.str.startswith("LED")]["texts cut"].iloc[0],
                 "Qwen: texts cut": r[r.methods.str.contains("zero-shot")]["texts cut"].iloc[0],
                 "Copying methods: texts cut": r[r.methods.str.startswith("Copying")]["texts cut"].iloc[0]})
st.dataframe(pd.DataFrame(rows), hide_index=True)

st.subheader("Result: LED versus BART-base")
rows = []
for ds, name in DATASET_NAMES.items():
    row = {"Dataset": name}
    for metric, col in [("ROUGE-1", "rouge1"), ("ROUGE-L", "rougeLsum"), ("BERTScore", "bertscore")]:
        a, b = per_text(ds, LED, col), per_text(ds, BART, col)
        row[f"{metric}: BART → LED"] = f"{b.mean():.1f} → {a.mean():.1f}"
    bs = paired_bootstrap(per_text(ds, LED, "rougeLsum"), per_text(ds, BART, "rougeLsum"))
    row["LED − BART (ROUGE-L)"] = round(bs["diff"], 2)
    row["95% interval"] = f"[{bs['lo']:.2f}, {bs['hi']:.2f}]"
    row["Real difference?"] = ("yes, LED better" if bs["lo"] > 0 else "yes, BART better" if bs["hi"] < 0
                               else "no (could be luck)")
    rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.markdown("""
- **Bills:** LED is better, and the difference is real.
- **News:** no difference. BART misses the end of 31% of the articles, but news puts the key facts first.
- **Chats:** both models read every chat, so this is the control. BART-base is very slightly ahead; the two
  should be equal in principle, and a gap of about one point is the size of the noise between two training runs.
""")

st.subheader("By text length")
st.markdown("Each dataset is split into four equal groups of 125 texts by length (in BART/LED tokens). Below "
            "each group: how much of the text BART can read.")
lt = load_table("length_tables.csv")
ds = st.segmented_control("Dataset", ["billsum", "cnn_dailymail"], format_func=DATASET_NAMES.get, default="billsum",
                          key="len_ds") or "billsum"
d = lt[lt.dataset == ds].copy()
d["label"] = d["method"].map(label)
d["x"] = d["length_tokens"] + " tokens|BART reads " + d["pct_bart_reads"].round(0).astype(int).astype(str) + "%"
styles = {
    label("Lead-k"): (GROUPS["Baseline"]["color"], [1, 0]),
    label("Supervised extractive (BERTSum-style)"): (GROUPS["Neural extractive"]["color"], [1, 0]),
    label(BART): (GROUPS["BART (reads 1,024 tokens)"]["color"], [1, 0]),
    label("BART-large-CNN, ready-made"): (GROUPS["BART (reads 1,024 tokens)"]["color"], [6, 4]),
    label(LED): (GROUPS["LED (reads the whole text)"]["color"], [1, 0]),
    label("Qwen2.5-7B zero-shot"): (GROUPS["LLM (Qwen2.5)"]["color"], [1, 0]),
}
order = d.sort_values("group")["x"].unique().tolist()
show(method_lines(d, "x", "text length", "rouge1", "ROUGE-1", styles, x_order=order,
                  label_expr="split(datum.label, '|')"), extra=170)
groups = d.sort_values("group").drop_duplicates("group")
cols = [f"{r.length_tokens} ({r.pct_bart_reads:.0f}%)" for r in groups.itertuples()]
wide = d.pivot_table(index="label", columns="group", values="rouge1")
wide.columns = cols
wide["Change, shortest to longest"] = wide[cols[-1]] - wide[cols[0]]
wide = wide.reindex([m for m in styles if m in wide.index]).reset_index().rename(columns={"label": "Method"})
st.dataframe(wide, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.1f")
                                                    for c in wide.columns[1:]})
st.caption("ROUGE-1 per length group. Column headers: length in tokens (share of the text BART reads).")
if ds == "billsum":
    st.markdown("""
- When BART reads almost the whole bill (first group), LED and BART are equal. **The less BART can read, the
  further LED pulls ahead:** +0.2, +0.6, +2.1, +2.3 ROUGE-1.
- **Reading everything is not enough by itself.** Qwen also reads every bill, yet stays 5–6 points below LED in
  every group: being trained for the task matters more.
- **The supervised extractor is the most stable** (−2.6 from shortest to longest) and ties LED on the longest
  bills, while taking the first sentences (Lead-k) collapses (−11.3).
""")
else:
    st.markdown("""
- On news, every model gets worse on longer articles, and **LED is no better than BART even on the longest
  ones**, where BART misses 30% of the text: the important facts are at the top.
- Facebook's BART-large-CNN, trained on 287,113 articles, is the best model in every length group.
- Qwen is the most stable across lengths, but at a lower level.
""")

st.subheader("Training: what reading everything costs")
logs = load_table("training_logs.csv")
ev = logs.dropna(subset=["eval_loss"]).copy()
ev["label"] = ev["model"]
ev["dataset_name"] = ev["dataset"].map(DATASET_NAMES)
color = alt.Color("model:N", title="Model", scale=alt.Scale(domain=["BART-base", "LED-base"], range=[
    GROUPS["BART (reads 1,024 tokens)"]["color"], GROUPS["LED (reads the whole text)"]["color"]]))
base = alt.Chart(ev)
curve = (base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=80, stroke="#ffffff", strokeWidth=2)).encode(
    x=alt.X("epoch:O", title="epoch", axis=alt.Axis(labelAngle=0)),
    y=alt.Y("eval_loss:Q", title="validation loss", scale=alt.Scale(zero=False)), color=color,
    tooltip=["model", "dataset_name", "epoch", alt.Tooltip("eval_loss:Q", format=".3f")])
chart = curve.properties(width=220, height=200).facet(
    column=alt.Column("dataset_name:N", title=None, sort=list(DATASET_NAMES.values())), spacing=36).resolve_scale(
    x="independent", y="independent")
show(finish(chart))
st.caption("Lower is better: how well each model predicts the human summary of validation texts it has not "
           "trained on. On bills, seeing the whole bill makes LED far better at predicting the summary.")
cost = logs.groupby(["dataset", "model"]).first().reset_index()
cost = cost.assign(Dataset=cost.dataset.map(DATASET_NAMES))[["Dataset", "model", "train_texts", "train_texts_cut",
                                                        "longest_train_tokens", "train_minutes", "peak_gpu_gb"]]
st.dataframe(cost.rename(columns={"model": "Model", "train_texts": "Training texts",
                                  "train_texts_cut": "Training texts cut", "longest_train_tokens": "Longest (tokens)",
                                  "train_minutes": "Training minutes", "peak_gpu_gb": "Peak GPU memory (GB)"}).round(1),
             hide_index=True)
st.caption("LED is 10–23 times slower to train: its local attention works in blocks of 1,024 tokens, so even "
           "short chats are padded to 1,024, and gradient checkpointing recomputes activations to save memory.")

st.subheader("Did every step fit on a T4?")
mem = load_table("gpu_memory.csv").sort_values("peak_gb", ascending=False)
st.caption(f"Peak GPU memory of all {len(mem)} steps of the three notebooks. A 16 GB T4 leaves about 14.5 GB "
           f"for PyTorch; the largest step needed {mem.peak_gb.max():.1f} GB.")
st.dataframe(mem.rename(columns={"notebook": "Notebook", "step": "Step", "peak_gb": "Peak GPU memory (GB)",
                                 "gpu": "Measured on"}), hide_index=True, height=300)
