import altair as alt
import pandas as pd
import streamlit as st

from lib import charts, data
from lib.content import DS_NAMES, GROUPS

LED, BART = "LED-base, trained by us", "BART-base, trained by us"

st.title("Long texts: does reading everything help?")
st.markdown("""
This is the study's controlled experiment. **LED-base** and **BART-base** start from the *same* pre-trained
weights and were fine-tuned on the *same* texts with the *same* settings. The only difference: **LED reads up
to 16,384 tokens, BART stops after 1,024** (about 750 words). If reading the whole text matters, LED should
pull ahead, and more so on longer texts.
""")

st.subheader("How much of each text the models could read")
rc = data.table("reading_check.csv")
rows = []
for ds, name in DS_NAMES.items():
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
for ds, name in DS_NAMES.items():
    row = {"Dataset": name}
    for metric, col in [("ROUGE-1", "rouge1"), ("ROUGE-L", "rougeLsum"), ("BERTScore", "bertscore")]:
        a, b = data.per_text(ds, LED, col), data.per_text(ds, BART, col)
        row[f"{metric}: BART → LED"] = f"{b.mean():.1f} → {a.mean():.1f}"
    bs = data.paired_bootstrap(data.per_text(ds, LED, "rougeLsum"), data.per_text(ds, BART, "rougeLsum"))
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
lt = data.table("length_tables.csv")
ds = st.segmented_control("Dataset", ["billsum", "cnn_dailymail"], format_func=DS_NAMES.get, default="billsum",
                          key="len_ds") or "billsum"
d = lt[lt.dataset == ds].copy()
d["label"] = d["method"].map(data.label)
d["x"] = d["length_tokens"] + " tokens|BART reads " + d["pct_bart_reads"].round(0).astype(int).astype(str) + "%"
styles = {
    data.label("Lead-k"): (GROUPS["Baseline"]["color"], [1, 0]),
    data.label("Supervised extractive (BERTSum-style)"): (GROUPS["Neural extractive"]["color"], [1, 0]),
    data.label(BART): (GROUPS["BART (reads 1,024 tokens)"]["color"], [1, 0]),
    data.label("BART-large-CNN, ready-made"): (GROUPS["BART (reads 1,024 tokens)"]["color"], [6, 4]),
    data.label(LED): (GROUPS["LED (reads the whole text)"]["color"], [1, 0]),
    data.label("Qwen2.5-7B zero-shot"): (GROUPS["LLM (Qwen2.5)"]["color"], [1, 0]),
}
order = d.sort_values("group")["x"].unique().tolist()
charts.show(charts.method_lines(d, "x", "text length", "rouge1", "ROUGE-1", styles, x_order=order,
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
logs = data.table("training_logs.csv")
ev = logs.dropna(subset=["eval_loss"]).copy()
ev["label"] = ev["model"]
ev["dataset_name"] = ev["dataset"].map(DS_NAMES)
color = alt.Color("model:N", title="Model", scale=alt.Scale(domain=["BART-base", "LED-base"], range=[
    GROUPS["BART (reads 1,024 tokens)"]["color"], GROUPS["LED (reads the whole text)"]["color"]]))
base = alt.Chart(ev)
curve = (base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=80, stroke="#ffffff", strokeWidth=2)).encode(
    x=alt.X("epoch:O", title="epoch", axis=alt.Axis(labelAngle=0)),
    y=alt.Y("eval_loss:Q", title="validation loss", scale=alt.Scale(zero=False)), color=color,
    tooltip=["model", "dataset_name", "epoch", alt.Tooltip("eval_loss:Q", format=".3f")])
chart = curve.properties(width=220, height=200).facet(
    column=alt.Column("dataset_name:N", title=None, sort=list(DS_NAMES.values())), spacing=36).resolve_scale(
    x="independent", y="independent")
charts.show(charts.finish(chart))
st.caption("Lower is better: how well each model predicts the human summary of validation texts it has not "
           "trained on. On bills, seeing the whole bill makes LED far better at predicting the summary.")
cost = logs.groupby(["dataset", "model"]).first().reset_index()
cost = cost.assign(Dataset=cost.dataset.map(DS_NAMES))[["Dataset", "model", "train_texts", "train_texts_cut",
                                                        "longest_train_tokens", "train_minutes", "peak_gpu_gb"]]
st.dataframe(cost.rename(columns={"model": "Model", "train_texts": "Training texts",
                                  "train_texts_cut": "Training texts cut", "longest_train_tokens": "Longest (tokens)",
                                  "train_minutes": "Training minutes", "peak_gpu_gb": "Peak GPU memory (GB)"}).round(1),
             hide_index=True)
st.caption("LED is 10–23 times slower to train: its local attention works in blocks of 1,024 tokens, so even "
           "short chats are padded to 1,024, and gradient checkpointing recomputes activations to save memory.")

st.subheader("Did every step fit on a T4?")
mem = data.table("gpu_memory.csv").sort_values("peak_gb", ascending=False)
st.caption(f"Peak GPU memory of all {len(mem)} steps of the three notebooks. A 16 GB T4 leaves about 14.5 GB "
           f"for PyTorch; the largest step needed {mem.peak_gb.max():.1f} GB.")
st.dataframe(mem.rename(columns={"notebook": "Notebook", "step": "Step", "peak_gb": "Peak GPU memory (GB)",
                                 "gpu": "Measured on"}), hide_index=True, height=300)
