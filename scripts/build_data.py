"""Turn the results exported from the three Colab notebooks into the compact files the app reads.

Usage:
    python scripts/build_data.py path/to/summarization_project_v4

The input folder is what notebook 4 (4_export_results.ipynb) zips: `n500_seed42/` with predictions,
per-text scores and tables, plus `models/*/training_log.csv`. The output goes to `data/`.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "summarization_project_v4"
RES = os.path.join(SRC, "n500_seed42")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATASETS = ["cnn_dailymail", "samsum", "billsum"]
# Methods the notebooks ran that are left out of the comparison: two TextRank versions written for this project
# instead of taken from a library. The site compares only established methods.
EXCLUDED = {"TextRank (ours)", "TextRank + MMR (ours)"}


def n_words(text):
    """Word count as in notebook 1 (runs of letters and digits)."""
    return len(re.findall(r"\w+", text.lower()))
os.makedirs(OUT, exist_ok=True)


def write(df, name):
    path = os.path.join(OUT, name)
    if name.endswith(".parquet"):
        df.to_parquet(path, index=False, compression="zstd")
    else:
        df.to_csv(path, index=False)
    print(f"{name:32s} {len(df):6d} rows  {os.path.getsize(path) / 1e6:6.2f} MB")


# 1. Test texts and human summaries --------------------------------------------------------------
texts = []
for ds in DATASETS:
    for i, item in enumerate(json.load(open(os.path.join(RES, f"test_{ds}.json")))):
        texts.append({"dataset": ds, "text_id": i, "doc": item["doc"], "ref": item["ref"],
                      "doc_words": n_words(item["doc"]), "ref_words": n_words(item["ref"])})
texts = pd.DataFrame(texts)
write(texts, "texts.parquet")

# 2. Every summary with its per-text scores --------------------------------------------------------
rows = []
for ds in DATASETS:
    refs = texts[texts.dataset == ds].sort_values("text_id")["ref"].tolist()
    for mfile in sorted(glob.glob(os.path.join(RES, "metrics", ds, "*.json"))):
        m = json.load(open(mfile))
        method = m["method"]
        if method in EXCLUDED:
            continue
        pfile = os.path.join(RES, "preds", ds, os.path.basename(mfile))
        preds = json.load(open(pfile))["preds"] if os.path.exists(pfile) else refs   # the reference has no pred file
        n = len(m["rouge1"])
        nli = list(m.get("factuality", [])) + [np.nan] * (n - len(m.get("factuality", [])))
        for i in range(n):
            rows.append({"dataset": ds, "text_id": i, "method": method, "era": m["era"], "summary": preds[i],
                         "rouge1": m["rouge1"][i], "rouge2": m["rouge2"][i], "rougeL": m["rougeL"][i],
                         "rougeLsum": m["rougeLsum"][i], "bertscore": m["bertscore"][i], "nli": nli[i],
                         "novel2": m["novel2"][i], "words": m["words"][i]})
summaries = pd.DataFrame(rows)
for col in ["rouge1", "rouge2", "rougeL", "rougeLsum", "bertscore", "nli", "novel2"]:
    summaries[col] = summaries[col].astype("float32")
write(summaries, "summaries.parquet")

# 3. Tables -----------------------------------------------------------------------------------------
results = pd.read_csv(os.path.join(RES, "results_all_notebooks.csv"))
write(results[~results["method"].isin(EXCLUDED)], "results.csv")
write(pd.read_csv(os.path.join(RES, "dataset_statistics.csv")), "dataset_statistics.csv")
positions = pd.read_csv(os.path.join(RES, "sentence_positions_notebook1.csv"))
write(positions[~positions["method"].isin(EXCLUDED)], "sentence_positions.csv")
judge = sorted(glob.glob(os.path.join(RES, "llm_judge_*.csv")))
if judge:
    write(pd.read_csv(judge[-1]), "llm_judge.csv")
write(pd.concat([pd.read_csv(f).assign(notebook=os.path.basename(f)[len("reading_check_"):-4])
                 for f in sorted(glob.glob(os.path.join(RES, "reading_check_*.csv")))]), "reading_check.csv")
mem = []
for f in sorted(glob.glob(os.path.join(RES, "gpu_memory_*.json"))):
    nb = os.path.basename(f)[len("gpu_memory_"):-5]
    for step, v in json.load(open(f)).items():
        mem.append({"notebook": nb, "step": step, "peak_gb": v["peak_gb"], "gpu": v["gpu"]})
write(pd.DataFrame(mem), "gpu_memory.csv")

logs = []
for f in sorted(glob.glob(os.path.join(SRC, "models", "*", "training_log.csv"))):
    folder = os.path.basename(os.path.dirname(f))                 # e.g. led-base-billsum
    model, ds = ("LED-base", folder[len("led-base-"):]) if folder.startswith("led") else ("BART-base", folder[len("bart-base-"):])
    log = pd.read_csv(f)
    logs.append(log.assign(model=model, dataset=ds))
write(pd.concat(logs, ignore_index=True), "training_logs.csv")
print("done ->", OUT)
