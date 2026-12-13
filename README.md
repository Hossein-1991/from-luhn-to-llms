# From Luhn to LLMs

**Text summarization from 1958 to today, compared on three datasets on a single 16 GB GPU.**

20 summarization systems, from Luhn's word-frequency method (1958) to fine-tuned transformers and
instruction-tuned LLMs, evaluated on the same 1,500 test texts from three very different domains:
news, chats and US bills. Everything runs on a free Google Colab T4 GPU.

**Interactive report:** *https://from-luhn-to-llms-ikfqvyumgwzbu8fvvm8gmc.streamlit.app/*
· **Notebooks:** [`notebooks/`](notebooks/)

![Best method of each group](assets/best_of_each_group.png)

## Research questions

1. How far do classical copying (extractive) methods get, and when do models that write their own sentences (abstractive) pay off?
2. Does reading the whole text matter for long documents?
3. Can a general-purpose LLM, with no training, compete with small models trained on the task?

## Key findings

- **News rewards position.** Taking the first three sentences (Lead-3, 40.3 ROUGE-1) ties the best trained extractor and both of our fine-tuned transformers. Only Facebook's BART-large-CNN, trained on all 287,113 articles, is clearly better (43.8).
- **Chats must be rewritten.** Fine-tuned BART-base and LED-base reach about 50 ROUGE-1 on SAMSum, above even the best possible copied summary (oracle: 46.5). The best copying method reaches 34.4.
- **Reading the whole text matters for long documents.** On BillSum, LED (reads 16,384 tokens) beats the otherwise identical BART-base (reads 1,024) by 1.3 ROUGE-L (paired bootstrap, p = 0.002). On the longest quarter of bills, where BART sees only 38% of the text, the gap grows to 2.3 ROUGE-1. On news, reading the end of an article does not help.
- **Training on the task beats size.** On chats and bills, 140–160M-parameter models fine-tuned on 5,000–15,000 examples beat both the 406M-parameter news model and a 7B LLM.
- **LLMs work out of the box but trail fine-tuned models.** Qwen2.5-7B with two in-context examples beats every copying method on chats (43.8 vs 34.4), but stays below the fine-tuned models, and scores below Lead-3 on news.
- **Writing costs faithfulness.** Rewritten summaries are less often supported by the source (NLI consistency 44–54 for Qwen on bills, against 85–90 for copying methods), and automatic fact-checkers are themselves unreliable on chats.
- **It all fits a 16 GB T4:** the largest step needed 8.4 GB of GPU memory.

## Main results

ROUGE-1 / BERTScore (rescaled) on 500 random test texts per dataset. The oracle is the best possible copied summary (an upper bound for extractive methods, not a real method).

| Method | Type | CNN/DailyMail | SAMSum | BillSum |
|---|---|---|---|---|
| Lead-k | extractive baseline | 40.3 / 24.8 | 28.4 / 21.3 | 37.6 / 3.0 |
| TextRank + MMR (ours) | extractive, graph | 36.8 / 22.1 | 24.8 / 17.2 | 41.6 / 6.8 |
| Supervised extractor (BERTSum-style) | extractive, trained | 40.2 / 25.5 | 34.4 / 27.6 | 45.0 / 11.0 |
| BART-large-CNN (ready-made) | abstractive, reads 1,024 tokens | **43.8 / 30.0** | 34.0 / 29.5 | 41.2 / 12.7 |
| BART-base (fine-tuned by us) | abstractive, reads 1,024 tokens | 40.9 / 29.3 | **50.3 / 54.9** | 47.1 / 31.0 |
| LED-base (fine-tuned by us) | abstractive, reads 16,384 tokens | 40.4 / 29.7 | 49.4 / 53.6 | **48.4 / 34.4** |
| Qwen2.5-7B, zero-shot | LLM | 37.0 / 25.5 | 40.2 / 46.1 | 42.6 / 26.4 |
| Qwen2.5-7B, 2-shot | LLM | – | 43.8 / 47.8 | – |
| *Oracle (upper bound for copying)* | | *56.8 / 42.0* | *46.5 / 35.4* | *63.0 / 30.0* |

All 20 systems, all metrics, significance tests and every individual summary are in the interactive report.

![ROUGE-1 by text length](assets/rouge1_by_length.png)

## What was compared

| Group | Methods |
|---|---|
| Baselines | Lead-k, Random-k, extractive oracle (upper bound) |
| Statistical (1958–2009) | Luhn, TF-IDF, LSA, SumBasic, KL-Sum |
| Graph-based (2004) | LexRank, TextRank (library and our own NumPy version), TextRank + MMR |
| Neural extractive (2019) | Sentence-BERT centroid, supervised BERTSum-style extractor |
| Fine-tuned transformers | BART-large-CNN (ready-made), BART-base and LED-base (fine-tuned by us on identical data) |
| LLMs | Qwen2.5-3B (fp16) and Qwen2.5-7B (4-bit), zero-shot and 2-shot |

**Datasets:** CNN/DailyMail (news), SAMSum (chats), BillSum (US Congressional bills), each with 500 random test texts used at full length.
**Metrics:** ROUGE-1/2/L, BERTScore, NLI-based factual consistency (SummaC-style), novel n-grams, an LLM judge (SummEval criteria) and paired bootstrap significance tests.
**Fairness:** every method reads every text in full; only BART stops at 1,024 tokens, and is kept to measure what cutting costs.

## Repository

```
├── streamlit_app.py        # the interactive report (entry point)
├── app_pages/              # one file per page
├── lib/                    # data loading, charts, text content
├── config.py               # author details shown in the app (edit before publishing)
├── data/                   # all results: summaries, per-text scores, tables (built by scripts/build_data.py)
├── notebooks/              # the four Colab notebooks, with outputs
├── scripts/build_data.py   # turns the notebooks' exported results into data/
└── assets/                 # figures for this README
```

## Run the interactive report

Locally:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Online (free): push this repository to GitHub, sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub,
choose **Create app**, select the repository and `streamlit_app.py`, and deploy.

## Reproduce the experiments

Open the notebooks in Google Colab (*Runtime → Change runtime type → T4 GPU*) and run them in order:

| Notebook | Contents | Time on a T4 (rough) |
|---|---|---|
| `1_copying_methods.ipynb` | Data, all extractive methods, evaluation | 1–2 h |
| `2_LED_and_BART.ipynb` | BART-large-CNN; fine-tuning of BART-base and LED-base | 5–7 h |
| `3_Qwen_LLMs_and_final_comparison.ipynb` | Qwen2.5 3B/7B, LLM judge, comparison of everything | about 3 h |
| `4_export_results.ipynb` | Packs all results from Google Drive into one zip | minutes |

Results are saved to Google Drive after every step, so a disconnected session continues where it stopped.
To rebuild the report's data from your own run, unzip the export and run
`python scripts/build_data.py path/to/summarization_project_v4`.

## Data and licenses

- **CNN/DailyMail:** Hermann et al. (2015); See et al. (2017). Apache-2.0, as stated on the [dataset card](https://huggingface.co/datasets/abisee/cnn_dailymail).
- **SAMSum:** Gliwa et al. (2019). CC BY-NC-ND 4.0, non-commercial research use ([dataset card](https://huggingface.co/datasets/knkarthick/samsum)).
- **BillSum:** Kornilova & Eidelman (2019). CC0-1.0, as stated on the [dataset card](https://huggingface.co/datasets/FiscalNote/billsum).

The test texts in `data/` come from these datasets and remain under their original licenses; they are included for
non-commercial research and educational purposes. The code is released under the MIT License (see `LICENSE`).

## Citation

```bibtex
@misc{luhn2llms2026,
  author = {Your Name},
  title  = {From Luhn to LLMs: Text Summarization from 1958 to LLMs on a Single 16 GB GPU},
  year   = {2026},
  note   = {Course project, Natural Language Processing},
  url    = {https://github.com/your-username/from-luhn-to-llms}
}
```
