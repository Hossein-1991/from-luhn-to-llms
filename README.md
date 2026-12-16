# From Luhn to LLMs

**Text summarization from 1958 to today, compared on three datasets on a single 16 GB GPU.**

20 summarization systems, from Luhn's word-frequency method (1958) to fine-tuned transformers and
instruction-tuned LLMs, evaluated on the same 1,500 test texts from three very different domains:
news, chats and US bills. Everything runs on a free Google Colab T4 GPU.

**Interactive report:** https://from-luhn-to-llms-ikfqvyumgwzbu8fvvm8gmc.streamlit.app/

![Best method of each group](assets/best_of_each_group.png)

## Research questions

1. **What can you train and test on a single free 16 GB T4 GPU?** How far does each generation of
   summarization methods get within that limit, and what does it cost in memory and time?
2. **When is it enough to copy sentences, and when does a model need to write its own summary?**
   Extractive methods pick the most important sentences from the text; abstractive models write new
   sentences. On which kinds of text does writing pay off?
3. **Does reading the whole text matter for long documents?**
4. **Can a general-purpose LLM, used without any training, compete with small models trained on the task?**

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

## Code map

```
from-luhn-to-llms/
├── streamlit_app.py          # starts the site: the menu, i.e. which pages exist, their order, titles and icons
├── app_pages/                # one file per page; each file holds ALL the code of its page
│   ├── home.py               #   Home: research questions, key findings, best method of each group (bar chart)
│   ├── datasets.py           #   Datasets: dataset descriptions, text-length histograms, an example chat
│   ├── methods.py            #   Methods: what each of the 20 systems does, and why it is in the study
│   ├── setup.py              #   Setup and evaluation: the 16 GB rule, settings, LLM prompts, metrics
│   ├── leaderboard.py        #   Leaderboard: bar chart per metric, full score table, ROUGE vs BERTScore
│   ├── long_texts.py         #   Long texts: LED vs BART, results by text length, training cost, GPU memory
│   ├── faithfulness.py       #   Faithfulness: NLI fact-checker scores, two examples, LLM judge
│   ├── compare.py            #   Compare two methods: paired bootstrap test, text-by-text scatter plot
│   ├── examples.py           #   Example browser: any test text with every method's summary
│   └── about.py              #   About: abstract, how to reproduce, citation, limitations, licenses, references
├── shared.py                 # names and colours used on several pages (datasets, methods, groups); no code
├── config.py                 # your name, role, university and links, shown on Home and About
├── .streamlit/config.toml    # the site's theme (light mode, colours)
├── requirements.txt          # Python packages that Streamlit Cloud installs
├── data/                     # all results the site reads (built by scripts/build_data.py)
├── scripts/build_data.py     # turns the notebooks' exported results into the files in data/
├── notebooks/                # the four Colab notebooks, with their outputs
└── assets/                   # the two figures shown in this README
```

### Inside each page file

Every file in `app_pages/` is complete on its own and follows the same order, from top to bottom:

1. **Description:** what the page shows and which files in `data/` it reads.
2. **Text:** longer text the page needs, for example the dataset descriptions in `datasets.py` or the method
   descriptions in `methods.py`.
3. **Loading the data:** functions that read files from `data/`. They are cached, so each file is read only once.
4. **Calculations:** for example the best method of each group, or the paired bootstrap test.
5. **Charts:** functions that build the page's Altair charts, plus `finish()` and `show()`, which give every
   chart the same look. Pages with charts each have their own copy of these two, so to change the look of all
   charts (for example the font), change it in each of those pages.
6. **The page:** the Streamlit commands that put everything on screen, in the order you see it.

To find the code behind something on the site, open that page's file and search for a few words of the text
you see.

### Which page reads which data file

| File in `data/` | What it contains | Read by |
|---|---|---|
| `results.csv` | Average scores, one row per dataset and method | home, methods, leaderboard, faithfulness, compare |
| `summaries.parquet` | Every summary of every method, with its scores (31,000 rows) | long_texts, faithfulness, compare, examples |
| `texts.parquet` | The 1,500 test texts, their human summaries and word counts | datasets, faithfulness, examples |
| `dataset_statistics.csv` | Dataset sizes and lengths | datasets |
| `reading_check.csv` | How many texts each method had to cut | long_texts |
| `length_tables.csv` | ROUGE-1 by text-length group | long_texts |
| `training_logs.csv` | BART and LED training: loss per epoch, time, memory | long_texts |
| `gpu_memory.csv` | Peak GPU memory of every notebook step | home, long_texts |
| `llm_judge.csv` | Ratings by the Qwen2.5-7B judge | faithfulness |
| `sentence_positions.csv` | Where in the text extractive methods pick sentences | not shown on the site |

### Where to make common changes

| To change… | Edit |
|---|---|
| The text, a table or a chart on one page | That page's file in `app_pages/` |
| The name of a dataset or method, or the colour of a group, everywhere | `shared.py` |
| Your name, role, university or links | `config.py` |
| The order or titles of the pages in the menu | `streamlit_app.py` |
| The site's colours and theme | `.streamlit/config.toml` |
| Add a page | Create a file in `app_pages/` and add one `st.Page(...)` line to `streamlit_app.py` |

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
  author = {Hossein Salahshoor Gavalan},
  title  = {From Luhn to LLMs: Text Summarization from 1958 to LLMs on a Single 16 GB GPU},
  year   = {2026},
  note   = {Course project, Natural Language Processing},
  url    = {https://github.com/Hossein-1991/from-luhn-to-llms}
}
```
