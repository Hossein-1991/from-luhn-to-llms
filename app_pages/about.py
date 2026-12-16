import streamlit as st

import config
from lib.content import DATASETS, REFERENCES, TITLE

st.title("About and reproduce")

st.subheader(config.AUTHOR)
st.markdown("  \n".join(x for x in [", ".join(x for x in [config.ROLE, config.AFFILIATION] if x),
                                     config.PROJECT_CONTEXT] if x))
links = {k: v for k, v in config.LINKS.items() if v}
if config.REPO_URL:
    links = {"Code on GitHub": config.REPO_URL, **links}
email = getattr(config, "EMAIL", "")
if email:
    links["Email"] = f"mailto:{email}"
if links:
    cols = st.columns(len(links))
    for col, (name, url) in zip(cols, links.items()):
        col.link_button(name, url, width="stretch")

st.subheader("Abstract")
st.markdown("""
This project compares 20 text summarization systems, from Luhn's word-frequency method (1958) through
graph-based ranking, Sentence-BERT and a supervised BERTSum-style extractor to fine-tuned transformers (BART,
LED) and instruction-tuned LLMs (Qwen2.5 3B and 7B), on three benchmarks of very different texts: news
(CNN/DailyMail), chats (SAMSum) and US bills (BillSum). Every system ran on a 16 GB GPU and, apart from BART, read
every text in full. Copying the first sentences is as good as most models on news, but chats require rewriting:
fine-tuned models score about 16 ROUGE-1 points above the best copying method there. In a controlled
comparison, the long-input LED beats an otherwise identical BART on long bills, and its advantage grows as BART
reads less of each bill. Small fine-tuned models beat a 7B LLM on chats and bills, and rewriting comes at a cost
in faithfulness that current automatic checkers measure only imperfectly.
""")

st.subheader("Reproduce the study")
st.markdown("""
Everything runs in Google Colab on a free T4 GPU (an L4 or A100 just runs faster). The notebooks are in the
repository's `notebooks/` folder; run them in order, with the same settings:

| Notebook | Contents | Time on a T4 (rough) |
|---|---|---|
| `1_copying_methods.ipynb` | Data, all extractive methods, evaluation | 1–2 h |
| `2_LED_and_BART.ipynb` | BART-large-CNN, fine-tuning of BART-base and LED-base | 5–7 h |
| `3_Qwen_LLMs_and_final_comparison.ipynb` | Qwen2.5 3B/7B, LLM judge, comparison of all notebooks | about 3 h |
| `4_export_results.ipynb` | Packs all results from Google Drive into one zip | minutes |

Results are saved to Google Drive after every step, so a disconnected session resumes where it stopped.
To rebuild this site's data from your own run: `python scripts/build_data.py path/to/summarization_project_v4`.
""")

st.subheader("Cite this work")
key = (config.AUTHOR.split()[-1].lower() if config.AUTHOR.split() else "author") + str(config.YEAR)
st.code(f"""@misc{{{key}luhn2llms,
  author = {{{config.AUTHOR}}},
  title  = {{{TITLE}: Text Summarization from 1958 to LLMs on a Single 16 GB GPU}},
  year   = {{{config.YEAR}}},
  note   = {{{config.PROJECT_CONTEXT}{', ' + config.AFFILIATION if config.AFFILIATION else ''}}},
  url    = {{{config.REPO_URL or 'https://github.com/your-username/from-luhn-to-llms'}}}
}}""", language="bibtex")

st.subheader("Limitations")
st.markdown("""
- 500 test texts per dataset (not the full test sets), to keep LLM runs feasible on one GPU. Bootstrap tests
  account for this sampling.
- Fine-tuned models were trained on subsets (5,000 news articles and 5,000 bills) for a few epochs; more data
  would likely raise their scores.
- Faithfulness is measured automatically (NLI on 100 texts, 50 for bills; an LLM judge on 30). Both checkers have
  clear weaknesses, and no human evaluation was done.
- The LLMs were used with simple prompts and greedy decoding; prompt engineering could change their results.
""")

st.subheader("Data and licenses")
st.markdown("\n".join(f"- **{d['name']}:** {d['citation']}. License: {d['license']}. [Dataset card]({d['hf']})"
                      for d in DATASETS.values()))
st.markdown("Texts shown on this site come from these datasets' test sets and remain under their original "
            "licenses; they are shown for non-commercial research and educational purposes. The code is MIT-licensed.")

st.subheader("Built with")
st.markdown("PyTorch, Hugging Face Transformers and Datasets, sumy, Sentence-Transformers, scikit-learn, "
            "rouge-score, bert-score, bitsandbytes, pandas, Altair and Streamlit.")

with st.expander("References"):
    st.markdown("\n".join(f"- {r}" for r in REFERENCES))
