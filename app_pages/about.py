"""About page: who made this, the abstract, how to reproduce the study, how to cite it, limitations,
data licenses and references.

Everything this page shows is made in this file. Your name, links and repository address come from
config.py. It reads no data files.
"""
import streamlit as st

import config

# Where each dataset comes from and its license (shown under "Data and licenses")
DATA_SOURCES = [
    "- **CNN/DailyMail:** Hermann et al. (2015); non-anonymized version by See et al. (2017). License: Apache-2.0 (as stated on the dataset's Hugging Face card). [Dataset card](https://huggingface.co/datasets/abisee/cnn_dailymail)",
    "- **SAMSum:** Gliwa et al. (2019). License: CC BY-NC-ND 4.0, non-commercial research use. [Dataset card](https://huggingface.co/datasets/knkarthick/samsum)",
    "- **BillSum:** Kornilova & Eidelman (2019). License: CC0-1.0 (as stated on the dataset's Hugging Face card). [Dataset card](https://huggingface.co/datasets/FiscalNote/billsum)",
]

# Shown under "References" at the bottom of the page
REFERENCES = [
    "Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The Long-Document Transformer. arXiv:2004.05150.",
    "Brin, S., & Page, L. (1998). The anatomy of a large-scale hypertextual web search engine. WWW.",
    "Brown, T. B., et al. (2020). Language models are few-shot learners. NeurIPS.",
    "Carbonell, J., & Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. SIGIR.",
    "Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. NeurIPS.",
    "Erkan, G., & Radev, D. R. (2004). LexRank: Graph-based lexical centrality as salience in text summarization. JAIR.",
    "Fabbri, A. R., et al. (2021). SummEval: Re-evaluating summarization evaluation. TACL.",
    "Gliwa, B., Mochol, I., Biesek, M., & Wawer, A. (2019). SAMSum Corpus: A human-annotated dialogue dataset for abstractive summarization. Workshop on New Frontiers in Summarization.",
    "Gong, Y., & Liu, X. (2001). Generic text summarization using relevance measure and latent semantic analysis. SIGIR.",
    "Haghighi, A., & Vanderwende, L. (2009). Exploring content models for multi-document summarization. NAACL.",
    "Hermann, K. M., et al. (2015). Teaching machines to read and comprehend. NeurIPS.",
    "Kornilova, A., & Eidelman, V. (2019). BillSum: A corpus for automatic summarization of US legislation. Workshop on New Frontiers in Summarization.",
    "Kupiec, J., Pedersen, J., & Chen, F. (1995). A trainable document summarizer. SIGIR.",
    "Laban, P., Schnabel, T., Bennett, P. N., & Hearst, M. A. (2022). SummaC: Re-visiting NLI-based models for inconsistency detection in summarization. TACL.",
    "Lewis, M., et al. (2020). BART: Denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. ACL.",
    "Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. Text Summarization Branches Out.",
    "Liu, Y., & Lapata, M. (2019). Text summarization with pretrained encoders. EMNLP.",
    "Luhn, H. P. (1958). The automatic creation of literature abstracts. IBM Journal of Research and Development.",
    "Mihalcea, R., & Tarau, P. (2004). TextRank: Bringing order into texts. EMNLP.",
    "Nallapati, R., Zhai, F., & Zhou, B. (2017). SummaRuNNer: A recurrent neural network based sequence model for extractive summarization of documents. AAAI.",
    "Nenkova, A., & Vanderwende, L. (2005). The impact of frequency on summarization. Microsoft Research Technical Report.",
    "Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.",
    "Radev, D. R., Jing, H., Styś, M., & Tam, D. (2004). Centroid-based summarization of multiple documents. Information Processing & Management.",
    "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. EMNLP.",
    "Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. Information Processing & Management.",
    "See, A., Liu, P. J., & Manning, C. D. (2017). Get to the point: Summarization with pointer-generator networks. ACL.",
    "Steinberger, J., & Ježek, K. (2004). Using latent semantic analysis in text summarization and summary evaluation. ISIM.",
    "Zhang, T., et al. (2020). BERTScore: Evaluating text generation with BERT. ICLR.",
]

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
This project compares 18 text summarization systems, from Luhn's word-frequency method (1958) through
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

Notebook 1 also runs two versions of TextRank that were written for this project. They are left out of the comparison, which includes only established methods.

Results are saved to Google Drive after every step, so a disconnected session resumes where it stopped.
To rebuild this site's data from your own run: `python scripts/build_data.py path/to/summarization_project_v4`.
""")

st.subheader("Cite this work")
key = (config.AUTHOR.split()[-1].lower() if config.AUTHOR.split() else "author") + str(config.YEAR)
st.code(f"""@misc{{{key}luhn2llms,
  author = {{{config.AUTHOR}}},
  title  = {{From Luhn to LLMs: Text Summarization from 1958 to LLMs on a Single 16 GB GPU}},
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
st.markdown("\n".join(DATA_SOURCES))
st.markdown("Texts shown on this site come from these datasets' test sets and remain under their original "
            "licenses; they are shown for non-commercial research and educational purposes. The code is MIT-licensed.")

st.subheader("Built with")
st.markdown("PyTorch, Hugging Face Transformers and Datasets, sumy, Sentence-Transformers, scikit-learn, "
            "rouge-score, bert-score, bitsandbytes, pandas, Altair and Streamlit.")

with st.expander("References"):
    st.markdown("\n".join(f"- {r}" for r in REFERENCES))
