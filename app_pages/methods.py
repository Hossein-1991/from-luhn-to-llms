"""Methods page: what each of the 18 systems does, and why it is in the study.

Everything this page shows is made in this file, in this order:
  1. Text about each method
  2. Loading the data      data/results.csv (only to know which methods exist and their groups)
  3. The page itself
Names and groups shared by all pages come from shared.py.
"""
import os

import pandas as pd
import streamlit as st

from shared import DATASET_NAMES, ERA_TO_GROUP, GROUPS, METHOD_LABELS

# ---------------------------------------------------------------------------------------------------------------
# 1. Text about each method
# ---------------------------------------------------------------------------------------------------------------
# Method name in the data files -> its year, type, idea, steps, why it is here, reference, notebook section
# and, if it uses a model from Hugging Face, that model's name there (hf).
# The name shown on the site comes from shared.py.
METHODS = {
    "Lead-k": dict(
        year="—", kind="extractive", where="Notebook 1, section 4",
        idea="Take the first k sentences of the text.",
        how=["k = 3 for CNN/DailyMail, 2 for SAMSum, and 4 for BillSum (the median number of sentences in "
             "the training-set bill summaries)."],
        why="Journalists put the key facts first, so on news this simple rule is famously hard to beat. "
            "Every other method has to clear it.",
        ref="Standard baseline (e.g. See et al., 2017)"),
    "Random-k": dict(
        year="—", kind="extractive", where="Notebook 1, section 4",
        idea="Pick k random sentences, kept in their original order.",
        how=["Same k as Lead-k; fixed random seed."],
        why="The floor. The gap between Random and Lead shows how much a sentence's position matters.",
        ref="Standard baseline"),
    "Oracle (extractive)": dict(
        year="—", kind="extractive", where="Notebook 1, section 4",
        idea="The copied summary with the highest possible ROUGE, found by looking at the human summary.",
        how=["Start with an empty summary.",
             "Try adding each sentence; score = average of ROUGE-1 and ROUGE-2 F1 against the human summary.",
             "Keep the sentence that raises the score most; repeat until k sentences or no improvement."],
        why="Not a real method (it needs the answer). It shows how far copying can go on each dataset, and "
            "its choices on training texts are the labels for the supervised extractor.",
        ref="Greedy oracle labels as in SummaRuNNer (Nallapati et al., 2017)"),
    "Luhn": dict(
        year="1958", kind="extractive", where="Notebook 1, section 5",
        idea="Important words are the ones the author repeats; good sentences have them close together.",
        how=["Significant words: content words that occur more than once.",
             "In each sentence, find clusters of significant words at most 4 words apart.",
             "Cluster score = (significant words)² / cluster length; a sentence's score is its best cluster."],
        why="The first automatic summarizer (IBM).",
        ref="Luhn (1958), IBM Journal of Research and Development"),
    "LSA": dict(
        year="2001", kind="extractive", where="Notebook 1, section 5",
        idea="A text has a few hidden topics; pick the sentences that express the strongest ones.",
        how=["Build a word × sentence matrix.",
             "Singular value decomposition (SVD) finds topics and their strength.",
             "Score each sentence by how strongly it expresses the strongest topics."],
        why="Looks beyond single words to groups of words that occur together.",
        ref="Gong & Liu (2001); Steinberger & Ježek (2004)"),
    "SumBasic": dict(
        year="2005", kind="extractive", where="Notebook 1, section 5",
        idea="Frequent words matter, but the summary should not repeat itself.",
        how=["Word probability = frequency / total words; sentence score = average word probability.",
             "Pick the best sentence, then square the probabilities of its words so they count less.",
             "Repeat until k sentences."],
        why="A simple frequency model with a built-in penalty for redundancy.",
        ref="Nenkova & Vanderwende (2005)"),
    "KL-Sum": dict(
        year="2009", kind="extractive", where="Notebook 1, section 5",
        idea="A good summary uses words in the same proportions as the whole text.",
        how=["Add sentences one at a time.",
             "Each time, choose the sentence that makes the summary's word distribution closest (smallest "
             "KL divergence) to the text's."],
        why="Turns 'representative' into a measurable distance between distributions.",
        ref="Haghighi & Vanderwende (2009)"),
    "TF-IDF": dict(
        year="1988", kind="extractive", where="Notebook 1, section 5",
        idea="A word matters if it is frequent in this text but rare in texts in general.",
        how=["Learn IDF (inverse document frequency) from 2,000 training texts.",
             "Sentence score = sum over its words of log(1 + count in text) × IDF; pick the top k."],
        why="Classic term weighting. Known weakness: summing favours long sentences.",
        ref="Salton & Buckley (1988) term weighting; our implementation"),
    "LexRank": dict(
        year="2004", kind="extractive", where="Notebook 1, section 6",
        idea="Sentences vote for similar sentences; the most 'central' ones win (PageRank).",
        how=["Similarity = cosine of TF-IDF vectors; links weaker than 0.1 are dropped.",
             "PageRank gives every sentence an importance score; pick the top k."],
        why="The first graph-based summarizer, using Google's PageRank idea.",
        ref="Erkan & Radev (2004)"),
    "TextRank (sumy)": dict(
        year="2004", kind="extractive", where="Notebook 1, section 6",
        idea="Same voting idea as LexRank with a word-overlap similarity.",
        how=["Similarity = shared words / (log length₁ + log length₂).",
             "PageRank; pick the top k."],
        why="The most widely used graph method.",
        ref="Mihalcea & Tarau (2004)"),
    "SBERT centroid": dict(
        year="2019", kind="extractive", where="Notebook 1, section 7",
        idea="Pick the sentences whose meaning is closest to the meaning of the whole text.",
        how=["Embed every sentence with Sentence-BERT (all-MiniLM-L6-v2, 384 numbers per sentence). "
             "Sentences longer than its 256-token limit are embedded in pieces and averaged, so no word is lost.",
             "Centroid = average vector; score = similarity to the centroid; select with MMR (0.8 / 0.2)."],
        why="Centrality based on meaning instead of word counts ('car' and 'vehicle' are similar).",
        ref="Centroid-based summarization (Radev et al., 2004) with Sentence-BERT vectors (Reimers & Gurevych, 2019); selection with MMR (Carbonell & Goldstein, 1998)",
        hf="sentence-transformers/all-MiniLM-L6-v2"),
    "Supervised extractive (BERTSum-style)": dict(
        year="2019", kind="extractive", where="Notebook 1, section 7",
        idea="Learn from human summaries which sentences to pick.",
        how=["Labels: the oracle's choices on 2,000 training texts (1 = in summary).",
             "Features: Sentence-BERT vector, similarity to the centroid, position, length.",
             "Logistic regression (balanced classes) predicts how likely each sentence is a summary sentence.",
             "Pick the most likely sentences, skipping any that shares a three-word sequence with one "
             "already chosen (trigram blocking)."],
        why="The bridge to modern methods: trained on data. On news it learned the lead bias by itself "
            "(63% of its picks are among the first three sentences).",
        ref="Trainable sentence classifier (Kupiec et al., 1995); oracle labels as in SummaRuNNer (Nallapati et al., 2017); trigram blocking as in BERTSum (Liu & Lapata, 2019)",
        hf="sentence-transformers/all-MiniLM-L6-v2"),
    "BART-large-CNN, ready-made": dict(
        year="2020", kind="abstractive", where="Notebook 2, section 5",
        idea="Facebook's BART-large (406M parameters), fine-tuned on all 287,113 CNN/DailyMail articles.",
        how=["Encoder–decoder transformer that writes a new summary word by word (beam search, 4 beams).",
             "Reads at most 1,024 tokens (about 750 words); the rest of a longer text is cut."],
        why="A strong reference from the literature, used as-is on all three datasets.",
        ref="Lewis et al. (2020)",
        hf="facebook/bart-large-cnn"),
    "BART-base, trained by us": dict(
        year="2020", kind="abstractive", where="Notebook 2, section 6",
        idea="BART-base (140M parameters) fine-tuned by us on each dataset.",
        how=["Same training texts and settings as LED-base (CNN 5,000 articles, SAMSum all 14,686 chats, "
             "BillSum 5,000 bills; 2–3 epochs, best epoch kept).",
             "Reads at most 1,024 tokens."],
        why="Half of the key experiment: identical to LED-base except for how much of the text it reads.",
        ref="Lewis et al. (2020)",
        hf="facebook/bart-base"),
    "LED-base, trained by us": dict(
        year="2020", kind="abstractive", where="Notebook 2, section 6",
        idea="BART rebuilt for long documents: local attention lets it read 16,384 tokens.",
        how=["Starts from BART-base's weights; each word attends to its neighbours plus one global token.",
             "Fine-tuned by us on the same texts as BART-base, with no text cut; fp16 and gradient "
             "checkpointing keep it on a 16 GB GPU."],
        why="Reads every text in full, so comparing it with BART-base shows what reading everything buys.",
        ref="Beltagy, Peters & Cohan (2020), Longformer / LED",
        hf="allenai/led-base-16384"),
    "Qwen2.5-3B zero-shot": dict(
        year="2024", kind="abstractive", where="Notebook 3, section 5",
        idea="A 3-billion-parameter instruction-tuned LLM, asked to summarize with no training and no examples.",
        how=["fp16; greedy decoding; the prompt sets the summary length (60 words for news, 25 for chats, "
             "170 for bills).", "Reads up to 32,768 tokens, so every text is read in full."],
        why="Shows what a general-purpose LLM does without any task-specific training.",
        ref="Qwen Team (2024), Qwen2.5",
        hf="Qwen/Qwen2.5-3B-Instruct"),
    "Qwen2.5-7B zero-shot": dict(
        year="2024", kind="abstractive", where="Notebook 3, section 6",
        idea="The 7-billion-parameter version, loaded in 4-bit so it fits a 16 GB GPU.",
        how=["Same prompts and settings as the 3B model."],
        why="Does a bigger model help?",
        ref="Qwen Team (2024), Qwen2.5; 4-bit NF4 loading (Dettmers et al., 2023)",
        hf="Qwen/Qwen2.5-7B-Instruct"),
    "Qwen2.5-3B 2-shot": dict(
        year="2024", kind="abstractive", where="Notebook 3, section 5",
        idea="The 3B model with two solved example chats in the prompt.",
        how=["Before the real chat, the prompt shows two solved examples: short chats (30–120 words) from the "
             "SAMSum training set with their human summaries, the same two for every test chat.",
             "The model is not trained on them; it only sees them in the prompt.",
             "Only on SAMSum: news articles and bills are too long to add examples."],
        why="Do examples teach the model the expected summary style?",
        ref="Qwen Team (2024), Qwen2.5; in-context learning (Brown et al., 2020)",
        hf="Qwen/Qwen2.5-3B-Instruct"),
    "Qwen2.5-7B 2-shot": dict(
        year="2024", kind="abstractive", where="Notebook 3, section 6",
        idea="The 7B model with two solved example chats in the prompt.",
        how=["The same prompt and the same two example chats as the 3B model.", "Only on SAMSum."],
        why="The best LLM configuration in this study.",
        ref="Qwen Team (2024), Qwen2.5; in-context learning (Brown et al., 2020); 4-bit NF4 loading (Dettmers et al., 2023)",
        hf="Qwen/Qwen2.5-7B-Instruct"),
}

# ---------------------------------------------------------------------------------------------------------------
# 2. Loading the data
# ---------------------------------------------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------------------------------------------
# 3. The page
# ---------------------------------------------------------------------------------------------------------------
st.title("Methods")
st.markdown("""
Every method answers the same question, *"what are the most important points of this text?"*, in one of two
ways:

- **Extractive** methods **copy** sentences from the text. They split the text into sentences, give each
  sentence a score, and keep the best *k*. They can never invent a fact, but they also cannot rephrase.
- **Abstractive** models **write** a new summary word by word, like a person would. They can paraphrase and
  combine information, but they can also get facts wrong.

The abstractive models learn the task in one of three ways:

| How the model learns the task | Models | Is the model itself changed? |
|---|---|---|
| **Fine-tuned by us:** trained on thousands of texts with their human summaries, a separate copy for each dataset | BART-base, LED-base | Yes |
| **Ready-made:** already fine-tuned on news by Facebook, used as it comes on all three datasets | BART-large-CNN | No |
| **Prompted (LLMs):** only given an instruction (zero-shot, all datasets), or an instruction plus two solved example chats (2-shot, SAMSum only) | Qwen2.5-3B, Qwen2.5-7B | No |

The systems are grouped by idea, from the 1950s to 2024.
""")

res = load_results()
methods = res[~res.method.isin([REFERENCE])][["method", "group", "group_rank"]].drop_duplicates("method")
methods["year"] = pd.to_numeric(methods["method"].map(lambda m: METHODS[m]["year"]), errors="coerce").fillna(0)
methods = methods.sort_values(["group_rank", "year", "method"])

timeline = pd.DataFrame([{"Year": METHODS[m]["year"], "Method": label(m), "Group": g,
                          "Type": METHODS[m]["kind"], "Idea": METHODS[m]["idea"]}
                         for m, g in zip(methods.method, methods.group)])
timeline["sort"] = pd.to_numeric(timeline["Year"], errors="coerce").fillna(0)
st.subheader("At a glance")
# Every column is made as wide as its longest text (about 8 pixels per character), so nothing is cut off;
# when the table is wider than the page, it gets a horizontal scroll bar.
table = timeline.sort_values(["sort", "Method"]).drop(columns="sort")
widths = {col: 8 * max(len(col), int(table[col].str.len().max())) + 24 for col in table.columns}
st.dataframe(table, hide_index=True,
             column_config={col: st.column_config.TextColumn(width=w) for col, w in widths.items()})

for group in GROUPS:
    in_group = methods[methods.group == group]["method"].tolist()
    if not in_group:
        continue
    st.subheader(group)
    for m in in_group:
        info = METHODS[m]
        with st.expander(f"**{label(m)}** ({info['year']}): {info['idea']}"):
            if info["how"]:
                st.markdown("**How it works**\n" + "\n".join(f"{i}. {step}" for i, step in enumerate(info["how"], 1)))
            if info["why"]:
                st.markdown(f"**Why it is here:** {info['why']}")
            # The Hugging Face page of the model the method uses, if it uses one
            hf = f" · Hugging Face: [{info['hf']}](https://huggingface.co/{info['hf']})" if info.get("hf") else ""
            st.caption(f"Reference: {info['ref']} · Code: {info['where']}{hf}")

st.subheader("The shared idea behind graph-based methods")
st.markdown("""
LexRank and TextRank treat sentences as people voting for each other. Each sentence is a node, two sentences
are linked by how similar they are, and **PageRank** (Google's original ranking algorithm) gives every
sentence an importance score: a sentence is important if it is similar to many other important sentences.
In one line, PageRank repeats
""")
st.latex(r"r \leftarrow \frac{1-d}{n} + d\,P^{\top} r, \qquad d = 0.85")
st.markdown("until the scores stop changing, where *P* holds the similarities, normalized so that each row "
            "sums to 1.")
