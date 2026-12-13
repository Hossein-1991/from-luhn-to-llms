"""Text content of the site: datasets, method groups and methods."""

TITLE = "From Luhn to LLMs"
SUBTITLE = "Text summarization from 1958 to today, compared on three datasets on a single 16 GB GPU"

DATASETS = {
    "cnn_dailymail": dict(
        name="CNN/DailyMail", domain="News articles",
        summary_style="3–4 bullet-point highlights written by the journalists",
        who="Journalists at CNN and the Daily Mail",
        citation="Hermann et al. (2015); non-anonymized version by See et al. (2017)",
        license="Apache-2.0 (as stated on the dataset's Hugging Face card)",
        hf="https://huggingface.co/datasets/abisee/cnn_dailymail",
        note="News is written as an 'inverted pyramid': the key facts come first. Most highlight words also "
             "appear in the article, so copying methods can do well.",
    ),
    "samsum": dict(
        name="SAMSum", domain="Messenger-style chats",
        summary_style="1–2 sentences in the third person",
        who="Linguists hired by Samsung R&D Institute Poland",
        citation="Gliwa et al. (2019)",
        license="CC BY-NC-ND 4.0, non-commercial research use",
        hf="https://huggingface.co/datasets/knkarthick/samsum",
        note="Chats are written in the first person ('I'll bring cookies'), summaries in the third person "
             "('Amanda will bring cookies'), so a good summary must be rewritten, not copied.",
    ),
    "billsum": dict(
        name="BillSum", domain="US Congressional bills",
        summary_style="A paragraph describing what the bill does",
        who="The Congressional Research Service",
        citation="Kornilova & Eidelman (2019)",
        license="CC0-1.0 (as stated on the dataset's Hugging Face card)",
        hf="https://huggingface.co/datasets/FiscalNote/billsum",
        note="Bills are long (up to about 3,000 words here) and start with titles and findings; what the "
             "bill actually does is spread across the whole text.",
    ),
}
DS_NAMES = {k: v["name"] for k, v in DATASETS.items()}

# Method groups, in the order they are shown everywhere. Colors are validated for colour-blind safety
# on adjacent bars (dataviz palette check); gray marks baselines and the dashed rule marks the upper bound.
GROUPS = {
    "Baseline": dict(color="#8a8a8a", shape="square"),
    "Statistical": dict(color="#257de0", shape="circle"),
    "Graph-based": dict(color="#f47230", shape="triangle-up"),
    "Neural extractive": dict(color="#00b894", shape="diamond"),
    "LED (reads the whole text)": dict(color="#008a17", shape="cross"),
    "LLM (Qwen2.5)": dict(color="#6a4ce2", shape="triangle-down"),
    "BART (reads 1,024 tokens)": dict(color="#ee7fac", shape="triangle-right"),
    "Human reference": dict(color="#191919", shape="triangle-left"),
    "Upper bound": dict(color="#666666", shape="wedge"),
}
ERA_TO_GROUP = {
    "Baseline": "Baseline", "Statistical": "Statistical", "Graph-based": "Graph-based",
    "Neural extractive": "Neural extractive", "Long-input transformer (LED)": "LED (reads the whole text)",
    "LLM": "LLM (Qwen2.5)", "BART (first 1,024 tokens)": "BART (reads 1,024 tokens)",
    "Reference": "Human reference",
}
EXTRACTIVE_GROUPS = ["Baseline", "Statistical", "Graph-based", "Neural extractive"]
ABSTRACTIVE_GROUPS = ["LED (reads the whole text)", "LLM (Qwen2.5)", "BART (reads 1,024 tokens)"]

# name in the data -> how it is shown, plus what it is
METHODS = {
    "Lead-k": dict(
        label="Lead-k", year="—", kind="extractive", where="Notebook 1, section 4",
        idea="Take the first k sentences of the text.",
        how=["k = 3 for CNN/DailyMail, 2 for SAMSum, and 4 for BillSum (the median number of sentences in "
             "the training-set bill summaries)."],
        why="Journalists put the key facts first, so on news this simple rule is famously hard to beat. "
            "Every other method has to clear it.",
        ref="Standard baseline (e.g. See et al., 2017)"),
    "Random-k": dict(
        label="Random-k", year="—", kind="extractive", where="Notebook 1, section 4",
        idea="Pick k random sentences, kept in their original order.",
        how=["Same k as Lead-k; fixed random seed."],
        why="The floor. The gap between Random and Lead shows how much a sentence's position matters.",
        ref="Standard baseline"),
    "Oracle (extractive)": dict(
        label="Oracle (upper bound)", year="—", kind="extractive", where="Notebook 1, section 4",
        idea="The copied summary with the highest possible ROUGE, found by looking at the human summary.",
        how=["Start with an empty summary.",
             "Try adding each sentence; score = average of ROUGE-1 and ROUGE-2 F1 against the human summary.",
             "Keep the sentence that raises the score most; repeat until k sentences or no improvement."],
        why="Not a real method (it needs the answer). It shows how far copying can go on each dataset, and "
            "its choices on training texts are the labels for the supervised extractor.",
        ref="Greedy oracle labels as in SummaRuNNer (Nallapati et al., 2017)"),
    "Luhn": dict(
        label="Luhn", year="1958", kind="extractive", where="Notebook 1, section 5",
        idea="Important words are the ones the author repeats; good sentences have them close together.",
        how=["Significant words: content words that occur more than once.",
             "In each sentence, find clusters of significant words at most 4 words apart.",
             "Cluster score = (significant words)² / cluster length; a sentence's score is its best cluster."],
        why="The first automatic summarizer (IBM).",
        ref="Luhn (1958), IBM Journal of Research and Development"),
    "LSA": dict(
        label="LSA", year="2001", kind="extractive", where="Notebook 1, section 5",
        idea="A text has a few hidden topics; pick the sentences that express the strongest ones.",
        how=["Build a word × sentence matrix.",
             "Singular value decomposition (SVD) finds topics and their strength.",
             "Score each sentence by how strongly it expresses the strongest topics."],
        why="Looks beyond single words to groups of words that occur together.",
        ref="Gong & Liu (2001); Steinberger & Ježek (2004)"),
    "SumBasic": dict(
        label="SumBasic", year="2005", kind="extractive", where="Notebook 1, section 5",
        idea="Frequent words matter, but the summary should not repeat itself.",
        how=["Word probability = frequency / total words; sentence score = average word probability.",
             "Pick the best sentence, then square the probabilities of its words so they count less.",
             "Repeat until k sentences."],
        why="A simple frequency model with a built-in penalty for redundancy.",
        ref="Nenkova & Vanderwende (2005)"),
    "KL-Sum": dict(
        label="KL-Sum", year="2009", kind="extractive", where="Notebook 1, section 5",
        idea="A good summary uses words in the same proportions as the whole text.",
        how=["Add sentences one at a time.",
             "Each time, choose the sentence that makes the summary's word distribution closest (smallest "
             "KL divergence) to the text's."],
        why="Turns 'representative' into a measurable distance between distributions.",
        ref="Haghighi & Vanderwende (2009)"),
    "TF-IDF": dict(
        label="TF-IDF", year="1988", kind="extractive", where="Notebook 1, section 5",
        idea="A word matters if it is frequent in this text but rare in texts in general.",
        how=["Learn IDF (inverse document frequency) from 2,000 training texts.",
             "Sentence score = sum over its words of log(1 + count in text) × IDF; pick the top k."],
        why="Classic term weighting. Known weakness: summing favours long sentences.",
        ref="Salton & Buckley (1988) term weighting; our implementation"),
    "LexRank": dict(
        label="LexRank", year="2004", kind="extractive", where="Notebook 1, section 6",
        idea="Sentences vote for similar sentences; the most 'central' ones win (PageRank).",
        how=["Similarity = cosine of TF-IDF vectors; links weaker than 0.1 are dropped.",
             "PageRank gives every sentence an importance score; pick the top k."],
        why="The first graph-based summarizer, using Google's PageRank idea.",
        ref="Erkan & Radev (2004)"),
    "TextRank (sumy)": dict(
        label="TextRank (sumy)", year="2004", kind="extractive", where="Notebook 1, section 6",
        idea="Same voting idea as LexRank with a word-overlap similarity.",
        how=["Similarity = shared words / (log length₁ + log length₂).",
             "PageRank; pick the top k."],
        why="The most widely used graph method.",
        ref="Mihalcea & Tarau (2004)"),
    "TextRank (ours)": dict(
        label="TextRank (ours)", year="2004", kind="extractive", where="Notebook 1, section 6",
        idea="TextRank written from scratch in about 15 lines of NumPy.",
        how=["TF-IDF vectors of length 1, so X·Xᵀ gives every pairwise cosine similarity at once.",
             "No self-votes (diagonal = 0); PageRank by power iteration until changes < 1e-8."],
        why="Shows the algorithm itself. It ties the library's LexRank on news (difference 0.0, p = 0.49).",
        ref="Mihalcea & Tarau (2004); Brin & Page (1998)"),
    "TextRank + MMR (ours)": dict(
        label="TextRank + MMR (ours)", year="1998", kind="extractive", where="Notebook 1, section 6",
        idea="Central sentences often say the same thing twice; penalize repetition.",
        how=["Pick sentences one by one with value = 0.7 × importance − 0.3 × similarity to the most "
             "similar sentence already chosen (Maximal Marginal Relevance)."],
        why="Balances importance and novelty. Gains are real on news (+1.5 ROUGE-L) and bills (+2.3).",
        ref="Carbonell & Goldstein (1998)"),
    "SBERT centroid": dict(
        label="SBERT centroid", year="2019", kind="extractive", where="Notebook 1, section 7",
        idea="Pick the sentences whose meaning is closest to the meaning of the whole text.",
        how=["Embed every sentence with Sentence-BERT (all-MiniLM-L6-v2, 384 numbers per sentence). "
             "Sentences longer than its 256-token limit are embedded in pieces and averaged, so no word is lost.",
             "Centroid = average vector; score = similarity to the centroid; select with MMR (0.8 / 0.2)."],
        why="Centrality based on meaning instead of word counts ('car' and 'vehicle' are similar).",
        ref="Reimers & Gurevych (2019)"),
    "Supervised extractive (BERTSum-style)": dict(
        label="Supervised extractor", year="2019", kind="extractive", where="Notebook 1, section 7",
        idea="Learn from human summaries which sentences to pick.",
        how=["Labels: the oracle's choices on 2,000 training texts (1 = in summary).",
             "Features: Sentence-BERT vector, similarity to the centroid, position, length.",
             "Logistic regression (balanced classes) predicts how likely each sentence is a summary sentence.",
             "Pick the most likely sentences, skipping any that shares a three-word sequence with one "
             "already chosen (trigram blocking)."],
        why="The bridge to modern methods: trained on data. On news it learned the lead bias by itself "
            "(63% of its picks are among the first three sentences).",
        ref="Light version of BERTSum (Liu & Lapata, 2019)"),
    "BART-large-CNN, ready-made": dict(
        label="BART-large-CNN (ready-made)", year="2020", kind="abstractive", where="Notebook 2, section 5",
        idea="Facebook's BART-large (406M parameters), fine-tuned on all 287,113 CNN/DailyMail articles.",
        how=["Encoder–decoder transformer that writes a new summary word by word (beam search, 4 beams).",
             "Reads at most 1,024 tokens (about 750 words); the rest of a longer text is cut."],
        why="A strong reference from the literature, used as-is on all three datasets.",
        ref="Lewis et al. (2020)"),
    "BART-base, trained by us": dict(
        label="BART-base (ours)", year="2020", kind="abstractive", where="Notebook 2, section 6",
        idea="BART-base (140M parameters) fine-tuned by us on each dataset.",
        how=["Same training texts and settings as LED-base (CNN 5,000 articles, SAMSum all 14,686 chats, "
             "BillSum 5,000 bills; 2–3 epochs, best epoch kept).",
             "Reads at most 1,024 tokens."],
        why="Half of the key experiment: identical to LED-base except for how much of the text it reads.",
        ref="Lewis et al. (2020)"),
    "LED-base, trained by us": dict(
        label="LED-base (ours)", year="2020", kind="abstractive", where="Notebook 2, section 6",
        idea="BART rebuilt for long documents: local attention lets it read 16,384 tokens.",
        how=["Starts from BART-base's weights; each word attends to its neighbours plus one global token.",
             "Fine-tuned by us on the same texts as BART-base, with no text cut; fp16 and gradient "
             "checkpointing keep it on a 16 GB GPU."],
        why="Reads every text in full, so comparing it with BART-base shows what reading everything buys.",
        ref="Beltagy, Peters & Cohan (2020), Longformer / LED"),
    "Qwen2.5-3B zero-shot": dict(
        label="Qwen2.5-3B zero-shot", year="2024", kind="abstractive", where="Notebook 3, section 5",
        idea="A 3-billion-parameter instruction-tuned LLM, asked to summarize with no training and no examples.",
        how=["fp16; greedy decoding; the prompt sets the summary length (60 words for news, 25 for chats, "
             "170 for bills).", "Reads up to 32,768 tokens, so every text is read in full."],
        why="Shows what a general-purpose LLM does without any task-specific training.",
        ref="Qwen Team (2024), Qwen2.5"),
    "Qwen2.5-7B zero-shot": dict(
        label="Qwen2.5-7B zero-shot", year="2024", kind="abstractive", where="Notebook 3, section 6",
        idea="The 7-billion-parameter version, loaded in 4-bit so it fits a 16 GB GPU.",
        how=["Same prompts and settings as the 3B model."],
        why="Does a bigger model help?",
        ref="Qwen Team (2024), Qwen2.5"),
    "Qwen2.5-3B 2-shot": dict(
        label="Qwen2.5-3B 2-shot", year="2024", kind="abstractive", where="Notebook 3, section 5",
        idea="The 3B model with two solved example chats in the prompt.",
        how=["Only on SAMSum: news articles and bills are too long to add examples."],
        why="Do examples teach the model the expected summary style?",
        ref="In-context learning (Brown et al., 2020)"),
    "Qwen2.5-7B 2-shot": dict(
        label="Qwen2.5-7B 2-shot", year="2024", kind="abstractive", where="Notebook 3, section 6",
        idea="The 7B model with two solved example chats in the prompt.",
        how=["Only on SAMSum."],
        why="The best LLM configuration in this study.",
        ref="In-context learning (Brown et al., 2020)"),
    "Reference (human)": dict(
        label="Human reference", year="—", kind="—", where="—",
        idea="The human-written summary that every method is compared with.", how=[], why="", ref=""),
}

METRICS = {
    "ROUGE-1": "Share of single words in common with the human summary (F1, with stemming). The standard metric.",
    "ROUGE-2": "Share of word pairs in common with the human summary.",
    "ROUGE-L": "Longest common word sequence with the human summary (ROUGE-Lsum, the usual variant for "
               "multi-sentence summaries).",
    "BERTScore": "Similarity of meaning to the human summary, using RoBERTa-large embeddings; rescaled so "
                 "that about 0 means unrelated text. Gives credit for paraphrases that ROUGE misses.",
    "NLI consistency": "A fact-checker model (bart-large-mnli) estimates, for each summary sentence, the "
                       "probability that the source supports it (0–100). Measured on the first 100 texts "
                       "(50 for bills).",
    "novel bigrams %": "Share of the summary's word pairs that do not appear in the source: how much new "
                       "wording it uses.",
}
METRIC_COLS = {"ROUGE-1": "rouge1", "ROUGE-2": "rouge2", "ROUGE-L": "rougeLsum", "BERTScore": "bertscore",
               "NLI consistency": "nli"}

REFERENCES = [
    "Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The Long-Document Transformer. arXiv:2004.05150.",
    "Brin, S., & Page, L. (1998). The anatomy of a large-scale hypertextual web search engine. WWW.",
    "Carbonell, J., & Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. SIGIR.",
    "Erkan, G., & Radev, D. R. (2004). LexRank: Graph-based lexical centrality as salience in text summarization. JAIR.",
    "Fabbri, A. R., et al. (2021). SummEval: Re-evaluating summarization evaluation. TACL.",
    "Gliwa, B., Mochol, I., Biesek, M., & Wawer, A. (2019). SAMSum Corpus: A human-annotated dialogue dataset for abstractive summarization. Workshop on New Frontiers in Summarization.",
    "Gong, Y., & Liu, X. (2001). Generic text summarization using relevance measure and latent semantic analysis. SIGIR.",
    "Haghighi, A., & Vanderwende, L. (2009). Exploring content models for multi-document summarization. NAACL.",
    "Hermann, K. M., et al. (2015). Teaching machines to read and comprehend. NeurIPS.",
    "Kornilova, A., & Eidelman, V. (2019). BillSum: A corpus for automatic summarization of US legislation. Workshop on New Frontiers in Summarization.",
    "Laban, P., Schnabel, T., Bennett, P. N., & Hearst, M. A. (2022). SummaC: Re-visiting NLI-based models for inconsistency detection in summarization. TACL.",
    "Lewis, M., et al. (2020). BART: Denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. ACL.",
    "Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. Text Summarization Branches Out.",
    "Liu, Y., & Lapata, M. (2019). Text summarization with pretrained encoders. EMNLP.",
    "Luhn, H. P. (1958). The automatic creation of literature abstracts. IBM Journal of Research and Development.",
    "Mihalcea, R., & Tarau, P. (2004). TextRank: Bringing order into texts. EMNLP.",
    "Nallapati, R., Zhai, F., & Zhou, B. (2017). SummaRuNNer: A recurrent neural network based sequence model for extractive summarization of documents. AAAI.",
    "Nenkova, A., & Vanderwende, L. (2005). The impact of frequency on summarization. Microsoft Research Technical Report.",
    "Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.",
    "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. EMNLP.",
    "Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. Information Processing & Management.",
    "See, A., Liu, P. J., & Manning, C. D. (2017). Get to the point: Summarization with pointer-generator networks. ACL.",
    "Steinberger, J., & Ježek, K. (2004). Using latent semantic analysis in text summarization and summary evaluation. ISIM.",
    "Zhang, T., et al. (2020). BERTScore: Evaluating text generation with BERT. ICLR.",
]
