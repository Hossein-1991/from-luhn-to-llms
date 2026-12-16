"""Names and colours used on several pages.

They are kept in this one file so that a dataset, a method or a group has the same name and the same colour on
every page. There is no code here: everything a page does is in its own file in app_pages/.
"""

# Dataset id in the data files -> name shown on the site
DATASET_NAMES = {
    "cnn_dailymail": "CNN/DailyMail",
    "samsum": "SAMSum",
    "billsum": "BillSum",
}

# Method name in the data files -> name shown on the site
METHOD_LABELS = {
    "Lead-k": "Lead-k",
    "Random-k": "Random-k",
    "Oracle (extractive)": "Oracle (upper bound)",
    "Luhn": "Luhn",
    "LSA": "LSA",
    "SumBasic": "SumBasic",
    "KL-Sum": "KL-Sum",
    "TF-IDF": "TF-IDF",
    "LexRank": "LexRank",
    "TextRank (sumy)": "TextRank (sumy)",
    "TextRank (ours)": "TextRank (ours)",
    "TextRank + MMR (ours)": "TextRank + MMR (ours)",
    "SBERT centroid": "SBERT centroid",
    "Supervised extractive (BERTSum-style)": "Supervised extractor",
    "BART-large-CNN, ready-made": "BART-large-CNN (ready-made)",
    "BART-base, trained by us": "BART-base (ours)",
    "LED-base, trained by us": "LED-base (ours)",
    "Qwen2.5-3B zero-shot": "Qwen2.5-3B zero-shot",
    "Qwen2.5-7B zero-shot": "Qwen2.5-7B zero-shot",
    "Qwen2.5-3B 2-shot": "Qwen2.5-3B 2-shot",
    "Qwen2.5-7B 2-shot": "Qwen2.5-7B 2-shot",
    "Reference (human)": "Human reference",
}

# Method groups, in the order they are shown everywhere, with the colour and marker shape of each.
# The colours were checked for colour-blind safety on neighbouring bars; gray marks the baselines.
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

# Group name in the notebooks' results (the "era" column) -> group shown on the site
ERA_TO_GROUP = {
    "Baseline": "Baseline",
    "Statistical": "Statistical",
    "Graph-based": "Graph-based",
    "Neural extractive": "Neural extractive",
    "Long-input transformer (LED)": "LED (reads the whole text)",
    "LLM": "LLM (Qwen2.5)",
    "BART (first 1,024 tokens)": "BART (reads 1,024 tokens)",
    "Reference": "Human reference",
}
