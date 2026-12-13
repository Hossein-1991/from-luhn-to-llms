import streamlit as st

from lib import charts, data
from lib.content import DATASETS

st.title("Datasets")
st.markdown("""
Three well-known benchmarks, chosen to be as different as possible: **news**, **chats** and **laws**. From each
test set, **500 texts were drawn at random** (seed 42) and every method was run on exactly the same 500.
Texts were used at **full length**: nothing was removed or shortened because it was long. Only 4 empty
SAMSum chats were skipped.
""")

stats = data.table("dataset_statistics.csv")
txt = data.texts()

show = stats.rename(columns={"dataset": "Dataset", "train / val / test size": "Train / validation / test",
                             "avg text words": "Average text (words)", "longest text words": "Longest text (words)",
                             "avg summary words": "Average summary (words)", "compression": "Compression (×)",
                             "novel unigrams %": "New words in summary (%)", "novel bigrams %": "New word pairs (%)",
                             "novel trigrams %": "New word triples (%)"}).drop(columns=["texts"])
show["Dataset"] = show["Dataset"].map(lambda d: DATASETS[d]["name"])
st.dataframe(show.round(1), hide_index=True)
st.caption("BillSum has no validation split, so 1,000 training bills were set aside for validation. "
           "\"New word pairs\" is the share of the human summary's word pairs that never appear in the text: "
           "the higher it is, the more the human rewrote instead of copying, and the less a copying method "
           "can achieve.")

for ds, info in DATASETS.items():
    st.subheader(info["name"])
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"""
- **Domain:** {info['domain']}
- **Summaries:** {info['summary_style']}, written by {info['who'][0].lower() + info['who'][1:]}
- **Source:** {info['citation']} · [dataset card]({info['hf']})
- **License:** {info['license']}

{info['note']}
""")
    with right:
        words = txt[txt.dataset == ds]["doc_words"]
        st.caption(f"Length of the 500 test texts (median {int(words.median()):,} words)")
        charts.show(charts.histogram(words, "text length (words)"))

st.subheader("What the summaries look like")
st.caption("A short chat from the SAMSum test set, with its human summary. Browse all 1,500 texts on the "
           "Example browser page.")
example = txt[(txt.dataset == "samsum") & (txt.text_id == 0)].iloc[0]
c1, c2 = st.columns(2)
c1.markdown("**Chat**")
with c1.container(border=True):
    data.show_plain(example["doc"])
c2.markdown("**Human summary**")
c2.info(data.md(example["ref"]))
