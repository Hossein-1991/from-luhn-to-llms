import pandas as pd
import streamlit as st

from lib import data
from lib.content import GROUPS, METHODS

st.title("Methods")
st.markdown("""
Every method answers the same question, *"what are the most important points of this text?"*, in one of two
ways:

- **Extractive** methods **copy** sentences from the text. They split the text into sentences, give each
  sentence a score, and keep the best *k*. They can never invent a fact, but they also cannot rephrase.
- **Abstractive** models **write** a new summary word by word, like a person would. They can paraphrase and
  combine information, but they can also get facts wrong.

The systems are grouped by idea, from the 1950s to 2024.
""")

res = data.results()
methods = res[~res.method.isin([data.REFERENCE])][["method", "group", "group_rank"]].drop_duplicates("method")
methods["year"] = pd.to_numeric(methods["method"].map(lambda m: METHODS[m]["year"]), errors="coerce").fillna(0)
methods = methods.sort_values(["group_rank", "year", "method"])

timeline = pd.DataFrame([{"Year": METHODS[m]["year"], "Method": METHODS[m]["label"], "Group": g,
                          "Type": METHODS[m]["kind"], "Idea": METHODS[m]["idea"]}
                         for m, g in zip(methods.method, methods.group)])
timeline["sort"] = pd.to_numeric(timeline["Year"], errors="coerce").fillna(0)
st.subheader("At a glance")
st.dataframe(timeline.sort_values(["sort", "Method"]).drop(columns="sort"), hide_index=True,
             column_config={"Idea": st.column_config.TextColumn(width="large")})

for group in GROUPS:
    in_group = methods[methods.group == group]["method"].tolist()
    if not in_group:
        continue
    st.subheader(group)
    for m in in_group:
        info = METHODS[m]
        with st.expander(f"**{info['label']}** ({info['year']}): {info['idea']}"):
            if info["how"]:
                st.markdown("**How it works**\n" + "\n".join(f"{i}. {step}" for i, step in enumerate(info["how"], 1)))
            if info["why"]:
                st.markdown(f"**Why it is here:** {info['why']}")
            st.caption(f"Reference: {info['ref']} · Code: {info['where']}")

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
