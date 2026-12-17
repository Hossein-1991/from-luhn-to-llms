"""From Luhn to LLMs: an interactive report on text summarization methods.

Run locally with:  streamlit run streamlit_app.py
"""
import os

import streamlit as st

st.set_page_config(page_title="From Luhn to LLMs: text summarization", page_icon=":material/summarize:",
                   layout="wide")

# Streamlit keeps the data the pages have read (st.cache_data) in memory for as long as the app runs, and does not
# notice when the files in data/ are updated on GitHub. So when any data file changes, that memory is emptied and the
# pages read the files again; otherwise new page code could run on old data.
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@st.cache_resource
def data_version_in_memory():
    """Remembers, for the whole app, which version of the data files the cached data belongs to."""
    return {"version": None}


data_version = tuple(sorted((name, os.path.getmtime(os.path.join(DATA, name)), os.path.getsize(os.path.join(DATA, name)))
                            for name in os.listdir(DATA)))
in_memory = data_version_in_memory()
if in_memory["version"] != data_version:
    st.cache_data.clear()
    in_memory["version"] = data_version

pages = {
    "Overview": [
        st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
    ],
    "The study": [
        st.Page("app_pages/datasets.py", title="Datasets", icon=":material/dataset:"),
        st.Page("app_pages/methods.py", title="Methods", icon=":material/account_tree:"),
        st.Page("app_pages/setup.py", title="Setup and evaluation", icon=":material/tune:"),
    ],
    "Results": [
        st.Page("app_pages/leaderboard.py", title="Leaderboard", icon=":material/leaderboard:"),
        st.Page("app_pages/long_texts.py", title="Long texts: LED vs BART", icon=":material/article:"),
        st.Page("app_pages/faithfulness.py", title="Faithfulness", icon=":material/fact_check:"),
        st.Page("app_pages/compare.py", title="Compare two methods", icon=":material/compare_arrows:"),
    ],
    "Explore": [
        st.Page("app_pages/examples.py", title="Example browser", icon=":material/menu_book:"),
    ],
    "About": [
        st.Page("app_pages/about.py", title="About and reproduce", icon=":material/person:"),
    ],
}
st.navigation(pages).run()
