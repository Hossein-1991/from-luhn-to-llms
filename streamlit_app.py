"""From Luhn to LLMs: an interactive report on text summarization methods.

Run locally with:  streamlit run streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="From Luhn to LLMs: text summarization", page_icon=":material/summarize:",
                   layout="wide")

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
