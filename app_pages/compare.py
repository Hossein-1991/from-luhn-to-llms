import altair as alt
import pandas as pd
import streamlit as st

from lib import charts, data
from lib.content import DS_NAMES, METRIC_COLS

st.title("Compare two methods")
st.markdown("""
Is one method really better than another, or could the difference be luck? This page runs a **paired bootstrap
test**, the same as in the notebooks: the test texts are resampled 10,000 times, and we count how often method
A fails to beat method B. If that happens in fewer than 5% of the resamples (p < 0.05), the difference is
unlikely to be luck.
""")

res = data.results()
c1, c2, c3, c4 = st.columns(4)
ds = c1.selectbox("Dataset", list(DS_NAMES), format_func=DS_NAMES.get, index=2)
available = data.real_methods(res[res.dataset == ds]).sort_values("group_rank")["method"].tolist()
a = c2.selectbox("Method A", available, format_func=data.label,
                 index=available.index("LED-base, trained by us"))
b = c3.selectbox("Method B", available, format_func=data.label,
                 index=available.index("BART-base, trained by us"))
metric = c4.selectbox("Metric", list(METRIC_COLS), index=2)

col = METRIC_COLS[metric]
xa, xb = data.per_text(ds, a, col), data.per_text(ds, b, col)
if a == b:
    st.info("Choose two different methods.")
    st.stop()
bs = data.paired_bootstrap(xa, xb)
m1, m2, m3, m4 = st.columns(4)
m1.metric(data.label(a), f"{xa[~pd.isna(xa)].mean():.2f}")
m2.metric(data.label(b), f"{xb[~pd.isna(xb)].mean():.2f}")
m3.metric("Difference (A − B)", f"{bs['diff']:+.2f}", help=f"95% interval: [{bs['lo']:.2f}, {bs['hi']:.2f}]")
m4.metric("p (A not better)", data.fmt_p(bs["p"]))
if bs["lo"] > 0:
    st.success(f"**{data.label(a)} is better** on {metric}, and the difference is real (95% interval "
               f"[{bs['lo']:.2f}, {bs['hi']:.2f}] excludes 0; {bs['n']} texts).")
elif bs["hi"] < 0:
    st.success(f"**{data.label(b)} is better** on {metric}, and the difference is real (95% interval "
               f"[{bs['lo']:.2f}, {bs['hi']:.2f}] excludes 0; {bs['n']} texts).")
else:
    st.warning(f"**No real difference** on {metric}: the 95% interval [{bs['lo']:.2f}, {bs['hi']:.2f}] "
               f"includes 0, so the gap could be luck ({bs['n']} texts).")
if metric == "NLI consistency":
    st.caption("NLI consistency exists only for the first 100 texts (50 for bills), so the test uses those.")

st.subheader("Text by text")
st.caption("Each point is one test text. Points above the diagonal are texts where A scored higher.")
d = pd.DataFrame({"A": xa, "B": xb, "text": range(len(xa))}).dropna()
lim = [min(d.A.min(), d.B.min()), max(d.A.max(), d.B.max())]
pts = alt.Chart(d).mark_circle(size=40, opacity=0.55, color="#257de0").encode(
    x=alt.X("B:Q", title=f"{data.label(b)} ({metric})", scale=alt.Scale(domain=lim)),
    y=alt.Y("A:Q", title=f"{data.label(a)} ({metric})", scale=alt.Scale(domain=lim)),
    tooltip=[alt.Tooltip("text:Q", title="Text #"), alt.Tooltip("A:Q", format=".1f"), alt.Tooltip("B:Q", format=".1f")])
diag = alt.Chart(pd.DataFrame({"v": lim})).mark_line(color="#c2c2c2", strokeWidth=1).encode(x="v:Q", y="v:Q")
charts.show(charts.finish((diag + pts).properties(height=420)))
wins = (d.A > d.B).mean() * 100
st.caption(f"A scored higher on {wins:.0f}% of the texts, B on {(d.A < d.B).mean() * 100:.0f}%. "
           "Find any text by its number on the Example browser page.")
