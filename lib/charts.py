"""Altair charts with one consistent look: thin rounded bars, 2px lines, colors by method group."""
import altair as alt
import pandas as pd
import streamlit as st

from lib.content import GROUPS

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def _group_scale(groups):
    present = [g for g in GROUPS if g in set(groups)]
    return alt.Scale(domain=present, range=[GROUPS[g]["color"] for g in present])


def _shape_scale(groups):
    present = [g for g in GROUPS if g in set(groups)]
    return alt.Scale(domain=present, range=[GROUPS[g]["shape"] for g in present])


def finish(chart, height=None):
    if height:
        chart = chart.properties(height=height)
    return (chart.properties(background="#ffffff")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK_2, titleColor=INK_2, gridColor=GRID, domainColor=AXIS,
                            tickColor=AXIS, labelFont=FONT, titleFont=FONT, labelFontSize=12, titleFontSize=12,
                            titleFontWeight="normal")
            .configure_legend(labelColor=INK_2, titleColor=INK_2, labelFont=FONT, titleFont=FONT,
                              labelFontSize=12, titleFontSize=12, titleFontWeight="normal", orient="bottom",
                              direction="horizontal", columns=4, symbolSize=120, labelLimit=260)
            .configure_title(font=FONT, color=INK, fontSize=14, fontWeight="normal", anchor="start"))


def method_bars(df, value_col, value_title, upper=None, label_col="label", fmt=".1f", tooltip_cols=(), rule=None,
                sort_by="value"):
    """Horizontal bars, one per method, sorted by value, colored by group; optional dashed reference rule:
    `upper` labels it as the oracle, `rule=(value, text)` labels it freely."""
    if upper is not None and rule is None:
        rule = (upper, f"Oracle (upper bound for copying): {upper:.1f}")
    d = df.rename(columns={value_col: "value"}).copy()
    if sort_by == "group" and "group_rank" in d:
        sort = d.sort_values(["group_rank", "value"], ascending=[True, False])[label_col].tolist()
    else:
        sort = d.sort_values("value", ascending=False)[label_col].tolist()
    y = alt.Y(f"{label_col}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False))
    tips = [alt.Tooltip(f"{label_col}:N", title="Method"), alt.Tooltip("group:N", title="Group"),
            alt.Tooltip("value:Q", title=value_title, format=fmt)] + [alt.Tooltip(c, format=".1f") for c in tooltip_cols]
    vmax = max(d["value"].max(), rule[0] if rule else 0)
    x = alt.X("value:Q", title=value_title, scale=alt.Scale(domain=[min(0, d["value"].min()), vmax * 1.12]),
              axis=alt.Axis(grid=True, tickCount=6))
    bars = alt.Chart(d).mark_bar(size=16, cornerRadiusEnd=4).encode(
        y=y, x=x, color=alt.Color("group:N", scale=_group_scale(d["group"]), title="Group"), tooltip=tips)
    text = alt.Chart(d).mark_text(align="left", dx=4, color=INK, font=FONT, fontSize=12).encode(
        y=y, x="value:Q", text=alt.Text("value:Q", format=fmt))
    layers = [bars, text]
    if rule is not None:
        rule_df = pd.DataFrame({"value": [rule[0]], "text": [rule[1]]})
        layers.append(alt.Chart(rule_df).mark_rule(color=INK_2, strokeDash=[4, 4], strokeWidth=1.5).encode(x="value:Q"))
        layers.append(alt.Chart(rule_df).mark_text(align="right", baseline="bottom", dx=-4, dy=-4, color=INK_2,
                                                   font=FONT, fontSize=11).encode(x="value:Q", y=alt.value(0), text="text:N"))
    return finish(alt.layer(*layers), height=26 * len(d) + 30)


def scatter(df, x_col, y_col, x_title, y_title, label_methods=()):
    d = df.rename(columns={x_col: "x", y_col: "y"}).copy()
    base = alt.Chart(d)
    pts = base.mark_point(filled=True, size=110, opacity=1, stroke="#ffffff", strokeWidth=1.5).encode(
        x=alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
        y=alt.Y("y:Q", title=y_title, scale=alt.Scale(zero=False)),
        color=alt.Color("group:N", scale=_group_scale(d["group"]), title="Group"),
        shape=alt.Shape("group:N", scale=_shape_scale(d["group"]), title="Group"),
        tooltip=[alt.Tooltip("label:N", title="Method"), alt.Tooltip("group:N", title="Group"),
                 alt.Tooltip("x:Q", title=x_title, format=".1f"), alt.Tooltip("y:Q", title=y_title, format=".1f")])
    layers = [pts]
    if label_methods:
        lab = d[d["method"].isin(label_methods)]
        layers.append(alt.Chart(lab).mark_text(align="left", dx=8, dy=-6, color=INK_2, font=FONT, fontSize=11)
                      .encode(x="x:Q", y="y:Q", text="label:N"))
    return finish(alt.layer(*layers), height=380)


def method_lines(df, x_col, x_title, y_col, y_title, styles, x_order=None, label_expr=None):
    """One line per method. `styles`: method label -> (color, dash list)."""
    d = df.rename(columns={x_col: "x", y_col: "y"}).copy()
    names = [m for m in styles if m in set(d["label"])]
    cscale = alt.Scale(domain=names, range=[styles[m][0] for m in names])
    color = alt.Color("label:N", title="Method", scale=cscale)
    dash = alt.StrokeDash("label:N", title="Method", scale=alt.Scale(domain=names, range=[styles[m][1] for m in names]))
    xenc = alt.X("x:N", title=x_title, sort=x_order, axis=alt.Axis(labelAngle=0, labelExpr=label_expr) if label_expr
                 else alt.Axis(labelAngle=0))
    tips = [alt.Tooltip("label:N", title="Method"), alt.Tooltip("x:N", title=x_title),
            alt.Tooltip("y:Q", title=y_title, format=".1f")]
    line = alt.Chart(d).mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(
        x=xenc, y=alt.Y("y:Q", title=y_title, scale=alt.Scale(zero=False)), color=color, strokeDash=dash, tooltip=tips)
    pts = alt.Chart(d).mark_point(filled=True, size=80, opacity=1, stroke="#ffffff", strokeWidth=2).encode(
        x=xenc, y="y:Q", color=color, tooltip=tips)
    return finish(alt.layer(line, pts), height=360)


def histogram(values, x_title, color="#257de0", bins=30):
    d = pd.DataFrame({"v": values})
    chart = alt.Chart(d).mark_bar(color=color, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("v:Q", bin=alt.Bin(maxbins=bins), title=x_title, axis=alt.Axis(tickCount=6, labelOverlap="greedy")),
        y=alt.Y("count():Q", title="texts"),
        tooltip=[alt.Tooltip("v:Q", bin=alt.Bin(maxbins=bins), title=x_title), alt.Tooltip("count():Q", title="texts")])
    return finish(chart, height=220)


def show(chart, extra=90):
    """Full width; the chart's own height is passed explicitly (otherwise Streamlit may shrink it).
    `extra` leaves room below the plot for the axis and the legend."""
    h = chart.to_dict().get("height") if hasattr(chart, "to_dict") else None
    if isinstance(h, (int, float)):
        st.altair_chart(chart, width="stretch", height=int(h) + extra, theme=None)
    else:
        st.altair_chart(chart, width="stretch", theme=None)
