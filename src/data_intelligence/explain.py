"""Plain-language explanations of charts. Every number comes from the data; nothing is invented.

Statements are about association and description only; they never claim that one column causes another.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NONE = "(none)"

HOW_NUM = {
    "Histogram": "Each bar counts how many rows fall inside a value range. A taller bar means more rows there.",
    "Line (binned counts)": "The same information as a histogram, drawn as a line. Height = number of rows in that value range.",
    "Area (binned counts)": "The same information as a histogram, drawn as a filled area. Height = number of rows in that value range.",
    "Box": "The box covers the middle 50% of values (25th to 75th percentile). The line inside is the median. "
           "Dots beyond the whiskers are unusually high or low values.",
    "Violin": "The width of the shape shows how common each value is. The small box inside works like a box plot.",
    "ECDF": "The curve shows the share of rows at or below each value. A steep section means many rows sit in that range.",
    "Strip": "Each dot is one row (a sample is shown). Dense areas mean many rows have similar values.",
}
HOW_CAT = {
    "Bar": "Bar height is the number of rows in each category.",
    "Horizontal bar": "Bar length is the number of rows in each category.",
    "Pie": "Each slice is that category's share of all rows.",
    "Donut": "Each slice is that category's share of all rows.",
    "Treemap": "Each rectangle's area is that category's share of all rows.",
    "Line": "Points show the number of rows per category. The line only has meaning if the categories have a natural order.",
    "Area": "Filled area shows the number of rows per category. It only has meaning if the categories have a natural order.",
    "Funnel": "Categories are listed from the most rows to the fewest; wider = more rows.",
}
HOW_CUSTOM = {
    "Bar": "Each bar is one category; its height is the value being measured.",
    "Horizontal bar": "Each bar is one category; its length is the value being measured.",
    "Stacked bar": "Each bar is one category, divided into coloured parts for the groups; the full height is the total.",
    "Line": "Points are joined in order of the horizontal axis, so you can see rises and falls.",
    "Area": "Like a line chart, with the area below filled in, which emphasises the total size.",
    "Scatter": "Each dot is one row, placed by its two values. A pattern of dots rising or falling suggests a relationship.",
    "Bubble": "Like a scatter plot, with the dot size showing a third value.",
    "Histogram": "Bars count how many rows fall inside each value range.",
    "Box": "The box covers the middle 50% of values; the line inside is the median; dots are unusual values.",
    "Violin": "The width shows how common each value is; the inner box works like a box plot.",
    "Strip": "Each dot is one row; dense areas mean many similar values.",
    "ECDF": "The curve shows the share of rows at or below each value.",
    "Pie": "Each slice is a category's share of the total.",
    "Donut": "Each slice is a category's share of the total.",
    "Treemap": "Rectangle area is the category's share of the total; nested rectangles are sub-groups.",
    "Sunburst": "Rings show groups inside groups; the angle of each piece is its share of the total.",
    "Funnel": "Categories are ordered from largest to smallest; wider = larger value.",
    "Radar": "Each spoke is a category; the distance from the centre is its value. The shape shows which categories are high or low.",
    "Heatmap (pivot)": "Each cell combines one row group and one column group; a more intense colour means a higher value.",
    "Density heatmap": "Colour shows how many rows fall in each region of the plot; brighter = more rows.",
    "Density contour": "Lines outline regions where rows are concentrated, like contour lines on a map.",
    "Scatter matrix": "A grid of scatter plots, one for every pair of the chosen columns. Diagonal panels show each column on its own.",
    "Parallel coordinates": "Each line is one row, crossing a vertical axis per column. Lines that bunch together share similar values.",
}


def fmt(v: float) -> str:
    """Compact number formatting without trailing zeros: 273, 6.9, 12.3, 12,346."""
    v = float(v)
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    text = f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def strength(effect: float, name: str) -> str:
    e = abs(effect)
    cuts = (0.01, 0.06, 0.14) if name == "eta_squared" else (0.1, 0.3, 0.5)
    if name == "spearman_rho":
        cuts = (0.1, 0.3, 0.5)
        if e >= 0.7:
            return "very strong"
    return "negligible" if e < cuts[0] else "weak" if e < cuts[1] else "moderate" if e < cuts[2] else "strong"


def describe_numeric(s: pd.Series, name: str, kind: str = "Histogram") -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) < 3:
        return "Not enough values to describe this column."
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
    skew = s.skew()
    shape = ("roughly symmetric" if abs(skew) < 0.5 else
             "skewed to the right (a few very large values pull the average up)" if skew > 0 else
             "skewed to the left (a few very small values pull the average down)")
    two_peaks = False
    if len(s) >= 30:  # Sarle's bimodality coefficient: above ~0.555 the data may form two clusters
        n = len(s)
        denom = s.kurt() + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
        two_peaks = denom > 0 and (skew ** 2 + 1) / denom > 0.555
    text = (f"**{name}** has {len(s):,} values, ranging from {fmt(s.min())} to {fmt(s.max())}. "
            f"The typical (median) value is {fmt(med)} and the average is {fmt(s.mean())}; the middle 50% of rows lie between "
            f"{fmt(q1)} and {fmt(q3)}. The distribution is {shape}. ")
    if two_peaks:
        text += ("The values may form **two separate clusters** (more than one peak), which often means the rows come from "
                 "different groups. ")
    text += (f"{n_out:,} values ({100 * n_out / len(s):.1f}%) are unusually high or low by the 1.5 x IQR rule." if n_out
             else "No unusually high or low values by the 1.5 x IQR rule.")
    how = HOW_NUM.get(kind)
    return text + (f"\n\n*How to read it:* {how}" if how else "")


def describe_categorical(s: pd.Series, name: str, kind: str = "Bar") -> str:
    vc = s.astype("string").fillna("<missing>").value_counts()
    n = int(vc.sum())
    if n == 0:
        return "No values to describe."
    top, low = vc.index[0], vc.index[-1]
    ratio = vc.iloc[0] / max(vc.iloc[-1], 1)
    balance = "fairly balanced" if ratio < 1.5 else "uneven" if ratio < 4 else "very uneven"
    text = (f"**{name}** has {len(vc)} distinct values across {n:,} rows. The most common is **{top}** "
            f"({100 * vc.iloc[0] / n:.1f}% of rows) and the least common is **{low}** ({100 * vc.iloc[-1] / n:.1f}%). "
            f"The categories are {balance}.")
    how = HOW_CAT.get(kind)
    return text + (f"\n\n*How to read it:* {how}" if how else "")


def describe_relationship(df: pd.DataFrame, a: str, b: str, test: str, effect_name: str, effect: float,
                          p_adj: float, n: int, direction: str = "n/a") -> str:
    s = strength(effect, effect_name)
    if effect_name == "spearman_rho":
        way = "rises" if effect > 0 else "falls"
        core = (f"**{a}** and **{b}** have a **{s} {direction} relationship** (rank correlation = {effect:.2f}): "
                f"as {a} goes up, {b} tends to go {'up' if effect > 0 else 'down'}. 0 means no relationship and 1 means perfectly in step.")
    elif effect_name == "eta_squared":
        num, cat = (a, b) if pd.api.types.is_numeric_dtype(df[a]) else (b, a)
        core = (f"The values of **{num}** differ between groups of **{cat}**: the groups explain about {100 * effect:.1f}% of the "
                f"variation in {num} (a **{s}** effect).")
        try:
            med = df.groupby(cat)[num].median().dropna()
            if len(med) >= 2:
                core += (f" The group with the highest typical value is **{med.idxmax()}** (median {fmt(med.max())}) and the lowest is "
                         f"**{med.idxmin()}** (median {fmt(med.min())}).")
        except Exception:
            pass
    else:
        core = (f"The mix of **{b}** differs across groups of **{a}** (Cramer's V = {effect:.2f}, a **{s}** association; "
                f"0 = no association, 1 = perfect).")
    extra = ""
    if abs(effect) >= 0.95:
        extra = (" This is almost a perfect match, which usually means one column is calculated from the other "
                 "(for example a label created from a score), so it is probably not a new insight.")
    sig = ("The result is very unlikely to be due to chance" if p_adj < 0.001 else
           "The result is unlikely to be due to chance" if p_adj < 0.05 else "The result could be due to chance")
    return (f"{core}{extra}\n\n*Reliability:* {sig} (adjusted p = {p_adj:.2g}, {n:,} rows, tests: {test}). "
            f"Statistical significance is not the same as importance, and an association does not show that one column "
            f"causes the other. Use the Research Objective page to validate it on held-out data.")


def describe_correlations(corr: pd.DataFrame) -> str:
    if corr.empty or corr.shape[0] < 2:
        return "Not enough numeric columns."
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if np.isfinite(v):
                pairs.append((abs(v), v, cols[i], cols[j]))
    pairs.sort(reverse=True)
    if not pairs:
        return "No valid correlations."
    top = pairs[:3]
    lines = [f"- **{a}** and **{b}**: {v:+.2f} ({strength(v, 'spearman_rho')} {'positive' if v > 0 else 'negative'})"
             for _, v, a, b in top]
    weak = "All pairs are close to 0, so there is no clear linear relationship between these columns. " if pairs[0][0] < 0.1 else ""
    return (f"{weak}Strongest pairs:\n" + "\n".join(lines) +
            "\n\n*How to read it:* each cell is the correlation between two numeric columns, from -1 (move in opposite directions) "
            "through 0 (no linear relationship) to +1 (move together). The diagonal is always 1 (a column with itself). "
            "Correlation shows association, not cause.")


def _norm(v):
    return None if v in (None, NONE) else v


def describe_custom(kind: str, p: dict, d: pd.DataFrame, plotted: pd.DataFrame) -> str:
    """Explain a chart made in the chart builder."""
    how = HOW_CUSTOM.get(kind, "")
    x, y, color, size = _norm(p.get("x")), _norm(p.get("y")), _norm(p.get("color")), _norm(p.get("size"))
    agg = p.get("agg", "count")
    try:
        facts = _custom_facts(kind, x, y, color, size, agg, p, d, plotted)
    except Exception:
        facts = ""
    return (f"*How to read it:* {how}\n\n{facts}").strip()


def _custom_facts(kind, x, y, color, size, agg, p, d, plotted) -> str:
    value_name = "the number of rows" if (y is None or agg == "count") else f"the {agg} of **{y}**"
    if kind in ("Bar", "Horizontal bar", "Stacked bar", "Line", "Area", "Pie", "Donut", "Treemap", "Sunburst", "Funnel", "Radar"):
        val = plotted.columns[-1]
        head = f"This chart shows {value_name} for each **{x}**" + (f", split by **{color}**" if color else "") + ". "
        t = plotted.groupby(x)[val].sum()
        if t.empty:
            return head
        txt = head + f"The highest is **{t.idxmax()}** ({fmt(t.max())}) and the lowest is **{t.idxmin()}** ({fmt(t.min())})."
        if agg in ("count", "sum") and t.sum() > 0 and len(t) > 1:
            txt += f" **{t.idxmax()}** makes up {100 * t.max() / t.sum():.0f}% of the total shown."
        ordered_x = pd.api.types.is_numeric_dtype(t.index) or pd.api.types.is_datetime64_any_dtype(t.index)
        if kind in ("Line", "Area") and len(t) > 2 and ordered_x:
            t = t.sort_index()
            if t.iloc[0] != 0:
                txt += f" From the first point to the last, the value changed by {100 * (t.iloc[-1] - t.iloc[0]) / abs(t.iloc[0]):+.0f}%."
        return txt
    if kind in ("Scatter", "Bubble", "Density heatmap", "Density contour") and x and y:
        s = d[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(s) > 3:
            rho = s.corr(method="spearman").iloc[0, 1]
            return (f"Each point compares **{x}** with **{y}** ({len(s):,} rows). Their rank correlation is {rho:.2f}, "
                    f"a **{strength(rho, 'spearman_rho')}** {'positive' if rho > 0 else 'negative'} relationship "
                    f"(0 = none, +/-1 = perfect). Association is not causation.")
    if kind in ("Histogram", "ECDF") and x:
        return (describe_numeric(d[x], x, "") if pd.api.types.is_numeric_dtype(d[x]) else describe_categorical(d[x], x, ""))
    if kind in ("Box", "Violin", "Strip") and y:
        txt = describe_numeric(d[y], y, "")
        if x and not pd.api.types.is_numeric_dtype(d[x]):
            med = d.groupby(x)[y].median().dropna()
            if len(med) >= 2:
                txt += f"\n\nBy **{x}**, the highest median is **{med.idxmax()}** ({fmt(med.max())}) and the lowest is **{med.idxmin()}** ({fmt(med.min())})."
        return txt
    if kind == "Heatmap (pivot)":
        pv = plotted.set_index(plotted.columns[0])
        st_ = pv.stack()
        if len(st_):
            r, c = st_.idxmax()
            return f"The brightest cell is **{r}** x **{c}** with a value of {fmt(st_.max())}; the lowest shown is {fmt(st_.min())}."
    if kind in ("Scatter matrix", "Parallel coordinates"):
        cols = p.get("multi_cols", [])
        corr = d[cols].corr(method="spearman")
        return describe_correlations(corr).split("\n\n*How to read it:*")[0]
    return ""
