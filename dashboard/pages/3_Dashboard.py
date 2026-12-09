"""Auto Dashboard + Chart Builder.

AURA draws a dashboard automatically; users can then change colours, themes and chart types, or build
their own charts from any columns (bar, line, area, scatter, pie, heatmap, treemap and more).
"""
import common
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_intelligence import detect_duplicates, explain, profile_dataset
from src.discovery.patterns import assoc_kind, discover_patterns

st.set_page_config(page_title="Dashboard", layout="wide")
st.title("Dashboard")
st.caption("Built automatically from your dataset. Change colours and chart types in the sidebar, or build your own "
           "charts at the bottom. Relationships shown are statistical associations (FDR-corrected), not proven causes.")

ds = common.sidebar_dataset()
if not ds:
    st.info("Upload a dataset first (Dataset Upload page).")
    st.stop()

NONE = "(none)"
_Q, _S = px.colors.qualitative, px.colors.sequential
PALETTES = {  # name -> (discrete colours, continuous scale)
    "AURA Blue": (["#0068c9", "#83c9ff", "#ff2b2b", "#ffabab", "#29b09d", "#7defa1", "#ff8700", "#ffd16a", "#6d3fc0"], "Blues"),
    "Plotly": (_Q.Plotly, "Viridis"),
    "D3": (_Q.D3, "Plasma"),
    "Vivid": (_Q.Vivid, "Turbo"),
    "Bold": (_Q.Bold, "Inferno"),
    "Pastel": (_Q.Pastel, "Teal"),
    "Colour-blind safe": (_Q.Safe, "Cividis"),
    "Dark": (_Q.Dark24, "Magma"),
    "Sunset": (["#f94144", "#f3722c", "#f8961e", "#f9c74f", "#90be6d", "#43aa8b", "#577590"], "Sunset"),
    "Forest": (["#1b4332", "#2d6a4f", "#40916c", "#52b788", "#74c69d", "#95d5b2", "#b7e4c7"], "Greens"),
    "Ocean": (["#03045e", "#0077b6", "#00b4d8", "#48cae4", "#90e0ef", "#ade8f4", "#caf0f8"], "Ice"),
    "Custom colours": (None, None),
}
TEMPLATES = ["plotly", "plotly_white", "plotly_dark", "ggplot2", "seaborn", "simple_white", "presentation", "none"]
NUM_KINDS = ["Histogram", "Line (binned counts)", "Area (binned counts)", "Box", "Violin", "ECDF", "Strip"]
CAT_KINDS = ["Bar", "Horizontal bar", "Pie", "Donut", "Treemap", "Line", "Area", "Funnel"]
HEAT_SCALES = ["RdBu_r", "RdYlGn", "PiYG", "Spectral_r", "Viridis", "Plasma", "Blues", "Reds", "Greens", "Cividis"]
BUILDER_KINDS = ["Bar", "Horizontal bar", "Stacked bar", "Line", "Area", "Scatter", "Bubble", "Histogram", "Box", "Violin",
                 "Strip", "ECDF", "Pie", "Donut", "Treemap", "Sunburst", "Funnel", "Radar", "Heatmap (pivot)",
                 "Density heatmap", "Density contour", "Scatter matrix", "Parallel coordinates"]
AGG_KINDS = {"Bar", "Horizontal bar", "Stacked bar", "Line", "Area", "Pie", "Donut", "Treemap", "Sunburst", "Funnel", "Radar"}
MULTI_KINDS = {"Scatter matrix", "Parallel coordinates"}

# ---------------- appearance (sidebar) ----------------
with st.sidebar.expander("Appearance", expanded=True):
    palette = st.selectbox("Colour palette", list(PALETTES), key="pal")
    if palette == "Custom colours":
        c1 = st.color_picker("Colour 1", "#0068c9", key="cc1")
        c2 = st.color_picker("Colour 2", "#ff4b4b", key="cc2")
        c3 = st.color_picker("Colour 3", "#29b09d", key="cc3")
        SEQ, CONT = [c1, c2, c3], [c1, c2]
    else:
        SEQ, CONT = PALETTES[palette]
    TEMPLATE = st.selectbox("Chart theme", TEMPLATES, index=1, key="tpl")
    HEIGHT = st.slider("Chart height (px)", 220, 700, 320, 20, key="hgt")
    MULTI = st.checkbox("Multicolour category bars", True, key="multi")
    HEAT = st.selectbox("Correlation heatmap colours", HEAT_SCALES, key="heat")
    EXPLAIN = st.checkbox("Show chart explanations", True, key="expl")
TEMPLATE_ARG = None if TEMPLATE == "none" else TEMPLATE


def style(fig, h=None, legend=True):
    fig.update_layout(height=h or HEIGHT, margin=dict(l=10, r=10, t=45, b=10), showlegend=legend and fig.layout.showlegend is not False)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, theme=None)  # theme=None so OUR colours are used, not Streamlit's


def explain_box(text, label="What does this chart show?"):
    if EXPLAIN and text:
        with st.expander(label):
            st.markdown(text)


# ---------------- data ----------------
@st.cache_data(show_spinner="Reading dataset...")
def _load(owner_id: str, dataset_id: int) -> pd.DataFrame:
    return common.service().load_df(dataset_id)


@st.cache_data(show_spinner="Looking for relationships...")
def _patterns(sample: pd.DataFrame) -> pd.DataFrame:
    return discover_patterns(sample, seed=0)


df = _load(st.session_state["owner_id"], ds["id"])
full_prof = profile_dataset(df)
skip = set(full_prof["constant_columns"]) | set(full_prof["identifier_like_columns"]) | set(full_prof["high_cardinality_columns"])

filter_cols = [c for c in full_prof["categorical_columns"] if c not in skip and 2 <= df[c].nunique() <= 12][:3]
with st.sidebar.expander("Filters", expanded=False):
    for c in filter_cols:
        opts = sorted(df[c].dropna().astype(str).unique())
        picked = st.multiselect(c, opts, default=opts, key=f"flt_{c}")
        df = df[df[c].astype(str).isin(picked)]
if df.empty:
    st.warning("The filters removed every row.")
    st.stop()

prof = profile_dataset(df)
nums = [c for c in prof["numeric_columns"] if c not in skip]
cats = [c for c in prof["categorical_columns"] if c not in skip and 2 <= df[c].nunique() <= 15]

if EXPLAIN:
    with st.expander("How to read this dashboard", expanded=False):
        st.markdown(
            "- **Summary numbers** describe the data you selected (after any sidebar filters).\n"
            "- **Distributions** show how the values of each column are spread out.\n"
            "- **Key relationships** are pairs of columns whose link is statistically significant after correcting for "
            "testing many pairs. They describe association only; they do not prove cause and effect.\n"
            "- **Build your own charts** lets you replace any chart with the type, columns and colours you prefer.\n"
            "- Every chart has a **What does this chart show?** box that explains it in plain language using numbers "
            "computed from your data.")

# ---------------- KPIs & highlights ----------------
miss_pct = 100 * df.isna().sum().sum() / df.size
dups = detect_duplicates(df)["duplicate_rows"]
for col, (label, val) in zip(st.columns(6), [("Rows", f"{len(df):,}"), ("Columns", df.shape[1]), ("Numeric", len(nums)),
                                              ("Categorical", len(cats)), ("Missing", f"{miss_pct:.1f}%"), ("Duplicates", dups)]):
    col.metric(label, val)

insights = []
if miss_pct > 0:
    worst = df.isna().mean().sort_values(ascending=False)
    insights.append(f"Most missing data: **{worst.index[0]}** ({100 * worst.iloc[0]:.1f}% empty).")
if dups:
    insights.append(f"{dups} fully duplicated rows.")
for c in nums:
    s = df[c].dropna()
    if len(s) > 10 and abs(s.skew()) > 1:
        insights.append(f"**{c}** is strongly skewed (skew {s.skew():.2f}); consider a log transform.")
if full_prof["identifier_like_columns"]:
    insights.append(f"Identifier-like columns ignored: {', '.join(full_prof['identifier_like_columns'])}.")
st.subheader("Highlights")
for i in insights[:6] or ["No data-quality issues detected."]:
    st.markdown(f"- {i}")


# ---------------- automatic distributions (chart type switchable) ----------------
def numeric_chart(d, c, kind, i):
    one = dict(color_discrete_sequence=[SEQ[i % len(SEQ)]], template=TEMPLATE_ARG)  # a different palette colour per chart
    if kind == "Histogram":
        return px.histogram(d, x=c, nbins=30, title=c, **one)
    if kind in ("Line (binned counts)", "Area (binned counts)"):
        counts, edges = np.histogram(d[c].dropna(), bins=30)
        b = pd.DataFrame({c: (edges[:-1] + edges[1:]) / 2, "count": counts})
        return (px.line(b, x=c, y="count", markers=True, title=c, **one) if kind.startswith("Line")
                else px.area(b, x=c, y="count", title=c, **one))
    if kind == "Box":
        return px.box(d, y=c, title=c, **one)
    if kind == "Violin":
        return px.violin(d, y=c, box=True, title=c, **one)
    if kind == "ECDF":
        return px.ecdf(d, x=c, title=c, **one)
    return px.strip(d.sample(min(len(d), 2000), random_state=0), y=c, title=c, **one)


def category_chart(d, c, kind):
    n = d[c].astype("string").fillna("<missing>").value_counts().head(15).reset_index()
    n.columns = [c, "count"]
    base = dict(color_discrete_sequence=SEQ, template=TEMPLATE_ARG)
    if kind in ("Bar", "Horizontal bar"):
        col = c if MULTI else None
        return (px.bar(n, x=c, y="count", color=col, title=c, **base) if kind == "Bar"
                else px.bar(n, y=c, x="count", color=col, orientation="h", title=c, **base))
    if kind in ("Pie", "Donut"):
        return px.pie(n, names=c, values="count", hole=0.45 if kind == "Donut" else 0, title=c, **base)
    if kind == "Treemap":
        return px.treemap(n, path=[c], values="count", title=c, **base)
    if kind == "Line":
        return px.line(n, x=c, y="count", markers=True, title=c, **base)
    if kind == "Area":
        return px.area(n, x=c, y="count", title=c, **base)
    return px.funnel(n, x="count", y=c, title=c, **base)


st.subheader("Distributions")
s1, s2 = st.columns(2)
num_kind = s1.selectbox("Numeric columns shown as", NUM_KINDS, key="numkind")
cat_kind = s2.selectbox("Category columns shown as", CAT_KINDS, key="catkind")
charts = [("num", c) for c in nums[:6]] + [("cat", c) for c in cats[:6]]
if not charts:
    st.info("No numeric or low-cardinality categorical columns to chart.")
for r in range(0, len(charts), 3):
    for col, (j, (kind, c)) in zip(st.columns(3), enumerate(charts[r:r + 3], start=r)):
        fig = numeric_chart(df, c, num_kind, j) if kind == "num" else category_chart(df, c, cat_kind)
        with col:
            show(style(fig), f"auto_{kind}_{c}")
            explain_box(explain.describe_numeric(df[c], c, num_kind) if kind == "num"
                        else explain.describe_categorical(df[c], c, cat_kind))

# ---------------- automatic relationships ----------------
st.subheader("Key relationships (auto-detected)")
target = st.selectbox("Focus on one column (optional)", [NONE] + [c for c in df.columns if c not in skip], key="focus")
sample = df.sample(min(len(df), 8000), random_state=0)
pats = _patterns(sample)
shown = 0
if len(pats):
    sig = pats[pats["significant"]].copy()
    if target != NONE:
        sig = sig[(sig["var_a"] == target) | (sig["var_b"] == target)]
    sig = sig.reindex(sig["effect"].abs().sort_values(ascending=False).index).head(6)
    for r in range(0, len(sig), 2):
        for col, row in zip(st.columns(2), sig.iloc[r:r + 2].itertuples()):
            a, b = row.var_a, row.var_b
            ka, kb = assoc_kind(sample[a]), assoc_kind(sample[b])
            if ka == "num" and kb == "num":
                fig = px.scatter(sample.sample(min(len(sample), 2000), random_state=0), x=a, y=b, opacity=0.6,
                                 color_discrete_sequence=SEQ, template=TEMPLATE_ARG)
            elif ka != kb:
                num, cat = (a, b) if ka == "num" else (b, a)
                fig = px.box(sample, x=cat, y=num, color=cat, color_discrete_sequence=SEQ, template=TEMPLATE_ARG)
            else:
                fig = px.imshow(pd.crosstab(sample[a], sample[b], normalize="index"), text_auto=".0%", aspect="auto",
                                labels=dict(x=b, y=a, color="share"), color_continuous_scale=CONT, template=TEMPLATE_ARG)
            fig.update_layout(title=f"{a} vs {b}")
            with col:
                show(style(fig, 360), f"rel_{a}_{b}")
                st.caption(f"{row.test}: {row.effect_name} = {row.effect:.3f}, adjusted p = {row.p_adj:.2g}, n = {row.n}")
                explain_box(explain.describe_relationship(sample, a, b, row.test, row.effect_name, row.effect, row.p_adj,
                                                          row.n, row.direction), "What is this relationship?")
            shown += 1
if not shown:
    st.info("No statistically significant relationships found (after correcting for multiple tests). "
            "That is a valid result: the data may contain no detectable patterns.")

if len(nums) >= 2:
    st.subheader("Numeric correlations")
    corr = df[nums].corr(numeric_only=True)
    show(style(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto", color_continuous_scale=HEAT,
                         template=TEMPLATE_ARG, title="Correlation matrix (association, not causation)"), 420), "corr")
    explain_box(explain.describe_correlations(corr), "What does this heatmap show?")


# ---------------- chart builder ----------------
def aggregate(d, x, y, color, agg, top_n, sort):
    keys = [x] + ([color] if color and color != x else [])
    d = d.copy()
    for k in keys:
        if not (pd.api.types.is_numeric_dtype(d[k]) or pd.api.types.is_datetime64_any_dtype(d[k])):
            d[k] = d[k].astype(str)
    if y is None or agg == "count":
        g, val = d.groupby(keys, dropna=False).size().reset_index(name="count"), "count"
    else:
        if not pd.api.types.is_numeric_dtype(d[y]):
            raise ValueError(f"'{y}' is not numeric. Pick a numeric Y column, or set Aggregation to 'count'.")
        g, val = d.groupby(keys, dropna=False)[y].agg(agg).reset_index(), y
    x_is_cat = not (pd.api.types.is_numeric_dtype(g[x]) or pd.api.types.is_datetime64_any_dtype(g[x]))
    if x_is_cat:
        keep = g.groupby(x)[val].sum().sort_values(ascending=False).head(top_n).index
        g = g[g[x].isin(keep)]
    if sort in ("Largest first", "Smallest first"):
        g = g.sort_values(val, ascending=(sort == "Smallest first"))
    elif not x_is_cat:
        g = g.sort_values(x)
    return g, val


def build_chart(kind, d, p):
    x = None if p["x"] == NONE else p["x"]
    y = None if p["y"] == NONE else p["y"]
    color = None if p["color"] == NONE else p["color"]
    size = None if p["size"] == NONE else p["size"]
    d = d.copy()
    if p["as_date"] and x:
        d[x] = pd.to_datetime(d[x], errors="coerce")
        d = d.dropna(subset=[x])
        if p["date_group"] != "none":
            freq = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}[p["date_group"]]
            d[x] = d[x].dt.to_period(freq).dt.to_timestamp()
    disc = dict(color_discrete_sequence=SEQ, template=TEMPLATE_ARG)
    title = p["title"] or None

    if kind in MULTI_KINDS:
        cols = p["multi_cols"]
        if len(cols) < 2:
            raise ValueError("Pick at least 2 numeric columns.")
        d = d[list(dict.fromkeys(cols + ([color] if color else [])))].dropna()
        d = d.sample(min(len(d), 3000), random_state=0)
        if kind == "Scatter matrix":
            return px.scatter_matrix(d, dimensions=cols, color=color, title=title, color_continuous_scale=CONT, **disc), d
        num_color = color if color and pd.api.types.is_numeric_dtype(d[color]) else cols[0]  # parcoords needs a numeric colour
        return px.parallel_coordinates(d, dimensions=cols, color=num_color, title=title,
                                       color_continuous_scale=CONT, template=TEMPLATE_ARG), d

    if kind in AGG_KINDS:
        if not x:
            raise ValueError("Choose an X column.")
        g, val = aggregate(d, x, y, color, p["agg"], p["top_n"], p["sort"])
        if kind == "Bar":
            return px.bar(g, x=x, y=val, color=color, barmode=p["barmode"], title=title, **disc), g
        if kind == "Stacked bar":
            return px.bar(g, x=x, y=val, color=color, barmode="relative", title=title, **disc), g
        if kind == "Horizontal bar":
            return px.bar(g, y=x, x=val, color=color, orientation="h", barmode=p["barmode"], title=title, **disc), g
        if kind == "Line":
            return px.line(g, x=x, y=val, color=color, markers=True, title=title, **disc), g
        if kind == "Area":
            return px.area(g, x=x, y=val, color=color, title=title, **disc), g
        if kind in ("Pie", "Donut"):
            return px.pie(g, names=x, values=val, hole=0.45 if kind == "Donut" else 0, title=title, **disc), g
        if kind in ("Treemap", "Sunburst"):
            fn = px.treemap if kind == "Treemap" else px.sunburst
            return fn(g, path=[x] + ([color] if color else []), values=val, title=title, **disc), g
        if kind == "Funnel":
            return px.funnel(g.sort_values(val, ascending=False), x=val, y=x, title=title, **disc), g
        return px.line_polar(g, r=val, theta=x, color=color, line_close=True, title=title, **disc), g

    if kind == "Heatmap (pivot)":
        if not x or not color:
            raise ValueError("Set X (columns) and Colour/Group (rows) for a pivot heatmap.")
        t = d[[x, color] + ([y] if y else [])].dropna().copy()
        for k in (x, color):
            t[k] = t[k].astype(str)
            t = t[t[k].isin(t[k].value_counts().head(p["top_n"]).index)]
        if y is None or p["agg"] == "count":
            pv = pd.crosstab(t[color], t[x])
        else:
            pv = t.pivot_table(index=color, columns=x, values=y, aggfunc=p["agg"])
        return px.imshow(pv, text_auto=".2s", aspect="auto", color_continuous_scale=CONT, template=TEMPLATE_ARG,
                         title=title), pv.reset_index()

    # raw-data charts
    need = list(dict.fromkeys(c for c in (x, y, color, size) if c))  # no duplicate column names
    d = d[need].dropna(subset=[c for c in (x, y) if c]) if need else d
    if kind in ("Scatter", "Bubble", "Strip", "Density heatmap", "Density contour") and len(d) > 5000:
        d = d.sample(5000, random_state=0)
    if kind in ("Scatter", "Bubble", "Density heatmap", "Density contour") and not (x and y):
        raise ValueError("This chart needs both an X and a Y column.")
    if kind in ("Box", "Violin", "Strip") and not y:
        raise ValueError("Pick a numeric Y column.")
    if kind in ("Histogram", "ECDF") and not x:
        raise ValueError("Choose an X column.")
    if kind == "Bubble":
        if not size:
            raise ValueError("Pick a numeric Size column.")
        d = d[d[size] > 0]
    marginal = None if p["marginal"] == "none" else p["marginal"]
    if kind in ("Scatter", "Bubble"):
        tl = None if p["trendline"] == "none" else p["trendline"]
        return px.scatter(d, x=x, y=y, color=color, size=size if kind == "Bubble" else None, opacity=p["opacity"],
                          trendline=tl, marginal_x=marginal, marginal_y=marginal, log_x=p["log_x"], log_y=p["log_y"],
                          title=title, color_continuous_scale=CONT, **disc), d
    if kind == "Histogram":
        hn = {"count": None, "percent": "percent", "density": "probability density"}[p["histnorm"]]
        if p["agg"] == "median" and y:
            raise ValueError("Histograms support count, sum, mean, min and max (not median).")
        hf = {"count": "count", "sum": "sum", "mean": "avg", "min": "min", "max": "max"}.get(p["agg"], "count") if y else "count"
        return px.histogram(d, x=x, y=y if hf != "count" else None, color=color, nbins=p["bins"], histnorm=hn,
                            marginal=marginal, opacity=p["opacity"], log_y=p["log_y"], title=title, histfunc=hf,
                            barmode="overlay" if color else "relative", **disc), d
    if kind == "Box":
        return px.box(d, x=x, y=y, color=color, log_y=p["log_y"], title=title, **disc), d
    if kind == "Violin":
        return px.violin(d, x=x, y=y, color=color, box=True, log_y=p["log_y"], title=title, **disc), d
    if kind == "Strip":
        return px.strip(d, x=x, y=y, color=color, log_y=p["log_y"], title=title, **disc), d
    if kind == "ECDF":
        return px.ecdf(d, x=x, color=color, log_x=p["log_x"], title=title, **disc), d
    if kind == "Density heatmap":
        return px.density_heatmap(d, x=x, y=y, nbinsx=p["bins"], nbinsy=p["bins"], title=title,
                                  color_continuous_scale=CONT, template=TEMPLATE_ARG), d
    return px.density_contour(d, x=x, y=y, color=color, title=title, **disc), d


st.divider()
st.subheader("Build your own charts")
st.caption("Don't like what AURA drew? Pick any chart type, columns, aggregation and options below. "
           "Each chart can be downloaded as an interactive HTML file, and its data as CSV.")
n_charts = st.slider("Number of custom charts", 1, 4, 1, key="nch")
all_cols = list(df.columns)
tabs = st.tabs([f"Chart {i + 1}" for i in range(n_charts)])
for i, tab in enumerate(tabs):
    with tab:
        k = f"cb{i}_"
        c1, c2, c3 = st.columns(3)
        kind = c1.selectbox("Chart type", BUILDER_KINDS, key=k + "kind")
        if kind in MULTI_KINDS:
            multi_cols = st.multiselect("Numeric columns", nums, default=nums[:4], max_selections=8, key=k + "multi")
            xs, ys = NONE, NONE
        else:
            multi_cols = []
            xs = c2.selectbox("X (category / horizontal)", [NONE] + all_cols, index=1 if all_cols else 0, key=k + "x")
            ys = c3.selectbox("Y (value)", [NONE] + all_cols, key=k + "y",
                              help="Leave as (none) to count rows.")
        d1, d2, d3 = st.columns(3)
        colr = d1.selectbox("Colour / group by", [NONE] + all_cols, key=k + "color")
        size = d2.selectbox("Bubble size", [NONE] + nums, key=k + "size")
        agg = d3.selectbox("Aggregation", ["count", "sum", "mean", "median", "min", "max"], key=k + "agg")
        with st.expander("More options"):
            e1, e2, e3 = st.columns(3)
            title = e1.text_input("Chart title", key=k + "title")
            top_n = e2.slider("Show top N categories", 3, 50, 15, key=k + "top")
            sort = e3.selectbox("Sort", ["Default", "Largest first", "Smallest first"], key=k + "sort")
            f1, f2, f3 = st.columns(3)
            barmode = f1.selectbox("Bar layout", ["group", "stack", "overlay"], key=k + "bm")
            opacity = f2.slider("Opacity", 0.1, 1.0, 0.8, 0.1, key=k + "op")
            bins = f3.slider("Bins", 5, 100, 30, key=k + "bins")
            g1, g2, g3 = st.columns(3)
            trend = g1.selectbox("Trendline (scatter)", ["none", "ols", "lowess"], key=k + "trend")
            marginal = g2.selectbox("Marginal plot", ["none", "box", "violin", "rug", "histogram"], key=k + "marg")
            histnorm = g3.selectbox("Histogram scale", ["count", "percent", "density"], key=k + "hn")
            h1, h2, h3 = st.columns(3)
            log_x = h1.checkbox("Log X axis", key=k + "lx")
            log_y = h2.checkbox("Log Y axis", key=k + "ly")
            as_date = h3.checkbox("Treat X as a date", key=k + "date")
            date_group = st.selectbox("Group dates by", ["none", "day", "week", "month", "quarter", "year"],
                                      key=k + "dg") if as_date else "none"
            ch = st.slider("Chart height", 250, 800, 480, 10, key=k + "h")
        p = dict(x=xs, y=ys, color=colr, size=size, agg=agg, title=title, top_n=top_n, sort=sort, barmode=barmode,
                 opacity=opacity, bins=bins, trendline=trend, marginal=marginal, histnorm=histnorm, log_x=log_x,
                 log_y=log_y, as_date=as_date, date_group=date_group, multi_cols=multi_cols)
        try:
            fig, plotted = build_chart(kind, df, p)
            fig.update_layout(height=ch, margin=dict(l=10, r=10, t=50, b=10))
            show(fig, k + "fig")
            explain_box(explain.describe_custom(kind, p, df, plotted))
            d_a, d_b = st.columns(2)
            d_a.download_button("Download chart (HTML)", fig.to_html(include_plotlyjs="cdn"), f"chart_{i + 1}.html",
                                "text/html", key=k + "dl1")
            d_b.download_button("Download plotted data (CSV)", plotted.to_csv(index=False), f"chart_{i + 1}_data.csv",
                                "text/csv", key=k + "dl2")
        except Exception as exc:  # show a friendly message instead of a crash
            st.warning(f"Could not draw this chart: {exc}")
