"""Auto Dashboard: charts are chosen automatically from the active dataset (no configuration needed)."""
import common
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_intelligence import analyze_correlations, detect_duplicates, profile_dataset, visuals
from src.discovery.patterns import assoc_kind, discover_patterns

st.set_page_config(page_title="Dashboard", layout="wide")
st.title("Auto Dashboard")
st.caption("Built automatically from your dataset. Relationships shown are statistical associations "
           "(FDR-corrected), not proven causes. Use 'Research Objective' to validate them on held-out data.")

ds = common.sidebar_dataset()
if not ds:
    st.info("Upload a dataset first (Dataset Upload page).")
    st.stop()


@st.cache_data(show_spinner="Reading dataset...")
def _load(owner_id: str, dataset_id: int) -> pd.DataFrame:
    return common.service().load_df(dataset_id)


@st.cache_data(show_spinner="Looking for relationships...")
def _patterns(sample: pd.DataFrame) -> pd.DataFrame:
    return discover_patterns(sample, seed=0)


def _small(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=45, b=10))
    return fig


df = _load(st.session_state["owner_id"], ds["id"])
full_prof = profile_dataset(df)
skip = set(full_prof["constant_columns"]) | set(full_prof["identifier_like_columns"]) | set(full_prof["high_cardinality_columns"])

# ---- optional filters (up to 3 low-cardinality categorical columns) ----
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

# ---- KPIs ----
miss_pct = 100 * df.isna().sum().sum() / df.size
dups = detect_duplicates(df)["duplicate_rows"]
k = st.columns(6)
for col, (label, val) in zip(k, [("Rows", f"{len(df):,}"), ("Columns", df.shape[1]), ("Numeric", len(nums)),
                                  ("Categorical", len(cats)), ("Missing", f"{miss_pct:.1f}%"), ("Duplicates", dups)]):
    col.metric(label, val)

# ---- auto insights (all computed, nothing invented) ----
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

# ---- distributions ----
st.subheader("Distributions")
charts = [("num", c) for c in nums[:6]] + [("cat", c) for c in cats[:6]]
if not charts:
    st.info("No numeric or low-cardinality categorical columns to chart.")
for i in range(0, len(charts), 3):
    cols = st.columns(3)
    for col, (kind, c) in zip(cols, charts[i:i + 3]):
        if kind == "num":
            col.plotly_chart(_small(px.histogram(df, x=c, nbins=30, title=c)), key=f"h_{c}")
        else:
            counts = df[c].astype("string").fillna("<missing>").value_counts().head(15).reset_index()
            counts.columns = [c, "count"]
            col.plotly_chart(_small(px.bar(counts, x=c, y="count", title=c)), key=f"b_{c}")

# ---- relationships ----
st.subheader("Key relationships (auto-detected)")
target = st.selectbox("Focus on one column (optional)", ["(none)"] + [c for c in df.columns if c not in skip])
sample = df.sample(min(len(df), 8000), random_state=0)
pats = _patterns(sample)
shown = 0
if len(pats):
    sig = pats[pats["significant"]].copy()
    if target != "(none)":
        sig = sig[(sig["var_a"] == target) | (sig["var_b"] == target)]
    sig = sig.reindex(sig["effect"].abs().sort_values(ascending=False).index).head(6)
    for i in range(0, len(sig), 2):
        cols = st.columns(2)
        for col, r in zip(cols, sig.iloc[i:i + 2].itertuples()):
            a, b = r.var_a, r.var_b
            ka, kb = assoc_kind(sample[a]), assoc_kind(sample[b])
            if ka == "num" and kb == "num":
                fig = px.scatter(sample.sample(min(len(sample), 2000), random_state=0), x=a, y=b, opacity=0.5)
            elif ka != kb:
                num, cat = (a, b) if ka == "num" else (b, a)
                fig = px.box(sample, x=cat, y=num)
            else:
                fig = px.imshow(pd.crosstab(sample[a], sample[b], normalize="index"), text_auto=".0%", aspect="auto",
                                labels=dict(x=b, y=a, color="share"))
            fig.update_layout(title=f"{a} vs {b}")
            col.plotly_chart(_small(fig, 360), key=f"p_{a}_{b}")
            col.caption(f"{r.test}: {r.effect_name} = {r.effect:.3f}, adjusted p = {r.p_adj:.2g}, n = {r.n}")
            shown += 1
if not shown:
    st.info("No statistically significant relationships found (after correcting for multiple tests). "
            "That is a valid result: the data may contain no detectable patterns.")

# ---- correlation heatmap ----
corr = analyze_correlations(df[nums]) if len(nums) >= 2 else pd.DataFrame()
if not corr.empty:
    st.subheader("Numeric correlations")
    st.plotly_chart(visuals.correlation_heatmap(corr), key="corr")