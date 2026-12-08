import common
import streamlit as st

from src.data_intelligence import DatasetLoadError, profile_dataset

st.set_page_config(page_title="Dataset Upload", layout="wide")
st.title("Dataset Upload")
svc = common.service()
up = st.file_uploader("Upload CSV or Excel (.xlsx)", type=["csv", "xlsx"])
if up is not None:
    try:
        ds = svc.upload_dataset(up.getvalue(), up.name)
        st.session_state["dataset_id"] = ds["id"]
        st.success(f"Saved dataset #{ds['id']} ({ds['n_rows']} rows). The original file is preserved unmodified.")
    except DatasetLoadError as exc:
        st.error(str(exc))
ds = common.sidebar_dataset()
if ds:
    df = svc.load_df(ds["id"])
    q = ds["quality"]
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{ds['n_rows']:,}")
    b.metric("Columns", ds["n_columns"])
    c.metric("Missing cells", q["missing_cells"])
    d.metric("Quality score", f"{q['quality_score']} ({q['quality_grade']})")
    st.subheader("Preview")
    st.dataframe(df.head(100))
    st.subheader("Columns")
    st.dataframe(profile_dataset(df)["column_info"])
    for i in q["issues"]:
        {"high": st.error, "medium": st.warning}.get(i["severity"], st.info)(i["message"])
