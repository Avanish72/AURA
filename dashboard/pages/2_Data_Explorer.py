import common
import streamlit as st

from src.data_intelligence import (analyze_correlations, descriptive_statistics, detect_missing_values, detect_outliers,
                                   profile_dataset, visuals)

st.set_page_config(page_title="Data Explorer", layout="wide")
st.title("Data Explorer")
ds = common.sidebar_dataset()
if not ds:
    st.info("Upload a dataset first.")
    st.stop()
df = common.service().load_df(ds["id"])
prof = profile_dataset(df)
t1, t2, t3, t4, t5 = st.tabs(["Statistics", "Missing values", "Correlations", "Distributions", "Outliers"])
with t1:
    num, cat = descriptive_statistics(df)
    st.dataframe(num)
    st.dataframe(cat)
with t2:
    m = detect_missing_values(df)
    if m.empty:
        st.success("No missing values.")
    else:
        st.dataframe(m)
        st.plotly_chart(visuals.missing_bar(m))
with t3:
    corr = analyze_correlations(df)
    if corr.empty:
        st.write("Need 2+ numeric columns.")
    else:
        st.plotly_chart(visuals.correlation_heatmap(corr))
with t4:
    if prof["numeric_columns"]:
        st.plotly_chart(visuals.histogram(df, st.selectbox("Numeric column", prof["numeric_columns"])))
    if prof["categorical_columns"]:
        st.plotly_chart(visuals.category_bar(df, st.selectbox("Categorical column", prof["categorical_columns"])))
with t5:
    st.dataframe(detect_outliers(df))
    if prof["numeric_columns"]:
        st.plotly_chart(visuals.outlier_box(df, st.selectbox("Box plot column", prof["numeric_columns"])))
