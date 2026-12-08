import common
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Reports", layout="wide")
st.title("Research Reports")
b = common.session_picker()
if not b:
    st.stop()
html = common.service().store.get_report(b["session"]["id"])
if not html:
    st.info("Report not available (session not finished).")
    st.stop()
models = [{"algorithm": e["algorithm"], "cv": e["metrics"].get("cv", {}).get("balanced_cv_score"),
           "test": e["metrics"].get("test", {}).get("primary")} for e in b["experiments"] if e["kind"] == "model" and e["status"] == "completed"]
if models:
    st.plotly_chart(px.bar(pd.DataFrame(models).melt("algorithm"), x="algorithm", y="value", color="variable", barmode="group",
                           title="Model comparison (CV vs held-out test)"))
st.download_button("Download HTML report", html, f"aura_report_{b['session']['id']}.html", "text/html")
st.caption("To get a PDF: open the downloaded HTML and use Print -> Save as PDF.")
components.html(html, height=900, scrolling=True)
