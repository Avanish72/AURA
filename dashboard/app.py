"""AURA home dashboard. Run: streamlit run dashboard/app.py"""
import common  # noqa: F401  (also puts the project root on sys.path)
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AURA", page_icon="🔬", layout="wide")
svc = common.service()
st.title("🔬 AURA")
st.caption("Autonomous Understanding, Research and Analysis: an agent that proposes hypotheses, tests them, "
           "tries to break its own findings, and remembers what worked.")
c = svc.store.counts()
cols = st.columns(4)
for col, (label, key) in zip(cols, [("Datasets analyzed", "datasets"), ("Hypotheses generated", "hypotheses"),
                                    ("Experiments completed", "experiments"), ("Validated findings", "validated_findings")]):
    col.metric(label, c[key])
st.subheader("Recent research sessions")
sessions = svc.store.list_sessions()[:10]
if sessions:
    st.dataframe(pd.DataFrame(sessions)[["id", "objective", "target", "mode", "budget", "status", "created_at"]])
else:
    st.info("Start on the **Dataset Upload** page in the sidebar.")
st.markdown("**Workflow:** Upload → Explore → Set objective → Review hypotheses → Monitor experiments → Check validation → Read report.")
