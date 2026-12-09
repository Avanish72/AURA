import common
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Memory", layout="wide")
st.title("Research Memory")
svc = common.service()
st.subheader("Strategy track record")
st.caption("Share of validated hypotheses per test type. AURA uses a smoothed version of this to prioritise future hypotheses. "
           "It is evidence-weighted prioritisation, not proof that the system 'improves'.")
stats = svc.store.strategy_stats()
if stats:
    st.dataframe(pd.DataFrame(stats))
else:
    st.info("No history yet.")
st.subheader("Previous investigations")
sessions = svc.store.list_sessions()
if sessions:
    st.dataframe(pd.DataFrame(sessions)[["id", "objective", "target", "mode", "budget", "status", "created_at"]])
