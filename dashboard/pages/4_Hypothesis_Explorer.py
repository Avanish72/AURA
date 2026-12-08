import common
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hypotheses", layout="wide")
st.title("Hypothesis Explorer")
b = common.session_picker()
if not b:
    st.stop()
hyps = b["hypotheses"]
if not hyps:
    st.warning("No hypotheses: no relationship survived FDR-controlled testing on the discovery data.")
    st.stop()
st.dataframe(pd.DataFrame(hyps)[["id", "test_type", "priority", "testability", "status", "statement"]])
for h in hyps:
    with st.expander(f"[{h['status']}] {h['statement']}"):
        st.markdown(f"**Observation (computed):** {h['observation']}")
        st.markdown(f"**Hypothesis:** {h['statement']}")
        st.markdown(f"**Why test it:** {h['rationale']}")
        st.markdown(f"**Variables:** {', '.join(h['variables'])} | priority {h['priority']} | testability {h['testability']}")
