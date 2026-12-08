import common
import streamlit as st

from src.agents.llm import get_llm

st.set_page_config(page_title="Research Objective", layout="wide")
st.title("Research Objective")
svc = common.service()
ds = common.sidebar_dataset()
if not ds:
    st.info("Upload a dataset first.")
    st.stop()
df = svc.load_df(ds["id"])
objective = st.text_area("Objective", "Investigate this dataset and discover important patterns, relationships and insights that could help improve business decisions.")
target = st.selectbox("Optional prediction target (leave empty for unsupervised analysis)", [""] + list(df.columns))
mode = st.radio("Research mode", ["quick", "standard", "deep"], index=1, horizontal=True,
                help="Controls bootstrap size, Optuna trials and permutation count.")
budget = st.slider("Experiment budget (model fits + hypothesis tests)", 4, 60, 20)
replicate = st.checkbox("Allow deliberate replication of hypotheses tested in earlier sessions")
llm_ok = get_llm() is not None
allow_external = st.checkbox("Allow LLM calls (external; only rewords rationales, never produces numbers)", disabled=not llm_ok,
                             help="Set LLM_API_KEY in .env to enable.")
if st.button("Start investigation", type="primary"):
    try:
        sid = svc.create_session(ds["id"], objective, target or None, budget, mode, replicate, allow_external)
        st.session_state["session_id"] = sid
        with st.spinner("AURA is investigating..."):
            svc.run_session(sid)
        st.success(f"Session #{sid} finished. Open the Hypothesis, Experiment, Validation or Report pages.")
    except Exception as exc:
        st.error(f"Run failed: {exc}")
