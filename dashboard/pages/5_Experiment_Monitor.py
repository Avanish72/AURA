import common
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Experiments", layout="wide")
st.title("Experiment Monitor")
b = common.session_picker()
if not b:
    st.stop()
s = b["session"]
used = (s.get("config") or {}).get("budget_used", len(b["experiments"]))
st.progress(min(1.0, used / s["budget"]), text=f"Status: {s['status']} | budget used {used}/{s['budget']}")
if s["error"]:
    st.error(s["error"])
rows = [{"id": e["id"], "kind": e["kind"], "algorithm": e["algorithm"], "status": e["status"], "seconds": e["duration_s"],
         "error": e["error"], **{f"{sp}.{k}": v for sp, d in e["metrics"].items() for k, v in d.items()}} for e in b["experiments"]]
st.subheader("Experiment history")
if rows:
    st.dataframe(pd.DataFrame(rows))
else:
    st.write("None yet.")
st.subheader("Agent actions")
if b["actions"]:
    st.dataframe(pd.DataFrame(b["actions"])[["created_at", "agent", "action", "detail"]])
st.button("Refresh")
