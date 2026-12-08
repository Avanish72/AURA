import common
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Validation", layout="wide")
st.title("Discovery Validation")
b = common.session_picker()
if not b:
    st.stop()
hyps = {h["id"]: h for h in b["hypotheses"]}
vals = b["validations"]
if not vals:
    st.info("No validation results yet.")
    st.stop()
pts = [v for v in vals if v["effect"] is not None and v["ci_low"] is not None]
if pts:
    fig = go.Figure()
    for v in pts:
        name = hyps[v["hypothesis_id"]]["statement"][:45]
        fig.add_trace(go.Scatter(x=[v["effect"]], y=[name], mode="markers", error_x=dict(
            type="data", symmetric=False, array=[v["ci_high"] - v["effect"]], arrayminus=[v["effect"] - v["ci_low"]]),
            name=v["outcome"], marker=dict(color={"supported": "green", "unsupported": "red"}.get(v["outcome"], "orange"))))
    fig.update_layout(title="Effect on independent data with 95% bootstrap CI", showlegend=False, height=120 + 40 * len(pts))
    st.plotly_chart(fig)
for v in vals:
    h = hyps.get(v["hypothesis_id"], {})
    icon = {"supported": "✅", "unsupported": "❌"}.get(v["outcome"], "❓")
    with st.expander(f"{icon} {v['outcome'].upper()}: {h.get('statement', '')}"):
        st.write(f"Test: {v['test_used']} | effect={v['effect']} | p={v['p_value']} | BH-adjusted p={v['p_adjusted']}")
        st.markdown("**Supporting evidence**\n" + "\n".join(f"- {x}" for x in v["supporting"]))
        st.markdown("**Contradictory evidence**\n" + "\n".join(f"- {x}" for x in v["contradictory"]))
        st.markdown("**Limitations**\n" + "\n".join(f"- {x}" for x in v["limitations"]))
        for k in ("permutation_importance", "shap_importance"):
            if v["details"].get(k):
                st.write(k.replace("_", " ").title()); st.bar_chart(v["details"][k])
