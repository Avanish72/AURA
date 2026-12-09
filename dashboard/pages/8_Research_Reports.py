"""Research Reports: read, EDIT and download the report.

Edit tab: change the title and summary, hide sections, add notes under any section, add your own sections.
Advanced tab: edit the report's HTML directly. Edits can be saved with the session.
"""
import hashlib

import common
import pandas as pd
import plotly.express as px
import streamlit as st

from src.reports.editor import apply_edits, parse_report, plain_text, sanitize_html

st.set_page_config(page_title="Reports", layout="wide")
st.title("Research Reports")
b = common.session_picker()
if not b:
    st.stop()
svc = common.service()
sid = b["session"]["id"]
original = svc.store.get_report(sid)
if not original:
    st.info("Report not available (session not finished).")
    st.stop()

models = [{"algorithm": e["algorithm"], "cv": e["metrics"].get("cv", {}).get("balanced_cv_score"),
           "test": e["metrics"].get("test", {}).get("primary")} for e in b["experiments"] if e["kind"] == "model" and e["status"] == "completed"]
if models:
    st.plotly_chart(px.bar(pd.DataFrame(models).melt("algorithm"), x="algorithm", y="value", color="variable", barmode="group",
                           title="Model comparison (CV vs held-out test)"))
    st.caption("Chart: dark bars = cross-validation score on training data, light bars = score on the held-out test split. "
               "Bars at about the same height mean the model is not simply memorising the training data.")

cfg = b["session"].get("config") or {}
saved = cfg.get("report_edits") or {}
_, _, sections = parse_report(original)
titles = [s["title"] for s in sections]
P = f"rp{sid}_"
default_summary = plain_text(sections[0]["html"]) if sections else ""


def init(key, value):
    st.session_state.setdefault(P + key, value)


init("title", saved.get("title", ""))
init("author", saved.get("author", ""))
init("summary", saved.get("summary") or default_summary)
init("footer", saved.get("footer", ""))
init("ncustom", len(saved.get("custom", [])))
init("useraw", bool(saved.get("raw_html")))
for i, t in enumerate(titles):
    init(f"inc{i}", t not in saved.get("hidden", []))
    init(f"note{i}", saved.get("notes", {}).get(t, ""))
for i, c in enumerate(saved.get("custom", [])):
    init(f"ct{i}", c.get("title", ""))
    init(f"cb{i}", c.get("body", ""))


def _reset():
    for k in [k for k in st.session_state if k.startswith(P)]:
        del st.session_state[k]
    now = svc.store.get_session(sid).get("config") or {}
    svc.store.update_session(sid, config={k: v for k, v in now.items() if k != "report_edits"})


tab_edit, tab_prev, tab_adv = st.tabs(["Edit", "Preview & download", "Advanced (HTML)"])

# ---------------- Edit ----------------
with tab_edit:
    st.caption("Change the report in plain text. Blank line = new paragraph; start lines with '- ' for bullets; "
               "**bold** works. Your text is shown exactly as typed.")
    c1, c2 = st.columns(2)
    c1.text_input("Report title (leave empty to keep the original)", key=P + "title")
    c2.text_input("Prepared by", key=P + "author")
    st.text_area("Executive summary (edit freely)", height=170, key=P + "summary",
                 help="Prefilled with the summary AURA wrote from your results.")
    with st.expander("Section notes and visibility", expanded=False):
        st.caption("Untick a section to hide it. Anything you type under 'Your notes' is added to that section as an Analyst note.")
        for i, t in enumerate(titles):
            with st.container(border=True):
                st.checkbox(f"Include: {t}", key=P + f"inc{i}")
                st.text_area("Your notes", key=P + f"note{i}", height=80)
    with st.expander("Add your own sections", expanded=bool(saved.get("custom"))):
        st.number_input("Number of extra sections", 0, 8, key=P + "ncustom")
        for i in range(int(st.session_state[P + "ncustom"])):
            st.text_input(f"Section {i + 1} title", key=P + f"ct{i}")
            st.text_area(f"Section {i + 1} text", key=P + f"cb{i}", height=110)
    st.text_area("Closing note (added at the end)", key=P + "footer", height=70)

summary = st.session_state[P + "summary"]
edits = {
    "title": st.session_state[P + "title"],
    "author": st.session_state[P + "author"],
    "summary": "" if summary.strip() == default_summary.strip() else summary,
    "hidden": [t for i, t in enumerate(titles) if not st.session_state[P + f"inc{i}"]],
    "notes": {t: st.session_state[P + f"note{i}"] for i, t in enumerate(titles) if st.session_state[P + f"note{i}"].strip()},
    "custom": [{"title": st.session_state.get(P + f"ct{i}", ""), "body": st.session_state.get(P + f"cb{i}", "")}
               for i in range(int(st.session_state[P + "ncustom"]))],
    "footer": st.session_state[P + "footer"],
}
structured = apply_edits(original, edits)
base_hash = hashlib.md5(structured.encode()).hexdigest()[:10]

# ---------------- Advanced ----------------
with tab_adv:
    st.caption("For full control, edit the report's HTML. Do your normal edits first: if you change something on the Edit tab "
               "afterwards, this box starts again from the updated report. Scripts are always removed.")
    use_raw = st.checkbox("Edit the HTML directly", key=P + "useraw")
    final = structured
    if use_raw:
        start = saved["raw_html"] if saved.get("raw_html") and saved.get("raw_base") == base_hash else structured
        final = st.text_area("Report HTML", value=start, height=520, key=P + f"raw_{base_hash}")
safe = sanitize_html(final)

# ---------------- Preview & download ----------------
with tab_prev:
    a, bcol, ccol = st.columns([1, 1, 2])
    a.download_button("Download HTML report", safe, f"aura_report_{sid}.html", "text/html", key=P + "dl")
    if bcol.button("Save my edits", key=P + "save"):
        svc.store.update_session(sid, config={**cfg, "report_edits": {**edits, "raw_html": final if use_raw else "",
                                                                         "raw_base": base_hash}})
        st.success("Edits saved with this session. They will be here next time you open it.")
    ccol.button("Reset to the original report", key=P + "reset", on_click=_reset)
    st.caption("To get a PDF: open the downloaded HTML in your browser and use Print -> Save as PDF.")
    if hasattr(st, "iframe"):
        st.iframe(safe, height=900)
    else:  # older Streamlit versions
        import streamlit.components.v1 as components
        components.html(safe, height=900, scrolling=True)
