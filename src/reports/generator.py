"""Phase 11: research report (self-contained HTML; use the browser's Print -> Save as PDF for PDF).

Every number comes from stored, computed results. Nothing is invented.
"""
from __future__ import annotations

import html
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import sklearn

_CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.5}
h2{border-bottom:2px solid #eee;padding-bottom:4px;margin-top:2rem}table{border-collapse:collapse;font-size:13px;margin:8px 0}
td,th{border:1px solid #ddd;padding:4px 8px;text-align:left}th{background:#f5f5f5}.supported{color:#0a7a2f;font-weight:bold}
.unsupported{color:#b00020;font-weight:bold}.inconclusive{color:#b26a00;font-weight:bold}.note{color:#666;font-size:12px}"""
e = html.escape


def _fmt(v, nd=3):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}g}" if isinstance(v, float) else str(v)


def _table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "<p class='note'>None.</p>"
    head = "".join(f"<th>{e(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{e(_fmt(r.get(c)))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def build_report_html(b: dict) -> str:
    s, ds = b["session"], b["dataset"]
    q = ds.get("quality") or {}
    hyps = {h["id"]: h for h in b["hypotheses"]}
    vals = b["validations"]
    out = {"supported": 0, "unsupported": 0, "inconclusive": 0}
    for v in vals:
        out[v["outcome"]] += 1
    models = [x for x in b["experiments"] if x["kind"] == "model"]
    failed = [x for x in b["experiments"] if x["status"] == "failed"]
    cfg = s.get("config") or {}

    summary = (f"AURA investigated <b>{e(ds['filename'])}</b> ({ds['n_rows']} rows, {ds['n_columns']} columns) with the objective: "
               f"&ldquo;{e(s['objective'])}&rdquo;. It generated {len(b['hypotheses'])} hypotheses, ran {len(b['experiments'])} experiments "
               f"(budget {cfg.get('budget_used', '?')}/{s['budget']}), and validated findings on held-out data: "
               f"<b>{out['supported']} supported</b>, {out['unsupported']} unsupported, {out['inconclusive']} inconclusive. "
               f"Run stopped because: {e(str(cfg.get('stop_reason', 'n/a')))}. All findings are associations or predictive results, not causal claims.")

    hyp_rows = [{"hypothesis": h["statement"], "observation": h["observation"], "priority": h["priority"],
                 "testability": h["testability"], "status": h["status"]} for h in b["hypotheses"]]
    model_rows = []
    for m in models:
        mt = m["metrics"]
        model_rows.append({"algorithm": m["algorithm"], "status": m["status"], "cv": mt.get("cv", {}).get("balanced_cv_score"),
                           "test_primary": mt.get("test", {}).get("primary"), "seconds": m["duration_s"], "error": m["error"]})
    unsup = [{"algorithm": x["algorithm"], **x["metrics"].get("descriptive", {})} for x in b["experiments"] if x["kind"] == "unsupervised"]

    vsec = ""
    for v in vals:
        h = hyps.get(v["hypothesis_id"], {})
        li = lambda xs: "".join(f"<li>{e(x)}</li>" for x in xs) or "<li>None</li>"
        vsec += (f"<h3>{e(h.get('statement', ''))} <span class='{v['outcome']}'>[{v['outcome'].upper()}]</span></h3>"
                 f"<p>Test: {e(v['test_used'])} | effect={_fmt(v['effect'])} | CI=[{_fmt(v['ci_low'])}, {_fmt(v['ci_high'])}] | "
                 f"p={_fmt(v['p_value'])} | BH-adjusted p={_fmt(v['p_adjusted'])}</p>"
                 f"<b>Supporting evidence</b><ul>{li(v['supporting'])}</ul><b>Contradictory evidence</b><ul>{li(v['contradictory'])}</ul>"
                 f"<b>Limitations</b><ul>{li(v['limitations'])}</ul>")
    contra = [(hyps.get(v['hypothesis_id'], {}).get('statement', ''), c) for v in vals for c in v["contradictory"]]
    recs = []
    if out["supported"]:
        recs.append("Treat supported findings as leads: confirm with new data and, where decisions depend on cause and effect, use a controlled experiment or a causal-inference design.")
    if out["unsupported"]:
        recs.append("Deprioritise unsupported hypotheses; they did not replicate on independent data.")
    if out["inconclusive"]:
        recs.append("Collect more data for inconclusive hypotheses; current evidence cannot separate signal from noise.")
    for i in q.get("issues", []):
        if i["severity"] in ("high", "medium"):
            recs.append("Data quality: " + i["message"])
    versions = f"Python {sys.version.split()[0]}, pandas {pd.__version__}, numpy {np.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}, {platform.platform()}"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>AURA Research Report #{s['id']}</title><style>{_CSS}</style></head><body>
<h1>AURA Research Report #{s['id']}</h1><p class="note">Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}</p>
<h2>1. Executive summary</h2><p>{summary}</p>
<h2>2. Dataset description</h2><p>{e(ds['filename'])}; SHA-256 {e(ds['fingerprint'][:16])}...; {ds['n_rows']} rows x {ds['n_columns']} columns.</p>
<h2>3. Data-quality analysis</h2><p>Score {_fmt(q.get('quality_score'))} (grade {e(str(q.get('quality_grade')))}). Missing cells: {q.get('missing_cells', 0)}; duplicate rows: {q.get('duplicate_rows', 0)}.</p>
<ul>{''.join(f"<li>{e(i['severity'])}: {e(i['message'])}</li>" for i in q.get('issues', [])) or '<li>No issues.</li>'}</ul>
<h2>4. Important observations &amp; 5. Research hypotheses</h2>{_table(hyp_rows, ['hypothesis', 'observation', 'priority', 'testability', 'status'])}
<h2>6. Experiment methodology</h2><p>The data was split 60/40 into a discovery set (pattern mining, model training) and an independent validation set (all validation). Pairwise tests use rank/chi-square/Kruskal-Wallis tests with Benjamini-Hochberg FDR control. Hypotheses are validated with bootstrap CIs, fold-stability checks and, for inconclusive cases, an alternative permutation design. Predictive models are cross-validated, tuned with Optuna (Bayesian/TPE), selected by CV only, and finally scored on the independent set. Seed: {cfg.get('seed', 42)}.</p>
<h2>7. Algorithms used &amp; 8. Model comparison</h2>{_table(model_rows, ['algorithm', 'status', 'cv', 'test_primary', 'seconds', 'error'])}{_table(unsup, sorted({k for u in unsup for k in u}, key=lambda x: x != 'algorithm')) if unsup else ''}
<h2>9. Statistical validation &amp; 10. Important findings</h2>{vsec or '<p class="note">No validated hypotheses.</p>'}
<h2>11. Contradictory evidence</h2>{_table([{'hypothesis': h, 'evidence': c} for h, c in contra], ['hypothesis', 'evidence'])}
<h2>12. Limitations</h2><ul><li>Findings are associations/predictions, not causal.</li><li>Only pairwise relationships and standard models were examined.</li><li>Validation used one random split; results may differ on other populations.</li>{''.join(f'<li>Failed experiment: {e(str(f["algorithm"]))}: {e(str(f["error"]))}</li>' for f in failed)}</ul>
<h2>13. Recommendations</h2><ul>{''.join(f'<li>{e(r)}</li>' for r in recs) or '<li>None.</li>'}</ul>
<h2>14. Reproducibility</h2><p class="note">Session {s['id']}; dataset fingerprint {e(ds['fingerprint'])}; mode {e(s['mode'])}; seed {cfg.get('seed', 42)}; {e(versions)}.</p></body></html>"""
