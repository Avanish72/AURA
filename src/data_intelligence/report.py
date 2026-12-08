"""generate_eda_report(): self-contained HTML + JSON data-quality report."""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone

import pandas as pd

from src.data_intelligence.profiling import (
    analyze_correlations,
    descriptive_statistics,
    top_correlated_pairs,
)
from src.data_intelligence.quality import generate_quality_report

_CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222}
h1{margin-bottom:0}h2{border-bottom:2px solid #eee;padding-bottom:4px;margin-top:2rem}
table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border:1px solid #ddd;padding:4px 8px;text-align:right}
th{background:#f5f5f5}.sev-high{color:#b00020}.sev-medium{color:#b26a00}.sev-low{color:#555}
.score{font-size:2rem;font-weight:bold}.note{color:#666;font-size:12px}"""


def _table(df: pd.DataFrame, max_rows: int = 50) -> str:
    if df is None or df.empty:
        return "<p class='note'>None found.</p>"
    return df.head(max_rows).round(4).to_html(escape=True, border=0)


def generate_eda_report(df: pd.DataFrame, filename: str, fingerprint: str = "") -> tuple[str, dict]:
    """Return (html_string, quality_report_dict). Every number comes from computed statistics."""
    q = generate_quality_report(df, filename)
    numeric, categorical = descriptive_statistics(df)
    corr = analyze_correlations(df)
    pairs = top_correlated_pairs(corr)
    issues = "".join(
        f"<li class='sev-{html.escape(i['severity'])}'><b>{html.escape(i['severity'].upper())}</b>: {html.escape(i['message'])}</li>"
        for i in q["issues"]
    ) or "<li>No issues detected.</li>"
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>AURA Data-Quality Report</title>
<style>{_CSS}</style></head><body>
<h1>AURA Data-Quality Report</h1>
<p class="note">File: {html.escape(filename)} | SHA-256: {html.escape(fingerprint[:16])} | Generated: {generated}</p>
<h2>Summary</h2>
<p class="score">Quality score: {q['quality_score']} / 100 (grade {q['quality_grade']})</p>
<p>{q['n_rows']} rows x {q['n_columns']} columns, {q['memory_mb']} MB in memory. Missing cells: {q['missing_cells']} ({q['missing_pct']}%). Duplicate rows: {q['duplicate_rows']}.</p>
<p class="note">The score is a heuristic summary (capped penalties), not a statistical test.</p>
<h2>Issues</h2><ul>{issues}</ul>
<h2>Missing values</h2>{_table(pd.DataFrame(q['missing_by_column']))}
<h2>Outliers (IQR rule, flagged only, nothing removed)</h2>{_table(pd.DataFrame(q['outliers_by_column']))}
<h2>Numeric summary</h2>{_table(numeric)}
<h2>Categorical summary</h2>{_table(categorical)}
<h2>Strongly correlated pairs (|r| &ge; 0.7)</h2>{_table(pairs)}
<p class="note">Correlation indicates association only and does not establish causation.</p>
<h2>Reproducibility</h2><p class="note">Raw file preserved unmodified; no cleaning was applied to produce this report.</p>
</body></html>"""
    return page, q


def report_to_json(q: dict) -> str:
    return json.dumps(q, indent=2, default=str)
