import re

import numpy as np
import pandas as pd
import pytest

from benchmarks.synthetic import make_dataset
from src.data_intelligence import explain as ex
from src.reports.editor import apply_edits, parse_report, plain_text, sanitize_html, text_to_html


@pytest.fixture(scope="module")
def df():
    return make_dataset(600, 2)


def test_number_format():
    assert [ex.fmt(v) for v in (273.0, 6.9, 0.5, 12345.6, 12.34)] == ["273", "6.9", "0.5", "12,346", "12.3"]


def test_numeric_description_uses_real_numbers(df):
    t = ex.describe_numeric(df["age"], "age", "Histogram")
    assert f"{df['age'].median():.1f}".rstrip("0").rstrip(".") in t and "How to read it" in t


def test_bimodal_and_outlier_detection():
    rng = np.random.default_rng(0)
    two = pd.Series(np.concatenate([rng.normal(0, 1, 300), rng.normal(10, 1, 300)]))
    assert "two separate clusters" in ex.describe_numeric(two, "x", "")
    out = pd.Series(list(rng.normal(0, 1, 200)) + [50])
    assert "unusually high or low" in ex.describe_numeric(out, "x", "") and "1 values" in ex.describe_numeric(out, "x", "")


def test_categorical_and_relationship_text(df):
    assert "most common" in ex.describe_categorical(df["plan"], "plan", "Pie")
    t = ex.describe_relationship(df, "plan", "income", "kruskal_wallis", "eta_squared", 0.2, 1e-5, 600)
    assert "highest typical value" in t and "does not show that one column causes" in t
    near = ex.describe_relationship(df, "age", "income", "spearman", "spearman_rho", 0.99, 1e-9, 600, "positive")
    assert "calculated from the other" in near


def test_correlation_and_custom_descriptions(df):
    assert "Strongest pairs" in ex.describe_correlations(df[["age", "income", "tenure"]].corr())
    g = df.groupby("plan").size().reset_index(name="count")
    t = ex.describe_custom("Bar", dict(x="plan", y="(none)", color="(none)", agg="count"), df, g)
    assert "highest" in t and "How to read it" in t
    assert "rank correlation" in ex.describe_custom("Scatter", dict(x="age", y="income"), df, df)
    assert isinstance(ex.describe_custom("Funnel", dict(x="nope"), df, g), str)  # never raises


@pytest.fixture(scope="module")
def report():
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from src.memory.store import MemoryStore
    from src.service import ResearchService
    store = MemoryStore("ed", create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}))
    svc = ResearchService("ed", store)
    ds = svc.upload_dataset(make_dataset(500, 1).to_csv(index=False).encode(), "d.csv")
    sid = svc.create_session(ds["id"], "t", "churn", budget=6, mode="quick")
    svc.run_session(sid)
    return store.get_report(sid)


def test_editor_applies_all_edits_safely(report):
    _, _, secs = parse_report(report)
    edits = {"title": "A <i>T</i>", "author": "Me", "summary": "New **summary**\n\n- a\n- b", "hidden": [secs[2]["title"]],
             "notes": {secs[1]["title"]: "my note"}, "custom": [{"title": "Extra", "body": "hello <script>x</script>"}],
             "footer": "end"}
    out = apply_edits(report, edits)
    assert "<h1>A &lt;i&gt;T&lt;/i&gt;</h1>" in out and "Prepared by Me" in out and "<b>summary</b>" in out
    assert f"<h2>{secs[2]['title']}</h2>" not in out and "my note" in out and "Analyst notes" in out
    assert "<script>" not in out and out.index("Extra") < out.index("Reproducibility") and "end" in out
    assert "AURA investigated" not in out


def test_no_edits_changes_nothing(report):
    body = lambda h: re.search(r"<body>(.*)</body>", h, re.S).group(1)
    assert body(apply_edits(report, {})) == body(report)
    assert apply_edits("<p>not a report</p>", {"title": "x"}) == "<p>not a report</p>"


def test_sanitizer_and_text_helpers():
    bad = '<p onclick="x()">hi</p><script>alert(1)</script><a href="javascript:alert(2)">l</a><iframe src="//e.com"></iframe><img src=x onerror=alert(3)>'
    out = sanitize_html(bad)
    assert not re.search(r"<script|<iframe|onclick|onerror|javascript:", out, re.I) and "hi" in out
    assert text_to_html("a\n\n- x\n- y") == "<p>a</p><ul><li>x</li><li>y</li></ul>"
    assert plain_text("<p>Hello&nbsp;<b>w</b></p>") == "Hello w"
