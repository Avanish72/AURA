import io

import pandas as pd
import pytest

from src.data_intelligence import (
    CleaningLog,
    DatasetLoadError,
    analyze_correlations,
    detect_duplicates,
    detect_missing_values,
    detect_outliers,
    drop_duplicates_logged,
    generate_eda_report,
    generate_quality_report,
    load_dataset,
    profile_dataset,
)


def _csv_bytes(df):
    return df.to_csv(index=False).encode()


def test_load_csv_and_preserve_raw(sample_df, tmp_path, monkeypatch):
    from src.config import settings
    monkeypatch.setattr("src.data_intelligence.loader.settings", type(settings)(raw_dir=tmp_path))
    ds = load_dataset(_csv_bytes(sample_df), "my data.csv")
    assert ds.df.shape == sample_df.shape
    assert ds.raw_path.exists() and ds.raw_path.read_bytes() == _csv_bytes(sample_df)
    assert len(ds.fingerprint) == 64


def test_load_excel(sample_df):
    buf = io.BytesIO()
    sample_df.to_excel(buf, index=False)
    ds = load_dataset(buf.getvalue(), "d.xlsx", save_raw=False)
    assert ds.df.shape == sample_df.shape


@pytest.mark.parametrize("name,content", [("a.exe", b"abc"), ("a.csv", b""), ("a.csv", b"only_header\n")])
def test_invalid_uploads_rejected(name, content):
    with pytest.raises(DatasetLoadError):
        load_dataset(content, name, save_raw=False)


def test_missing_values(sample_df):
    m = detect_missing_values(sample_df)
    assert m.iloc[0]["column"] == "with_missing"
    assert m.iloc[0]["missing"] == int(sample_df["with_missing"].isna().sum())


def test_duplicates(sample_df):
    assert detect_duplicates(sample_df)["duplicate_rows"] == 2


def test_outliers_flags_planted_value(sample_df):
    out = detect_outliers(sample_df).set_index("column")
    assert out.loc["x", "n_outliers"] >= 1


def test_profile_detects_structure(sample_df):
    p = profile_dataset(sample_df)
    assert "const" in p["constant_columns"]
    assert "category" in p["categorical_columns"]
    assert "x" in p["numeric_columns"]


def test_correlations(sample_df):
    corr = analyze_correlations(sample_df, method="spearman")  # robust to the planted outlier
    assert "const" not in corr.columns
    assert corr.loc["x", "y"] > 0.9


def test_quality_report_is_json_safe_and_sensible(sample_df):
    import json
    q = generate_quality_report(sample_df, "t.csv")
    json.dumps(q)  # must not raise
    assert 0 <= q["quality_score"] <= 100 and q["issues"]


def test_cleaning_is_non_destructive_and_logged(sample_df):
    log = CleaningLog()
    before = len(sample_df)
    cleaned = drop_duplicates_logged(sample_df, log)
    assert len(sample_df) == before and len(cleaned) == before - 2
    assert log.entries[0]["rows_removed"] == 2


def test_html_report(sample_df):
    html_text, q = generate_eda_report(sample_df, "t.csv", "abc")
    assert "AURA Data-Quality Report" in html_text and "Quality score" in html_text
