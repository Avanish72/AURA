"""Data-quality report: findings with severities and a transparent heuristic score."""
from __future__ import annotations

from typing import Any

from src.data_intelligence.profiling import (
    detect_duplicates,
    detect_missing_values,
    detect_outliers,
    profile_dataset,
)
from src.data_intelligence.utils import to_builtin


def _grade(score: float) -> str:
    return "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "D" if score >= 40 else "F"


def generate_quality_report(df, filename: str = "") -> dict[str, Any]:
    """Build a JSON-serialisable quality report.

    Score = 100 minus capped penalties (missing cells, duplicate rows, constant /
    near-constant columns, outlier-heavy columns). It is a heuristic summary, not a statistical test.
    """
    prof = profile_dataset(df)
    missing = detect_missing_values(df)
    dups = detect_duplicates(df)
    outliers = detect_outliers(df)

    total_cells = df.shape[0] * df.shape[1]
    missing_cells = int(df.isna().sum().sum())
    missing_pct = 100 * missing_cells / total_cells
    heavy_outlier_cols = outliers[outliers["outlier_pct"] > 5]["column"].tolist() if not outliers.empty else []

    issues: list[dict[str, str]] = []

    def add(sev: str, msg: str) -> None:
        issues.append({"severity": sev, "message": msg})

    if missing_cells:
        worst = missing.iloc[0]
        sev = "high" if missing_pct > 20 else "medium" if missing_pct > 5 else "low"
        add(sev, f"{missing_cells} missing cells ({missing_pct:.2f}%). Worst column: '{worst['column']}' ({worst['missing_pct']}%).")
    if dups["duplicate_rows"]:
        sev = "high" if dups["duplicate_pct"] > 5 else "medium"
        add(sev, f"{dups['duplicate_rows']} fully duplicated rows ({dups['duplicate_pct']}%).")
    if prof["constant_columns"]:
        add("medium", f"Constant columns (no information): {prof['constant_columns']}")
    if prof["near_constant_columns"]:
        add("low", f"Near-constant columns (>=99% one value): {prof['near_constant_columns']}")
    if prof["high_cardinality_columns"]:
        add("low", f"High-cardinality categorical columns: {prof['high_cardinality_columns']}")
    if prof["identifier_like_columns"]:
        add("low", f"Identifier-like columns (all values unique; usually not predictive, may leak): {prof['identifier_like_columns']}")
    if heavy_outlier_cols:
        add("medium", f"Columns with >5% IQR outliers: {heavy_outlier_cols}")

    score = 100.0
    score -= min(30, missing_pct * 1.5)
    score -= min(20, dups["duplicate_pct"] * 2)
    score -= min(10, 5 * len(prof["constant_columns"]))
    score -= min(5, 2 * len(prof["near_constant_columns"]))
    score -= min(10, 2 * len(heavy_outlier_cols))
    score = round(max(score, 0.0), 1)

    return to_builtin(
        {
            "filename": filename,
            "n_rows": prof["n_rows"],
            "n_columns": prof["n_columns"],
            "memory_mb": prof["memory_mb"],
            "missing_cells": missing_cells,
            "missing_pct": round(missing_pct, 2),
            "duplicate_rows": dups["duplicate_rows"],
            "quality_score": score,
            "quality_grade": _grade(score),
            "issues": issues,
            "missing_by_column": missing,
            "outliers_by_column": outliers,
            "column_types": {
                "numeric": prof["numeric_columns"],
                "categorical": prof["categorical_columns"],
                "datetime": prof["datetime_columns"],
                "boolean": prof["boolean_columns"],
            },
        }
    )
