"""Dataset profiling: types, missing values, duplicates, outliers, correlations."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def infer_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def column_info(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, kind, missing counts, cardinality, example value."""
    n = len(df)
    rows = []
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        unique = int(s.nunique(dropna=True))
        non_null = s.dropna()
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "kind": infer_kind(s),
                "non_null": n - missing,
                "missing": missing,
                "missing_pct": round(100 * missing / n, 2),
                "unique": unique,
                "unique_pct": round(100 * unique / n, 2),
                "example": str(non_null.iloc[0])[:40] if len(non_null) else "",
            }
        )
    return pd.DataFrame(rows)


def profile_dataset(df: pd.DataFrame, near_constant_threshold: float = 0.99) -> dict[str, Any]:
    """High-level structural profile of the dataset."""
    n = len(df)
    info = column_info(df)
    kinds = info.set_index("column")["kind"]
    uniques = info.set_index("column")["unique"]

    numeric = kinds[kinds == "numeric"].index.tolist()
    categorical = kinds[kinds == "categorical"].index.tolist()
    datetime_cols = kinds[kinds == "datetime"].index.tolist()
    boolean = kinds[kinds == "boolean"].index.tolist()

    constant = [c for c in df.columns if uniques[c] <= 1]
    near_constant = []
    for c in df.columns:
        if c in constant:
            continue
        top_share = df[c].value_counts(normalize=True, dropna=True)
        if len(top_share) and top_share.iloc[0] >= near_constant_threshold:
            near_constant.append(c)

    high_cardinality = [c for c in categorical if uniques[c] > 20 and uniques[c] / n >= 0.5]
    non_null = info.set_index("column")["non_null"]
    id_like = [
        c
        for c in df.columns
        if n > 20 and uniques[c] == non_null[c] and kinds[c] in ("categorical", "numeric")
        and (kinds[c] == "categorical" or pd.api.types.is_integer_dtype(df[c]))
    ]

    return {
        "n_rows": n,
        "n_columns": df.shape[1],
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1024**2, 3),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "datetime_columns": datetime_cols,
        "boolean_columns": boolean,
        "constant_columns": constant,
        "near_constant_columns": near_constant,
        "high_cardinality_columns": high_cardinality,
        "identifier_like_columns": id_like,
        "column_info": info,
    }


def detect_missing_values(df: pd.DataFrame, only_missing: bool = True) -> pd.DataFrame:
    out = pd.DataFrame(
        {"column": df.columns, "missing": df.isna().sum().values}
    )
    out["missing_pct"] = (100 * out["missing"] / len(df)).round(2)
    out = out.sort_values("missing", ascending=False).reset_index(drop=True)
    return out[out["missing"] > 0].reset_index(drop=True) if only_missing else out


def detect_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Fully duplicated rows (every column identical). The first occurrence is not counted."""
    mask = df.duplicated(keep="first")
    count = int(mask.sum())
    return {
        "duplicate_rows": count,
        "duplicate_pct": round(100 * count / len(df), 2),
        "example_row_indices": df.index[mask][:20].tolist(),
    }


def detect_outliers(df: pd.DataFrame, method: str = "iqr", threshold: float | None = None) -> pd.DataFrame:
    """Per-column outlier counts. method='iqr' (default 1.5xIQR) or 'zscore' (default |z|>3).

    Outliers are only *flagged*; nothing is removed.
    """
    if method not in ("iqr", "zscore"):
        raise ValueError("method must be 'iqr' or 'zscore'")
    rows = []
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna().astype(float)
        if len(s) < 4 or s.nunique() < 2:
            continue
        if method == "iqr":
            k = 1.5 if threshold is None else threshold
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - k * iqr, q3 + k * iqr
        else:
            k = 3.0 if threshold is None else threshold
            lo, hi = s.mean() - k * s.std(), s.mean() + k * s.std()
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append(
            {
                "column": col,
                "method": method,
                "n_outliers": n_out,
                "outlier_pct": round(100 * n_out / len(s), 2),
                "lower_bound": float(lo),
                "upper_bound": float(hi),
            }
        )
    cols = ["column", "method", "n_outliers", "outlier_pct", "lower_bound", "upper_bound"]
    return pd.DataFrame(rows, columns=cols).sort_values("n_outliers", ascending=False).reset_index(drop=True)


def descriptive_statistics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (numeric_summary, categorical_summary)."""
    num = df.select_dtypes(include="number")
    numeric = num.describe().T if not num.empty else pd.DataFrame()
    if not num.empty:
        numeric["skew"] = num.skew()
    cat = df.select_dtypes(exclude="number")
    categorical = cat.describe().T if not cat.empty else pd.DataFrame()
    return numeric, categorical


def analyze_correlations(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Correlation matrix of non-constant numeric columns.

    NOTE: correlation measures association only. It never proves causation.
    """
    num = df.select_dtypes(include="number")
    num = num.loc[:, num.nunique(dropna=True) > 1]
    if num.shape[1] < 2:
        return pd.DataFrame()
    return num.corr(method=method)


def top_correlated_pairs(corr: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    if corr.empty:
        return pd.DataFrame(columns=["feature_a", "feature_b", "correlation"])
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if not np.isnan(v) and abs(v) >= threshold:
                pairs.append({"feature_a": cols[i], "feature_b": cols[j], "correlation": round(float(v), 4)})
    out = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "correlation"])
    return out.reindex(out["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)
