"""Phase 3: statistical pattern discovery with Benjamini-Hochberg multiple-testing correction."""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.data_intelligence.profiling import profile_dataset

MAX_LEVELS = 30


@dataclass
class Association:
    var_a: str
    var_b: str
    test: str
    statistic: float
    p_value: float
    effect: float
    effect_name: str
    direction: str
    n: int


def assoc_kind(s: pd.Series) -> str:
    """'num' (continuous-ish), 'cat' (few levels) or 'skip'."""
    if pd.api.types.is_bool_dtype(s):
        return "cat"
    if pd.api.types.is_numeric_dtype(s):
        return "num" if s.nunique(dropna=True) > 10 else "cat"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "skip"
    return "cat" if s.nunique(dropna=True) <= MAX_LEVELS else "skip"


def association(df: pd.DataFrame, a: str, b: str, min_n: int = 20) -> Association | None:
    """Pick an appropriate test for the pair (a, b) and return statistic, p-value and effect size."""
    sub = df[[a, b]].dropna()
    n = len(sub)
    if n < min_n:
        return None
    ka, kb = assoc_kind(sub[a]), assoc_kind(sub[b])
    if "skip" in (ka, kb):
        return None
    try:
        if ka == "num" and kb == "num":
            if sub[a].nunique() < 2 or sub[b].nunique() < 2:
                return None
            rho, p = stats.spearmanr(sub[a], sub[b])
            res = Association(a, b, "spearman", float(rho), float(p), float(rho), "spearman_rho",
                              "positive" if rho > 0 else "negative", n)
        elif ka != kb:
            num, cat = (a, b) if ka == "num" else (b, a)
            groups = [g.to_numpy(float) for _, g in sub.groupby(cat)[num] if len(g) >= 3]
            if len(groups) < 2:
                return None
            if len(groups) == 2:
                stat, p = stats.mannwhitneyu(*groups)
                test = "mann_whitney_u"
            else:
                stat, p = stats.kruskal(*groups)
                test = "kruskal_wallis"
            allv = np.concatenate(groups)
            gm = allv.mean()
            sst = ((allv - gm) ** 2).sum()
            ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
            eta = float(ssb / sst) if sst > 0 else 0.0
            res = Association(a, b, test, float(stat), float(p), eta, "eta_squared", "n/a", n)
        else:
            ct = pd.crosstab(sub[a], sub[b])
            if min(ct.shape) < 2:
                return None
            chi2, p, _, _ = stats.chi2_contingency(ct)
            v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
            res = Association(a, b, "chi_square", float(chi2), float(p), v, "cramers_v", "n/a", n)
    except ValueError:
        return None
    return res if np.isfinite(res.p_value) and np.isfinite(res.effect) else None


def discover_patterns(df: pd.DataFrame, alpha: float = 0.05, max_pairs: int = 800, seed: int = 0) -> pd.DataFrame:
    """Test all column pairs, then control the false discovery rate (BH).

    Returns one row per tested pair with p_value, p_adj and a `significant` flag.
    `attrs['n_tests']` records how many tests were run (important for honesty about multiplicity).
    """
    prof = profile_dataset(df)
    skip = set(prof["constant_columns"]) | set(prof["identifier_like_columns"])
    cols = [c for c in df.columns if c not in skip and assoc_kind(df[c]) != "skip"]
    pairs = list(itertools.combinations(cols, 2))
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_pairs, replace=False)]
    rows = [asdict(r) for a, b in pairs if (r := association(df, a, b)) is not None]
    cols_out = list(Association.__dataclass_fields__) + ["p_adj", "significant"]
    out = pd.DataFrame(rows)
    if out.empty:
        out = pd.DataFrame(columns=cols_out)
    else:
        out["p_adj"] = multipletests(out["p_value"], method="fdr_bh")[1]
        out["significant"] = out["p_adj"] < alpha
        out = out.sort_values("p_adj").reset_index(drop=True)
    out.attrs["n_tests"] = len(rows)
    return out
