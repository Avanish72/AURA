"""Phase 6: Discovery Validation Engine. AURA tries to *break* its own findings."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from statsmodels.stats.multitest import multipletests

from src.discovery.patterns import association
from src.experimentation.engine import SupervisedData, prep_X

NO_CAUSATION = "Association only: causation is not established (needs an identification strategy and assumptions)."


def bootstrap_ci(stat_fn, df: pd.DataFrame, n_boot: int = 200, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        s = df.iloc[rng.integers(0, len(df), len(df))]
        try:
            v = stat_fn(s)
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _effect(s: pd.DataFrame, a: str, b: str):
    r = association(s, a, b)
    return None if r is None else r.effect


def validate_association(df_val: pd.DataFrame, hyp: dict, n_boot: int = 200, seed: int = 0) -> dict[str, Any]:
    """Re-test a hypothesis on data that was NOT used to discover it."""
    a, b = hyp["variables"]
    res = association(df_val, a, b)
    if res is None:
        return {"key": hyp["key"], "test_used": hyp["test_type"], "p_value": None, "effect": None,
                "effect_name": hyp["effect_name"], "ci_low": None, "ci_high": None, "n": 0,
                "discovery_effect": hyp["effect"], "direction_consistent": False, "effect_ratio": 0.0,
                "fold_consistency": 0.0, "error": "Test could not be computed on validation data."}
    lo, hi = bootstrap_ci(lambda s: _effect(s, a, b), df_val, n_boot, seed)
    # robustness: does the effect hold in each of 5 disjoint folds?
    folds = np.array_split(np.random.default_rng(seed).permutation(len(df_val)), 5)
    ok = 0
    for f in folds:
        e = _effect(df_val.iloc[f], a, b)
        if e is not None and np.sign(e) == np.sign(hyp["effect"]) and abs(e) >= 0.5 * abs(hyp["effect"]):
            ok += 1
    return {
        "key": hyp["key"], "test_used": res.test, "p_value": res.p_value, "effect": res.effect,
        "effect_name": res.effect_name, "ci_low": lo, "ci_high": hi, "n": res.n,
        "discovery_effect": hyp["effect"],
        "direction_consistent": bool(np.sign(res.effect) == np.sign(hyp["effect"])),
        "effect_ratio": float(abs(res.effect) / abs(hyp["effect"])) if hyp["effect"] else 0.0,
        "fold_consistency": ok / 5,
    }


def permutation_test(df_val: pd.DataFrame, hyp: dict, n_perm: int = 500, seed: int = 0) -> dict[str, float]:
    """Alternative design (distribution-free): shuffle one variable and see how often chance matches the effect."""
    a, b = hyp["variables"]
    sub = df_val[[a, b]].dropna().reset_index(drop=True)
    obs = _effect(sub, a, b)
    if obs is None:
        return {"perm_p": 1.0, "n_perm": 0}
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        s2 = sub.copy()
        s2[b] = rng.permutation(s2[b].to_numpy())
        e = _effect(s2, a, b)
        hits += int(e is not None and abs(e) >= abs(obs))
    return {"perm_p": (1 + hits) / (1 + n_perm), "n_perm": n_perm}


def finalize_outcomes(raw: dict[str, dict], perm: dict[str, dict] | None = None, alpha: float = 0.05) -> dict[str, dict]:
    """Multiple-testing correction across ALL validated hypotheses, then a supported/unsupported/inconclusive verdict.

    A single p-value is never sufficient: also needs adequate effect size, consistent direction,
    a bootstrap CI that excludes 0 (rank correlations) and stability across folds.
    """
    perm = perm or {}
    keys = list(raw)
    if not keys:
        return {}
    pv = [1.0 if raw[k].get("p_value") is None else raw[k]["p_value"] for k in keys]
    padj = multipletests(pv, method="fdr_bh")[1]
    out = {}
    for k, pa in zip(keys, padj):
        r = dict(raw[k])
        r["p_adjusted"] = float(pa)
        sup, con, lim = [], [], [NO_CAUSATION, "Unmeasured confounders may explain the association."]
        n = r.get("n", 0)
        if r.get("p_value") is None:
            out[k] = {**r, "outcome": "inconclusive", "supporting": sup,
                      "contradictory": [r.get("error", "Not testable.")], "limitations": lim}
            continue
        sig = pa < alpha
        spearman = r["effect_name"] == "spearman_rho"
        ci_ok = (r["ci_low"] > 0 or r["ci_high"] < 0) if spearman and np.isfinite(r["ci_low"]) else not spearman
        pp = perm.get(k, {}).get("perm_p")
        (sup if sig else con).append(f"Validation set (n={n}): {r['test_used']} p={r['p_value']:.3g}, BH-adjusted p={pa:.3g} "
                                     f"across {len(keys)} validated hypotheses.")
        if np.isfinite(r["ci_low"]):
            (sup if ci_ok else con).append(f"Bootstrap 95% CI for {r['effect_name']}: [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
                                           + ("" if ci_ok else " (includes 0)") + ".")
        (sup if r["direction_consistent"] else con).append("Direction matches the discovery data." if r["direction_consistent"]
                                                            else "Direction flipped relative to discovery data.")
        (sup if r["effect_ratio"] >= 0.5 else con).append(f"Effect retained {r['effect_ratio']:.0%} of its discovery size.")
        (sup if r["fold_consistency"] >= 0.6 else con).append(f"Effect reproduced in {int(r['fold_consistency'] * 5)}/5 validation folds.")
        if pp is not None:
            (sup if pp < alpha else con).append(f"Permutation test (alternative design) p={pp:.3g}.")
        if n < 200:
            lim.append(f"Small validation sample (n={n}); low statistical power.")
        if spearman:
            lim.append("Rank correlation captures monotonic relationships only.")
        if sig and r["effect_ratio"] >= 0.5 and r["direction_consistent"] and r["fold_consistency"] >= 0.6 and ci_ok:
            outcome = "supported"
        elif not sig and n >= 200 and (pp is None or pp >= alpha):
            outcome = "unsupported"
        else:
            outcome = "inconclusive"
        out[k] = {**r, "outcome": outcome, "supporting": sup, "contradictory": con, "limitations": lim}
    return out


def _shap_importance(pipe: Pipeline, X: pd.DataFrame) -> dict[str, float] | None:
    try:
        import shap
        Xt = pipe.named_steps["prep"].transform(X.iloc[:200])
        names = pipe.named_steps["prep"].get_feature_names_out()
        sv = np.abs(np.array(shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)))
        axis = [i for i, s in enumerate(sv.shape) if s == len(names)][-1]
        imp = sv.mean(axis=tuple(j for j in range(sv.ndim) if j != axis))
        top = np.argsort(imp)[::-1][:8]
        return {str(names[i]): float(imp[i]) for i in top}
    except Exception:
        return None


def validate_model(record: dict, pipe: Pipeline, data: SupervisedData, df_val: pd.DataFrame,
                   seed: int = 0, n_boot: int = 300) -> dict[str, Any]:
    """Independent-set validation of a predictive claim, plus leakage, overfitting and importance checks."""
    problem, target = data.problem, data.target
    d = df_val.dropna(subset=[target])
    Xv, yv = prep_X(d, data.features), d[target]
    if problem == "classification":
        known = set(data.label_encoder.classes_)
        keep = yv.astype(str).isin(known).to_numpy()
        Xv, yv = Xv[keep], pd.Series(data.label_encoder.transform(yv.astype(str)[keep]), index=Xv.index[keep])
        dummy, metric = DummyClassifier(strategy="most_frequent"), balanced_accuracy_score
    else:
        dummy, metric = DummyRegressor(), r2_score
    dummy.fit(data.X_train, data.y_train)
    baseline = float(metric(yv, dummy.predict(Xv)))
    pred = pipe.predict(Xv)
    score = float(metric(yv, pred))
    rng = np.random.default_rng(seed)
    boots = []
    yv_a = yv.to_numpy()
    for _ in range(n_boot):
        i = rng.integers(0, len(yv_a), len(yv_a))
        try:
            boots.append(metric(yv_a[i], pred[i]))
        except Exception:
            pass
    lo, hi = np.percentile(boots, [2.5, 97.5])
    gap = record["train_primary"] - record["cv_mean"]
    suspects = []
    for c in data.X_train.select_dtypes(include="number").columns:
        x = data.X_train[c].fillna(data.X_train[c].median())
        r = pd.concat([x, data.y_train], axis=1).corr(method="spearman").iloc[0, 1]
        flag = np.isfinite(r) and abs(r) >= 0.95
        if not flag and problem == "classification" and data.y_train.nunique() == 2 and x.nunique() > 1:
            auc = roc_auc_score(data.y_train, x)  # a single feature that separates classes almost perfectly
            flag = max(auc, 1 - auc) >= 0.99
        if flag:
            suspects.append(c)
    imp = permutation_importance(pipe, Xv.iloc[:500], yv.iloc[:500], n_repeats=5, random_state=seed,
                                 scoring="balanced_accuracy" if problem == "classification" else "r2")
    order = np.argsort(imp.importances_mean)[::-1][:8]
    perm_imp = {data.features[i]: float(imp.importances_mean[i]) for i in order}
    sup, con, lim = [], [], ["Predictive performance does not imply a causal relationship.",
                              "Performance may not transfer to a different population or time period."]
    margin = lo - baseline
    (sup if margin > 0.02 else con).append(
        f"Independent validation score {score:.3f} (95% bootstrap CI [{lo:.3f}, {hi:.3f}]) vs naive baseline {baseline:.3f}.")
    (sup if gap < 0.15 else con).append(f"Train-vs-CV gap {gap:.3f} ({'acceptable' if gap < 0.15 else 'possible overfitting'}).")
    if suspects:
        con.append(f"Possible leakage: features nearly identical to the target: {suspects}.")
    outcome = "unsupported" if lo <= baseline else "inconclusive" if (gap >= 0.15 or suspects or margin <= 0.02) else "supported"
    return {"outcome": outcome, "independent_score": score, "ci_low": float(lo), "ci_high": float(hi),
            "baseline": baseline, "overfit_gap": float(gap), "leakage_suspects": suspects,
            "permutation_importance": perm_imp, "shap_importance": _shap_importance(pipe, Xv),
            "supporting": sup, "contradictory": con, "limitations": lim, "n": int(len(yv))}
