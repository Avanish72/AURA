"""Phase 5: ML experimentation engine (task detection, algorithm selection, CV, Optuna, tracking)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, IsolationForest, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import PROJECT_ROOT
from src.data_intelligence.profiling import profile_dataset

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False

optuna.logging.set_verbosity(optuna.logging.WARNING)
TUNABLE = {"random_forest", "xgboost", "gradient_boosting", "logistic_regression"}


def feature_columns(df: pd.DataFrame, target: str | None = None) -> list[str]:
    """Usable features: drops constants, identifier-like, datetime and very high-cardinality columns."""
    p = profile_dataset(df)
    drop = set(p["constant_columns"]) | set(p["identifier_like_columns"]) | set(p["datetime_columns"]) \
        | set(p["high_cardinality_columns"])
    return [c for c in df.columns if c != target and c not in drop]


def prep_X(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = df[features].copy()
    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(int)
    return X


def detect_problem_type(df: pd.DataFrame, target: str | None = None) -> str:
    if target is None:
        return "clustering"
    y = df[target].dropna()
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y) and y.nunique() > 15:
        return "regression"
    return "classification"


def select_algorithms(problem: str, n_rows: int, n_features: int, max_models: int = 4) -> list[str]:
    """Choose algorithms by task, data size and compute budget (never 'train everything')."""
    if problem == "classification":
        algos = ["logistic_regression", "random_forest"]
        if HAS_XGB and n_rows >= 300:
            algos.append("xgboost")
        if n_rows <= 3000:
            algos.append("svm")
        algos.append("decision_tree")
    elif problem == "regression":
        algos = ["linear_regression", "random_forest", "gradient_boosting"] + (["xgboost"] if HAS_XGB else [])
    elif problem == "clustering":
        algos = ["kmeans"] + (["dbscan"] if n_rows <= 20000 else []) + (["hierarchical"] if n_rows <= 3000 else [])
    elif problem == "anomaly":
        algos = ["isolation_forest", "lof"]
    else:
        raise ValueError(f"Unknown problem type {problem}")
    return algos[: max(1, max_models)]


@dataclass
class SupervisedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    features: list[str]
    problem: str
    target: str
    label_encoder: LabelEncoder | None


def prepare_supervised(df: pd.DataFrame, target: str, problem: str, seed: int = 42,
                       test_size: float = 0.2) -> SupervisedData:
    feats = feature_columns(df, target)
    if not feats:
        raise ValueError("No usable feature columns.")
    d = df.dropna(subset=[target])
    X, y, le, strat = prep_X(d, feats), d[target], None, None
    if problem == "classification":
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), index=y.index)
        if y.value_counts().min() < 2:
            raise ValueError("A target class has fewer than 2 rows.")
        strat = y
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    return SupervisedData(Xtr, Xte, ytr, yte, feats, problem, target, le)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20))]), cat),
    ])


def make_estimator(name: str, problem: str, params: dict | None, seed: int):
    p = dict(params or {})
    if problem == "classification":
        table = {
            "logistic_regression": lambda: LogisticRegression(max_iter=1000, **p),
            "decision_tree": lambda: DecisionTreeClassifier(max_depth=p.pop("max_depth", 5), random_state=seed, **p),
            "random_forest": lambda: RandomForestClassifier(**{"n_estimators": 150, **p}, random_state=seed, n_jobs=1),
            "svm": lambda: SVC(random_state=seed, **p),
        }
        if HAS_XGB:
            table["xgboost"] = lambda: XGBClassifier(**{"n_estimators": 150, **p}, eval_metric="logloss",
                                                      random_state=seed, n_jobs=1, verbosity=0)
    else:
        table = {
            "linear_regression": lambda: LinearRegression(),
            "random_forest": lambda: RandomForestRegressor(**{"n_estimators": 150, **p}, random_state=seed, n_jobs=1),
            "gradient_boosting": lambda: GradientBoostingRegressor(random_state=seed, **p),
        }
        if HAS_XGB:
            table["xgboost"] = lambda: XGBRegressor(**{"n_estimators": 150, **p}, random_state=seed, n_jobs=1, verbosity=0)
    if name not in table:
        raise ValueError(f"Algorithm '{name}' not available for {problem}")
    return table[name]()


def _scoring(problem: str) -> str:
    return "balanced_accuracy" if problem == "classification" else "r2"


def _cv(data: SupervisedData, seed: int):
    if data.problem == "classification":
        k = max(2, min(5, int(data.y_train.value_counts().min())))
        return StratifiedKFold(k, shuffle=True, random_state=seed)
    return KFold(5, shuffle=True, random_state=seed)


def evaluate_model(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, problem: str) -> dict[str, float]:
    pred = pipe.predict(X)
    if problem == "classification":
        m = {"balanced_accuracy": balanced_accuracy_score(y, pred), "accuracy": accuracy_score(y, pred),
             "f1_macro": f1_score(y, pred, average="macro")}
        if y.nunique() == 2:
            try:
                m["roc_auc"] = roc_auc_score(y, pipe.predict_proba(X)[:, 1])
            except Exception:
                pass
        m["primary"] = m["balanced_accuracy"]
    else:
        m = {"r2": r2_score(y, pred), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
             "mae": mean_absolute_error(y, pred)}
        m["primary"] = m["r2"]
    return {k: float(v) for k, v in m.items()}


def train_model(data: SupervisedData, name: str, params: dict | None = None, seed: int = 42):
    """Cross-validate on the training split, fit, then score once on the held-out test split."""
    t0 = time.perf_counter()
    pipe = Pipeline([("prep", build_preprocessor(data.X_train)),
                     ("model", make_estimator(name, data.problem, params, seed))])
    cv = cross_val_score(pipe, data.X_train, data.y_train, cv=_cv(data, seed), scoring=_scoring(data.problem))
    pipe.fit(data.X_train, data.y_train)
    record = {
        "algorithm": name, "problem_type": data.problem, "params": params or {},
        "cv_mean": float(cv.mean()), "cv_std": float(cv.std()),
        "train_primary": evaluate_model(pipe, data.X_train, data.y_train, data.problem)["primary"],
        "test_metrics": evaluate_model(pipe, data.X_test, data.y_test, data.problem),
        "fit_seconds": round(time.perf_counter() - t0, 3),
    }
    return record, pipe


def _space(trial: optuna.Trial, name: str) -> dict[str, Any]:
    if name == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 250), "max_depth": trial.suggest_int("max_depth", 3, 12),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10)}
    if name == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if name == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 250), "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True)}
    if name == "gradient_boosting":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 250), "max_depth": trial.suggest_int("max_depth", 2, 5),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True)}
    return {}


def optimize_hyperparameters(data: SupervisedData, name: str, n_trials: int = 8, seed: int = 42):
    """Bayesian optimisation (Optuna TPE) using CV on the training split only (test split untouched)."""
    if name not in TUNABLE:
        return {}, None

    def objective(trial: optuna.Trial) -> float:
        pipe = Pipeline([("prep", build_preprocessor(data.X_train)),
                         ("model", make_estimator(name, data.problem, _space(trial, name), seed))])
        return float(cross_val_score(pipe, data.X_train, data.y_train, cv=_cv(data, seed),
                                     scoring=_scoring(data.problem)).mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, float(study.best_value)


def run_unsupervised(df: pd.DataFrame, name: str, seed: int = 42, max_rows: int = 5000) -> dict:
    """Clustering or anomaly detection. No ground truth exists, so results are descriptive only."""
    t0 = time.perf_counter()
    feats = feature_columns(df, None)
    X = prep_X(df, feats)
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    if len(X) < 10 or not feats:
        raise ValueError("Not enough data for unsupervised analysis.")
    Xt = build_preprocessor(X).fit_transform(X)
    problem, metrics, params = "clustering", {}, {}
    sample = min(2000, len(Xt))

    def best_kmeans():
        best = (-1.0, 2, None)
        for k in range(2, 7 if len(Xt) >= 50 else 4):
            lab = KMeans(k, n_init=5, random_state=seed).fit_predict(Xt)
            s = silhouette_score(Xt, lab, sample_size=sample, random_state=seed)
            best = max(best, (s, k, lab), key=lambda t: t[0])
        return best

    if name == "kmeans":
        s, k, _ = best_kmeans()
        metrics, params = {"silhouette": float(s), "n_clusters": k}, {"k": k}
    elif name == "hierarchical":
        _, k, _ = best_kmeans()
        lab = AgglomerativeClustering(n_clusters=k).fit_predict(Xt)
        metrics = {"silhouette": float(silhouette_score(Xt, lab, sample_size=sample, random_state=seed)), "n_clusters": k}
        params = {"k": k}
    elif name == "dbscan":
        d, _ = NearestNeighbors(n_neighbors=5).fit(Xt).kneighbors(Xt)
        eps = float(np.percentile(d[:, -1], 90))
        lab = DBSCAN(eps=eps, min_samples=5).fit_predict(Xt)
        n_cl = len(set(lab)) - (1 if -1 in lab else 0)
        metrics = {"n_clusters": n_cl, "noise_fraction": float((lab == -1).mean())}
        mask = lab != -1
        if n_cl >= 2 and mask.sum() > n_cl:
            metrics["silhouette"] = float(silhouette_score(Xt[mask], lab[mask]))
        params = {"eps": eps, "min_samples": 5}
    elif name in ("isolation_forest", "lof"):
        problem = "anomaly"
        est = IsolationForest(contamination=0.05, random_state=seed) if name == "isolation_forest" \
            else LocalOutlierFactor(n_neighbors=20, contamination=0.05)
        lab = est.fit_predict(Xt)
        metrics, params = {"anomaly_fraction": float((lab == -1).mean())}, {"contamination": 0.05}
    else:
        raise ValueError(f"Unknown unsupervised algorithm {name}")
    return {"algorithm": name, "problem_type": problem, "params": params, "metrics": metrics,
            "fit_seconds": round(time.perf_counter() - t0, 3)}


def compare_experiments(records: list[dict]) -> pd.DataFrame:
    """Rank supervised experiments by CV score (selection never uses the test split)."""
    rows = [{"algorithm": r["algorithm"], "cv_mean": r["cv_mean"], "cv_std": r["cv_std"],
             "test_primary": r["test_metrics"]["primary"], "fit_seconds": r["fit_seconds"]} for r in records]
    return pd.DataFrame(rows).sort_values("cv_mean", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def save_experiment(record: dict, pipe: Pipeline | None, session_id: int, models_dir: Path | None = None) -> str | None:
    """Persist model + JSON config. Also logs to MLflow when installed and AURA_USE_MLFLOW=1."""
    models_dir = models_dir or (PROJECT_ROOT / "models")
    models_dir.mkdir(parents=True, exist_ok=True)
    stem = f"session{session_id}_{record['algorithm']}_{int(time.time() * 1000)}"
    (models_dir / f"{stem}.json").write_text(json.dumps(record, indent=2, default=str))
    path = None
    if pipe is not None:
        path = str(models_dir / f"{stem}.joblib")
        joblib.dump(pipe, path)
    if os.getenv("AURA_USE_MLFLOW") == "1":
        try:
            import mlflow
            mlflow.set_tracking_uri(f"file:{PROJECT_ROOT / 'mlruns'}")
            with mlflow.start_run(run_name=stem):
                mlflow.log_params({k: str(v) for k, v in record.get("params", {}).items()})
                flat = {**record.get("test_metrics", {}), **record.get("metrics", {}), "cv_mean": record.get("cv_mean")}
                mlflow.log_metrics({k: float(v) for k, v in flat.items() if isinstance(v, (int, float))})
        except Exception:
            pass
    return path
