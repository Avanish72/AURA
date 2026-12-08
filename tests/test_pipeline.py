import io

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from benchmarks.synthetic import TRUE_PAIRS, make_dataset
from src.discovery.hypotheses import generate_hypotheses
from src.discovery.patterns import association, discover_patterns
from src.experimentation import engine as eng
from src.memory.store import MemoryStore
from src.reports.generator import build_report_html
from src.service import ResearchService
from src.validation.validator import (finalize_outcomes, permutation_test, validate_association, validate_model)


@pytest.fixture(scope="module")
def df():
    return make_dataset(1200, seed=1)


def mem_store(owner="alice"):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    return MemoryStore(owner, engine)


def shared_service(store, owner):
    return ResearchService(owner, MemoryStore(owner, store.engine))


# ---- Phase 3/4 ----
def test_association_selects_tests(df):
    assert association(df, "age", "income").test == "spearman"
    assert association(df, "plan", "income").test == "kruskal_wallis"
    assert association(df, "plan", "churn").test == "chi_square"
    assert association(df, "churn", "income").test == "mann_whitney_u"


def test_patterns_find_planted_and_control_noise(df):
    p = discover_patterns(df)
    assert p.attrs["n_tests"] > 30 and "customer_id" not in set(p.var_a) | set(p.var_b)
    found = {frozenset((r.var_a, r.var_b)) for r in p[p.significant].itertuples()}
    assert frozenset(("support_calls", "churn")) in found
    false_pos = [f for f in found if f not in TRUE_PAIRS]
    assert len(false_pos) <= 1


def test_hypotheses_structure(df):
    h = generate_hypotheses(discover_patterns(df), df, top_k=5, focus="churn")
    assert 0 < len(h) <= 5 and h[0].priority >= h[-1].priority
    assert h[0].observation != h[0].statement and "no causal claim" in h[0].statement.lower()
    assert generate_hypotheses(pd.DataFrame(), df) == []


# ---- Phase 5 ----
def test_problem_type_and_algorithms(df):
    assert eng.detect_problem_type(df, "churn") == "classification"
    assert eng.detect_problem_type(df, "income") == "regression"
    assert eng.detect_problem_type(df) == "clustering"
    assert len(eng.select_algorithms("classification", 1000, 10, max_models=2)) == 2
    assert "svm" not in eng.select_algorithms("classification", 100000, 10, max_models=9)


def test_train_evaluate_optimize_save(df, tmp_path):
    data = eng.prepare_supervised(df, "churn", "classification", 0)
    assert "customer_id" not in data.features
    rec, pipe = eng.train_model(data, "logistic_regression", None, 0)
    assert 0.5 < rec["test_metrics"]["primary"] <= 1 and rec["cv_mean"] > 0.5
    params, best = eng.optimize_hyperparameters(data, "logistic_regression", 3, 0)
    assert "C" in params and best > 0.5
    path = eng.save_experiment(rec, pipe, 1, tmp_path)
    assert path and (tmp_path / path.split("/")[-1].replace(".joblib", ".json")).exists()
    assert not eng.compare_experiments([rec]).empty


def test_regression_and_unsupervised(df):
    data = eng.prepare_supervised(df, "income", "regression", 0)
    rec, _ = eng.train_model(data, "linear_regression", None, 0)
    assert rec["test_metrics"]["r2"] > 0.2
    for name in ("kmeans", "dbscan", "hierarchical", "isolation_forest", "lof"):
        assert eng.run_unsupervised(df, name, 0)["metrics"]


# ---- Phase 6 ----
def test_validation_supports_true_and_not_noise(df):
    d, v = df.iloc[:700].reset_index(drop=True), df.iloc[700:].reset_index(drop=True)
    hyps = {h.key: h.to_dict() for h in generate_hypotheses(discover_patterns(d), d, top_k=20)}
    raw = {k: validate_association(v, h, 100, 0) for k, h in hyps.items()}
    out = finalize_outcomes(raw)
    assert any(o["outcome"] == "supported" for o in out.values())
    for o in out.values():
        assert o["limitations"] and "p_adjusted" in o
    noise = dict(next(iter(hyps.values())), variables=["noise1", "noise2"], key="n", effect=0.2)
    r = validate_association(v, noise, 100, 0)
    assert finalize_outcomes({"n": r})["n"]["outcome"] != "supported"
    assert 0 < permutation_test(v, noise, 50, 0)["perm_p"] <= 1


def test_model_validation_flags_leakage(df):
    leaky = df.copy()
    leaky["leak"] = leaky["churn"] * 3.0 + np.random.default_rng(0).normal(0, 0.01, len(leaky))
    d, v = leaky.iloc[:800].reset_index(drop=True), leaky.iloc[800:].reset_index(drop=True)
    data = eng.prepare_supervised(d, "churn", "classification", 0)
    rec, pipe = eng.train_model(data, "logistic_regression", None, 0)
    res = validate_model(rec, pipe, data, v, 0, 100)
    assert "leak" in res["leakage_suspects"] and res["outcome"] != "supported"


# ---- Phase 7/8/11 ----
@pytest.fixture(scope="module")
def completed(df):
    store = mem_store()
    svc = ResearchService("alice", store)
    ds = svc.upload_dataset(df.to_csv(index=False).encode(), "synthetic.csv")
    sid = svc.create_session(ds["id"], "Find drivers of churn", "churn", budget=14, mode="quick")
    svc.run_session(sid)
    return store, svc, ds, sid


def test_agent_workflow_end_to_end(completed):
    store, _, _, sid = completed
    b = store.bundle(sid)
    assert b["session"]["status"] == "completed"
    assert len(b["experiments"]) <= b["session"]["budget"] + 2  # model tuning counted in budget
    assert any(x["kind"] == "model" for x in b["experiments"])
    assert {"data_analysis", "hypothesis", "planning", "ml_execution", "validation", "memory"} <= {a["agent"] for a in b["actions"]}
    assert b["validations"] and all(v["outcome"] in ("supported", "unsupported", "inconclusive") for v in b["validations"])


def test_memory_avoids_repeats_and_learns(completed, df):
    store, svc, ds, sid = completed
    assert store.tested_keys(ds["fingerprint"]) and store.counts()["experiments"] > 0
    stats = store.strategy_stats()
    assert stats and all(0 < s["weight"] <= 2 for s in stats)
    sid2 = svc.create_session(ds["id"], "Again", "churn", budget=8, mode="quick")
    svc.run_session(sid2)
    b2 = store.bundle(sid2)
    assert sum(1 for h in b2["hypotheses"] if h["status"] == "previously_tested") > 0
    sid3 = svc.create_session(ds["id"], "Deliberate replication", None, budget=8, mode="quick", replicate=True)
    svc.run_session(sid3)
    assert any(x["kind"] == "unsupervised" for x in store.bundle(sid3)["experiments"])


def test_user_isolation(completed):
    store, _, ds, sid = completed
    bob = shared_service(store, "bob")
    assert bob.store.get_dataset(ds["id"]) is None and bob.store.bundle(sid) is None
    with pytest.raises(PermissionError):
        bob.create_session(ds["id"], "spy")


def test_report_contents(completed):
    store, _, _, sid = completed
    html = build_report_html(store.bundle(sid))
    for sec in ("Executive summary", "Data-quality", "Model comparison", "Contradictory evidence", "Limitations",
                "Recommendations", "Reproducibility"):
        assert sec in html
    assert store.get_report(sid)


def test_service_validation_and_failure_recording(df):
    store = mem_store()
    svc = ResearchService("alice", store)
    ds = svc.upload_dataset(df.to_csv(index=False).encode(), "s.csv")
    with pytest.raises(ValueError):
        svc.create_session(ds["id"], "x", budget=1)
    with pytest.raises(ValueError):
        svc.create_session(ds["id"], "  ")
