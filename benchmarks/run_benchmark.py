"""Benchmark AURA vs. a naive EDA baseline and a conventional ML workflow on data with KNOWN ground truth.

Run: python -m benchmarks.run_benchmark [n_seeds]
All numbers are measured by running the code; nothing is hard-coded.
"""
import json
import sys
import time
import tracemalloc

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from benchmarks.synthetic import TRUE_PAIRS, make_dataset
from src.discovery.patterns import association
from src.experimentation import engine as eng
from src.memory.store import MemoryStore
from src.service import ResearchService
import itertools


def naive_eda(df, alpha=0.05):
    """Typical EDA: test every pair on all data, call anything with raw p<0.05 a 'finding'. No correction/validation."""
    t0 = time.perf_counter()
    cols = [c for c in df.columns if c != "customer_id"]
    found = {frozenset((a, b)) for a, b in itertools.combinations(cols, 2)
             if (r := association(df, a, b)) is not None and r.p_value < alpha}
    return found, time.perf_counter() - t0


def aura(df, seed):
    store = MemoryStore("bench", create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}))
    svc = ResearchService("bench", store)
    ds = svc.upload_dataset(df.to_csv(index=False).encode(), f"bench_{seed}.csv")
    sid = svc.create_session(ds["id"], "benchmark", "churn", budget=20, mode="quick", seed=seed)
    tracemalloc.start()
    t0 = time.perf_counter()
    svc.run_session(sid)
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    b = store.bundle(sid)
    hid = {h["id"]: h for h in b["hypotheses"]}
    sup = {frozenset(hid[v["hypothesis_id"]]["variables"]) for v in b["validations"]
           if v["outcome"] == "supported" and hid[v["hypothesis_id"]]["test_type"] != "predictive_model"}
    model = next((v for v in b["validations"] if v["test_used"] == "independent_validation_set"), None)
    return {"generated": len([h for h in b["hypotheses"] if h["test_type"] != "predictive_model"]), "supported": sup,
            "seconds": dt, "peak_mb": peak, "experiments": len(b["experiments"]),
            "model_score": model["effect"] if model else None}


def score(found):
    tp, fp = len(found & TRUE_PAIRS), len(found - TRUE_PAIRS)
    return {"found": len(found), "true_positives": tp, "false_positives": fp,
            "precision": tp / max(1, len(found)), "recall": tp / len(TRUE_PAIRS)}


def main(n_seeds: int = 3):
    res = {"aura": [], "naive": [], "conventional_ml": []}
    supported_sets = []
    for seed in range(n_seeds):
        df = make_dataset(1500, seed)
        found, dt = naive_eda(df)
        res["naive"].append({**score(found), "seconds": dt})
        a = aura(df, seed)
        supported_sets.append(a["supported"])
        res["aura"].append({**score(a["supported"]), "generated": a["generated"], "seconds": a["seconds"],
                            "peak_mb": a["peak_mb"], "experiments": a["experiments"], "independent_model_score": a["model_score"]})
        t0 = time.perf_counter()
        data = eng.prepare_supervised(df, "churn", "classification", seed)
        rec, _ = eng.train_model(data, "random_forest", None, seed)
        res["conventional_ml"].append({"test_balanced_accuracy": rec["test_metrics"]["primary"], "seconds": time.perf_counter() - t0})
    pairs = [(supported_sets[i], supported_sets[j]) for i in range(n_seeds) for j in range(i + 1, n_seeds)]
    jac = [len(x & y) / max(1, len(x | y)) for x, y in pairs]
    mean = lambda k, rows: float(np.mean([r[k] for r in rows if r[k] is not None]))
    summary = {
        "n_seeds": n_seeds, "dataset": "synthetic, 1500 rows, 6 true dependencies, 10+ noise pairs",
        "naive_eda": {k: mean(k, res["naive"]) for k in ("found", "true_positives", "false_positives", "precision", "recall", "seconds")},
        "aura": {k: mean(k, res["aura"]) for k in ("generated", "found", "true_positives", "false_positives", "precision", "recall",
                                                   "seconds", "peak_mb", "experiments", "independent_model_score")},
        "aura_useful_findings_per_experiment": mean("true_positives", res["aura"]) / mean("experiments", res["aura"]),
        "aura_reproducibility_jaccard_across_seeds": float(np.mean(jac)) if jac else None,
        "conventional_ml": {k: mean(k, res["conventional_ml"]) for k in ("test_balanced_accuracy", "seconds")},
        "raw": json.loads(json.dumps(res, default=lambda o: sorted(map(sorted, o)) if isinstance(o, set) else str(o))),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
