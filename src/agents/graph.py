"""Phase 7: stateful LangGraph research workflow.

Nodes: data_analysis -> hypothesis -> planning -> ml_execution -> validation -> (loop to planning | finalize_memory) -> report
Python does all computation; the optional LLM only rewords rationales. Every action is logged to memory.
"""
from __future__ import annotations

import time
from typing import Any, Callable, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.data_intelligence.quality import generate_quality_report
from src.discovery.hypotheses import generate_hypotheses
from src.discovery.patterns import discover_patterns
from src.experimentation import engine as eng
from src.memory.store import MemoryStore
from src.reports.generator import build_report_html
from src.validation.validator import (finalize_outcomes, permutation_test, validate_association,
                                      validate_model)

MODES = {"quick": {"n_boot": 100, "trials": 4, "n_perm": 200}, "standard": {"n_boot": 200, "trials": 8, "n_perm": 500},
         "deep": {"n_boot": 500, "trials": 20, "n_perm": 1000}}


class ResearchState(TypedDict, total=False):
    budget: int
    budget_used: int
    target: str | None
    df_d: Any
    df_v: Any
    queue: list[str]
    batch: list[str]
    replicate_batch: list[str]
    replicated: list[str]
    raw: dict
    perm: dict
    ml_done: bool
    ml_alloc: int
    iteration: int
    stop_reason: str


class AuraAgent:
    def __init__(self, store: MemoryStore, df: pd.DataFrame, session: dict, dataset: dict,
                 llm: Callable[[str], str] | None = None):
        self.store, self.df, self.sid = store, df, session["id"]
        self.session, self.dataset = session, dataset
        cfg = session.get("config") or {}
        self.seed = int(cfg.get("seed", 42))
        self.replicate = bool(cfg.get("replicate", False))
        self.llm = llm if cfg.get("allow_external") else None  # human-approval gate for external calls
        self.p = MODES.get(session["mode"], MODES["standard"])
        self.hyps: dict[str, dict] = {}
        self.hyp_ids: dict[str, int] = {}
        self.best: dict | None = None
        self.model_validation: dict | None = None

    def log(self, agent: str, action: str, **detail) -> None:
        self.store.log_action(self.sid, agent, action, detail)

    # ---------------- nodes ----------------
    def data_analysis(self, s: ResearchState) -> dict:
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(self.df))
        cut = int(0.6 * len(idx))
        d, v = self.df.iloc[idx[:cut]].reset_index(drop=True), self.df.iloc[idx[cut:]].reset_index(drop=True)
        q = generate_quality_report(self.df, self.dataset["filename"])
        self.log("data_analysis", "profile_and_split", rows=len(self.df), discovery_rows=len(d), validation_rows=len(v),
                 quality_score=q["quality_score"], seed=self.seed)
        return {"df_d": d, "df_v": v, "budget_used": 0, "iteration": 0, "ml_done": False, "replicated": [],
                "raw": {}, "perm": {}, "batch": [], "replicate_batch": [], "queue": []}

    def hypothesis(self, s: ResearchState) -> dict:
        patterns = discover_patterns(s["df_d"], seed=self.seed)
        weights = self.store.strategy_weights()
        hyps = generate_hypotheses(patterns, s["df_d"], top_k=15, focus=s.get("target"), weights=weights, llm=self.llm)
        self.log("hypothesis", "generated", n_pairs_tested=patterns.attrs.get("n_tests", 0), n_hypotheses=len(hyps),
                 learned_weights=weights, llm_used=bool(self.llm))
        dicts = [h.to_dict() for h in hyps]
        self.hyps = {h["key"]: h for h in dicts}
        self.hyp_ids = self.store.add_hypotheses(self.sid, dicts) if dicts else {}
        seen = set() if self.replicate else self.store.tested_keys(self.dataset["fingerprint"], exclude_session=self.sid)
        queue = [h["key"] for h in dicts if h["key"] not in seen]
        skipped = [h["key"] for h in dicts if h["key"] in seen]
        if skipped:
            self.log("memory", "skipped_previously_tested", keys=skipped)
            for k in skipped:
                self.store.update_hypothesis_status(self.hyp_ids[k], "previously_tested")
        return {"queue": queue}

    def _outcomes(self, s: ResearchState) -> dict:
        return finalize_outcomes(s.get("raw", {}), s.get("perm", {}))

    def planning(self, s: ResearchState) -> dict:
        remaining = s["budget"] - s["budget_used"]
        ml_alloc = min(remaining, max(2, round(0.4 * s["budget"]))) if not s["ml_done"] else 0
        slots = max(0, remaining - ml_alloc)
        new = s["queue"][: min(5, slots)]
        pending_rep = [k for k, o in self._outcomes(s).items() if o["outcome"] == "inconclusive" and k not in s["replicated"]]
        rep = pending_rep[: max(0, min(3, slots - len(new)))]
        self.log("planning", "plan", remaining_budget=remaining, ml_alloc=ml_alloc, test=new, replicate_with_alt_design=rep)
        return {"batch": new, "replicate_batch": rep, "ml_alloc": ml_alloc, "queue": s["queue"][len(new):],
                "iteration": s["iteration"] + 1}

    def ml_execution(self, s: ResearchState) -> dict:
        if s["ml_done"] or s["ml_alloc"] <= 0:
            return {}
        alloc, used = s["ml_alloc"], 0
        df_d, target = s["df_d"], s.get("target")
        try:
            if target and target in df_d.columns:
                used = self._run_supervised(df_d, target, alloc)
            else:
                used = self._run_unsupervised(df_d, alloc)
        except Exception as exc:
            self.log("ml_execution", "failed", error=str(exc))
            used = max(used, 1)
        return {"ml_done": True, "budget_used": s["budget_used"] + used}

    def _run_supervised(self, df: pd.DataFrame, target: str, alloc: int) -> int:
        problem = eng.detect_problem_type(df, target)
        data = eng.prepare_supervised(df, target, problem, self.seed)
        mh = self.store.add_hypotheses(self.sid, [{
            "key": f"predictive_model|{target}", "statement": f"The available features predict '{target}' better than a naive baseline on unseen data.",
            "observation": f"Task detected as {problem}.", "variables": [target], "test_type": "predictive_model",
            "priority": 1.0, "testability": 1.0}])
        hid = mh[f"predictive_model|{target}"]
        self.hyp_ids[f"predictive_model|{target}"] = hid
        algos = eng.select_algorithms(problem, len(data.X_train), len(data.features), max_models=max(1, alloc - 1))
        self.log("ml_execution", "algorithms_selected", problem=problem, algorithms=algos, n_features=len(data.features))
        records, pipes, exp_ids, used = [], {}, {}, 0
        for name in algos:
            used += 1
            try:
                rec, pipe = eng.train_model(data, name, None, self.seed)
                records.append(rec)
                pipes[name] = pipe
                exp_ids[name] = self.store.add_experiment(
                    self.sid, "model", name, problem, rec["params"], duration_s=rec["fit_seconds"], hypothesis_id=hid,
                    metrics={"cv": {"balanced_cv_score": rec["cv_mean"], "cv_std": rec["cv_std"]},
                             "train": {"primary": rec["train_primary"]}, "test": rec["test_metrics"]})
            except Exception as exc:  # tool failure: record and move on to the next algorithm
                self.store.add_experiment(self.sid, "model", name, problem, status="failed", error=str(exc), hypothesis_id=hid)
                self.log("ml_execution", "algorithm_failed", algorithm=name, error=str(exc))
        if not records:
            raise RuntimeError("All algorithms failed.")
        best = eng.compare_experiments(records).iloc[0]["algorithm"]
        if used < alloc and best in eng.TUNABLE:
            used += 1
            params, bv = eng.optimize_hyperparameters(data, best, self.p["trials"], self.seed)
            rec, pipe = eng.train_model(data, best, params, self.seed)
            rec["algorithm"] = f"{best}_tuned"
            records.append(rec)
            pipes[rec["algorithm"]] = pipe
            exp_ids[rec["algorithm"]] = self.store.add_experiment(
                self.sid, "model", rec["algorithm"], problem, params, duration_s=rec["fit_seconds"], hypothesis_id=hid,
                metrics={"cv": {"balanced_cv_score": rec["cv_mean"], "cv_std": rec["cv_std"]},
                         "train": {"primary": rec["train_primary"]}, "test": rec["test_metrics"]})
            self.log("ml_execution", "optuna_tuned", algorithm=best, params=params, best_cv=bv)
        top = eng.compare_experiments(records).iloc[0]["algorithm"]
        rec = next(r for r in records if r["algorithm"] == top)
        path = eng.save_experiment(rec, pipes[top], self.sid)
        self.store.set_model_path(exp_ids[top], path)
        self.best = {"record": rec, "pipe": pipes[top], "data": data, "exp_id": exp_ids[top], "hyp_id": hid}
        self.log("ml_execution", "best_model_selected_by_cv", algorithm=top, cv=rec["cv_mean"])
        return used

    def _run_unsupervised(self, df: pd.DataFrame, alloc: int) -> int:
        used = 0
        for name in (eng.select_algorithms("clustering", len(df), 0, 1) + eng.select_algorithms("anomaly", len(df), 0, 1))[:alloc]:
            used += 1
            try:
                rec = eng.run_unsupervised(df, name, self.seed)
                self.store.add_experiment(self.sid, "unsupervised", name, rec["problem_type"], rec["params"],
                                          duration_s=rec["fit_seconds"], metrics={"descriptive": rec["metrics"]})
                eng.save_experiment(rec, None, self.sid)
            except Exception as exc:
                self.store.add_experiment(self.sid, "unsupervised", name, status="failed", error=str(exc))
                self.log("ml_execution", "algorithm_failed", algorithm=name, error=str(exc))
        return used

    def validation(self, s: ResearchState) -> dict:
        raw, perm, used = dict(s["raw"]), dict(s["perm"]), s["budget_used"]
        for k in s["batch"]:
            used += 1
            t0 = time.perf_counter()
            try:
                r = validate_association(s["df_v"], self.hyps[k], self.p["n_boot"], self.seed)
                raw[k] = r
                self.store.add_experiment(self.sid, "hypothesis_test", r["test_used"], "association",
                                          {"n_boot": self.p["n_boot"]}, duration_s=time.perf_counter() - t0,
                                          hypothesis_id=self.hyp_ids[k],
                                          metrics={"validation": {"effect": r["effect"], "p_value": r["p_value"]}})
            except Exception as exc:
                self.store.add_experiment(self.sid, "hypothesis_test", self.hyps[k]["test_type"], status="failed",
                                          error=str(exc), hypothesis_id=self.hyp_ids[k])
                self.log("validation", "test_failed", key=k, error=str(exc))
        rep_done = []
        for k in s["replicate_batch"]:
            used += 1
            rep_done.append(k)
            t0 = time.perf_counter()
            try:
                perm[k] = permutation_test(s["df_v"], self.hyps[k], self.p["n_perm"], self.seed + 1)
                self.store.add_experiment(self.sid, "robustness_test", "permutation_test", "association",
                                          {"n_perm": self.p["n_perm"]}, duration_s=time.perf_counter() - t0,
                                          hypothesis_id=self.hyp_ids[k], metrics={"validation": {"perm_p": perm[k]["perm_p"]}})
            except Exception as exc:
                self.log("validation", "robustness_failed", key=k, error=str(exc))
        if self.best and self.model_validation is None:
            try:
                self.model_validation = validate_model(self.best["record"], self.best["pipe"], self.best["data"], s["df_v"], self.seed)
                self.log("validation", "model_validated", outcome=self.model_validation["outcome"])
            except Exception as exc:
                self.log("validation", "model_validation_failed", error=str(exc))
        return {"raw": raw, "perm": perm, "budget_used": used, "replicated": s["replicated"] + rep_done}

    def route(self, s: ResearchState) -> str:
        rem = s["budget"] - s["budget_used"]
        pending = [k for k, o in self._outcomes(s).items() if o["outcome"] == "inconclusive" and k not in s["replicated"]]
        return "planning" if rem > 0 and (s["queue"] or pending) and s["iteration"] < 8 else "finalize_memory"

    def finalize_memory(self, s: ResearchState) -> dict:
        outcomes = self._outcomes(s)
        for k, o in outcomes.items():
            hid = self.hyp_ids[k]
            self.store.add_validation(self.sid, dict(
                hypothesis_id=hid, test_used=o["test_used"], p_value=o["p_value"], p_adjusted=o["p_adjusted"],
                effect=o["effect"], ci_low=o["ci_low"] if o["ci_low"] == o["ci_low"] else None,
                ci_high=o["ci_high"] if o["ci_high"] == o["ci_high"] else None, outcome=o["outcome"],
                supporting=o["supporting"], contradictory=o["contradictory"], limitations=o["limitations"],
                details={"n": o["n"], "effect_name": o["effect_name"], "fold_consistency": o["fold_consistency"],
                         "effect_ratio": o["effect_ratio"], "perm": s["perm"].get(k)}))
            self.store.update_hypothesis_status(hid, o["outcome"])
            if o["outcome"] == "supported":
                self.store.add_discovery(self.sid, hid, f"{self.hyps[k]['statement']} Validated on independent data "
                                         f"({o['effect_name']}={o['effect']:.3f}, BH p={o['p_adjusted']:.3g}).")
        mv = self.model_validation
        if mv and self.best:
            self.store.add_validation(self.sid, dict(
                hypothesis_id=self.best["hyp_id"], experiment_id=self.best["exp_id"], test_used="independent_validation_set",
                effect=mv["independent_score"], ci_low=mv["ci_low"], ci_high=mv["ci_high"], outcome=mv["outcome"],
                supporting=mv["supporting"], contradictory=mv["contradictory"], limitations=mv["limitations"],
                details={k: mv[k] for k in ("baseline", "overfit_gap", "leakage_suspects", "permutation_importance",
                                            "shap_importance", "n")}))
            self.store.update_hypothesis_status(self.best["hyp_id"], mv["outcome"])
            if mv["outcome"] == "supported":
                self.store.add_discovery(self.sid, self.best["hyp_id"],
                                         f"Predictive model ({self.best['record']['algorithm']}) beats baseline on independent data "
                                         f"(score {mv['independent_score']:.3f}, CI [{mv['ci_low']:.3f}, {mv['ci_high']:.3f}]).")
        reason = "experiment_budget_exhausted" if s["budget_used"] >= s["budget"] else "no_more_testable_hypotheses"
        self.log("memory", "persisted", stop_reason=reason, budget_used=s["budget_used"])
        return {"stop_reason": reason}

    def report(self, s: ResearchState) -> dict:
        self.store.update_session(self.sid, status="completed", finished_at=pd.Timestamp.now(tz="UTC").to_pydatetime(),
                                  config={**(self.session.get("config") or {}), "budget_used": s["budget_used"],
                                          "stop_reason": s["stop_reason"]})
        self.store.save_report(self.sid, build_report_html(self.store.bundle(self.sid)))
        return {}

    def build(self):
        g = StateGraph(ResearchState)
        for n in ("data_analysis", "hypothesis", "planning", "ml_execution", "validation", "finalize_memory", "report"):
            g.add_node(n, getattr(self, n))
        g.add_edge(START, "data_analysis")
        for a, b in (("data_analysis", "hypothesis"), ("hypothesis", "planning"), ("planning", "ml_execution"),
                     ("ml_execution", "validation"), ("finalize_memory", "report"), ("report", END)):
            g.add_edge(a, b)
        g.add_conditional_edges("validation", self.route, {"planning": "planning", "finalize_memory": "finalize_memory"})
        return g.compile()


def run_research(store: MemoryStore, df: pd.DataFrame, session_id: int, llm=None) -> None:
    """Execute the workflow for an existing session, recording failures instead of crashing."""
    session = store.get_session(session_id)
    dataset = store.get_dataset(session["dataset_id"])
    store.update_session(session_id, status="running")
    try:
        agent = AuraAgent(store, df, session, dataset, llm)
        agent.build().invoke({"budget": session["budget"], "target": session["target"]}, {"recursion_limit": 60})
    except Exception as exc:
        store.log_action(session_id, "orchestrator", "run_failed", {"error": str(exc)})
        store.update_session(session_id, status="failed", error=str(exc))
        raise
