"""Phase 8: Research Memory. All reads/writes are scoped to an owner."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from database import models as m
from database.connection import get_engine, init_db, session_factory


def _row(obj) -> dict:
    return {c.name: getattr(obj, c.name) for c in obj.__table__.columns}


class MemoryStore:
    def __init__(self, owner_id: str = "local", engine: Engine | None = None):
        self.owner_id = owner_id
        self.engine = engine or get_engine()
        init_db(self.engine)
        self._sf = session_factory(self.engine)

    @contextmanager
    def _s(self):
        s = self._sf()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    # ---- datasets ----
    def add_dataset(self, filename: str, fingerprint: str, n_rows: int, n_cols: int, raw_path: str, quality: dict) -> int:
        with self._s() as s:
            ex = s.scalar(select(m.Dataset).where(m.Dataset.owner_id == self.owner_id, m.Dataset.fingerprint == fingerprint))
            if ex:
                return ex.id
            d = m.Dataset(owner_id=self.owner_id, filename=filename, fingerprint=fingerprint, n_rows=n_rows,
                          n_columns=n_cols, raw_path=raw_path, quality=quality)
            s.add(d)
            s.flush()
            return d.id

    def list_datasets(self) -> list[dict]:
        with self._s() as s:
            return [_row(d) for d in s.scalars(select(m.Dataset).where(m.Dataset.owner_id == self.owner_id)
                                               .order_by(m.Dataset.id.desc()))]

    def get_dataset(self, dataset_id: int) -> dict | None:
        with self._s() as s:
            d = s.get(m.Dataset, dataset_id)
            return _row(d) if d and d.owner_id == self.owner_id else None

    # ---- sessions ----
    def create_session(self, dataset_id: int, objective: str, target: str | None, mode: str, budget: int, config: dict) -> int:
        if not self.get_dataset(dataset_id):
            raise PermissionError("Dataset not found for this user.")
        with self._s() as s:
            r = m.ResearchSession(owner_id=self.owner_id, dataset_id=dataset_id, objective=objective, target=target,
                                  mode=mode, budget=budget, config=config)
            s.add(r)
            s.flush()
            return r.id

    def get_session(self, session_id: int) -> dict | None:
        with self._s() as s:
            r = s.get(m.ResearchSession, session_id)
            return _row(r) if r and r.owner_id == self.owner_id else None

    def update_session(self, session_id: int, **fields) -> None:
        if not self.get_session(session_id):
            raise PermissionError("Session not found for this user.")
        with self._s() as s:
            r = s.get(m.ResearchSession, session_id)
            for k, v in fields.items():
                setattr(r, k, v)

    def list_sessions(self) -> list[dict]:
        with self._s() as s:
            return [_row(r) for r in s.scalars(select(m.ResearchSession).where(m.ResearchSession.owner_id == self.owner_id)
                                               .order_by(m.ResearchSession.id.desc()))]

    # ---- writes inside a session (session ownership checked once) ----
    def _own(self, session_id: int) -> None:
        if not self.get_session(session_id):
            raise PermissionError("Session not found for this user.")

    def log_action(self, session_id: int, agent: str, action: str, detail: dict | None = None) -> None:
        with self._s() as s:
            s.add(m.AgentAction(session_id=session_id, agent=agent, action=action, detail=detail or {}))

    def add_hypotheses(self, session_id: int, hyps: list[dict]) -> dict[str, int]:
        self._own(session_id)
        ids = {}
        with self._s() as s:
            for h in hyps:
                row = m.Hypothesis(session_id=session_id, key=h["key"], statement=h["statement"], observation=h["observation"],
                                   rationale=h.get("rationale", ""), variables=h["variables"], test_type=h["test_type"],
                                   priority=h["priority"], testability=h["testability"])
                s.add(row)
                s.flush()
                ids[h["key"]] = row.id
        return ids

    def update_hypothesis_status(self, hyp_id: int, status: str) -> None:
        with self._s() as s:
            s.get(m.Hypothesis, hyp_id).status = status

    def add_experiment(self, session_id: int, kind: str, algorithm: str, problem_type: str = "", config: dict | None = None,
                       status: str = "completed", error: str | None = None, duration_s: float = 0.0,
                       hypothesis_id: int | None = None, model_path: str | None = None,
                       metrics: dict[str, dict[str, float]] | None = None) -> int:
        with self._s() as s:
            e = m.Experiment(session_id=session_id, hypothesis_id=hypothesis_id, kind=kind, algorithm=algorithm,
                             problem_type=problem_type, config=config or {}, status=status, error=error,
                             duration_s=duration_s, model_path=model_path)
            s.add(e)
            s.flush()
            for split, d in (metrics or {}).items():
                for name, v in d.items():
                    if isinstance(v, (int, float)) and v == v:
                        s.add(m.ExperimentMetric(experiment_id=e.id, split=split, name=name, value=float(v)))
            return e.id

    def set_model_path(self, experiment_id: int, path: str | None) -> None:
        with self._s() as s:
            s.get(m.Experiment, experiment_id).model_path = path

    def add_validation(self, session_id: int, v: dict) -> int:
        with self._s() as s:
            row = m.ValidationResult(session_id=session_id, **v)
            s.add(row)
            s.flush()
            return row.id

    def add_discovery(self, session_id: int, hypothesis_id: int, summary: str, status: str = "supported") -> None:
        with self._s() as s:
            s.add(m.Discovery(session_id=session_id, hypothesis_id=hypothesis_id, summary=summary, status=status))

    def save_report(self, session_id: int, content: str, fmt: str = "html") -> int:
        with self._s() as s:
            r = m.Report(session_id=session_id, format=fmt, content=content)
            s.add(r)
            s.flush()
            return r.id

    def get_report(self, session_id: int) -> str | None:
        self._own(session_id)
        with self._s() as s:
            r = s.scalar(select(m.Report).where(m.Report.session_id == session_id).order_by(m.Report.id.desc()))
            return r.content if r else None

    # ---- memory retrieval (drives active experiment selection) ----
    def tested_keys(self, fingerprint: str, exclude_session: int | None = None) -> set[str]:
        """Hypothesis keys already given a validation outcome on this exact dataset version."""
        with self._s() as s:
            q = (select(m.Hypothesis.key).join(m.ValidationResult, m.ValidationResult.hypothesis_id == m.Hypothesis.id)
                 .join(m.ResearchSession, m.ResearchSession.id == m.Hypothesis.session_id)
                 .join(m.Dataset, m.Dataset.id == m.ResearchSession.dataset_id)
                 .where(m.Dataset.fingerprint == fingerprint, m.ResearchSession.owner_id == self.owner_id))
            if exclude_session:
                q = q.where(m.Hypothesis.session_id != exclude_session)
            return set(s.scalars(q))

    def strategy_stats(self) -> list[dict]:
        """Per test type: how often past hypotheses were supported (this owner's history)."""
        with self._s() as s:
            q = (select(m.Hypothesis.test_type, m.ValidationResult.outcome, func.count())
                 .join(m.Hypothesis, m.Hypothesis.id == m.ValidationResult.hypothesis_id)
                 .join(m.ResearchSession, m.ResearchSession.id == m.ValidationResult.session_id)
                 .where(m.ResearchSession.owner_id == self.owner_id)
                 .group_by(m.Hypothesis.test_type, m.ValidationResult.outcome))
            agg: dict[str, dict[str, int]] = {}
            for t, o, c in s.execute(q):
                agg.setdefault(t, {})[o] = c
        out = []
        for t, d in agg.items():
            n, sup = sum(d.values()), d.get("supported", 0)
            out.append({"test_type": t, "n": n, "supported": sup, "unsupported": d.get("unsupported", 0),
                        "inconclusive": d.get("inconclusive", 0),
                        "weight": round(2 * (sup + 1) / (n + 2), 3)})  # Laplace-smoothed; 1.0 = neutral prior
        return out

    def strategy_weights(self) -> dict[str, float]:
        return {r["test_type"]: r["weight"] for r in self.strategy_stats()}

    def counts(self) -> dict[str, int]:
        with self._s() as s:
            own = select(m.ResearchSession.id).where(m.ResearchSession.owner_id == self.owner_id)
            return {
                "datasets": s.scalar(select(func.count()).select_from(m.Dataset).where(m.Dataset.owner_id == self.owner_id)) or 0,
                "sessions": s.scalar(select(func.count()).select_from(m.ResearchSession).where(m.ResearchSession.owner_id == self.owner_id)) or 0,
                "hypotheses": s.scalar(select(func.count()).select_from(m.Hypothesis).where(m.Hypothesis.session_id.in_(own))) or 0,
                "experiments": s.scalar(select(func.count()).select_from(m.Experiment).where(m.Experiment.session_id.in_(own))) or 0,
                "validated_findings": s.scalar(select(func.count()).select_from(m.ValidationResult).where(
                    m.ValidationResult.session_id.in_(own), m.ValidationResult.outcome == "supported")) or 0,
            }

    def bundle(self, session_id: int) -> dict[str, Any] | None:
        """Everything about one session as plain dicts (for UI, API and reports)."""
        sess = self.get_session(session_id)
        if not sess:
            return None
        with self._s() as s:
            def rows(model, order=None):
                q = select(model).where(model.session_id == session_id)
                return [_row(r) for r in s.scalars(q.order_by(order or model.id))]
            exps = rows(m.Experiment)
            for e in exps:
                e["metrics"] = {}
                for mt in s.scalars(select(m.ExperimentMetric).where(m.ExperimentMetric.experiment_id == e["id"])):
                    e["metrics"].setdefault(mt.split, {})[mt.name] = mt.value
            return {"session": sess, "dataset": self.get_dataset(sess["dataset_id"]), "hypotheses": rows(m.Hypothesis),
                    "experiments": exps, "validations": rows(m.ValidationResult), "actions": rows(m.AgentAction),
                    "discoveries": rows(m.Discovery)}
