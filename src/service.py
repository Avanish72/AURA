"""Service layer shared by the FastAPI backend and the Streamlit dashboard."""
from __future__ import annotations

import pandas as pd

from src.agents.graph import run_research
from src.agents.llm import get_llm
from src.data_intelligence.loader import load_dataset
from src.data_intelligence.quality import generate_quality_report
from src.memory.store import MemoryStore

MIN_BUDGET, MAX_BUDGET = 4, 100


class ResearchService:
    def __init__(self, owner_id: str = "local", store: MemoryStore | None = None):
        self.store = store or MemoryStore(owner_id)

    def upload_dataset(self, content: bytes, filename: str) -> dict:
        ds = load_dataset(content, filename)
        q = generate_quality_report(ds.df, ds.filename)
        did = self.store.add_dataset(ds.filename, ds.fingerprint, len(ds.df), ds.df.shape[1], str(ds.raw_path), q)
        return self.store.get_dataset(did)

    def load_df(self, dataset_id: int) -> pd.DataFrame:
        d = self.store.get_dataset(dataset_id)
        if not d:
            raise PermissionError("Dataset not found for this user.")
        from pathlib import Path
        p = Path(d["raw_path"])
        return load_dataset(p.read_bytes(), d["filename"], save_raw=False).df

    def create_session(self, dataset_id: int, objective: str, target: str | None = None, budget: int = 20,
                       mode: str = "standard", replicate: bool = False, allow_external: bool = False, seed: int = 42) -> int:
        if not MIN_BUDGET <= budget <= MAX_BUDGET:
            raise ValueError(f"Budget must be between {MIN_BUDGET} and {MAX_BUDGET}.")
        if mode not in ("quick", "standard", "deep"):
            raise ValueError("mode must be quick, standard or deep")
        if not objective.strip():
            raise ValueError("Objective must not be empty.")
        cfg = {"replicate": replicate, "allow_external": allow_external, "seed": seed}
        return self.store.create_session(dataset_id, objective.strip(), target or None, mode, budget, cfg)

    def run_session(self, session_id: int) -> None:
        s = self.store.get_session(session_id)
        if not s:
            raise PermissionError("Session not found for this user.")
        run_research(self.store, self.load_df(s["dataset_id"]), session_id, get_llm())
