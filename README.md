# AURA: Autonomous Understanding, Research and Analysis

An autonomous ML research agent: profiles a dataset, finds statistical patterns (FDR-controlled), turns them into
ranked hypotheses, runs ML experiments, **tries to break its own findings on independent data**, remembers outcomes
in a database, and writes an evidence-backed report. Python computes every number; an LLM is optional and never supplies results.

## Setup (Windows PowerShell)
```powershell
cd AURA
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
pytest -q                                   # expect 28 passed
```
## Run
```powershell
streamlit run dashboard/app.py              # UI  -> http://localhost:8501
uvicorn backend.main:app --reload           # API -> http://localhost:8000/docs   (separate terminal)
python -m benchmarks.run_benchmark 3        # measured benchmark on synthetic data with known ground truth
```
Without `DATABASE_URL`, AURA uses SQLite at `data/aura.db`. For PostgreSQL set `DATABASE_URL` in `.env`
and run `alembic upgrade head` (or just start the app, which creates tables). Docker: `docker compose up --build`.

## Architecture
`src/data_intelligence` (Phase 1-2) -> `src/discovery` (patterns, hypotheses) -> `src/experimentation` -> `src/validation`
-> `src/agents/graph.py` (LangGraph: data_analysis, hypothesis, planning, ml_execution, validation, finalize_memory, report)
-> `src/memory` + `database/` (SQLAlchemy) -> `src/service.py` -> `backend/` (FastAPI) and `dashboard/` (Streamlit).

## Honest limitations
- Findings are associations or predictive results, never causal claims.
- Pairwise relationships only; no interaction or time-series discovery.
- Single 60/40 discovery/validation split per run.
- Auth is a placeholder (`X-User-Id` header). Add real authentication before exposing the API.
- Experiments run in-process with fixed, vetted code paths (no LLM-generated or user-uploaded code is ever executed).
- PDF = browser Print-to-PDF of the HTML report.
- Benchmark is on synthetic data; run it on real data before drawing conclusions.
