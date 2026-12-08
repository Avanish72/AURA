import logging

from fastapi import FastAPI

from backend.routes import datasets, research

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="AURA API", version="1.0.0")
app.include_router(datasets.router)
app.include_router(research.router)


@app.get("/health")
def health():
    return {"status": "ok"}
