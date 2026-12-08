from datetime import datetime

from pydantic import BaseModel, Field


class DatasetOut(BaseModel):
    id: int
    filename: str
    fingerprint: str
    n_rows: int
    n_columns: int
    created_at: datetime


class ResearchRequest(BaseModel):
    dataset_id: int
    objective: str = Field(min_length=3, max_length=2000)
    target: str | None = None
    budget: int = Field(default=20, ge=4, le=100)
    mode: str = Field(default="standard", pattern="^(quick|standard|deep)$")
    replicate: bool = False
    allow_external: bool = False


class SessionOut(BaseModel):
    id: int
    dataset_id: int
    objective: str
    target: str | None
    mode: str
    budget: int
    status: str
    error: str | None = None
    created_at: datetime
