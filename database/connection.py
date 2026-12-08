"""Engine/session helpers. PostgreSQL via DATABASE_URL; falls back to a local SQLite file for easy dev."""
from __future__ import annotations

import os

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from database.models import Base
from src.config import PROJECT_ROOT


def database_url() -> str:
    return os.getenv("DATABASE_URL") or f"sqlite:///{PROJECT_ROOT / 'data' / 'aura.db'}"


def get_engine(url: str | None = None) -> Engine:
    url = url or database_url()
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    return create_engine(url, **kwargs)


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def session_factory(engine: Engine):
    return sessionmaker(bind=engine, expire_on_commit=False)
