"""Shared dashboard helpers."""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from database.connection import get_engine
from src.memory.store import MemoryStore
from src.service import ResearchService


@st.cache_resource
def _engine():
    return get_engine()


@st.cache_resource
def _service_for(owner_id: str) -> ResearchService:
    return ResearchService(owner_id, MemoryStore(owner_id, _engine()))


def service() -> ResearchService:
    """Each browser session gets its own private owner id, so visitors never see each other's data."""
    if "owner_id" not in st.session_state:
        st.session_state["owner_id"] = uuid.uuid4().hex[:16]
    return _service_for(st.session_state["owner_id"])


def sidebar_dataset():
    """Dataset picker shown on every page. Returns the dataset dict or None."""
    svc = service()
    datasets = svc.store.list_datasets()
    if not datasets:
        return None
    labels = {f"#{d['id']} {d['filename']}": d for d in datasets}
    default = next((i for i, d in enumerate(labels.values()) if d["id"] == st.session_state.get("dataset_id")), 0)
    choice = st.sidebar.selectbox("Active dataset", list(labels), index=default)
    st.session_state["dataset_id"] = labels[choice]["id"]
    return labels[choice]


def session_picker(key: str = "sid"):
    svc = service()
    sessions = svc.store.list_sessions()
    if not sessions:
        st.info("No research sessions yet. Start one on the 'Research Objective' page.")
        return None
    labels = {f"#{s['id']} [{s['status']}] {s['objective'][:50]}": s for s in sessions}
    default = next((i for i, s in enumerate(labels.values()) if s["id"] == st.session_state.get("session_id")), 0)
    choice = st.sidebar.selectbox("Research session", list(labels), index=default, key=key)
    st.session_state["session_id"] = labels[choice]["id"]
    return svc.store.bundle(labels[choice]["id"])
