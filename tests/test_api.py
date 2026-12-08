import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend import deps
from backend.main import app
from benchmarks.synthetic import make_dataset
from src.memory.store import MemoryStore
from src.service import ResearchService

ENGINE = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})


@pytest.fixture(scope="module")
def client():
    deps._service.cache_clear()
    deps._service = lambda owner: ResearchService(owner, MemoryStore(owner, ENGINE))  # type: ignore
    app.dependency_overrides = {}
    return TestClient(app)


CSV = make_dataset(600, 3).to_csv(index=False).encode()


def test_health_and_validation(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/datasets", files={"file": ("x.exe", b"abc")}).status_code == 400
    assert client.post("/research", json={"dataset_id": 999, "objective": "abc"}).status_code == 404
    assert client.get("/datasets", headers={"X-User-Id": "bad user!"}).status_code == 422


def test_full_flow_and_isolation(client):
    r = client.post("/datasets", files={"file": ("d.csv", CSV)}, headers={"X-User-Id": "u1"})
    assert r.status_code == 200
    did = r.json()["id"]
    assert client.get(f"/datasets/{did}/quality", headers={"X-User-Id": "u1"}).json()["n_rows"] == 600
    r = client.post("/research", json={"dataset_id": did, "objective": "find churn drivers", "target": "churn",
                                       "budget": 8, "mode": "quick"}, headers={"X-User-Id": "u1"})
    assert r.status_code == 202
    sid = r.json()["id"]
    for _ in range(60):  # TestClient runs background tasks before returning, but poll anyway
        if client.get(f"/research/{sid}", headers={"X-User-Id": "u1"}).json()["session"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    d = client.get(f"/research/{sid}", headers={"X-User-Id": "u1"}).json()
    assert d["session"]["status"] == "completed" and d["experiments"]
    assert "Executive summary" in client.get(f"/research/{sid}/report", headers={"X-User-Id": "u1"}).text
    assert client.get("/memory/stats", headers={"X-User-Id": "u1"}).json()["counts"]["datasets"] == 1
    # another user must not see it
    assert client.get(f"/research/{sid}", headers={"X-User-Id": "u2"}).status_code == 404
    assert client.get("/datasets", headers={"X-User-Id": "u2"}).json() == []
    assert client.post("/research", json={"dataset_id": did, "objective": "steal"}, headers={"X-User-Id": "u2"}).status_code == 404
