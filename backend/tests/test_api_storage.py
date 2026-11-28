from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from hydroscope.api import app
from hydroscope.data import CACHE
from hydroscope.models import MANIFEST
from hydroscope.storage import get_record, history, save_record


def test_sqlite_write_and_report(tmp_path):
    path = tmp_path / "history.sqlite3"
    assert history(5, path) == []
    record = save_record(25, "model", {"cost": 3, "components": []}, path)
    assert history(1, path)[0]["cost"] == 3
    assert get_record(record["id"], path) == record
    assert get_record("unknown", path) is None


@contextmanager
def client():
    with TestClient(app) as connection:
        yield connection


def test_health_validation_and_size_bound():
    with client() as connection:
        assert connection.get("/api/v1/health").json()["status"] == "ok"
        assert connection.get("/openapi.json").status_code == 200
        assert connection.post("/api/v1/diagnostics", content=b"x" * 16_385).status_code == 413
        reply = connection.get("/api/v1/history/not-a-uuid/report")
        assert reply.status_code == 422
        assert reply.json()["issues"][0]["field"] == "path.record_id"
        assert (
            connection.get("/api/v1/health", headers={"Host": "other.invalid"}).status_code == 400
        )
        assert (
            connection.post(
                "/api/v1/diagnostics",
                json={"cycle": 0},
                headers={"Origin": "https://other.invalid"},
            ).status_code
            == 403
        )


@pytest.mark.skipif(
    not MANIFEST.exists() or not (CACHE / "manifest.json").exists(),
    reason="Real UCI assets are optional for fast tests",
)
def test_real_archive_to_api():
    with client() as connection:
        assert connection.get("/api/v1/ready").status_code == 200
        data = connection.get("/api/v1/dataset").json()
        assert data["rows"] == 2205
        cycle = connection.get("/api/v1/cases?limit=1").json()[0]["cycle"]
        reply = connection.post("/api/v1/diagnostics", json={"cycle": cycle, "budget": 3})
        assert reply.status_code == 200
        diagnosis = reply.json()["diagnosis"]
        assert len(diagnosis["components"]) == 4
        assert diagnosis["cost"] <= 3
        assert (
            connection.post("/api/v1/diagnostics", json={"cycle": cycle, "budget": -1}).status_code
            == 422
        )
        assert connection.get(f"/api/v1/cases/{cycle}/telemetry/PS1").json()["samples"] == 6000
        manual = connection.post(
            "/api/v1/predictions",
            json={
                "cycle": cycle,
                "budget": 1,
                "initial": ["pressure"],
                "group_costs": {"pressure": 1},
            },
        )
        assert manual.status_code == 200
        assert manual.json()["diagnosis"]["cost"] == 1
        assert manual.json()["diagnosis"]["observed"] == ["pressure"]
        reply = connection.post(
            "/api/v1/robustness",
            json={
                "cycle": cycle,
                "channel": "PS1",
                "kind": "noise",
                "unavailable": ["pressure"],
            },
        )
        assert reply.status_code == 200
        assert reply.json()["before"]["unavailable"] == []
        assert reply.json()["after"]["unavailable"] == ["pressure"]
