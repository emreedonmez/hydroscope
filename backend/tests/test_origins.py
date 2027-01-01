import pytest
from fastapi.testclient import TestClient

from hydroscope.api import app
from hydroscope.origins import browser_origins


@pytest.mark.parametrize(
    "value",
    [
        "*",
        "https://*.invalid",
        "null",
        "https://app.invalid/path",
        "https://user@app.invalid",
        "https://a.invalid:65536",
    ],
)
def test_invalid_browser_origins(monkeypatch, value):
    monkeypatch.setenv("HYDROSCOPE_CORS", value)
    with pytest.raises(ValueError):
        browser_origins()


def test_explicit_origins_and_headers(monkeypatch):
    monkeypatch.setenv("HYDROSCOPE_CORS", " https://one.invalid , http://localhost:5173 ")
    assert browser_origins() == ["https://one.invalid", "http://localhost:5173"]
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["cache-control"] == "no-store"
        assert client.get("/api/v1/history", headers={"host": "other.invalid"}).status_code == 400
