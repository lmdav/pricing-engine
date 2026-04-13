
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["status"] == "ok"


def test_price_endpoint_returns_sensible_rate(client):
    r = client.post(
        "/price",
        json={
            "property_id": "charleston_p99",
            "location": "charleston",
            "check_in": "2026-07-18",
            "check_out": "2026-07-19",
            "room_type": "suite",
            "base_rate": 320.0,
            "star_rating": 4.3,
            "capacity": 2,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["recommended_rate"] > 0
    assert body["confidence_interval"]["lo"] <= body["recommended_rate"] <= body["confidence_interval"]["hi"]
    assert len(body["agents_consulted"]) == 3
    assert body["reasoning"]["market_context"]["comp_count"] > 0


def test_price_rejects_invalid_dates(client):
    r = client.post(
        "/price",
        json={
            "property_id": "x",
            "location": "charleston",
            "check_in": "2026-07-19",
            "check_out": "2026-07-18",
            "base_rate": 200.0,
            "star_rating": 4.0,
        },
    )
    assert r.status_code == 422


def test_price_unknown_location_returns_404(client):
    r = client.post(
        "/price",
        json={
            "property_id": "x",
            "location": "atlantis",
            "check_in": "2026-07-18",
            "check_out": "2026-07-19",
            "base_rate": 200.0,
            "star_rating": 4.0,
        },
    )
    assert r.status_code == 404
