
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
    # Error should enumerate known markets so the caller can self-correct.
    detail = r.json()["detail"].lower()
    assert "austin" in detail and "charleston" in detail


def test_price_accepts_location_aliases(client):
    """'Austin, TX' and 'ATX' resolve to the same market as 'austin'."""
    payload = {
        "property_id": "austin_p99",
        "location": "Austin, TX",
        "check_in": "2026-07-18",
        "check_out": "2026-07-19",
        "room_type": "standard",
        "base_rate": 240.0,
        "star_rating": 4.0,
        "capacity": 2,
    }
    r1 = client.post("/price", json=payload)
    r2 = client.post("/price", json={**payload, "location": "ATX"})
    r3 = client.post("/price", json={**payload, "location": "austin"})
    assert r1.status_code == r2.status_code == r3.status_code == 200
    # Same market, same stay → same recommendation to within model determinism.
    assert abs(r1.json()["recommended_rate"] - r2.json()["recommended_rate"]) < 0.01
    assert abs(r1.json()["recommended_rate"] - r3.json()["recommended_rate"]) < 0.01
