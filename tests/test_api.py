"""API tests: API key, input validation, and API == offline prediction."""
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from fleet.features import FEATURES, build_pipeline  # noqa: E402
from serve.app import create_app  # noqa: E402

KEY = "test-key-123"
ROW = {"date": "2025-04-10", "vehicle_id": "V005", "odometer_km": 120000.0, "km_today": 85.0,
       "engine_hours_today": 2.5, "idle_min": 30, "avg_speed_kmh": 35.0, "harsh_brake_count": 2,
       "harsh_accel_count": 1, "max_engine_temp_c": 96.0, "min_oil_pressure_kpa": 250.0,
       "min_battery_v": 12.2, "min_tire_pressure_kpa": 228.0, "fuel_l_per_100km": 13.0,
       "active_fault_codes": 1, "cargo_load_pct": 40.0, "ambient_temp_c": 12.0,
       "last_service_date": "2025-02-01", "last_service_odometer_km": 115000.0}


@pytest.fixture(scope="module")
def client(dataset, cleaned):
    lab = dataset[dataset["y"].notna()]
    model = build_pipeline("logreg").fit(lab[FEATURES], lab["y"].astype(int))
    app = create_app(model=model, data=cleaned, version="t1")
    mp = pytest.MonkeyPatch()
    mp.setenv("FLEET_API_KEY", KEY)
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_health_needs_no_key(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_requires_the_api_key(client):
    assert client.post("/predict", json=ROW).status_code == 401
    assert client.post("/predict", json=ROW, headers={"X-API-Key": "wrong"}).status_code == 401


def test_predict_returns_a_probability(client):
    r = client.post("/predict", json=ROW, headers={"X-API-Key": KEY})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["probability"] <= 1 and body["model_version"] == "t1"


@pytest.mark.parametrize("change", [
    {"min_battery_v": -999},             # sentinel is rejected at the door
    {"km_today": -5},
    {"vehicle_id": "truck-1"},
    {"date": "31/31/2025"},
    {"driver_name": "Ana Lee"},          # personal data is not accepted
])
def test_bad_input_is_rejected(client, change):
    r = client.post("/predict", json={**ROW, **change}, headers={"X-API-Key": KEY})
    assert r.status_code == 422


def test_unknown_vehicle_is_rejected(client):
    r = client.post("/predict", json={**ROW, "vehicle_id": "V999"}, headers={"X-API-Key": KEY})
    assert r.status_code == 422 and "unknown" in r.text


def test_batch_endpoint(client):
    rows = [ROW, {**ROW, "vehicle_id": "V006"}]
    r = client.post("/predict_batch", json={"rows": rows}, headers={"X-API-Key": KEY})
    assert r.status_code == 200 and len(r.json()) == 2
    single = client.post("/predict", json=ROW, headers={"X-API-Key": KEY}).json()["probability"]
    assert np.isclose(r.json()[0]["probability"], single)
