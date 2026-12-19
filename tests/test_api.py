import pickle

import pytest
from fastapi.testclient import TestClient

from airbnb.api import app

PAYLOAD = {
    "latitude": 51.5141,
    "longitude": -0.1768,
    "accommodates": 4,
    "bathrooms": 1.0,
    "bedrooms": 2.0,
    "beds": 2.0,
    "minimum_nights": 2.0,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


@pytest.fixture
def client(fitted, tmp_path, monkeypatch):
    pipeline, _, _ = fitted
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as test_client:  # with: чтобы сработал запуск lifespan
        yield test_client


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_returns_price(client):
    response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    price = response.json()["predicted_price"]
    assert isinstance(price, float)
    assert price > 0


def test_predict_rejects_invalid_payload(client):
    response = client.post("/predict", json={"latitude": 51.5})
    assert response.status_code == 422


def test_predict_without_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_such_model.pkl"))
    with TestClient(app) as test_client:
        response = test_client.post("/predict", json=PAYLOAD)
    assert response.status_code == 503
