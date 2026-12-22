"""Test het endpoint zonder een server te starten."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api
from src.predict import voorspel

GELDIG = {
    "item_id": "FOODS_3_064",
    "lag_1": 24.0,
    "lag_7": 36.0,
    "lag_28": 11.0,
    "gem_7": 25.43,
    "gem_28": 25.93,
    "sell_price": 1.0,
    "snap": 0,
    "weekday": "Friday",
    "event_type_1": "geen",
}


@pytest.fixture
def geladen():
    return []


@pytest.fixture
def client(model, geladen, monkeypatch):
    def nep_laad_model(pad):
        geladen.append(pad)
        return model

    monkeypatch.setattr(api, "laad_model", nep_laad_model)
    with TestClient(api.app) as client:
        yield client


def test_geldig_verzoek_geeft_een_verwachte_verkoop(client):
    antwoord = client.post("/predict", json=GELDIG)
    assert antwoord.status_code == 200
    assert antwoord.json()["verwachte_verkoop"] >= 0


def test_zelfde_uitkomst_als_voorspel(client, model, cfg):
    verwacht = voorspel(model, pd.DataFrame([GELDIG]), cfg)[0]
    antwoord = client.post("/predict", json=GELDIG).json()
    assert antwoord["verwachte_verkoop"] == pytest.approx(verwacht, abs=1e-4)


@pytest.mark.parametrize(
    "veld, waarde",
    [
        ("sell_price", 168),
        ("weekday", "maandag"),
        ("lag_7", -3),
        ("snap", 2),
        ("event_type_1", "Kerstmis"),
    ],
)
def test_ongeldige_waarde_geeft_422(client, veld, waarde):
    antwoord = client.post("/predict", json={**GELDIG, veld: waarde})
    assert antwoord.status_code == 422
    assert antwoord.json()["detail"][0]["loc"] == ["body", veld]


def test_ontbrekend_veld_geeft_422(client):
    zonder = {k: v for k, v in GELDIG.items() if k != "weekday"}
    assert client.post("/predict", json=zonder).status_code == 422


def test_model_wordt_een_keer_geladen(client, geladen):
    for _ in range(10):
        client.post("/predict", json=GELDIG)
    assert len(geladen) == 1


def test_health(client, monkeypatch):
    monkeypatch.setenv("APP_VERSIE", "1.0")
    assert client.get("/health").json() == {
        "status": "ok",
        "model_geladen": True,
        "versie": "1.0",
    }
