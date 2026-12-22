import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app

CSV = Path(__file__).resolve().parents[1] / "data/raw/BitstampData_sample1.csv"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def debut_csv(lignes):
    with CSV.open("rb") as f:
        return b"".join(next(f) for _ in range(lignes))


def test_sante(client):
    assert client.get("/sante").json() == {"statut": "ok"}


def test_signal_derniere_heure(client):
    r = client.get("/signal").json()
    assert r["heure"] == "2012-12-12T13:00:00"
    assert r["prix"] == 13.34
    assert r["signal"] in {"ACHAT", "VENTE"} and 0 <= r["probabilite_achat"] <= 1


def test_date_hors_donnees(client):
    assert client.get("/signal", params={"date": "2020-01-01T00:00"}).status_code == 404


def test_import_coherent_avec_les_donnees(client):
    """Un fichier coupé à une heure pleine donne le même signal que le fichier complet : rien ne vient du futur."""
    contenu = debut_csv(1 + 8 + 60 * 2000)  # 07:52-07:59, puis 2000 heures entières
    importe = client.post("/signal", files={"fichier": ("t.csv", io.BytesIO(contenu))}).json()
    assert client.get("/signal", params={"date": importe["heure"]}).json() == importe


@pytest.mark.parametrize("contenu", [b"a,b\n1,2\n", b"", debut_csv(5000)])
def test_fichier_refuse(client, contenu):
    assert client.post("/signal", files={"fichier": ("t.csv", io.BytesIO(contenu))}).status_code == 422


def test_evaluation(client):
    s = client.get("/evaluation").json()["scores"]
    assert s["Notre modèle"]["Exactitude équilibrée"] > s["Toujours « achat »"]["Exactitude équilibrée"]
