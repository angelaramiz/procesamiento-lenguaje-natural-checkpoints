from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health():
    respuesta = client.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"status": "ok"}


def test_prediccion_positiva():
    respuesta = client.post(
        "/predict",
        json={"texto": "el mesero fue muy amable y la hamburguesa rica"},
    )
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert datos["texto_recibido"] == "el mesero fue muy amable y la hamburguesa rica"
    assert datos["clasificacion"] == "positiva"


def test_prediccion_negativa():
    respuesta = client.post(
        "/predict",
        json={"texto": "pésimo servicio, tardaron mucho"},
    )
    assert respuesta.status_code == 200
    assert respuesta.json()["clasificacion"] == "negativa"


def test_entrada_invalida():
    respuesta = client.post("/predict", json={})
    assert respuesta.status_code == 422
