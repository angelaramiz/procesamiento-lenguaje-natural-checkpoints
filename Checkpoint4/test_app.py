import pytest
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health():
    respuesta = client.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "texto, esperado",
    [
        ("The pizza was amazing and the staff were very friendly", "positiva"),
        ("The food was cold and the waiter was rude", "negativa"),
        ("Great atmosphere and delicious desserts", "positiva"),
    ],
)
def test_resenas_nuevas(texto, esperado):
    respuesta = client.post("/predict", json={"texto": texto})
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert datos["texto_recibido"] == texto
    assert datos["clasificacion"] == esperado


def test_entrada_invalida():
    respuesta = client.post("/predict", json={})
    assert respuesta.status_code == 422
