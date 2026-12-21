from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
# Cargar el pipeline entrenado
pipeline = joblib.load('pipeline_reseñas_v2.pkl')


class Entrada(BaseModel):
    texto: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predecir(entrada: Entrada):
    prediccion = pipeline.predict([entrada.texto])[0]
    return {"texto_recibido": entrada.texto, "clasificacion": prediccion}
