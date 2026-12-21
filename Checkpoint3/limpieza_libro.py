"""Limpieza y lematización de un libro en español (Checkpoint 3).

Uso:
    python limpieza_libro.py
    python limpieza_libro.py entrada.txt salida.txt
"""

import re
import sys
from pathlib import Path

import spacy

# Carpetas del proyecto, para que funcione aunque se ejecute desde otra ruta.
BASE_DIR = Path(__file__).resolve().parent
ENTRADA_POR_DEFECTO = BASE_DIR / "libro.txt"
SALIDA_POR_DEFECTO = BASE_DIR / "libro_limpio.txt"

# Cargar el modelo en español
nlp = spacy.load("es_core_news_sm")


def leer_texto(ruta):
    """Lee el archivo intentando UTF-8 y, si falla, codificaciones de Windows."""
    for codificacion in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return Path(ruta).read_text(encoding=codificacion)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"No se pudo leer el archivo con una codificación conocida: {ruta}")


def normalizar(texto):
    """Minúsculas, solo letras (con acentos) y espacios simples."""
    texto = texto.lower()
    texto = re.sub(r"[^a-záéíóúüñ\s]", "", texto)
    return re.sub(r"\s+", " ", texto).strip()


def lematizar(texto):
    """Lematiza, quita stopwords y signos, y devuelve la lista de lemas."""
    # Permite procesar libros completos, no solo capítulos cortos.
    nlp.max_length = max(nlp.max_length, len(texto) + 100)
    doc = nlp(texto)
    return [
        token.lemma_
        for token in doc
        if token.is_alpha and not token.is_stop and not token.is_punct and token.lemma_.strip()
    ]


def procesar_libro(entrada, salida):
    texto = leer_texto(entrada)
    texto = normalizar(texto)
    lemas = lematizar(texto)

    with open(salida, "w", encoding="utf-8") as f:
        f.write(" ".join(lemas))
    print("Libro procesado y guardado.")
    return lemas


if __name__ == "__main__":
    entrada = Path(sys.argv[1]) if len(sys.argv) > 1 else ENTRADA_POR_DEFECTO
    salida = Path(sys.argv[2]) if len(sys.argv) > 2 else SALIDA_POR_DEFECTO
    procesar_libro(entrada, salida)
