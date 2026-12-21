# Checkpoint 3: Limpieza y lematización de un libro

Flujo de procesamiento de lenguaje natural sobre el capítulo 1 de *El Principito* (`libro.txt`):
normalización del texto, eliminación de stopwords y signos, y lematización con spaCy (`es_core_news_sm`).

## Archivos

- `libro.txt`: texto de entrada.
- `limpieza_libro.py`: script de limpieza y lematización.
- `libro_limpio.txt`: resultado generado.
- `requirements.txt`: dependencias congeladas del entorno.

## Entorno

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución

```bash
python limpieza_libro.py
```

También acepta otras rutas: `python limpieza_libro.py entrada.txt salida.txt`.

## Qué hace el script

1. Lee `libro.txt` (UTF-8, con respaldo para codificaciones de Windows).
2. Normaliza: minúsculas y elimina todo lo que no sea letra o espacio.
3. Lematiza con `es_core_news_sm` y descarta stopwords, signos y tokens no alfabéticos.
4. Guarda los lemas separados por espacios en `libro_limpio.txt`.
