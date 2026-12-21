"""
Checkpoint 5: Semantica distribucional sobre el libro.
Flujo completo: carga -> limpieza -> vectorizacion (embeddings) -> graficos PCA y t-SNE.
"""
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spacy
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

BASE_DIR = Path(__file__).resolve().parent
# es_core_news_lg trae vectores de palabra de 300 dimensiones (es_core_news_sm no trae)
nlp = spacy.load("es_core_news_lg")


def normalizar(texto):
    texto = texto.lower()
    texto = re.sub(r"[^a-záéíóúüñ\s]", "", texto)
    return re.sub(r"\s+", " ", texto).strip()


def lematizar(texto):
    nlp.max_length = max(nlp.max_length, len(texto) + 100)
    return [
        token.lemma_
        for token in nlp(texto)
        if token.is_alpha and not token.is_stop and token.lemma_.strip()
    ]


def extraer_embeddings(lemas, top=300):
    """Cada palabra se representa por su vector denso (contexto = significado)."""
    words, vectors = [], []
    for palabra, _ in Counter(lemas).most_common(top):
        vector = nlp.vocab[palabra].vector
        if np.linalg.norm(vector) > 0:
            words.append(palabra)
            vectors.append(vector)
    return words, np.array(vectors)


def graficar(xy, words, titulo, xlabel, ylabel, salida):
    plt.figure(figsize=(8, 6))
    plt.scatter(xy[:, 0], xy[:, 1], s=12, alpha=0.6)
    for i in range(0, len(words), max(1, len(words) // 20)):
        plt.annotate(words[i], (xy[i, 0], xy[i, 1]), fontsize=7)
    plt.title(titulo)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(salida, dpi=150)
    plt.close()


def main():
    texto = (BASE_DIR / "libro.txt").read_text(encoding="utf-8")
    lemas = lematizar(normalizar(texto))
    (BASE_DIR / "libro_limpio.txt").write_text(" ".join(lemas), encoding="utf-8")

    words, vecs = extraer_embeddings(lemas)
    print(f"Embeddings: {vecs.shape[0]} palabras x {vecs.shape[1]} dims")

    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(vecs)
    graficar(
        xy,
        words,
        "Espacio vectorial del libro (PCA 2D)",
        f"PC1 ({pca.explained_variance_ratio_[0]:.2f})",
        f"PC2 ({pca.explained_variance_ratio_[1]:.2f})",
        BASE_DIR / "espacio_pca.png",
    )

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(words) - 1))
    xy = tsne.fit_transform(vecs)
    graficar(
        xy,
        words,
        "Espacio vectorial del libro (t-SNE 2D)",
        "",
        "",
        BASE_DIR / "espacio_tsne.png",
    )
    print("2 PNG generados.")


if __name__ == "__main__":
    main()
