import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# 1000 resenas de restaurantes: 1 = positiva, 0 = negativa
datos = pd.read_csv("Restaurant_Reviews.txt", sep="\t")
X = datos["Review"]
y = datos["Liked"].map({1: "positiva", 0: "negativa"})

# Comparar Bag of Words (CountVectorizer) vs TF-IDF con validacion cruzada de 3 folds
tecnicas = {
    "CountVectorizer (Bag of Words)": CountVectorizer(),
    "TfidfVectorizer (TF-IDF)": TfidfVectorizer(),
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
resultados = {}
for nombre, vectorizador in tecnicas.items():
    modelo = Pipeline([("vectorizador", vectorizador), ("clf", MultinomialNB())])
    resultados[nombre] = cross_val_score(modelo, X, y, cv=cv).mean()
    print(f"{nombre}: accuracy = {resultados[nombre]:.4f}")

# Seleccionar automaticamente la tecnica con mejor accuracy
mejor = max(resultados, key=resultados.get)
pipeline = Pipeline([("vectorizador", tecnicas[mejor]), ("clf", MultinomialNB())])
pipeline.fit(X, y)
joblib.dump(pipeline, "pipeline_reseñas_v2.pkl")
print(f"Mejor tecnica: {mejor} ({resultados[mejor]:.4f})")
print("Pipeline guardado en pipeline_reseñas_v2.pkl")

# Pruebas con 3 resenas nuevas
nuevas = [
    "The pizza was amazing and the staff were very friendly",
    "The food was cold and the waiter was rude",
    "Great atmosphere and delicious desserts",
]
for resena in nuevas:
    print(f"{resena} -> {pipeline.predict([resena])[0]}")
