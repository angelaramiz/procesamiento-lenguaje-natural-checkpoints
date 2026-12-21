import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Tu corpus de reseñas de restaurantes
X = ["la comida estaba deliciosa", "pésimo servicio", "excelente atención", "tardaron mucho"]
y = ["positiva", "negativa", "positiva", "negativa"]

pipeline = Pipeline([('tfidf', TfidfVectorizer()), ('clf', MultinomialNB())])
pipeline.fit(X, y)
joblib.dump(pipeline, 'pipeline_reseñas.pkl')
print("Pipeline guardado.")
