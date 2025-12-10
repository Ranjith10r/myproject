# train_model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
import os

# ✅ Load dataset
df = pd.read_csv("data/med_recs.csv")

# Drop any rows where Treatments are missing
df = df.dropna(subset=["Treatments"])

# ✅ Define inputs (X) and outputs (y)
X = df["Symptoms"]
y = df["Treatments"]

# ✅ Create a simple text classification pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000))
])

# ✅ Train the model
print("Training model... please wait ⏳")
model.fit(X, y)
print("✅ Model training complete!")

# ✅ Save the trained model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/med_model.joblib")
print("✅ Model saved successfully to model/med_model.joblib")
