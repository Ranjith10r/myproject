# train_model_multilabel.py
import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 1) Load data
df = pd.read_csv("data/med_recs.csv").fillna("")

# 2) Normalize the Treatments column to a list of med tokens
def split_treatments(x):
    if not isinstance(x, str) or not x.strip():
        return []
    # split on semicolon or comma
    parts = []
    for part in x.split(";"):
        for p2 in part.split(","):
            p = p2.strip()
            if p:
                parts.append(p)
    # optional: dedupe while preserving order
    seen = set(); out = []
    for p in parts:
        if p not in seen:
            seen.add(p); out.append(p)
    return out

df['med_list'] = df['Treatments'].apply(split_treatments)

# drop rows with no meds (optional)
df = df[df['med_list'].map(len) > 0].reset_index(drop=True)

# 3) Build MultiLabelBinarizer
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df['med_list'])

print("Found", len(mlb.classes_), "unique med labels. Examples:", mlb.classes_[:10])

# 4) Pipeline: TF-IDF -> OneVsRest(LogisticRegression)
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=5000)),
    ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear", max_iter=1000)))
])

X = df['Symptoms'].astype(str)
pipeline.fit(X, Y)

# 5) Save both objects
os.makedirs("model", exist_ok=True)
joblib.dump({"pipeline": pipeline, "mlb": mlb}, "model/med_model_multilabel.joblib")
print("Saved multilabel model to model/med_model_multilabel.joblib")
