# med-recs/app/medicine_recommender.py
import pandas as pd
from collections import Counter
import os

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE, "data")  # unused but helpful if needed

# Load CSVs (relative path from project root)
_med_df = pd.read_csv("data/medicine_recs.csv")
_sym_df = pd.read_csv("data/disease_symptoms.csv")

# Preprocess symptom lists
_sym_df['symptom_list'] = _sym_df['symptoms'].fillna("").apply(lambda s: [x.strip().lower() for x in s.split(";") if x.strip()])

# Build quick lookup dicts
DISEASE_TO_MEDS = {row['disease']: row['medicines'] for _, row in _med_df.iterrows()}
DISEASE_SYM_MAP = {row['disease']: row['symptom_list'] for _, row in _sym_df.iterrows()}

def infer_diseases_from_symptoms(selected_symptoms, top_k=3):
    """
    selected_symptoms: iterable of symptom strings (already normalized)
    returns: list of tuples (disease, score) sorted desc by score
    Scoring = overlap count / disease_symptom_count (simple)
    """
    if not selected_symptoms:
        return []

    # normalize input
    sel = [s.strip().lower() for s in selected_symptoms if s and s.strip()]
    counts = []
    for disease, dsym in DISEASE_SYM_MAP.items():
        # overlap count
        overlap = len(set(s for s in sel if s in dsym))
        if overlap > 0:
            # score: overlap / len(dsym) (favor diseases with higher proportion match)
            score = overlap / max(1, len(dsym))
            counts.append((disease, float(score), overlap))
    # sort by score then by raw overlap
    counts.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return counts[:top_k]

def get_medicines_for_disease(disease):
    # exact match first
    if disease in DISEASE_TO_MEDS:
        return DISEASE_TO_MEDS[disease]
    # fallback: case-insensitive match
    for d, meds in DISEASE_TO_MEDS.items():
        if d.lower() == disease.lower():
            return meds
    return None
