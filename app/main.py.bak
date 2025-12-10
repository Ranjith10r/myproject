# med-recs/app/main.py
import os
import re
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

# optional: import recommender you added earlier
from app.medicine_recommender import infer_diseases_from_symptoms, get_medicines_for_disease

# --- Try to load models (multilabel preferred) ---
pipeline = None
mlb = None

MULTI_MODEL_PATH = "model/med_model_multilabel.joblib"
SINGLE_MODEL_PATH = "model/med_model.joblib"

if os.path.exists(MULTI_MODEL_PATH):
    try:
        state = joblib.load(MULTI_MODEL_PATH)
        pipeline = state.get("pipeline") if isinstance(state, dict) else state
        mlb = state.get("mlb") if isinstance(state, dict) else None
        print(f"Loaded multilabel model from {MULTI_MODEL_PATH}")
    except Exception as e:
        print("Failed loading multilabel model:", e)

elif os.path.exists(SINGLE_MODEL_PATH):
    try:
        pipeline = joblib.load(SINGLE_MODEL_PATH)
        mlb = None
        print(f"Loaded single-label model from {SINGLE_MODEL_PATH}")
    except Exception as e:
        print("Failed loading single-label model:", e)
else:
    print("No model file found. Model predictions will be disabled; disease->med lookup still works.")

app = FastAPI(title="Doctor Dashboard + AI Recommender (with medicines)")

# CORS - allow local frontend
origins = [
    "http://localhost",
    "http://localhost:3000",
    "http://127.0.0.1",
    "http://127.0.0.1:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Temporary in-memory patient store
patients = {}

# --- Pydantic models ---
class Patient(BaseModel):
    id: int
    bed_number: int
    name: str
    age: int
    gender: str
    symptoms: str
    treatment: Optional[str] = None

class SymptomRequest(BaseModel):
    symptoms: str

class DiseaseRequest(BaseModel):
    disease: str

# --- Routes ---
@app.get("/")
def home():
    return {"message": "Doctor Dashboard API Running ✅"}

@app.get("/patients")
def get_patients():
    return list(patients.values())

@app.post("/patients")
def add_patient(patient: Patient):
    if patient.bed_number in patients:
        raise HTTPException(status_code=400, detail="Bed already occupied.")
    patients[patient.bed_number] = patient.dict()
    return {"message": f"Patient added to bed {patient.bed_number}"}

@app.put("/patients/{bed_number}")
def update_patient(bed_number: int, patient: Patient):
    if bed_number not in patients:
        raise HTTPException(status_code=404, detail="No patient found in this bed.")
    patients[bed_number] = patient.dict()
    return {"message": f"Updated patient in bed {bed_number}"}

@app.delete("/patients/{bed_number}")
def discharge_patient(bed_number: int):
    if bed_number not in patients:
        raise HTTPException(status_code=404, detail="No patient in this bed.")
    del patients[bed_number]
    return {"message": f"Patient discharged from bed {bed_number}"}

# Optional helper: /recommend_meds (single disease lookup)
@app.post("/recommend_meds")
def recommend_medicines(req: DiseaseRequest):
    meds = get_medicines_for_disease(req.disease)
    if meds is None:
        return {"disease": req.disease, "recommended_medicines": "No common medicines found"}
    return {"disease": req.disease, "recommended_medicines": meds}

# --- MAIN predict endpoint: returns model predictions + disease->med lookups ---
@app.post("/predict")
def predict_treatment(request: SymptomRequest):
    symptoms_raw = request.symptoms or ""
    symptoms = symptoms_raw.strip()
    if not symptoms:
        raise HTTPException(status_code=400, detail="Please provide symptoms.")

    # ---- MODEL PREDICTION (if model loaded) ----
    model_prediction = []
    try:
        if pipeline is not None:
            # If pipeline is a full pipeline returning multi-label probabilities
            # we use predict_proba when available
            if hasattr(pipeline, "predict_proba"):
                probs = pipeline.predict_proba([symptoms])[0]
                if mlb is not None and hasattr(mlb, "classes_"):
                    # multilabel: zip classes with probs
                    med_probs = list(zip(mlb.classes_, probs))
                    med_probs.sort(key=lambda x: x[1], reverse=True)
                    threshold = 0.08
                    top = [(m, float(p)) for m, p in med_probs if p >= threshold][:8]
                    if not top:
                        top = [(m, float(p)) for m, p in med_probs[:3]]
                    model_prediction = [{"med": m, "score": s} for m, s in top]
                else:
                    # single-output classifier with predict_proba (unlikely), handle generically
                    # take top class probability
                    class_probs = probs
                    # if pipeline has classes_ attribute:
                    classes = getattr(pipeline, "classes_", None)
                    if classes is not None:
                        med_probs = list(zip(classes, class_probs[0] if isinstance(class_probs[0], (list, tuple)) else class_probs))
                        med_probs.sort(key=lambda x: x[1], reverse=True)
                        model_prediction = [{"med": m, "score": float(p)} for m, p in med_probs[:3]]
            else:
                # pipeline has no predict_proba => fallback to predict (single label)
                pred = pipeline.predict([symptoms])[0]
                model_prediction = [{"med": str(pred), "score": 1.0}]
    except Exception as e:
        # Log but do not crash the endpoint; model_prediction stays empty
        print("Model prediction failed:", e)

    # ---- DISEASE INFERENCE from symptom tokens (rule-based) ----
    # we treat request.symptoms as tokens; split on commas/semicolons and use those as selected chips
    try:
        tokens = [t.strip().lower() for t in re.split(r"[;,]", symptoms) if t.strip()]
        disease_hits = infer_diseases_from_symptoms(tokens, top_k=3)  # returns list of (disease, score, overlap)
        disease_med_boxes = []
        for disease_name, score, overlap in disease_hits:
            meds = get_medicines_for_disease(disease_name)
            disease_med_boxes.append({
                "disease": disease_name,
                "score": float(score),
                "overlap": int(overlap),
                "medicines": meds or "No medicines found"
            })
    except Exception as e:
        print("Disease inference failed:", e)
        disease_med_boxes = []

    # ---- simple red flag detection ----
    red_flags = ["chest pain", "breathlessness", "unconscious", "severe bleeding"]
    alert = any(flag in symptoms.lower() for flag in red_flags)

    return {
        "prediction": model_prediction,
        "disease_inference": disease_med_boxes,
        "alert": alert,
        "note": "⚠️ Red flag detected — immediate attention needed." if alert else "OK"
    }



# # app/main.py
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# from fastapi.middleware.cors import CORSMiddleware
# import joblib
# import numpy as np

# # Load multilabel model
# state = joblib.load("model/med_model_multilabel.joblib")
# pipeline = state["pipeline"]
# mlb = state["mlb"]

# app = FastAPI(title="Doctor Dashboard + AI Recommender (multilabel)")

# origins = [
#     "http://localhost",
#     "http://localhost:3000",
#     "http://127.0.0.1",
#     "http://127.0.0.1:3000",
# ]
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=origins,
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # temporary patients store
# patients = {}

# class Patient(BaseModel):
#     id: int
#     bed_number: int
#     name: str
#     age: int
#     gender: str
#     symptoms: str
#     treatment: str = None

# class SymptomRequest(BaseModel):
#     symptoms: str

# @app.get("/")
# def home():
#     return {"message":"Running"}

# @app.post("/predict")
# def predict_treatment(req: SymptomRequest):
#     symptoms = req.symptoms.strip()
#     if not symptoms:
#         raise HTTPException(status_code=400, detail="Provide symptoms")
#     # get probabilities for each med label
#     probs = pipeline.predict_proba([symptoms])[0]  # shape (n_labels,)
#     # pair med -> prob
#     med_probs = list(zip(mlb.classes_, probs))
#     # sort descending by prob
#     med_probs.sort(key=lambda x: x[1], reverse=True)
#     # return top N meds (e.g., top 5 with prob > threshold)
#     threshold = 0.08
#     top = [(m, float(p)) for m,p in med_probs if p >= threshold][:8]
#     # fallback: if nothing above threshold, return top 3
#     if not top:
#         top = [(m, float(p)) for m,p in med_probs[:3]]
#     # Simple red-flag detection
#     red_flags = ["chest pain","breathlessness","unconscious","severe bleeding"]
#     alert = any(flag in symptoms.lower() for flag in red_flags)
#     return {
#         "prediction": [ {"med": m, "score": s} for m,s in top ],
#         "alert": alert,
#         "note": "⚠️ Red flag — urgent assessment" if alert else "OK"
#     }

# # patient endpoints remain unchanged (GET/POST/PUT/DELETE)
# @app.get("/patients")
# def get_patients():
#     return list(patients.values())

# @app.post("/patients")
# def add_patient(patient: Patient):
#     if patient.bed_number in patients:
#         raise HTTPException(status_code=400, detail="Bed already occupied.")
#     patients[patient.bed_number] = patient.dict()
#     return {"message": "added"}

# @app.put("/patients/{bed_number}")
# def update_patient(bed_number: int, patient: Patient):
#     if bed_number not in patients:
#         raise HTTPException(status_code=404, detail="No patient")
#     patients[bed_number] = patient.dict()
#     return {"message":"updated"}

# @app.delete("/patients/{bed_number}")
# def discharge_patient(bed_number: int):
#     if bed_number not in patients:
#         raise HTTPException(status_code=404, detail="No patient")
#     del patients[bed_number]
#     return {"message":"discharged"}
