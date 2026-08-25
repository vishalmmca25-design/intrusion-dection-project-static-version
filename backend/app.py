"""
FastAPI backend serving the CICIDS2017 intrusion-detection model.

Run with:
    uvicorn app:app --reload --port 5000
(or just: python app.py)

Interactive API docs are auto-generated at http://localhost:5000/docs

Endpoints:
  GET    /api/health          -> model status + evaluation metrics
  GET    /api/features         -> feature schema the frontend uses to build its form
  GET    /api/samples           -> example benign + attack payloads
  POST   /api/predict             -> single-flow prediction
  POST   /api/predict/batch        -> multi-flow prediction from a JSON array
  POST   /api/predict/csv            -> multi-flow prediction from an uploaded CSV
  GET    /api/insights                -> feature importances + confusion matrix
  GET    /api/history                   -> most recent predictions made this server session
  DELETE /api/history                     -> clear prediction history
"""
import io
import json
import time
import uuid
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, create_model

from features import FEATURES, FEATURE_ORDER

MODEL_DIR = Path(__file__).parent / "model"
MAX_HISTORY = 50

app = FastAPI(
    title="FlowGuard IDS API",
    description="Serves predictions from a CICIDS2017-trained intrusion detection model.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_scaler = None
_metadata = None
_history: List[dict] = []  # newest first, in-memory only (resets on server restart)

# Build a Pydantic model dynamically from FEATURE_ORDER so every field is
# validated as a proper float with a helpful error message per-field.
FlowFeatures = create_model(
    "FlowFeatures",
    **{key: (float, Field(..., description=FEATURES[key][0])) for key in FEATURE_ORDER},
)


class PredictRequest(BaseModel):
    features: FlowFeatures


class PredictResult(BaseModel):
    prediction: str
    is_intrusion: bool
    confidence: float
    probabilities: Dict[str, float]


class BatchPredictRequest(BaseModel):
    flows: List[FlowFeatures]


def load_artifacts():
    global _model, _scaler, _metadata
    if _model is None:
        if not (MODEL_DIR / "model.pkl").exists():
            raise RuntimeError("No trained model found. Run `python train_model.py` first.")
        _model = joblib.load(MODEL_DIR / "model.pkl")
        _scaler = joblib.load(MODEL_DIR / "scaler.pkl")
        with open(MODEL_DIR / "metadata.json") as f:
            _metadata = json.load(f)
    return _model, _scaler, _metadata


def run_prediction(feature_dict: dict) -> PredictResult:
    model, scaler, _ = load_artifacts()
    row = [float(feature_dict[k]) for k in FEATURE_ORDER]
    X_scaled = scaler.transform(np.array(row).reshape(1, -1))

    pred = int(model.predict(X_scaled)[0])
    proba = model.predict_proba(X_scaled)[0]  # [P(benign), P(attack)]

    return PredictResult(
        prediction="INTRUSION" if pred == 1 else "NORMAL",
        is_intrusion=bool(pred == 1),
        confidence=float(proba[pred]),
        probabilities={"benign": float(proba[0]), "attack": float(proba[1])},
    )


def record_history(feature_dict: dict, result: PredictResult, source: str):
    _history.insert(
        0,
        {
            "id": str(uuid.uuid4())[:8],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": source,
            "prediction": result.prediction,
            "confidence": round(result.confidence, 4),
            "flow_duration": feature_dict.get("Flow Duration"),
            "total_fwd_packets": feature_dict.get("Total Fwd Packets"),
        },
    )
    del _history[MAX_HISTORY:]


@app.get("/api/health")
def health():
    try:
        _, _, meta = load_artifacts()
        return {
            "status": "ok",
            "model_loaded": True,
            "trained_at": meta.get("trained_at"),
            "metrics": meta.get("metrics"),
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/api/features")
def get_features():
    return {
        "features": [
            {
                "key": key,
                "label": label,
                "unit": unit,
                "example_benign": benign_ex,
                "example_attack": attack_ex,
            }
            for key, (label, unit, benign_ex, attack_ex) in FEATURES.items()
        ]
    }


@app.get("/api/samples")
def get_samples():
    return {
        "benign": {k: v[2] for k, v in FEATURES.items()},
        "attack": {k: v[3] for k, v in FEATURES.items()},
    }


@app.post("/api/predict", response_model=PredictResult)
def predict(req: PredictRequest):
    feature_dict = req.features.model_dump()
    result = run_prediction(feature_dict)
    record_history(feature_dict, result, source="manual")
    return result


@app.post("/api/predict/batch")
def predict_batch(req: BatchPredictRequest):
    if not req.flows:
        raise HTTPException(status_code=400, detail="No flows provided.")
    results = []
    for flow in req.flows:
        feature_dict = flow.model_dump()
        result = run_prediction(feature_dict)
        record_history(feature_dict, result, source="batch-json")
        results.append(result)
    n_intrusion = sum(r.is_intrusion for r in results)
    return {
        "results": results,
        "summary": {
            "total": len(results),
            "intrusions": n_intrusion,
            "normal": len(results) - n_intrusion,
        },
    }


@app.post("/api/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    raw = await file.read()
    try:
        df = pd.read_csv(io.StringIO(raw.decode("utf-8", errors="replace")))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required columns: {missing[:6]}"
            + (" ..." if len(missing) > 6 else ""),
        )

    df = df[FEATURE_ORDER].apply(pd.to_numeric, errors="coerce")
    bad_rows = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    if df.empty:
        raise HTTPException(status_code=400, detail="No valid numeric rows found in CSV.")

    results = []
    for _, row in df.iterrows():
        feature_dict = row.to_dict()
        result = run_prediction(feature_dict)
        record_history(feature_dict, result, source=f"csv:{file.filename}")
        results.append(result.model_dump())

    n_intrusion = sum(r["is_intrusion"] for r in results)
    return {
        "results": results,
        "summary": {
            "total": len(results),
            "intrusions": n_intrusion,
            "normal": len(results) - n_intrusion,
            "skipped_invalid_rows": bad_rows,
        },
    }


@app.get("/api/insights")
def insights():
    _, _, meta = load_artifacts()
    importances = meta.get("feature_importances", {})
    top = sorted(importances.items(), key=lambda kv: -kv[1])[:12]
    return {
        "metrics": meta.get("metrics"),
        "top_features": [{"feature": k, "importance": v} for k, v in top],
        "trained_at": meta.get("trained_at"),
    }


@app.get("/api/history")
def get_history():
    return {"history": _history}


@app.delete("/api/history")
def clear_history():
    _history.clear()
    return {"cleared": True}


if __name__ == "__main__":
    import uvicorn

    load_artifacts()  # fail fast if model isn't trained yet
    uvicorn.run("app:app", host="0.0.0.0", port=5000, reload=True)
