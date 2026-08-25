"""
Trains a binary network-intrusion classifier (BENIGN vs ATTACK) on
CICIDS2017 flow data.

Usage:
    python train_model.py

Reads every *.csv in ./data (real CICIDS2017 files if present, otherwise
auto-generates a small synthetic stand-in). Writes the trained model,
scaler, and metadata to ./model/ for app.py to serve.
"""
import glob
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from features import FEATURE_ORDER, LABEL_COLUMN_CANDIDATES, BENIGN_LABEL

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "model"


def load_raw_data() -> pd.DataFrame:
    csv_files = sorted(glob.glob(str(DATA_DIR / "*.csv")))
    if not csv_files:
        print("No CSVs found in ./data — generating a synthetic demo dataset.")
        from generate_sample_data import generate

        csv_files = [str(generate())]

    frames = []
    for f in csv_files:
        print(f"Loading {f} ...")
        df = pd.read_csv(f, low_memory=False, encoding="latin1")
        # CICIDS2017's real CSVs have a leading space in most headers.
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def find_label_column(df: pd.DataFrame) -> str:
    for cand in LABEL_COLUMN_CANDIDATES:
        if cand.strip() in df.columns:
            return cand.strip()
    raise ValueError(
        f"Could not find a label column. Looked for {LABEL_COLUMN_CANDIDATES}, "
        f"got columns: {list(df.columns)[:10]}..."
    )


def clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing expected CICIDS2017 columns: {missing}\n"
            "If you're using a different CSV export, update FEATURE_ORDER "
            "in features.py to match your column names."
        )

    label_col = find_label_column(df)
    keep_cols = FEATURE_ORDER + [label_col]
    df = df[keep_cols].copy()
    df = df.rename(columns={label_col: "Label"})

    # CICIDS2017 is notorious for inf/-inf in Flow Bytes/s and Flow Packets/s
    df[FEATURE_ORDER] = df[FEATURE_ORDER].apply(pd.to_numeric, errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    df["Label"] = df["Label"].astype(str).str.strip()
    df["is_attack"] = (df["Label"] != BENIGN_LABEL).astype(int)
    return df


def train():
    t0 = time.time()
    raw = load_raw_data()
    print(f"Raw rows: {len(raw)}")

    df = clean(raw)
    print(f"Rows after cleaning: {len(df)}")
    print("Class balance:\n", df["is_attack"].value_counts())

    X = df[FEATURE_ORDER].values
    y = df["is_attack"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "trained_on_synthetic_data": not any(
            "ISCX" in f or "workingHours" in f for f in glob.glob(str(DATA_DIR / "*.csv"))
        ),
    }

    print("\n=== Evaluation on held-out test set ===")
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(np.array(metrics["confusion_matrix"]))
    print("\n" + classification_report(y_test, y_pred, target_names=["BENIGN", "ATTACK"]))

    importances = sorted(
        zip(FEATURE_ORDER, model.feature_importances_), key=lambda x: -x[1]
    )
    print("\nTop 10 most important features:")
    for name, imp in importances[:10]:
        print(f"  {name:35s} {imp:.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(
            {
                "feature_order": FEATURE_ORDER,
                "metrics": metrics,
                "feature_importances": {n: float(i) for n, i in importances},
                "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            f,
            indent=2,
        )

    print(f"\nSaved model + scaler + metadata to {MODEL_DIR}/  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    train()
