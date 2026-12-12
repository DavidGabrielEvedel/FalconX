import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

from src.feature_engineering import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "logs" / "network_baseline.csv"
MODEL_DIR = ROOT / "models" / "experimental"

# Load completed flow records only.
df = pd.read_csv(DATA)
df = df[df["is_final"].astype(str).str.lower() == "true"].copy()

# Use RF-BENIGN predictions for the initial clean baseline.
clean = df[df["rf_label"] == "BENIGN"].copy()

X = clean[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan).dropna()

print(f"Clean completed samples: {len(X)}")

if len(X) < 100:
    raise ValueError("Not enough clean samples for this experiment.")

# Keep a holdout set for threshold calibration.
X_train, X_val = train_test_split(
    X, test_size=0.30, random_state=42
)

# Use the existing production preprocessing pipeline.
pipeline = joblib.load(ROOT / "models" / "preprocessing_pipeline.pkl")

X_train_scaled = pipeline.transform(X_train)
X_val_scaled = pipeline.transform(X_val)

# Train a separate experimental Isolation Forest.
model = IsolationForest(
    n_estimators=200,
    max_samples="auto",
    contamination="auto",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train_scaled)

# Calibrate threshold using held-out normal traffic.
val_scores = -model.score_samples(X_val_scaled)
threshold = float(np.quantile(val_scores, 0.99))

# Compare with the existing production IF.
production_if = joblib.load(ROOT / "models" / "isolation_forest.pkl")
old_scores = -production_if.score_samples(X_val_scaled)

metrics = {
    "training_samples": len(X_train),
    "validation_samples": len(X_val),
    "threshold": threshold,
    "validation_anomalies": int(np.sum(val_scores > threshold)),
    "validation_false_positive_rate": float(
        np.mean(val_scores > threshold)
    ),
    "production_if_threshold": float(
        np.quantile(old_scores, 0.99)
    ),
    "production_if_99th_percentile": float(np.quantile(old_scores, 0.99)),
}

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_DIR / "network_isolation_forest.pkl")

with open(MODEL_DIR / "network_if_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nEXPERIMENTAL NETWORK IF")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved experimental model. Production models unchanged.")
