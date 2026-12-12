import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src.feature_engineering import FEATURE_COLUMNS

df = pd.read_csv(ROOT / "logs/network_baseline.csv")

test = df[
    (df["is_final"].astype(str).str.lower() == "true")
    & (df["rf_label"] != "BENIGN")
]

if test.empty:
    raise ValueError("No suspicious completed flows found.")

pipeline = joblib.load(ROOT / "models/preprocessing_pipeline.pkl")
old_if = joblib.load(ROOT / "models/isolation_forest.pkl")
new_if = joblib.load(ROOT / "models/experimental/network_isolation_forest.pkl")

X = test[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
X_scaled = pipeline.transform(X)

old_scores = -old_if.score_samples(X_scaled)
new_scores = -new_if.score_samples(X_scaled)

new_threshold = 0.60027602486235
old_threshold = 0.6173363335557904

for i in range(len(test)):
    print(f"\nSample {i + 1}")
    print(f"RF label: {test.iloc[i]['rf_label']}")
    print(f"RF confidence: {test.iloc[i]['rf_confidence']:.4f}")
    print(f"Production IF score: {old_scores[i]:.6f}")
    print(f"Production IF anomaly: {old_scores[i] > old_threshold}")
    print(f"Experimental IF score: {new_scores[i]:.6f}")
    print(f"Experimental IF anomaly: {new_scores[i] > new_threshold}")