import sys
from pathlib import Path
from networkx import config



ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

import config
from src.feature_engineering import FEATURE_COLUMNS, build_pipeline

SEED = config.RANDOM_SEED
TARGET_FPR = config.IF_TARGET_FPR
MAX_TRAIN = config.IF_MAX_TRAIN_ROWS

print("Loading dataset...")
df = pd.read_parquet(config.PROCESSED_FILE)

X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
labels = df["label"].to_numpy()
days = df["day"].to_numpy()

benign_idx = np.where(labels == "BENIGN")[0]

train_parts = []
val_parts = []

for day in np.unique(days[benign_idx]):
    idx = benign_idx[days[benign_idx] == day]

    tr, va = train_test_split(
        idx,
        test_size=0.30,
        random_state=SEED
    )

    train_parts.extend(tr)
    val_parts.extend(va)

train_idx = np.array(train_parts)
val_idx = np.array(val_parts)

rng = np.random.default_rng(SEED)

if len(train_idx) > MAX_TRAIN:
    train_idx = rng.choice(
        train_idx,
        MAX_TRAIN,
        replace=False
    )

print("Training rows:", len(train_idx))
print("Validation rows:", len(val_idx))

print("Fitting preprocessing...")
pipeline = build_pipeline()
pipeline.fit(X[train_idx])

print("Training experimental Isolation Forest...")
model = IsolationForest(
    n_estimators=config.IF_N_ESTIMATORS,
    max_samples="auto",
    contamination="auto",
    random_state=SEED,
    n_jobs=-1
)

model.fit(pipeline.transform(X[train_idx]))

print("Scoring validation and attack samples...")

attack_idx = np.where(labels != "BENIGN")[0]
eval_idx = np.concatenate([val_idx, attack_idx])

scores = []

for start in range(0, len(eval_idx), 100000):
    batch = X[eval_idx[start:start + 100000]]
    Z = pipeline.transform(batch)
    scores.extend(-model.score_samples(Z))

result = df.iloc[eval_idx][["day", "label"]].copy()
result["score"] = scores

threshold = float(
    result.loc[result["label"] == "BENIGN", "score"]
    .quantile(1 - TARGET_FPR)
)

result["detected"] = result["score"] > threshold

print("\nEXPERIMENTAL THRESHOLD:", threshold)

print("\nFALSE POSITIVE RATE BY DAY (%)")

benign = result[result["label"] == "BENIGN"]

print(
    (benign.groupby("day", observed=True)["detected"].mean() * 100)
    .round(3)
)

print("\nATTACK DETECTION RATE (%)")

attacks = result[result["label"] != "BENIGN"]

print(
    (attacks.groupby("label", observed=True)["detected"].mean() * 100)
    .round(3)
)

print("\nATTACK SCORE DISTRIBUTION")

print(
    attacks.groupby("label", observed=True)["score"]
    .agg(["count", "median", "mean", "max"])
    .round(4)
)

print("\nEXPERIMENT COMPLETE.")
print("Original models have NOT been modified.")