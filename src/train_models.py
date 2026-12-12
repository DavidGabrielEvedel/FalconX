"""
Train and evaluate the FalconX models.

    python -m src.train_models                # full training on dataset/processed
    python -m src.train_models --trees 60     # smaller / faster Random Forest

Design (see README for the reasoning):
  * Preprocessing pipeline (log1p + StandardScaler) is fitted ONLY on the
    Isolation Forest training rows (Monday BENIGN, 70 %). Nothing else leaks into it.
  * Isolation Forest: trained on BENIGN only. Evaluated on everything it has not
    seen: held-out Monday benign, all other days' benign, and every attack.
    Alert threshold = (1 - target FPR) quantile of held-out Monday benign scores.
  * Random Forest: stratified 70/30 split after global de-duplication, class
    imbalance handled with class_weight='balanced_subsample' + per-class cap on the
    training rows (test rows are never capped). Reports per-class P/R/F1, macro-F1
    and the confusion matrix.
  * Generalisation check: a second, smaller RF is trained without selected attack
    variants (default SSH-Patator, DoS slowloris) and asked about them.
Everything is saved to models/ including metrics.json used by the dashboard.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

import config
from src.feature_engineering import FEATURE_COLUMNS, build_pipeline
from src.preprocessing import LABEL_ORDER

log = logging.getLogger("falconx.train")


def _py(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


def _cap_per_class(idx: np.ndarray, labels: np.ndarray, cap: int, rng) -> np.ndarray:
    keep = []
    for cls in np.unique(labels[idx]):
        members = idx[labels[idx] == cls]
        keep.append(rng.choice(members, cap, replace=False) if len(members) > cap else members)
    return np.concatenate(keep)


def _score_chunks(iforest, pipeline, feat, chunk=200_000):
    out = [-iforest.score_samples(pipeline.transform(feat[i:i + chunk])) for i in range(0, len(feat), chunk)]
    return np.concatenate(out) if out else np.array([])


def _predict_chunks(rf, pipeline, feat, chunk=200_000):
    return np.concatenate([rf.predict(pipeline.transform(feat[i:i + chunk])) for i in range(0, len(feat), chunk)])


# ----------------------------------------------------------------------------
def train_isolation_forest(df, feat, labels, days, opts, pipeline, seed):
    benign_mask = labels == "BENIGN"
    base_idx = np.where(benign_mask & (days == "monday"))[0]
    baseline_note = "Monday BENIGN"
    if len(base_idx) < 1000:
        log.warning("No usable Monday benign data (%d rows). Falling back to 50%% of all BENIGN rows; "
                    "evaluation will be less meaningful.", len(base_idx))
        all_b = np.where(benign_mask)[0]
        base_idx = np.random.default_rng(seed).choice(all_b, size=max(len(all_b) // 2, 1), replace=False)
        baseline_note = "random half of all BENIGN rows (fallback)"

    tr_idx, val_idx = train_test_split(base_idx, test_size=opts["test_size"], random_state=seed)
    if len(tr_idx) > opts["if_max_train"]:
        tr_idx = np.random.default_rng(seed).choice(tr_idx, opts["if_max_train"], replace=False)

    log.info("Fitting preprocessing pipeline on %d IF-training rows (%s)", len(tr_idx), baseline_note)
    pipeline.fit(feat[tr_idx])
    log.info("Training Isolation Forest (%d trees)...", opts["if_estimators"])
    iforest = IsolationForest(n_estimators=opts["if_estimators"], max_samples="auto",
                              contamination="auto", random_state=seed, n_jobs=-1)
    iforest.fit(pipeline.transform(feat[tr_idx]))

    eval_mask = np.ones(len(feat), dtype=bool)
    eval_mask[tr_idx] = False
    eval_idx = np.where(eval_mask)[0]
    log.info("Scoring %d unseen rows...", len(eval_idx))
    scores = _score_chunks(iforest, pipeline, feat[eval_idx])

    is_val = np.isin(eval_idx, val_idx)
    thr = float(np.quantile(scores[is_val], 1.0 - opts["target_fpr"]))
    pred = scores > thr
    lab_e = labels[eval_idx]
    sub_e = df["sub_label"].astype(str).to_numpy()[eval_idx]
    attack = lab_e != "BENIGN"
    auc = float(roc_auc_score(attack, scores)) if 0 < attack.sum() < len(attack) else None

    other_benign = (~attack) & (~is_val)
    res = {
        "baseline": baseline_note, "train_rows": int(len(tr_idx)), "validation_rows": int(is_val.sum()),
        "n_estimators": opts["if_estimators"], "contamination": "auto",
        "thresholding": f"anomaly_score = -score_samples; threshold = {1 - opts['target_fpr']:.2%} quantile "
                        "of held-out baseline-benign scores",
        "target_fpr": opts["target_fpr"], "threshold": thr, "roc_auc_attack_vs_benign": auc,
        "fpr_same_baseline": float(pred[is_val].mean()) if is_val.any() else None,
        "fpr_other_days_benign": float(pred[other_benign].mean()) if other_benign.any() else None,
        "detection_rate_by_class": {c: float(pred[lab_e == c].mean()) for c in LABEL_ORDER if c != "BENIGN" and (lab_e == c).any()},
        "detection_rate_by_variant": {s: float(pred[(sub_e == s) & attack].mean())
                                      for s in sorted(set(sub_e[attack]))},
    }
    log.info("IF: AUC=%s threshold=%.4f FPR(same)=%s FPR(other days)=%s", res["roc_auc_attack_vs_benign"],
             thr, res["fpr_same_baseline"], res["fpr_other_days_benign"])
    return iforest, res


def train_random_forest(df, feat, labels, opts, pipeline, seed):
    counts = pd.Series(labels).value_counts()
    keep_classes = [c for c in LABEL_ORDER if counts.get(c, 0) >= 10]
    dropped = [c for c in counts.index if c not in keep_classes]
    if dropped:
        log.warning("Dropping classes with <10 rows: %s", dropped)
    usable = np.where(np.isin(labels, keep_classes))[0]
    tr, te = train_test_split(usable, test_size=opts["test_size"], stratify=labels[usable], random_state=seed)
    rng = np.random.default_rng(seed)
    tr_capped = _cap_per_class(tr, labels, opts["rf_max_per_class"], rng)
    log.info("RF train rows: %d (capped from %d), test rows: %d", len(tr_capped), len(tr), len(te))

    def make(n):
        return RandomForestClassifier(
            n_estimators=n, max_depth=config.RF_MAX_DEPTH, min_samples_leaf=config.RF_MIN_SAMPLES_LEAF,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed)

    t0 = time.time()
    rf = make(opts["trees"]).fit(pipeline.transform(feat[tr_capped]), labels[tr_capped])
    log.info("RF trained in %.0fs", time.time() - t0)

    y_true = labels[te]
    y_pred = _predict_chunks(rf, pipeline, feat[te])
    present = [c for c in LABEL_ORDER if c in set(y_true) | set(y_pred)]
    report = classification_report(y_true, y_pred, labels=present, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=present)
    imp = sorted(zip(FEATURE_COLUMNS, rf.feature_importances_), key=lambda t: -t[1])
    res = {
        "n_estimators": opts["trees"], "max_depth": config.RF_MAX_DEPTH, "min_samples_leaf": config.RF_MIN_SAMPLES_LEAF,
        "class_weight": "balanced_subsample", "split": "stratified random 70/30 after global de-duplication",
        "train_rows": int(len(tr_capped)), "test_rows": int(len(te)),
        "accuracy": float(report["accuracy"]), "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "report": report, "labels": present, "confusion_matrix": cm.tolist(),
        "feature_importance": [{"feature": f, "importance": float(v)} for f, v in imp],
    }
    log.info("RF: accuracy=%.4f macro-F1=%.4f", res["accuracy"], res["macro_f1"])

    # --- generalisation to unseen attack variants -------------------------------------
    subs = df["sub_label"].astype(str).to_numpy()
    hold = [h for h in opts["holdout"] if (subs == h).any()]
    if hold and not opts["skip_holdout"]:
        log.info("Hold-out generalisation test: %s", hold)
        keep = tr_capped[~np.isin(subs[tr_capped], hold)]
        rf2 = make(max(30, opts["trees"] // 2)).fit(pipeline.transform(feat[keep]), labels[keep])
        gen = {}
        for h in hold:
            idx = np.where(subs == h)[0]
            pred = rf2.predict(pipeline.transform(feat[idx]))
            parent = labels[idx][0]
            gen[h] = {"rows": int(len(idx)), "parent_class": parent,
                      "predicted_as_parent_class": float((pred == parent).mean()),
                      "predicted_as_any_attack": float((pred != "BENIGN").mean())}
        res["holdout_generalisation"] = gen
        log.info("Hold-out results: %s", gen)
    return rf, res


def train_all(data_path: Path, models_dir: Path, opts: dict | None = None) -> dict:
    o = {"trees": config.RF_N_ESTIMATORS, "if_estimators": config.IF_N_ESTIMATORS,
         "if_max_train": config.IF_MAX_TRAIN_ROWS, "target_fpr": config.IF_TARGET_FPR,
         "rf_max_per_class": config.RF_MAX_PER_CLASS, "test_size": config.TEST_SIZE,
         "holdout": config.HOLDOUT_SUBTYPES, "skip_holdout": False}
    o.update(opts or {})
    seed = config.RANDOM_SEED
    t_start = time.time()
    df = pd.read_parquet(data_path)
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Processed data lacks features {missing}. Re-run src.preprocessing.")
    log.info("Loaded %d rows", len(df))
    feat = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    labels = df["label"].astype(str).to_numpy()
    days = df["day"].astype(str).to_numpy()

    pipeline = build_pipeline()
    iforest, if_res = train_isolation_forest(df, feat, labels, days, o, pipeline, seed)
    rf, rf_res = train_random_forest(df, feat, labels, o, pipeline, seed)

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, models_dir / config.PIPELINE_FILE, compress=3)
    joblib.dump(iforest, models_dir / config.IF_MODEL_FILE, compress=3)
    joblib.dump(rf, models_dir / config.RF_MODEL_FILE, compress=3)
    meta = {
        "created": dt.datetime.now().isoformat(timespec="seconds"), "sklearn_version": sklearn.__version__,
        "feature_columns": FEATURE_COLUMNS, "classes": [str(c) for c in rf.classes_],
        "dataset": {"rows": int(len(df)), "class_counts": {k: int(v) for k, v in pd.Series(labels).value_counts().items()}},
        "options": {k: v for k, v in o.items()},
        "isolation_forest": if_res, "random_forest": rf_res,
        "training_seconds": round(time.time() - t_start, 1),
    }
    with open(models_dir / config.METRICS_FILE, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=_py)
    print_summary(meta, models_dir)
    return meta


def print_summary(meta: dict, models_dir: Path) -> None:
    rf, iff = meta["random_forest"], meta["isolation_forest"]
    print("\n================ Random Forest (stratified hold-out) ================")
    print(f"accuracy {rf['accuracy']:.4f} | macro-F1 {rf['macro_f1']:.4f} | weighted-F1 {rf['weighted_f1']:.4f}")
    rows = [(c, rf["report"][c]["precision"], rf["report"][c]["recall"], rf["report"][c]["f1-score"], int(rf["report"][c]["support"]))
            for c in rf["labels"]]
    print(pd.DataFrame(rows, columns=["class", "precision", "recall", "f1", "support"]).round(4).to_string(index=False))
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(rf["confusion_matrix"], index=rf["labels"], columns=rf["labels"]).to_string())
    if "holdout_generalisation" in rf:
        print("\nUnseen-variant generalisation:")
        print(pd.DataFrame(rf["holdout_generalisation"]).T.to_string())
    print("\n================ Isolation Forest ================")
    print(f"AUC {iff['roc_auc_attack_vs_benign']} | threshold {iff['threshold']:.4f} | "
          f"FPR same-baseline {iff['fpr_same_baseline']} | FPR other-days benign {iff['fpr_other_days_benign']}")
    print("Detection rate by class:", {k: round(v, 3) for k, v in iff["detection_rate_by_class"].items()})
    print(f"\nTotal training time: {meta['training_seconds']}s. Models saved to {models_dir}")


def main(argv=None) -> int:
    config.setup_logging()
    ap = argparse.ArgumentParser(description="Train FalconX Isolation Forest + Random Forest")
    ap.add_argument("--data", type=Path, default=config.PROCESSED_FILE)
    ap.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    ap.add_argument("--trees", type=int, default=config.RF_N_ESTIMATORS)
    ap.add_argument("--target-fpr", type=float, default=config.IF_TARGET_FPR)
    ap.add_argument("--max-per-class", type=int, default=config.RF_MAX_PER_CLASS)
    ap.add_argument("--skip-holdout", action="store_true")
    a = ap.parse_args(argv)
    if not a.data.exists():
        log.error("%s not found. Run: python -m src.preprocessing", a.data)
        return 1
    train_all(a.data, a.models_dir, {"trees": a.trees, "target_fpr": a.target_fpr,
                                     "rf_max_per_class": a.max_per_class, "skip_holdout": a.skip_holdout})
    return 0


if __name__ == "__main__":
    sys.exit(main())
