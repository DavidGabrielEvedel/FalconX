"""
CIC-IDS2017 preprocessing (MachineLearningCVE CSVs).

    python -m src.preprocessing                     # all CSVs in dataset/raw
    python -m src.preprocessing --max-rows 50000    # quick trial run

Steps per file: load -> normalise column names -> numeric coercion -> remove
inf/NaN/negative rows -> recompute derived features with the shared live formulas
-> remove duplicates -> map labels -> cap BENIGN rows.
Then: concatenate -> global de-duplication (prevents identical rows landing in both
train and test) -> class distribution report -> Parquet.
Scaling is NOT done here; the scaler is fitted on training data only (train_models).
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.feature_engineering import BASE_COLUMNS, FEATURE_COLUMNS, recompute_derived

log = logging.getLogger("falconx.preprocessing")

LABEL_ORDER = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "Bot", "Other"]


def normalize_column(name: str) -> str:
    """' Flow Bytes/s' -> 'flow_bytes_s'."""
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def normalize_sub_label(raw: str) -> str:
    """'Web Attack \x96 Brute Force' -> 'web_attack_brute_force' (robust to encoding damage)."""
    return re.sub(r"[^0-9a-z]+", "_", str(raw).strip().lower()).strip("_")


def map_label(sub: str) -> str:
    if sub == "benign":
        return "BENIGN"
    if sub == "ddos":
        return "DDoS"
    if sub == "dos" or sub.startswith("dos_"):
        return "DoS"
    if sub == "portscan":
        return "PortScan"
    if sub in ("ftp_patator", "ssh_patator"):
        return "BruteForce"
    if sub == "bot":
        return "Bot"
    # web attacks (brute force / XSS / SQL injection), infiltration, heartbleed, ...
    return "Other"


def day_from_filename(path: Path) -> str:
    return Path(path).name.lower().split("-")[0].split("_")[0].split(".")[0]


def process_file(path: Path, benign_cap: int | None, max_rows: int | None, seed: int):
    stats = {"file": Path(path).name}
    header = pd.read_csv(path, nrows=0, encoding="latin1")
    mapping = {raw: normalize_column(raw) for raw in header.columns}
    needed = set(BASE_COLUMNS) | {"label"}
    seen, usecols = set(), []
    for raw, norm in mapping.items():
        if norm in needed and norm not in seen:
            usecols.append(raw)
            seen.add(norm)
    missing = needed - seen
    if missing:
        raise ValueError(
            f"{Path(path).name}: missing columns {sorted(missing)}. "
            "FalconX expects the 'MachineLearningCVE' CSV package of CIC-IDS2017."
        )
    df = pd.read_csv(path, usecols=usecols, encoding="latin1", low_memory=False, nrows=max_rows)
    df.columns = [mapping[c] for c in df.columns]
    stats["rows_read"] = len(df)

    sub = df.pop("label").astype(str).map(normalize_sub_label)
    for c in BASE_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    bad = df[BASE_COLUMNS].isna().any(axis=1) | (df[BASE_COLUMNS] < 0).any(axis=1) | (sub == "") | (sub == "nan")
    keep = ~bad.to_numpy()
    stats["dropped_invalid"] = int(bad.sum())
    df = df.loc[keep].copy()
    sub = sub.loc[keep]

    df = recompute_derived(df)
    df["sub_label"] = sub.to_numpy()
    dup = df.duplicated(subset=FEATURE_COLUMNS + ["sub_label"])
    stats["dropped_duplicates"] = int(dup.sum())
    df = df.loc[~dup]
    df["label"] = df["sub_label"].map(map_label)

    if benign_cap:
        is_benign = df["label"] == "BENIGN"
        if int(is_benign.sum()) > benign_cap:
            sampled = df[is_benign].sample(n=benign_cap, random_state=seed)
            df = pd.concat([sampled, df[~is_benign]])
            stats["benign_capped_to"] = benign_cap

    df["day"] = day_from_filename(path)
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].astype("float32")
    stats["rows_kept"] = len(df)
    return df[FEATURE_COLUMNS + ["label", "sub_label", "day"]], stats


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["label"].astype(str).value_counts()
    table = pd.DataFrame({"rows": counts, "percent": (counts / len(df) * 100).round(3)})
    return table.reindex([c for c in LABEL_ORDER if c in table.index])


def build_dataset(raw_dir: Path, out_path: Path, benign_cap: int | None = config.BENIGN_CAP_PER_FILE,
                  max_rows: int | None = None, seed: int = config.RANDOM_SEED,
                  dist_path: Path | None = None) -> pd.DataFrame:
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. Download the CIC-IDS2017 'MachineLearningCVE' "
            "package and copy the 8 CSV files there."
        )
    t0 = time.time()
    frames, report = [], []
    for f in files:
        log.info("Processing %s ...", f.name)
        df, st = process_file(f, benign_cap, max_rows, seed)
        frames.append(df)
        report.append(st)
        log.info("  read=%d invalid=%d duplicates=%d kept=%d", st["rows_read"],
                 st["dropped_invalid"], st["dropped_duplicates"], st["rows_kept"])

    data = pd.concat(frames, ignore_index=True)
    before = len(data)
    data = data.drop_duplicates(subset=FEATURE_COLUMNS + ["sub_label"]).reset_index(drop=True)
    log.info("Cross-file duplicate removal: %d -> %d rows", before, len(data))
    for col in ("label", "sub_label", "day"):
        data[col] = data[col].astype("category")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_path, index=False)

    dist = class_distribution(data)
    sub_dist = data.groupby(["label", "sub_label"], observed=True).size().rename("rows").reset_index()
    sub_dist = sub_dist[sub_dist["rows"] > 0]
    by_day = pd.crosstab(data["label"], data["day"])
    print("\n=== Per-file report ===")
    print(pd.DataFrame(report).fillna("").to_string(index=False))
    print("\n=== Class distribution (after cleaning) ===")
    print(dist.to_string())
    print("\n=== Sub-label distribution ===")
    print(sub_dist.to_string(index=False))
    print("\n=== Label x capture day ===")
    print(by_day.to_string())
    minority = dist["rows"].min()
    print(f"\nImbalance ratio (largest/smallest class): {dist['rows'].max() / max(minority, 1):.0f}:1")
    (dist_path or config.CLASS_DIST_FILE).parent.mkdir(parents=True, exist_ok=True)
    dist.to_csv(dist_path or config.CLASS_DIST_FILE)
    print(f"\nSaved {len(data):,} rows x {len(FEATURE_COLUMNS)} features to {out_path} in {time.time() - t0:.0f}s")
    return data


def main(argv=None) -> int:
    config.setup_logging()
    ap = argparse.ArgumentParser(description="FalconX CIC-IDS2017 preprocessing")
    ap.add_argument("--raw-dir", type=Path, default=config.DATASET_RAW_DIR)
    ap.add_argument("--out", type=Path, default=config.PROCESSED_FILE)
    ap.add_argument("--benign-cap", type=int, default=config.BENIGN_CAP_PER_FILE,
                    help="max BENIGN rows kept per CSV (0 = no cap)")
    ap.add_argument("--max-rows", type=int, default=None, help="read only the first N rows of each CSV")
    args = ap.parse_args(argv)
    try:
        build_dataset(args.raw_dir, args.out, args.benign_cap or None, args.max_rows)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
