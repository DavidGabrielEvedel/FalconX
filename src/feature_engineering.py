"""
Single source of truth for the FalconX feature schema.

Both the offline training pipeline (CIC-IDS2017 CSVs) and the live flow builder
use FEATURE_COLUMNS, so the models can never silently receive a different
feature set at inference time.

Only features the live flow builder can compute faithfully from TShark output
are used. CIC-IDS2017 columns that depend on CICFlowMeter internals (bulk rates,
active/idle times, initial window bytes, header lengths, ...) are deliberately
excluded, and so is Destination Port, which is a dataset artefact: the 2017
testbed attacked a handful of fixed ports and the model would memorise them.

Units follow CICFlowMeter: durations / inter-arrival times in microseconds,
lengths are TCP/UDP payload bytes, standard deviations are sample (n-1).
"""
from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

FEATURE_COLUMNS = [
    "flow_duration",
    "total_fwd_packets", "total_backward_packets",
    "total_length_of_fwd_packets", "total_length_of_bwd_packets",
    "fwd_packet_length_max", "fwd_packet_length_min", "fwd_packet_length_mean",
    "bwd_packet_length_max", "bwd_packet_length_min", "bwd_packet_length_mean",
    "flow_bytes_s", "flow_packets_s",
    "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min",
    "fwd_iat_total", "fwd_iat_mean", "fwd_iat_std", "fwd_iat_max", "fwd_iat_min",
    "bwd_iat_total", "bwd_iat_mean", "bwd_iat_std", "bwd_iat_max", "bwd_iat_min",
    "fin_flag_count", "syn_flag_count", "rst_flag_count",
    "psh_flag_count", "ack_flag_count", "urg_flag_count",
    "min_packet_length", "max_packet_length", "packet_length_mean", "packet_length_std",
    "down_up_ratio", "fwd_packets_s", "bwd_packets_s",
]

# Columns recomputed from base counts in BOTH pipelines (training and live) so
# the formulas are guaranteed identical, including the duration == 0 case.
DERIVED_COLUMNS = [
    "flow_bytes_s", "flow_packets_s", "fwd_packets_s", "bwd_packets_s", "down_up_ratio",
]
BASE_COLUMNS = [c for c in FEATURE_COLUMNS if c not in DERIVED_COLUMNS]


def derive_rates(duration_us, fwd_pkts, bwd_pkts, fwd_bytes, bwd_bytes) -> dict:
    """Rates and ratio features. Works on scalars, numpy arrays and pandas Series.

    Rate is 0 when the flow duration is 0 (single-instant flows) instead of
    inf/NaN. down_up_ratio uses integer division like CICFlowMeter.
    """
    sec = np.asarray(duration_us, dtype=np.float64) / 1e6
    ok = sec > 0
    safe = np.where(ok, sec, 1.0)
    fp = np.asarray(fwd_pkts, dtype=np.float64)
    bp = np.asarray(bwd_pkts, dtype=np.float64)
    fb = np.asarray(fwd_bytes, dtype=np.float64)
    bb = np.asarray(bwd_bytes, dtype=np.float64)

    def rate(x):
        return np.where(ok, x / safe, 0.0)

    return {
        "flow_bytes_s": rate(fb + bb),
        "flow_packets_s": rate(fp + bp),
        "fwd_packets_s": rate(fp),
        "bwd_packets_s": rate(bp),
        "down_up_ratio": np.floor(bp / np.maximum(fp, 1.0)),
    }


def recompute_derived(df):
    """Overwrite DERIVED_COLUMNS of a DataFrame from its base columns."""
    out = derive_rates(
        df["flow_duration"].to_numpy(), df["total_fwd_packets"].to_numpy(),
        df["total_backward_packets"].to_numpy(),
        df["total_length_of_fwd_packets"].to_numpy(),
        df["total_length_of_bwd_packets"].to_numpy(),
    )
    for name, values in out.items():
        df[name] = values
    return df


def log_clip_transform(X):
    """log1p of the non-negative part. Tames the very heavy tails of flow features."""
    arr = np.asarray(X, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.log1p(np.clip(arr, 0.0, None))


def build_pipeline() -> Pipeline:
    """log1p + standardisation. Always fed plain numpy arrays in FEATURE_COLUMNS order."""
    return Pipeline([
        ("log1p", FunctionTransformer(log_clip_transform, validate=False)),
        ("scale", StandardScaler()),
    ])


def validate_columns(columns) -> None:
    if list(columns) != FEATURE_COLUMNS:
        missing = [c for c in FEATURE_COLUMNS if c not in columns]
        raise ValueError(
            "Feature schema mismatch between data/model and FEATURE_COLUMNS. "
            f"Missing: {missing[:5]}... Retrain the models (python -m src.train_models)."
        )
