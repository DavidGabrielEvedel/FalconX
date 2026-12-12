"""
FalconX central configuration.

Every tunable value lives here: paths, training options, capture settings,
flow-window settings, detection thresholds and alert behaviour.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATASET_RAW_DIR = BASE_DIR / "dataset" / "raw"
DATASET_PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
PROCESSED_FILE = DATASET_PROCESSED_DIR / "cicids2017_clean.parquet"
CLASS_DIST_FILE = DATASET_PROCESSED_DIR / "class_distribution.csv"

MODELS_DIR = BASE_DIR / "models"
IF_MODEL_FILE = "isolation_forest.pkl"
RF_MODEL_FILE = "random_forest.pkl"
PIPELINE_FILE = "preprocessing_pipeline.pkl"
METRICS_FILE = "metrics.json"          # training report + thresholds + feature list

LOGS_DIR = BASE_DIR / "logs"
DB_PATH = LOGS_DIR / "falconx.db"      # SQLite alert store

RANDOM_SEED = 42
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
BENIGN_CAP_PER_FILE = 250_000     # subsample BENIGN rows per CSV (keeps RAM modest)
TEST_SIZE = 0.30                  # RF stratified hold-out; IF validation share of Monday benign
IF_N_ESTIMATORS = 200
IF_MAX_TRAIN_ROWS = 200_000
IF_TARGET_FPR = 0.01              # alert threshold = (1 - FPR) quantile of validation-benign scores
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 20
RF_MIN_SAMPLES_LEAF = 5
RF_MAX_PER_CLASS = 100_000        # cap per class in the RF *training* set (test set is never capped)
HOLDOUT_SUBTYPES = ["ssh_patator", "dos_slowloris"]   # unseen-variant generalisation test

# ----------------------------------------------------------------------------
# Capture (TShark)
# ----------------------------------------------------------------------------
TSHARK_PATH = os.environ.get("FALCONX_TSHARK", "")    # optional override
TSHARK_CANDIDATES = [
    r"C:\Program Files\Wireshark\tshark.exe",
    r"C:\Program Files (x86)\Wireshark\tshark.exe",
]
CAPTURE_FILTER = "ip or ip6"      # BPF capture filter (drops ARP etc. in the kernel)
CAPTURE_PROMISCUOUS = False       # False => only traffic to/from this host (honest visibility)
PACKET_QUEUE_SIZE = 50_000        # bounded queue: capture -> processing
PACKET_LOG_SIZE = 500             # packets kept for the live packet table

# ----------------------------------------------------------------------------
# Flow windows
# ----------------------------------------------------------------------------
FLOW_IDLE_TIMEOUT = 15.0          # s without packets  -> flow completed
FLOW_ACTIVE_TIMEOUT = 120.0       # s maximum flow lifetime (same as CICFlowMeter default)
FLOW_CLOSE_GRACE = 2.0            # s after FIN/FIN or RST before the flow is completed
FLOW_SNAPSHOT_INTERVAL = 5.0      # s between periodic evaluations of long-running flows
FLOW_MAX_ACTIVE = 50_000          # hard memory bound; oldest flows are force-completed
FLOW_QUEUE_SIZE = 20_000          # bounded queue: processing -> detection
TICK_INTERVAL = 1.0               # s between expiry / rule evaluation sweeps
ML_MIN_PACKETS = 2                # flows with fewer packets are not scored by the ML models
ML_BATCH_SIZE = 256

# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------
RF_ALERT_CONFIDENCE = 0.80        # min RF probability for a non-BENIGN class to raise an alert
ALERT_ON_IF_ONLY = False           # raise LOW alerts when only Isolation Forest flags a flow
IF_THRESHOLD_OVERRIDE = None      # set a float to override the trained anomaly threshold

RULES = {
    "window_sec": 10,
    "port_scan_unique_ports": 20,       # unique dst ports on one host inside the window
    "syn_only_packets": 100,            # SYN (no ACK) packets from one source inside the window
    "syn_only_fraction": 0.5,           # ... and at least this share of its TCP packets
    "excessive_new_flows": 150,         # new flows from one source inside the window
    "high_conn_freq_new_flows": 300,    # new flows towards one ip:port inside the window
    "burst_min_pps": 1000,              # minimum packets/s to be a burst candidate
    "burst_min_bps": 5_000_000,         # minimum bytes/s to be a burst candidate
    "burst_factor": 5.0,                # x the recent baseline
    "burst_baseline_seconds": 30,
    "burst_min_history_seconds": 10,
    "cooldown_sec": 10,                 # re-emit a hit for the same (rule, key) at most this often
    "max_tracked_sources": 5000,
    "max_events_per_key": 20000,
}

# ----------------------------------------------------------------------------
# Alerts
# ----------------------------------------------------------------------------
SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
ALERT_DEDUP_WINDOW = 60.0         # s: same (source, category group) merges into one alert
ALERT_MAX_NEW_PER_MINUTE = 200    # alert-storm protection (suppressed count is reported)


def ensure_dirs() -> None:
    for d in (DATASET_RAW_DIR, DATASET_PROCESSED_DIR, MODELS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the 'falconx' logger tree (console + logs/falconx.log)."""
    ensure_dirs()
    root = logging.getLogger("falconx")
    if root.handlers:
        return root
    root.setLevel(level)
    fmt = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        fh = logging.FileHandler(LOGS_DIR / "falconx.log", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass
    root.propagate = False
    return root
