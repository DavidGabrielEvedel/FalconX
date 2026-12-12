"""
Alert engine: correlation, de-duplication, severity and SQLite persistence.

Alerts for the same source and the same category *group* inside ALERT_DEDUP_WINDOW
are merged into one alert (event counter, union of detection methods, strongest
evidence). Severity = strongest single-method level + 1 per additional independent
method, capped at CRITICAL. A per-minute cap protects against alert storms.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import config

log = logging.getLogger("falconx.alerts")
SEV = config.SEVERITIES
METHOD_RULE, METHOD_IF, METHOD_RF = "Rule Engine", "Isolation Forest", "Random Forest"
ML_CLASSES = {"DoS", "DDoS", "PortScan", "BruteForce", "Bot", "Other"}
CATEGORY_GROUPS = {"DoS": "Flood", "DDoS": "Flood", "SYNActivity": "Flood", "HighConnectionFrequency": "Flood"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT, created_ts REAL, last_seen_ts REAL,
    src_ip TEXT, dst_ip TEXT, src_port INTEGER, dst_port INTEGER, protocol TEXT,
    methods TEXT, category TEXT, anomaly_score REAL, rf_confidence REAL,
    severity TEXT, severity_level INTEGER, event_count INTEGER,
    explanation TEXT, detection_latency_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_alerts_last_seen ON alerts(last_seen_ts);
"""


class AlertEngine:
    def __init__(self, db_path: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        Path(db_path or config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path or config.DB_PATH), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._active: dict = {}
        self._recent_new: deque = deque()
        self.suppressed = 0

    # ------------------------------------------------------------------ submit
    def submit(self, cand: dict):
        """Returns (alert_dict | None, status, escalated). status: new | updated | suppressed."""
        now = time.time()
        group = CATEGORY_GROUPS.get(cand["category"], cand["category"])
        key = (cand["src_ip"], group)
        with self._lock:
            a = self._active.get(key)
            if a is not None and now - a["last_seen_ts"] <= config.ALERT_DEDUP_WINDOW:
                return self._merge(a, cand, now)
            while self._recent_new and now - self._recent_new[0] > 60:
                self._recent_new.popleft()
            if len(self._recent_new) >= config.ALERT_MAX_NEW_PER_MINUTE:
                self.suppressed += 1
                return None, "suppressed", False
            self._recent_new.append(now)
            methods = list(cand["methods"])
            level = min(cand["base_level"] + len(methods) - 1, len(SEV) - 1)
            latency = cand.get("latency_ms")
            if latency is None:
                latency = (now - cand["eligible_ts"]) * 1000 if cand.get("eligible_ts") else None
            a = {"id": None, "alert_id": None, "created_ts": now, "last_seen_ts": now, "src_ip": cand["src_ip"],
                 "dst_ip": cand["dst_ip"], "src_port": cand["src_port"], "dst_port": cand["dst_port"],
                 "protocol": cand["protocol"], "methods": methods, "category": cand["category"],
                 "anomaly_score": cand.get("anomaly_score"), "rf_confidence": cand.get("confidence"),
                 "base_level": cand["base_level"], "severity_level": level, "event_count": 1,
                 "expl": {"+".join(methods): cand["explanation"]}, "detection_latency_ms": latency,
                 "dirty": False, "group": group}
            cur = self._conn.execute(
                "INSERT INTO alerts (created_ts,last_seen_ts,src_ip,dst_ip,src_port,dst_port,protocol,methods,category,"
                "anomaly_score,rf_confidence,severity,severity_level,event_count,explanation,detection_latency_ms) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (now, now, a["src_ip"], a["dst_ip"], a["src_port"], a["dst_port"], a["protocol"], ", ".join(methods),
                 a["category"], a["anomaly_score"], a["rf_confidence"], SEV[level], level, 1,
                 self._explanation(a), latency))
            a["id"] = cur.lastrowid
            a["alert_id"] = f"FX-{datetime.fromtimestamp(now):%Y%m%d}-{a['id']:06d}"
            self._conn.execute("UPDATE alerts SET alert_id=? WHERE id=?", (a["alert_id"], a["id"]))
            self._conn.commit()
            self._active[key] = a
            return a, "new", False

    @staticmethod
    def _explanation(a: dict) -> str:
        return "\n".join(a["expl"].values())[:1800]

    def _merge(self, a: dict, cand: dict, now: float):
        old = a["severity_level"]
        a["last_seen_ts"] = now
        a["event_count"] += 1
        for m in cand["methods"]:
            if m not in a["methods"]:
                a["methods"].append(m)
        a["expl"]["+".join(cand["methods"])] = cand["explanation"]
        if METHOD_RF in cand["methods"] and a["category"] not in ML_CLASSES and cand["category"] in ML_CLASSES:
            a["category"] = cand["category"]            # the specific ML class beats a generic rule label
        for fld, ck in (("anomaly_score", "anomaly_score"), ("rf_confidence", "confidence")):
            v = cand.get(ck)
            if v is not None and (a[fld] is None or v > a[fld]):
                a[fld] = v
        if cand.get("dst_ip") and a["dst_ip"] and cand["dst_ip"] != a["dst_ip"]:
            a["dst_ip"] = "multiple"
        elif cand.get("dst_ip") and not a["dst_ip"]:
            a["dst_ip"] = cand["dst_ip"]
        if cand.get("dst_port") != a["dst_port"]:
            a["dst_port"] = None
        if cand.get("src_port") != a["src_port"]:
            a["src_port"] = None
        a["base_level"] = max(a["base_level"], cand["base_level"])
        a["severity_level"] = min(a["base_level"] + len(a["methods"]) - 1, len(SEV) - 1)
        a["dirty"] = True
        escalated = a["severity_level"] > old
        if escalated:
            self._write(a)
        return a, "updated", escalated

    # ------------------------------------------------------------------ persistence
    def _write(self, a: dict) -> None:
        self._conn.execute(
            "UPDATE alerts SET last_seen_ts=?,dst_ip=?,src_port=?,dst_port=?,methods=?,category=?,anomaly_score=?,"
            "rf_confidence=?,severity=?,severity_level=?,event_count=?,explanation=? WHERE id=?",
            (a["last_seen_ts"], a["dst_ip"], a["src_port"], a["dst_port"], ", ".join(a["methods"]), a["category"],
             a["anomaly_score"], a["rf_confidence"], SEV[a["severity_level"]], a["severity_level"], a["event_count"],
             self._explanation(a), a["id"]))
        a["dirty"] = False
        self._conn.commit()

    def flush_dirty(self) -> None:
        now = time.time()
        with self._lock:
            for a in self._active.values():
                if a["dirty"]:
                    self._write(a)
            stale = [k for k, a in self._active.items() if now - a["last_seen_ts"] > config.ALERT_DEDUP_WINDOW * 2]
            for k in stale:
                del self._active[k]

    # ------------------------------------------------------------------ queries (dashboard)
    def fetch_alerts(self, limit: int = 500) -> list[dict]:
        self.flush_dirty()
        with self._lock:
            rows = self._conn.execute("SELECT * FROM alerts ORDER BY last_seen_ts DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["methods"] = [m.strip() for m in (d["methods"] or "").split(",") if m.strip()]
            out.append(d)
        return out

    def count_by_severity(self) -> dict:
        with self._lock:
            rows = self._conn.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity").fetchall()
        counts = {s: 0 for s in SEV}
        counts.update({r[0]: r[1] for r in rows})
        return counts

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM alerts")
            self._conn.commit()
            self._active.clear()

    def close(self) -> None:
        with self._lock:
            self.flush_dirty()
            self._conn.close()


def format_banner(a: dict) -> str:
    """Console / dashboard text for an alert (matches the FalconX alert format)."""
    methods = a["methods"] if isinstance(a["methods"], list) else [m.strip() for m in str(a["methods"]).split(",")]
    sev = a.get("severity") or SEV[a["severity_level"]]
    if METHOD_IF in methods:
        score = a.get("anomaly_score")
        if_text = "ANOMALY" + (" (score %.3f)" % score if score is not None else "")
    else:
        if_text = "no"
    if METHOD_RF in methods:
        conf = a.get("rf_confidence")
        rf_text = "CLASSIFIED" + (" (%.0f%% confidence)" % (conf * 100) if conf is not None else "")
    else:
        rf_text = "no"
    src = str(a["src_ip"]) + (":%s" % a["src_port"] if a.get("src_port") else "")
    dst = str(a["dst_ip"] or "n/a") + (":%s" % a["dst_port"] if a.get("dst_port") else "")
    why = a.get("explanation") if isinstance(a.get("explanation"), str) else "\n".join(a["expl"].values())
    lines = [
        "=" * 64,
        "FALCONX SECURITY ALERT  %s" % a.get("alert_id", ""),
        "",
        "Source IP:        " + src,
        "Destination IP:   " + dst,
        "Protocol:         %s" % a["protocol"],
        "Detection:        %s" % a["category"],
        "Events merged:    %s" % a["event_count"],
        "",
        "Rule Engine:      " + ("TRIGGERED" if METHOD_RULE in methods else "no"),
        "Isolation Forest: " + if_text,
        "Random Forest:    " + rf_text,
        "",
        "Why: " + why,
        "",
        "Severity: %s" % sev,
        "=" * 64,
    ]
    return "\n".join(lines)
