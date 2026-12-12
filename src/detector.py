"""
Detection engine: three complementary layers.

  Layer 1  RuleEngine   behavioural rules over a sliding window (source level):
                        port scan, abnormal SYN activity, excessive connection attempts,
                        high connection frequency towards one target, traffic bursts.
  Layer 2  Isolation Forest   unsupervised anomaly score per flow window.
  Layer 3  Random Forest      known-category classification per flow window.

An anomaly is NOT treated as proof of an attack. Alert severity grows with the number
of independent layers that agree (see Detector.flow_candidate / alert_engine).
"""
from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

import config
from src.alert_engine import METHOD_IF, METHOD_RF, METHOD_RULE
from src.feature_engineering import FEATURE_COLUMNS
from src.flow_builder import FlowSnapshot
from src.packet_parser import Packet

log = logging.getLogger("falconx.detector")
FIDX = {c: i for i, c in enumerate(FEATURE_COLUMNS)}


# =============================================================================
# Layer 1: rules
# =============================================================================
@dataclass
class RuleHit:
    rule: str
    category: str
    title: str
    src_ip: str
    dst_ip: str | None
    dst_port: int | None
    protocol: str
    base_level: int
    explanation: str
    details: dict = field(default_factory=dict)
    ts: float = 0.0


class RuleEngine:
    """Fed with every packet (observe) and swept once per tick (evaluate).
    Time base = packet timestamps / the `now` passed to evaluate()."""

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = dict(config.RULES if cfg is None else cfg)
        self.src_events: dict = {}      # src -> deque[(t, dst_ip, dst_port, new_flow, syn_only, is_tcp)]
        self.target_events: dict = {}   # (dst_ip, dst_port) -> deque[(t, src_ip)]
        self._cooldown: dict = {}
        self._pending: list[RuleHit] = []
        self.untracked = 0
        self.hits_total = 0
        # one-second buckets for burst detection
        self._sec = None
        self._pk = self._by = 0
        self._src_c: Counter = Counter()
        self._dst_c: Counter = Counter()
        self._hist: deque = deque(maxlen=max(60, int(self.cfg["burst_baseline_seconds"]) * 2))

    # ------------------------------------------------------------------ observe
    def observe(self, pkt: Packet, new_flow: bool) -> None:
        c = self.cfg
        maxev = c["max_events_per_key"]
        dq = self.src_events.get(pkt.src_ip)
        if dq is None:
            if len(self.src_events) < c["max_tracked_sources"]:
                dq = self.src_events[pkt.src_ip] = deque(maxlen=maxev)
            else:
                self.untracked += 1
        if dq is not None:
            is_tcp = pkt.proto == "TCP"
            dq.append((pkt.ts, pkt.dst_ip, pkt.dst_port, new_flow, is_tcp and (pkt.flags & 0x12) == 0x02, is_tcp))
        if new_flow:
            key = (pkt.dst_ip, pkt.dst_port)
            tq = self.target_events.get(key)
            if tq is None and len(self.target_events) < c["max_tracked_sources"]:
                tq = self.target_events[key] = deque(maxlen=maxev)
            if tq is not None:
                tq.append((pkt.ts, pkt.src_ip))
        sec = int(pkt.ts)
        if self._sec is None:
            self._sec = sec
        elif sec > self._sec:
            self._close_bucket(sec)
        self._pk += 1
        self._by += pkt.length
        if len(self._src_c) < 2000 or pkt.src_ip in self._src_c:
            self._src_c[pkt.src_ip] += 1
        if len(self._dst_c) < 2000 or pkt.dst_ip in self._dst_c:
            self._dst_c[pkt.dst_ip] += 1

    def _close_bucket(self, new_sec: int) -> None:
        c = self.cfg
        if self._sec is not None:
            for s in range(self._sec + 1, min(new_sec, self._sec + 60)):   # silent seconds count as zero
                self._hist.append((s, 0, 0))
            hist = list(self._hist)[-int(c["burst_baseline_seconds"]):]
            if len(hist) >= c["burst_min_history_seconds"]:
                base_pps = float(np.mean([h[1] for h in hist]))
                base_bps = float(np.mean([h[2] for h in hist]))
                pps, bps = self._pk, self._by
                pkt_burst = pps >= c["burst_min_pps"] and pps >= c["burst_factor"] * max(base_pps, 1.0)
                byte_burst = bps >= c["burst_min_bps"] and bps >= c["burst_factor"] * max(base_bps, 1.0)
                if pkt_burst or byte_burst:
                    top_src, n_src = (self._src_c.most_common(1) or [("unknown", 0)])[0]
                    top_dst = (self._dst_c.most_common(1) or [("unknown", 0)])[0][0]
                    share = n_src / max(pps, 1)
                    self._emit(RuleHit(
                        "traffic_burst", "TrafficBurst", "Sudden Traffic Burst", top_src, top_dst, None, "IP", 1,
                        f"{pps:,} packets/s ({bps / 1e6:.2f} MB/s) against a {c['burst_baseline_seconds']} s baseline of "
                        f"{base_pps:,.0f} packets/s; top talker {top_src} contributed {share:.0%} of the packets",
                        {"pps": pps, "bps": bps, "baseline_pps": base_pps, "top_talker_share": share}, float(self._sec)),
                        ("burst", "global"))
            self._hist.append((self._sec, self._pk, self._by))
        self._sec = new_sec
        self._pk = self._by = 0
        self._src_c = Counter()
        self._dst_c = Counter()

    def _emit(self, hit: RuleHit, cooldown_key) -> None:
        last = self._cooldown.get(cooldown_key)
        if last is not None and hit.ts - last < self.cfg["cooldown_sec"]:
            return
        self._cooldown[cooldown_key] = hit.ts
        self.hits_total += 1
        self._pending.append(hit)

    # ------------------------------------------------------------------ evaluate
    def evaluate(self, now: float) -> list[RuleHit]:
        c = self.cfg
        if self._sec is not None and int(now) > self._sec:
            self._close_bucket(int(now))
        cutoff = now - c["window_sec"]
        win = c["window_sec"]
        quick = min(c["port_scan_unique_ports"], c["syn_only_packets"], c["excessive_new_flows"])

        for src, dq in list(self.src_events.items()):
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            if not dq:
                del self.src_events[src]
                continue
            if len(dq) < quick:
                continue
            new_cnt = syn_cnt = tcp_cnt = 0
            ports_by_dst: dict = defaultdict(set)
            for _t, dst, dport, new, syn_only, is_tcp in dq:
                tcp_cnt += is_tcp
                syn_cnt += syn_only
                if new:
                    new_cnt += 1
                    ports_by_dst[dst].add(dport)
            proto = "TCP" if tcp_cnt >= len(dq) / 2 else "UDP/ICMP"
            # priority: port scan > abnormal SYN > excessive connections (one alert per source per sweep)
            if ports_by_dst:
                best_dst, best_ports = max(ports_by_dst.items(), key=lambda kv: len(kv[1]))
                if len(best_ports) >= c["port_scan_unique_ports"]:
                    self._emit(RuleHit(
                        "port_scan", "PortScan", "Potential Port Scanning", src, best_dst, None, proto, 1,
                        f"{len(best_ports)} unique destination ports probed on {best_dst} within {win} s "
                        f"(threshold {c['port_scan_unique_ports']}); {syn_cnt} SYN-only packets, {new_cnt} new flows",
                        {"unique_ports": len(best_ports), "window_sec": win, "syn_only": syn_cnt, "new_flows": new_cnt}, now),
                        ("port_scan", src))
                    continue
            if syn_cnt >= c["syn_only_packets"] and tcp_cnt and syn_cnt / tcp_cnt >= c["syn_only_fraction"]:
                self._emit(RuleHit(
                    "abnormal_syn", "SYNActivity", "Abnormal SYN Activity", src, None, None, "TCP", 2,
                    f"{syn_cnt} SYN-only packets ({syn_cnt / tcp_cnt:.0%} of its TCP packets) within {win} s "
                    f"(threshold {c['syn_only_packets']})",
                    {"syn_only": syn_cnt, "tcp_packets": tcp_cnt, "window_sec": win}, now), ("abnormal_syn", src))
                continue
            if new_cnt >= c["excessive_new_flows"]:
                self._emit(RuleHit(
                    "excessive_connections", "ExcessiveConnections", "Excessive Connection Attempts", src, None, None, proto, 1,
                    f"{new_cnt} new connections/flows within {win} s (threshold {c['excessive_new_flows']})",
                    {"new_flows": new_cnt, "window_sec": win}, now), ("excessive", src))

        for key, tq in list(self.target_events.items()):
            while tq and tq[0][0] < cutoff:
                tq.popleft()
            if not tq:
                del self.target_events[key]
                continue
            if len(tq) >= c["high_conn_freq_new_flows"]:
                srcs = Counter(s for _t, s in tq)
                top, _ = srcs.most_common(1)[0]
                src_label = top if len(srcs) < 5 else "multiple"
                self._emit(RuleHit(
                    "high_connection_frequency", "HighConnectionFrequency", "High Connection Frequency to One Target",
                    src_label, key[0], key[1], "TCP/UDP", 2,
                    f"{len(tq)} new connections to {key[0]}:{key[1]} from {len(srcs)} source(s) within {win} s "
                    f"(threshold {c['high_conn_freq_new_flows']})",
                    {"new_flows": len(tq), "unique_sources": len(srcs), "window_sec": win}, now), ("highfreq", key))

        if len(self._cooldown) > 20000:
            self._cooldown = {k: v for k, v in self._cooldown.items() if now - v < 3600}
        hits, self._pending = self._pending, []
        return hits

    @staticmethod
    def to_candidate(hit: RuleHit) -> dict:
        return {"kind": "rule", "ts": time.time(), "eligible_ts": time.time(), "src_ip": hit.src_ip,
                "dst_ip": hit.dst_ip, "src_port": None, "dst_port": hit.dst_port, "protocol": hit.protocol,
                "methods": [METHOD_RULE], "category": hit.category, "anomaly_score": None, "confidence": None,
                "base_level": hit.base_level, "explanation": f"{hit.title}: {hit.explanation}",
                "flow_id": None, "details": hit.details}


# =============================================================================
# Layers 2 + 3: machine learning
# =============================================================================
class MLDetector:
    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = Path(models_dir or config.MODELS_DIR)
        self.available = False
        self.reason = ""
        self.meta: dict = {}
        self.threshold = 0.0
        self.pipeline = self.iforest = self.rf = None
        self.classes: np.ndarray = np.array([])
        self.load()

    def load(self) -> None:
        paths = [self.models_dir / n for n in (config.PIPELINE_FILE, config.IF_MODEL_FILE,
                                               config.RF_MODEL_FILE, config.METRICS_FILE)]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            self.reason = f"Models not found ({', '.join(missing)}). Run: python -m src.train_models"
            log.warning(self.reason)
            return
        try:
            import json
            self.meta = json.loads(paths[3].read_text(encoding="utf-8"))
            if self.meta.get("feature_columns") != FEATURE_COLUMNS:
                raise RuntimeError("Models were trained with a different feature set than the live pipeline "
                                   "(FEATURE_COLUMNS). Retrain with: python -m src.train_models")
            self.pipeline = joblib.load(paths[0])
            self.iforest = joblib.load(paths[1])
            self.rf = joblib.load(paths[2])
            self.rf.n_jobs = 1               # tiny batches: thread start-up would dominate latency
            self.iforest.n_jobs = 1
            self.classes = np.asarray(self.rf.classes_)
            thr = self.meta["isolation_forest"]["threshold"]
            self.threshold = float(config.IF_THRESHOLD_OVERRIDE if config.IF_THRESHOLD_OVERRIDE is not None else thr)
            self.available = True
            log.info("ML models loaded (IF threshold %.4f, classes %s)", self.threshold, list(self.classes))
        except Exception as exc:  # noqa: BLE001
            self.reason = f"Could not load models: {exc}"
            log.error(self.reason)

    def predict(self, X: np.ndarray):
        Z = self.pipeline.transform(X)
        score = -self.iforest.score_samples(Z)
        proba = self.rf.predict_proba(Z)
        top = proba.argmax(axis=1)
        return score, self.classes[top], proba[np.arange(len(top)), top], proba


@dataclass
class FlowDetection:
    snap: FlowSnapshot
    anomaly_score: float
    is_anomaly: bool
    rf_label: str
    rf_conf: float
    rf_top: list


class Detector:
    def __init__(self, models_dir: Path | None = None) -> None:
        self.ml = MLDetector(models_dir)
        self.rules_cfg = config.RULES

    @property
    def ml_available(self) -> bool:
        return self.ml.available

    def evaluate_flows(self, snaps: list[FlowSnapshot]) -> list[FlowDetection]:
        X = np.vstack([s.features for s in snaps])
        score, labels, conf, proba = self.ml.predict(X)
        out = []

        for i, s in enumerate(snaps):
            order = np.argsort(proba[i])[::-1][:3]
            out.append(
                FlowDetection(
                s,
                float(score[i]),
                bool(score[i] > self.ml.threshold),
                str(labels[i]),
                float(conf[i]),
                [(str(self.ml.classes[j]), float(proba[i][j])) for j in order]
            )
        )

        return out

    def flow_candidate(self, d: FlowDetection) -> dict | None:
        """Combine IF + RF into at most one alert candidate for a flow window."""
        s = d.snap
        rf_attack = d.rf_label != "BENIGN" and d.rf_conf >= config.RF_ALERT_CONFIDENCE
        methods, levels, parts = [], [], []
        if rf_attack:
            methods.append(METHOD_RF)
            levels.append(2 if d.rf_conf >= 0.95 else 1)
            parts.append(f"Random Forest classified this flow as {d.rf_label} ({d.rf_conf:.0%} confidence)")
        if d.is_anomaly:
            methods.append(METHOD_IF)
            levels.append(0)
            parts.append(f"Isolation Forest anomaly score {d.anomaly_score:.3f} above threshold {self.ml.threshold:.3f}")
            if not rf_attack:
                if d.rf_label != "BENIGN":
                    parts.append(f"Random Forest leans {d.rf_label} but only at {d.rf_conf:.0%} confidence")
                else:
                    parts.append(f"Random Forest considers it BENIGN ({d.rf_conf:.0%}); treat as unexplained anomaly")
        if not methods or (methods == [METHOD_IF] and not config.ALERT_ON_IF_ONLY):
            return None
        f = s.features
        parts.append(f"flow {s.src_ip}:{s.src_port} -> {s.dst_ip}:{s.dst_port}, "
                     f"{int(f[FIDX['total_fwd_packets']])} fwd / {int(f[FIDX['total_backward_packets']])} bwd packets, "
                     f"{int(f[FIDX['total_length_of_fwd_packets']] + f[FIDX['total_length_of_bwd_packets']])} payload bytes, "
                     f"{f[FIDX['flow_duration']] / 1e6:.2f} s{'' if s.is_final else ' (ongoing window)'}")
        return {"kind": "flow", "ts": time.time(), "eligible_ts": s.emitted_at, "src_ip": s.src_ip, "dst_ip": s.dst_ip,
                "src_port": s.src_port, "dst_port": s.dst_port, "protocol": s.protocol, "methods": methods,
                "category": d.rf_label if rf_attack else "Anomaly", "anomaly_score": d.anomaly_score,
                "confidence": d.rf_conf if rf_attack else None, "base_level": max(levels),
                "explanation": "; ".join(parts), "flow_id": s.flow_id, "details": {}}
