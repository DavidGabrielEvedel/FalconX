
from __future__ import annotations
import csv
import os
import argparse
import logging
import queue
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
from numpy.linalg import det

import config
from src.alert_engine import AlertEngine, format_banner
from src.detector import Detector, RuleEngine
from src.flow_builder import FlowBuilder
from src.packet_capture import CaptureThread, list_interfaces
from src.packet_parser import PacketParser

log = logging.getLogger("falconx.engine")


def _prune(counter: Counter, limit: int = 4000, keep: int = 1000) -> None:
    if len(counter) > limit:
        for k, _ in counter.most_common()[keep:]:
            del counter[k]


def latency_summary(values) -> dict:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {"n": int(arr.size), "mean": float(arr.mean()), "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)), "max": float(arr.max())}


# =============================================================================
class SharedState:
    """Everything the dashboard shows. One lock; readers get plain copies."""
    SERIES_LEN = 900

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.reset()

    def reset(self, mode: str = "live", interface: str = "") -> None:
        with self.lock:
            self.mode, self.interface = mode, interface
            self.running, self.status, self.error = False, "Stopped", ""
            self.started_at = self.stopped_at = None
            self.packets_total = self.bytes_total = 0
            self.flows_total = self.active_flows = 0
            self.flow_evals = self.flows_normal = self.flows_anomalous = self.flows_skipped = 0
            self.pkt_queue_depth = self.pkt_queue_dropped = self.flow_queue_dropped = 0
            self.lag_ms = 0.0
            self.proto_counts: Counter = Counter()
            self.ip_bytes: Counter = Counter()
            self.dport_pkts: Counter = Counter()
            self.recent_packets: deque = deque(maxlen=config.PACKET_LOG_SIZE)
            self.series: deque = deque(maxlen=self.SERIES_LEN)
            self._cur_sec = None
            self._cur = [0, 0, 0, 0, 0]          # packets, bytes, tcp, udp, icmp
            self.detections: deque = deque(maxlen=3000)
            self.eval_latency_ms: deque = deque(maxlen=5000)
            self.alert_latency_ms: deque = deque(maxlen=2000)
            self.parser: PacketParser | None = None
            self.tshark_report: dict = {}
            self.rule_untracked = 0
            self.rule_hits = 0

    # -- writers -----------------------------------------------------------
    def set_status(self, status: str, running: bool | None = None) -> None:
        with self.lock:
            self.status = status
            if running is not None:
                self.running = running

    def set_error(self, message: str) -> None:
        with self.lock:
            self.error, self.status = message, "Error"

    def set_tshark_report(self, report: dict) -> None:
        with self.lock:
            self.tshark_report = dict(report)

    def add_queue_drop(self) -> None:
        with self.lock:
            self.pkt_queue_dropped += 1

    def roll(self, wall: float) -> None:
        """Close finished one-second buckets (called by the processing thread)."""
        with self.lock:
            sec = int(wall)
            if self._cur_sec is None:
                self._cur_sec = sec
            if sec - self._cur_sec > 120:
                self._cur_sec, self._cur = sec, [0, 0, 0, 0, 0]
            while self._cur_sec < sec:
                self.series.append((self._cur_sec, *self._cur))
                self._cur_sec += 1
                self._cur = [0, 0, 0, 0, 0]

    def record_batch(self, pkts: list, wall: float, queue_depth: int) -> None:
        with self.lock:
            self.roll(wall)
            cur = self._cur
            for p in pkts:
                self.packets_total += 1
                self.bytes_total += p.length
                cur[0] += 1
                cur[1] += p.length
                if p.proto == "TCP":
                    cur[2] += 1
                elif p.proto == "UDP":
                    cur[3] += 1
                else:
                    cur[4] += 1
                self.proto_counts[p.proto] += 1
                self.ip_bytes[p.src_ip] += p.length
                self.ip_bytes[p.dst_ip] += p.length
                if p.dst_port:
                    self.dport_pkts[p.dst_port] += 1
                self.recent_packets.append((p.ts, p.src_ip, p.dst_ip, p.proto, p.src_port, p.dst_port, p.length))
            _prune(self.ip_bytes)
            _prune(self.dport_pkts)
            self.pkt_queue_depth = queue_depth
            if self.mode == "live" and pkts:
                lag = max(0.0, (wall - pkts[-1].ts) * 1000.0)
                self.lag_ms = lag if self.lag_ms == 0 else 0.8 * self.lag_ms + 0.2 * lag

    def record_detection(self, det, latency_ms: float, flagged: bool) -> None:
        with self.lock:
            self.flow_evals += 1
            if flagged:
                self.flows_anomalous += 1
            else:
                self.flows_normal += 1
            self.eval_latency_ms.append(latency_ms)
            s = det.snap
            self.detections.append({"t": time.time(), "flow_id": s.flow_id, "src": s.src_ip, "dst": s.dst_ip,
                                    "dport": s.dst_port, "proto": s.protocol, "score": det.anomaly_score,
                                    "anomaly": det.is_anomaly, "rf_label": det.rf_label, "rf_conf": det.rf_conf,
                                    "flagged": flagged, "final": s.is_final})

    # -- reader ------------------------------------------------------------
    def snapshot(self) -> dict:
        with self.lock:
            last = self.series[-1] if self.series else None
            end = self.stopped_at or time.time()
            uptime = (end - self.started_at) if self.started_at else 0.0
            p = self.parser
            return {
                "running": self.running, "status": self.status, "error": self.error, "mode": self.mode,
                "interface": self.interface, "uptime": uptime,
                "packets_total": self.packets_total, "bytes_total": self.bytes_total,
                "flows_total": self.flows_total, "active_flows": self.active_flows,
                "flow_evals": self.flow_evals, "flows_normal": self.flows_normal,
                "flows_anomalous": self.flows_anomalous, "flows_skipped": self.flows_skipped,
                "pps_current": last[1] if last else 0, "bps_current": last[2] if last else 0,
                "avg_pps": self.packets_total / uptime if uptime > 0 else 0.0,
                "proto_counts": dict(self.proto_counts),
                "top_ips": self.ip_bytes.most_common(10), "top_ports": self.dport_pkts.most_common(10),
                "recent_packets": list(self.recent_packets), "series": list(self.series),
                "detections": list(self.detections),
                "eval_latency": latency_summary(self.eval_latency_ms),
                "alert_latency": latency_summary(self.alert_latency_ms),
                "pkt_queue_depth": self.pkt_queue_depth, "pkt_queue_dropped": self.pkt_queue_dropped,
                "flow_queue_dropped": self.flow_queue_dropped, "lag_ms": self.lag_ms,
                "parse": {"parsed": p.parsed, "non_ip": p.non_ip, "other_proto": p.other_proto,
                          "malformed": p.malformed} if p else {},
                "tshark_report": dict(self.tshark_report),
                "rule_hits": self.rule_hits, "rule_untracked": self.rule_untracked,
            }


# =============================================================================
class FalconXEngine:
    def __init__(self, models_dir: Path | None = None, db_path: Path | None = None) -> None:
        config.ensure_dirs()
        self.state = SharedState()
        self.alerts = AlertEngine(db_path)
        self.detector = Detector(models_dir)
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self.capture: CaptureThread | None = None
        self.flow_builder = FlowBuilder()
        self.rules = RuleEngine()
        self._capture_done = threading.Event()
        self._proc_done = threading.Event()
        self.offline = False
        self.print_banners = False

    @property
    def running(self) -> bool:
        return self.state.running

    # ------------------------------------------------------------------ start / stop
    def start(self, interface: str | None = None, pcap: str | None = None, line_source=None,
              offline: bool | None = None) -> tuple[bool, str]:
        with self._lock:
            if self.state.running:
                return False, "Monitoring is already running."
            if not (interface or pcap or line_source):
                return False, "Select a network interface first."
            self.offline = bool(pcap or line_source) if offline is None else offline
            self.state.reset("offline" if self.offline else "live", interface or (pcap or "synthetic"))
            self.pkt_q: queue.Queue = queue.Queue(maxsize=config.PACKET_QUEUE_SIZE)
            self.flow_q: queue.Queue = queue.Queue(maxsize=config.FLOW_QUEUE_SIZE)
            self.flow_builder = FlowBuilder()
            self.rules = RuleEngine()
            self._capture_done.clear()
            self._proc_done.clear()
            parser = PacketParser()
            self.state.parser = parser
            self.state.started_at = time.time()
            self.state.set_status("Starting", True)
            self.capture = CaptureThread(self.pkt_q, parser, self.state, interface=interface, pcap=pcap,
                                         line_source=line_source)
            threads = [threading.Thread(target=self._processing_loop, name="falconx-processing", daemon=True),
                       threading.Thread(target=self._detection_loop, name="falconx-detection", daemon=True)]
            self._threads = threads
            for t in threads:
                t.start()
            self.capture.start()
            # fail fast on obvious errors (bad interface, missing permissions, TShark absent)
            deadline = time.time() + 3.0
            while time.time() < deadline and not self.capture.failed.is_set() and not self.capture.finished.is_set():
                time.sleep(0.1)
            if self.capture.failed.is_set():
                err = self.capture.error
                self._stop_locked()
                self.state.set_error(err)
                return False, err
            self.state.set_status("Running", True)
            if not self.detector.ml_available:
                log.warning("Running in RULES-ONLY mode: %s", self.detector.ml.reason)
            return True, "Monitoring started."

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if not self.state.running and self.capture is None:
            return
        self.state.set_status("Stopping", True)
        if self.capture:
            self.capture.stop()
            self._capture_done.set()
        for t in self._threads:
            t.join(timeout=30)
        self.alerts.flush_dirty()
        with self.state.lock:
            self.state.stopped_at = time.time()
            if self.state.status != "Error":
                self.state.status = "Finished" if self.offline else "Stopped"
            self.state.running = False

    def wait_until_finished(self, timeout: float | None = None) -> bool:
        end = time.time() + timeout if timeout else None
        for t in self._threads:
            t.join(timeout=None if end is None else max(0.0, end - time.time()))
        self.alerts.flush_dirty()
        with self.state.lock:
            self.state.stopped_at = time.time()
            self.state.running = False
            if self.state.status not in ("Error",):
                self.state.status = "Finished"
        return not any(t.is_alive() for t in self._threads)

    # ------------------------------------------------------------------ processing thread
    def _processing_loop(self) -> None:
        fb, rules, st = self.flow_builder, self.rules, self.state
        stream_time, last_tick_wall, last_tick_stream = 0.0, time.time(), 0.0
        while True:
            batch: list = []
            try:
                batch.append(self.pkt_q.get(timeout=0.1))
                while len(batch) < 2000:
                    batch.append(self.pkt_q.get_nowait())
            except queue.Empty:
                pass
            try:
                if batch:
                    st.record_batch(batch, time.time(), self.pkt_q.qsize())
                    created_n = 0
                    for pkt in batch:
                        if self.offline:      # replay: tick through stream-time gaps like the wall clock would
                            if not last_tick_stream:
                                last_tick_stream = pkt.ts
                            else:
                                steps = 0
                                while pkt.ts - last_tick_stream >= config.TICK_INTERVAL and steps < 40:
                                    last_tick_stream += config.TICK_INTERVAL
                                    self._tick(last_tick_stream)
                                    steps += 1
                                if pkt.ts - last_tick_stream >= config.TICK_INTERVAL:
                                    last_tick_stream = pkt.ts
                        created, emitted = fb.add_packet(pkt)
                        rules.observe(pkt, created)
                        created_n += created
                        for snap in emitted:
                            self._enqueue_flow(snap)
                        if pkt.ts > stream_time:
                            stream_time = pkt.ts
                    with st.lock:
                        st.flows_total += created_n
                if not self.offline and time.time() - last_tick_wall >= config.TICK_INTERVAL:
                    self._tick(time.time())
                    last_tick_wall = time.time()
                elif self.offline and not batch:
                    st.roll(time.time())
            except Exception:  # noqa: BLE001
                log.exception("processing loop error (continuing)")
            if self._capture_done.is_set() or self.capture.finished.is_set():
                if self.pkt_q.empty() and not batch:
                    break
        try:       # final sweep: complete every flow so the detectors see the last windows
            final_now = stream_time if self.offline else time.time()
            for snap in fb.flush_all(final_now):
                self._enqueue_flow(snap, block=True)
            self._emit_rule_hits(rules.evaluate(final_now))
        except Exception:  # noqa: BLE001
            log.exception("final flush error")
        self._proc_done.set()

    def _tick(self, now: float) -> None:
        for snap in self.flow_builder.tick(now):
            self._enqueue_flow(snap)
        self._emit_rule_hits(self.rules.evaluate(now))
        with self.state.lock:
            self.state.active_flows = self.flow_builder.active_count
            self.state.rule_untracked = self.rules.untracked
            self.state.rule_hits = self.rules.hits_total
        self.state.roll(time.time())

    def _emit_rule_hits(self, hits: list) -> None:
        for h in hits:
            cand = RuleEngine.to_candidate(h)
            cand["latency_ms"] = (time.time() - cand["eligible_ts"]) * 1000
            self._submit(cand)

    def _enqueue_flow(self, snap, block: bool = False) -> None:
        if snap.pkt_count < config.ML_MIN_PACKETS or not self.detector.ml_available:
            with self.state.lock:
                self.state.flows_skipped += 1
            return
        try:
            if block:
                self.flow_q.put(snap, timeout=5)
            else:
                self.flow_q.put_nowait(snap)
        except queue.Full:
            with self.state.lock:
                self.state.flow_queue_dropped += 1
    def _record_baseline_candidate(self, det):
        if os.getenv("FALCONX_RECORD_BASELINE") != "1":
            return

        from src.feature_engineering import FEATURE_COLUMNS

        features = np.asarray(det.snap.features, dtype=float).ravel()

        if len(features) != len(FEATURE_COLUMNS) or not np.isfinite(features).all():
            return

        path = Path("logs/network_baseline.csv")
        path.parent.mkdir(parents=True, exist_ok=True)

        fields = [
            "timestamp", "rf_label", "rf_confidence",
            "if_score", "if_anomaly", "packet_count",
            "is_final", *FEATURE_COLUMNS
        ]

        new_file = not path.exists()

        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)

            if new_file:
                writer.writeheader()

            writer.writerow({
                "timestamp": time.time(),
                "rf_label": det.rf_label,
                "rf_confidence": det.rf_conf,
                "if_score": det.anomaly_score,
                "if_anomaly": det.is_anomaly,
                "packet_count": det.snap.pkt_count,
                "is_final": det.snap.is_final,
                **dict(zip(FEATURE_COLUMNS, features.tolist()))
            })
    # ------------------------------------------------------------------ detection thread
    def _detection_loop(self) -> None:
        last_flush = time.time()
        while True:
            items: list = []
            try:
                items.append(self.flow_q.get(timeout=0.2))
                while len(items) < config.ML_BATCH_SIZE:
                    items.append(self.flow_q.get_nowait())
            except queue.Empty:
                pass
            if items:
                try:
                    dets = self.detector.evaluate_flows(items)
                    for d in dets:
                        self._record_baseline_candidate(d)
                        cand = self.detector.flow_candidate(d)
                        self.state.record_detection(d, (time.time() - d.snap.emitted_at) * 1000, cand is not None)
                        if cand is not None:
                            cand["latency_ms"] = (time.time() - d.snap.emitted_at) * 1000
                            self._submit(cand)
                except Exception:  # noqa: BLE001
                    log.exception("detection error (batch of %d skipped)", len(items))
            if time.time() - last_flush >= 1.0:
                self.alerts.flush_dirty()
                last_flush = time.time()
            if self._proc_done.is_set() and self.flow_q.empty() and not items:
                break
        self.alerts.flush_dirty()

    def _submit(self, cand: dict) -> None:
        alert, status, escalated = self.alerts.submit(cand)
        if alert is None:
            return
        if status == "new":
            if alert.get("detection_latency_ms") is not None:
                with self.state.lock:
                    self.state.alert_latency_ms.append(alert["detection_latency_ms"])
        if status == "new" or escalated:
            text = format_banner(alert)
            log.warning("\n%s", text)


# =============================================================================
def _resolve_interface(value: str) -> str:
    if value.isdigit():
        ifaces, err = list_interfaces()
        if err:
            raise SystemExit(err)
        for i in ifaces:
            if i["index"] == int(value):
                return i["device"]
        raise SystemExit(f"No interface with index {value}. Run --list-interfaces.")
    return value


def main(argv=None) -> int:
    config.setup_logging()
    ap = argparse.ArgumentParser(description="FalconX headless monitor")
    ap.add_argument("--list-interfaces", action="store_true")
    ap.add_argument("--interface", help="interface index (from --list-interfaces) or device name")
    ap.add_argument("--pcap", help="replay a PCAP (debugging only)")
    ap.add_argument("--duration", type=int, default=0, help="stop after N seconds (0 = until Ctrl+C)")
    a = ap.parse_args(argv)
    if a.list_interfaces:
        ifaces, err = list_interfaces()
        print(err or "\n".join(f"{i['index']:>3}  {i['name']:<36} {i['device']}" for i in ifaces))
        return 1 if err else 0
    if not a.interface and not a.pcap:
        ap.error("give --interface or --pcap (or --list-interfaces)")

    eng = FalconXEngine()
    ok, msg = eng.start(interface=_resolve_interface(a.interface) if a.interface else None, pcap=a.pcap)
    print(msg)
    if not ok:
        return 1
    t0 = time.time()
    try:
        while eng.state.running and not (a.pcap and eng._proc_done.is_set()):
            time.sleep(5)
            s = eng.state.snapshot()
            print(f"[{s['uptime']:6.0f}s] packets={s['packets_total']:,} pps={s['avg_pps']:,.0f} flows={s['flows_total']:,} "
                  f"active={s['active_flows']:,} evals={s['flow_evals']:,} anomalous={s['flows_anomalous']:,} "
                  f"dropped={s['pkt_queue_dropped']:,} lag={s['lag_ms']:.0f}ms")
            if a.duration and time.time() - t0 >= a.duration:
                break
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if a.pcap:
            eng.wait_until_finished(120)
        eng.stop()
    s = eng.state.snapshot()
    sev = eng.alerts.count_by_severity()
    print("\n=== Session summary ===")
    print(f"packets {s['packets_total']:,} | bytes {s['bytes_total']:,} | avg {s['avg_pps']:,.0f} pkt/s | flows {s['flows_total']:,}")
    print(f"flow windows evaluated {s['flow_evals']:,} (flagged {s['flows_anomalous']:,}) | skipped {s['flows_skipped']:,}")
    print(f"queue drops: packets {s['pkt_queue_dropped']:,}, flows {s['flow_queue_dropped']:,} | parse {s['parse']}")
    print(f"flow-window->decision latency ms: {s['eval_latency']}")
    print(f"flow/rule->alert latency ms:      {s['alert_latency']}")
    print(f"alerts by severity: {sev}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
