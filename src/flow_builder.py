"""
Bidirectional flow construction and flow-level feature extraction.

Packet level  -> packet_parser.Packet
Flow level    -> Flow (running statistics, no per-packet storage) -> FlowSnapshot

A flow is identified by the bidirectional 5-tuple. The "forward" direction is the
direction of the first packet (the initiator); if the first packet seen is a TCP
SYN-ACK the capture started mid-handshake, so the sender is treated as responder.

A FlowSnapshot is emitted ("eligible for detection") when
  * the flow is completed: idle timeout, active timeout, FIN from both sides or RST
    (after a short grace period), TCP port reuse, or forced out by the memory bound; or
  * periodically while a long flow is still active and has new packets.
Snapshots of ongoing flows are PARTIAL windows: the models were trained on completed
flows, so partial-window scores are less reliable (see README, limitations).
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

import config
from src.feature_engineering import FEATURE_COLUMNS, derive_rates
from src.packet_parser import Packet


class _Stat:
    """Welford running statistics (sample std, like CICFlowMeter's commons-math)."""
    __slots__ = ("n", "sum", "mean", "m2", "mn", "mx")

    def __init__(self) -> None:
        self.n = 0
        self.sum = 0.0
        self.mean = 0.0
        self.m2 = 0.0
        self.mn = 0.0
        self.mx = 0.0

    def add(self, x: float) -> None:
        if self.n == 0:
            self.mn = self.mx = x
        else:
            if x < self.mn:
                self.mn = x
            if x > self.mx:
                self.mx = x
        self.n += 1
        self.sum += x
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 and self.m2 > 0 else 0.0


@dataclass(slots=True)
class FlowSnapshot:
    flow_id: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    start_ts: float
    last_ts: float
    is_final: bool
    pkt_count: int
    features: np.ndarray      # FEATURE_COLUMNS order
    emitted_at: float         # wall clock when the window became eligible for detection


class Flow:
    __slots__ = ("fid", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "start_ts", "last_ts",
                 "fwd_n", "bwd_n", "fwd_bytes", "bwd_bytes", "fwd_min", "fwd_max", "bwd_min", "bwd_max",
                 "len_all", "len_min", "len_max", "iat", "fwd_iat", "bwd_iat", "fwd_last", "bwd_last",
                 "fin", "syn", "rst", "psh", "ack", "urg", "fin_f", "fin_b", "closing",
                 "last_emit_time", "last_emit_pkts")

    def __init__(self, fid: int, pkt: Packet) -> None:
        self.fid = fid
        syn_ack = pkt.proto == "TCP" and (pkt.flags & 0x12) == 0x12
        if syn_ack:      # capture began mid-handshake: the sender is the responder
            self.src_ip, self.src_port, self.dst_ip, self.dst_port = pkt.dst_ip, pkt.dst_port, pkt.src_ip, pkt.src_port
        else:
            self.src_ip, self.src_port, self.dst_ip, self.dst_port = pkt.src_ip, pkt.src_port, pkt.dst_ip, pkt.dst_port
        self.proto = pkt.proto
        self.start_ts = self.last_ts = pkt.ts
        self.fwd_n = self.bwd_n = 0
        self.fwd_bytes = self.bwd_bytes = 0
        self.fwd_min = self.fwd_max = self.bwd_min = self.bwd_max = 0
        self.len_all = _Stat()
        self.len_min = self.len_max = 0
        self.iat, self.fwd_iat, self.bwd_iat = _Stat(), _Stat(), _Stat()
        self.fwd_last = self.bwd_last = 0.0
        self.fin = self.syn = self.rst = self.psh = self.ack = self.urg = 0
        self.fin_f = self.fin_b = self.closing = False
        self.last_emit_time = pkt.ts
        self.last_emit_pkts = 0

    @property
    def pkt_count(self) -> int:
        return self.fwd_n + self.bwd_n

    def add(self, pkt: Packet) -> None:
        ts, plen = pkt.ts, pkt.payload
        fwd = pkt.src_port == self.src_port and pkt.src_ip == self.src_ip
        if self.pkt_count > 0:
            self.iat.add(max(0.0, (ts - self.last_ts) * 1e6))
        if ts > self.last_ts:
            self.last_ts = ts
        if self.pkt_count == 0:
            self.len_min = self.len_max = plen
        else:
            if plen < self.len_min:
                self.len_min = plen
            if plen > self.len_max:
                self.len_max = plen
        self.len_all.add(plen)

        if fwd:
            if self.fwd_n > 0:
                self.fwd_iat.add(max(0.0, (ts - self.fwd_last) * 1e6))
                self.fwd_min, self.fwd_max = min(self.fwd_min, plen), max(self.fwd_max, plen)
            else:
                self.fwd_min = self.fwd_max = plen
            self.fwd_last = ts
            self.fwd_n += 1
            self.fwd_bytes += plen
        else:
            if self.bwd_n > 0:
                self.bwd_iat.add(max(0.0, (ts - self.bwd_last) * 1e6))
                self.bwd_min, self.bwd_max = min(self.bwd_min, plen), max(self.bwd_max, plen)
            else:
                self.bwd_min = self.bwd_max = plen
            self.bwd_last = ts
            self.bwd_n += 1
            self.bwd_bytes += plen

        if pkt.proto == "TCP":
            f = pkt.flags
            if f & 0x01:
                self.fin += 1
                if fwd:
                    self.fin_f = True
                else:
                    self.fin_b = True
            if f & 0x02:
                self.syn += 1
            if f & 0x04:
                self.rst += 1
            if f & 0x08:
                self.psh += 1
            if f & 0x10:
                self.ack += 1
            if f & 0x20:
                self.urg += 1
            if self.rst or (self.fin_f and self.fin_b):
                self.closing = True

    def features(self) -> list[float]:
        fn, bn = self.fwd_n, self.bwd_n
        tn = fn + bn
        fb, bb = self.fwd_bytes, self.bwd_bytes
        dur = max(0.0, (self.last_ts - self.start_ts) * 1e6)
        d = {
            "flow_duration": dur,
            "total_fwd_packets": fn, "total_backward_packets": bn,
            "total_length_of_fwd_packets": fb, "total_length_of_bwd_packets": bb,
            "fwd_packet_length_max": self.fwd_max if fn else 0.0,
            "fwd_packet_length_min": self.fwd_min if fn else 0.0,
            "fwd_packet_length_mean": fb / fn if fn else 0.0,
            "bwd_packet_length_max": self.bwd_max if bn else 0.0,
            "bwd_packet_length_min": self.bwd_min if bn else 0.0,
            "bwd_packet_length_mean": bb / bn if bn else 0.0,
            "flow_iat_mean": self.iat.mean, "flow_iat_std": self.iat.std(),
            "flow_iat_max": self.iat.mx, "flow_iat_min": self.iat.mn,
            "fwd_iat_total": self.fwd_iat.sum, "fwd_iat_mean": self.fwd_iat.mean, "fwd_iat_std": self.fwd_iat.std(),
            "fwd_iat_max": self.fwd_iat.mx, "fwd_iat_min": self.fwd_iat.mn,
            "bwd_iat_total": self.bwd_iat.sum, "bwd_iat_mean": self.bwd_iat.mean, "bwd_iat_std": self.bwd_iat.std(),
            "bwd_iat_max": self.bwd_iat.mx, "bwd_iat_min": self.bwd_iat.mn,
            "fin_flag_count": self.fin, "syn_flag_count": self.syn, "rst_flag_count": self.rst,
            "psh_flag_count": self.psh, "ack_flag_count": self.ack, "urg_flag_count": self.urg,
            "min_packet_length": self.len_min if tn else 0.0, "max_packet_length": self.len_max,
            "packet_length_mean": (fb + bb) / tn if tn else 0.0, "packet_length_std": self.len_all.std(),
        }
        for k, v in derive_rates(dur, fn, bn, fb, bb).items():
            d[k] = float(v)
        return [float(d[c]) for c in FEATURE_COLUMNS]      # KeyError if the schema ever diverges


class FlowBuilder:
    def __init__(self, idle=config.FLOW_IDLE_TIMEOUT, active=config.FLOW_ACTIVE_TIMEOUT,
                 close_grace=config.FLOW_CLOSE_GRACE, snapshot_interval=config.FLOW_SNAPSHOT_INTERVAL,
                 max_active=config.FLOW_MAX_ACTIVE) -> None:
        self.idle, self.active, self.close_grace = idle, active, close_grace
        self.snapshot_interval, self.max_active = snapshot_interval, max_active
        self.flows: OrderedDict = OrderedDict()
        self.total_created = 0
        self.total_snapshots = 0
        self.forced_evictions = 0
        self._next_id = 1

    @staticmethod
    def _key(pkt: Packet):
        a, b = (pkt.src_ip, pkt.src_port), (pkt.dst_ip, pkt.dst_port)
        return (a, b, pkt.proto) if a <= b else (b, a, pkt.proto)

    def _snapshot(self, flow: Flow, final: bool, now: float) -> FlowSnapshot | None:
        if flow.pkt_count == flow.last_emit_pkts:
            return None                              # nothing new since the last evaluation
        flow.last_emit_pkts = flow.pkt_count
        flow.last_emit_time = now
        self.total_snapshots += 1
        return FlowSnapshot(flow.fid, flow.src_ip, flow.dst_ip, flow.src_port, flow.dst_port, flow.proto,
                            flow.start_ts, flow.last_ts, final, flow.pkt_count,
                            np.asarray(flow.features(), dtype=np.float64), time.time())

    def add_packet(self, pkt: Packet):
        """Returns (created_new_flow, [snapshots emitted immediately])."""
        key = self._key(pkt)
        flow = self.flows.get(key)
        emitted: list[FlowSnapshot] = []
        created = False
        if flow is not None:
            reuse = flow.closing and pkt.proto == "TCP" and (pkt.flags & 0x12) == 0x02
            if reuse or pkt.ts - flow.last_ts > self.idle or pkt.ts - flow.start_ts > self.active:
                snap = self._snapshot(flow, True, pkt.ts)
                if snap:
                    emitted.append(snap)
                del self.flows[key]
                flow = None
        if flow is None:
            flow = Flow(self._next_id, pkt)
            self._next_id += 1
            self.total_created += 1
            self.flows[key] = flow
            created = True
        flow.add(pkt)
        self.flows.move_to_end(key)
        while len(self.flows) > self.max_active:
            _, old = self.flows.popitem(last=False)
            self.forced_evictions += 1
            snap = self._snapshot(old, True, pkt.ts)
            if snap:
                emitted.append(snap)
        return created, emitted

    def tick(self, now: float) -> list[FlowSnapshot]:
        """Complete expired flows and emit periodic snapshots. `now` is wall clock in
        live mode and stream time (latest packet timestamp) in offline replay."""
        out: list[FlowSnapshot] = []
        for key, flow in list(self.flows.items()):
            idle = now - flow.last_ts
            if (idle >= self.idle or (flow.closing and idle >= self.close_grace)
                    or flow.last_ts - flow.start_ts >= self.active):
                snap = self._snapshot(flow, True, now)
                del self.flows[key]
                if snap:
                    out.append(snap)
            elif now - flow.last_emit_time >= self.snapshot_interval and flow.pkt_count != flow.last_emit_pkts:
                snap = self._snapshot(flow, False, now)
                if snap:
                    out.append(snap)
        return out

    def flush_all(self, now: float | None = None) -> list[FlowSnapshot]:
        if now is None:
            now = time.time()

        out = [
            snapshot
            for snapshot in (
                self._snapshot(flow, True, now)
                for flow in self.flows.values()
        )
        if snapshot is not None
    ]

        self.flows.clear()
        return out

    @property
    def active_count(self) -> int:
        return len(self.flows)
