"""Unit tests (stdlib unittest, no extra dependencies).

    python -m unittest discover -s tests -t . -v
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import config
from src.alert_engine import AlertEngine, METHOD_IF, METHOD_RF, METHOD_RULE
from src.detector import RuleEngine
from src.feature_engineering import (BASE_COLUMNS, DERIVED_COLUMNS, FEATURE_COLUMNS, build_pipeline,
                                     derive_rates, log_clip_transform)
from src.flow_builder import FlowBuilder
from src.packet_parser import Packet, PacketParser


def pkt(ts, src, dst, sp, dp, flags=0, payload=0, proto="TCP", length=None):
    return Packet(ts, length or payload + 54, src, dst, sp, dp, proto, flags, payload)


class TestFeatureSchema(unittest.TestCase):
    def test_schema_consistency(self):
        self.assertEqual(len(FEATURE_COLUMNS), len(set(FEATURE_COLUMNS)))
        self.assertEqual(len(FEATURE_COLUMNS), 40)
        self.assertTrue(set(DERIVED_COLUMNS) <= set(FEATURE_COLUMNS))
        self.assertEqual(len(BASE_COLUMNS) + len(DERIVED_COLUMNS), len(FEATURE_COLUMNS))

    def test_rates_zero_duration(self):
        r = derive_rates(0, 1, 0, 10, 0)
        self.assertEqual(float(r["flow_bytes_s"]), 0.0)
        self.assertEqual(float(r["down_up_ratio"]), 0.0)

    def test_transform_handles_bad_values(self):
        out = log_clip_transform(np.array([[np.nan, np.inf, -5.0, 3.0]]))
        self.assertTrue(np.isfinite(out).all())

    def test_pipeline_accepts_live_vectors(self):
        X = np.abs(np.random.default_rng(0).normal(size=(50, len(FEATURE_COLUMNS)))) * 100
        pipe = build_pipeline().fit(X)
        self.assertEqual(pipe.transform(X[:3]).shape, (3, len(FEATURE_COLUMNS)))


class TestFlowFeatures(unittest.TestCase):
    def test_hand_computed_flow(self):
        t = 100.0
        pk = [pkt(t, "A", "B", 1000, 80, 0x02), pkt(t + .001, "B", "A", 80, 1000, 0x12),
              pkt(t + .002, "A", "B", 1000, 80, 0x10), pkt(t + .004, "A", "B", 1000, 80, 0x18, 100),
              pkt(t + .006, "B", "A", 80, 1000, 0x18, 300)]
        fb = FlowBuilder()
        for p in pk:
            fb.add_packet(p)
        (flow,) = fb.flows.values()
        f = dict(zip(FEATURE_COLUMNS, flow.features()))
        self.assertAlmostEqual(f["flow_duration"], 6000, delta=1)
        self.assertEqual((f["total_fwd_packets"], f["total_backward_packets"]), (3, 2))
        self.assertEqual((f["total_length_of_fwd_packets"], f["total_length_of_bwd_packets"]), (100, 300))
        self.assertAlmostEqual(f["fwd_packet_length_mean"], 100 / 3, places=4)
        self.assertEqual((f["fwd_packet_length_max"], f["bwd_packet_length_max"], f["min_packet_length"]), (100, 300, 0))
        self.assertAlmostEqual(f["flow_iat_mean"], 1500, delta=1)
        self.assertAlmostEqual(f["flow_iat_std"], 577.35, delta=1)       # sample std of [1000,1000,2000,2000]
        self.assertAlmostEqual(f["fwd_iat_total"], 4000, delta=1)
        self.assertAlmostEqual(f["bwd_iat_total"], 5000, delta=1)
        self.assertEqual((f["syn_flag_count"], f["ack_flag_count"], f["psh_flag_count"], f["fin_flag_count"]), (2, 4, 2, 0))
        self.assertAlmostEqual(f["packet_length_mean"], 80, places=4)
        self.assertAlmostEqual(f["flow_packets_s"], 5 / 0.006, delta=2)
        self.assertEqual(f["down_up_ratio"], 0)

    def test_feature_vector_order_and_length(self):
        fb = FlowBuilder()
        fb.add_packet(pkt(1.0, "A", "B", 1, 2, proto="UDP", payload=10))
        vec = next(iter(fb.flows.values())).features()
        self.assertEqual(len(vec), len(FEATURE_COLUMNS))

    def test_direction_normalisation_and_syn_ack_swap(self):
        fb = FlowBuilder()
        fb.add_packet(pkt(1.0, "A", "B", 1000, 80, 0x02))
        fb.add_packet(pkt(1.1, "B", "A", 80, 1000, 0x12))
        self.assertEqual(fb.total_created, 1)
        fb2 = FlowBuilder()
        fb2.add_packet(pkt(1.0, "B", "A", 80, 1000, 0x12))      # capture started mid-handshake
        flow = next(iter(fb2.flows.values()))
        self.assertEqual((flow.src_ip, flow.dst_port), ("A", 80))


class TestFlowLifecycle(unittest.TestCase):
    def test_idle_expiry_and_final_snapshot(self):
        fb = FlowBuilder(idle=5, snapshot_interval=1000)
        fb.add_packet(pkt(10.0, "A", "B", 1, 2, proto="UDP", payload=5))
        fb.add_packet(pkt(10.5, "B", "A", 2, 1, proto="UDP", payload=5))
        self.assertEqual(fb.tick(12.0), [])
        snaps = fb.tick(16.0)
        self.assertEqual(len(snaps), 1)
        self.assertTrue(snaps[0].is_final)
        self.assertEqual(fb.active_count, 0)

    def test_fin_close_and_port_reuse(self):
        fb = FlowBuilder(close_grace=1, snapshot_interval=1000)
        for p in (pkt(1, "A", "B", 5, 80, 0x02), pkt(1.1, "A", "B", 5, 80, 0x11), pkt(1.2, "B", "A", 80, 5, 0x11)):
            fb.add_packet(p)
        self.assertEqual(len(fb.tick(3.0)), 1)                   # closed after grace
        fb.add_packet(pkt(4, "A", "B", 5, 80, 0x02))
        created, emitted = fb.add_packet(pkt(4.1, "A", "B", 5, 80, 0x04))
        self.assertFalse(created)

    def test_periodic_snapshot_only_when_new_packets(self):
        fb = FlowBuilder(snapshot_interval=2, idle=100)
        fb.add_packet(pkt(1.0, "A", "B", 1, 2, proto="UDP"))
        self.assertEqual(len(fb.tick(4.0)), 1)
        self.assertEqual(len(fb.tick(8.0)), 0)                   # unchanged -> no duplicate evaluation
        fb.add_packet(pkt(8.5, "A", "B", 1, 2, proto="UDP"))
        self.assertEqual(len(fb.tick(11.0)), 1)

    def test_memory_bound(self):
        fb = FlowBuilder(max_active=10)
        for i in range(50):
            fb.add_packet(pkt(1.0 + i * .01, "A", "B", 1000 + i, 80, 0x02))
        self.assertEqual(fb.active_count, 10)
        self.assertEqual(fb.forced_evictions, 40)


class TestParser(unittest.TestCase):
    def test_tcp_udp_icmp_and_skips(self):
        p = PacketParser()
        tcp = "\t".join(["1700000000.5", "74", "10.0.0.1", "10.0.0.2", "", "", "6", "", "5555", "443", "", "",
                         "0x00000018", "20", "", "60", "20", ""])
        r = p.parse(tcp + "\n")
        self.assertEqual((r.proto, r.src_port, r.dst_port, r.flags, r.payload), ("TCP", 5555, 443, 0x18, 20))
        udp = "\t".join(["1.0", "100", "10.0.0.1", "8.8.8.8", "", "", "17", "", "", "", "5000", "53", "", "", "58", "86", "20", ""])
        r = p.parse(udp)
        self.assertEqual((r.proto, r.payload), ("UDP", 50))
        icmp = "\t".join(["1.0", "98", "10.0.0.1", "10.0.0.2", "", "", "1", "", "", "", "", "", "", "", "", "84", "20", ""])
        r = p.parse(icmp)
        self.assertEqual((r.proto, r.src_port, r.payload), ("ICMP", 0, 56))
        v6 = "\t".join(["1.0", "90", "", "", "fe80::1", "fe80::2", "", "58", "", "", "", "", "", "", "", "", "", "40"])
        self.assertEqual(p.parse(v6).proto, "ICMP")
        self.assertIsNone(p.parse("\t".join(["1.0", "60"] + [""] * 16)))   # ARP etc.
        self.assertIsNone(p.parse("garbage"))
        gre = "\t".join(["1.0", "60", "1.1.1.1", "2.2.2.2", "", "", "47"] + [""] * 11)
        self.assertIsNone(p.parse(gre))
        self.assertEqual((p.non_ip, p.malformed, p.other_proto), (1, 1, 1))


class TestRules(unittest.TestCase):
    def _feed(self, rules, packets):
        for p in packets:
            rules.observe(p, True)

    def test_port_scan_detected(self):
        r = RuleEngine()
        self._feed(r, [pkt(100 + i * .05, "9.9.9.9", "10.0.0.1", 40000 + i, 1 + i, 0x02) for i in range(40)])
        hits = r.evaluate(103.0)
        self.assertEqual([h.category for h in hits], ["PortScan"])
        self.assertEqual(hits[0].details["unique_ports"], 40)

    def test_normal_browsing_not_flagged(self):
        r = RuleEngine()
        self._feed(r, [pkt(100 + i * .2, "10.0.0.5", "93.1.1.1", 50000 + i, 443, 0x02) for i in range(30)])
        self.assertEqual(r.evaluate(106.0), [])

    def test_syn_flood_and_single_alert_per_source(self):
        r = RuleEngine()
        self._feed(r, [pkt(100 + i * .002, "7.7.7.7", "10.0.0.1", 10000 + i, 80, 0x02) for i in range(400)])
        cats = [h.category for h in r.evaluate(101.0)]
        self.assertIn("SYNActivity", cats)
        self.assertNotIn("ExcessiveConnections", cats)

    def test_burst_detected_after_baseline(self):
        r = RuleEngine()
        for s in range(20):
            for i in range(10):
                r.observe(pkt(1000 + s + i / 10, "10.0.0.5", "1.1.1.1", 5000, 443, 0x10, 100), False)
        for i in range(3000):
            r.observe(pkt(1020 + i / 3000, "10.0.0.9", "1.1.1.1", 6000, 443, 0x10, 1000), False)
        hits = r.evaluate(1022.0)
        self.assertTrue(any(h.category == "TrafficBurst" and h.src_ip == "10.0.0.9" for h in hits))


class TestAlerts(unittest.TestCase):
    def test_dedup_merge_and_severity(self):
        with tempfile.TemporaryDirectory() as d:
            ae = AlertEngine(Path(d) / "a.db")
            base = {"ts": 0, "eligible_ts": None, "src_ip": "9.9.9.9", "dst_ip": "10.0.0.1", "src_port": None,
                    "dst_port": None, "protocol": "TCP", "anomaly_score": None, "confidence": None, "flow_id": None,
                    "details": {}}
            a, status, _ = ae.submit({**base, "methods": [METHOD_RULE], "category": "PortScan", "base_level": 1,
                                      "explanation": "scan"})
            self.assertEqual((status, a["severity_level"]), ("new", 1))
            a, status, esc = ae.submit({**base, "src_port": 4444, "dst_port": 22, "methods": [METHOD_RF, METHOD_IF],
                                        "category": "PortScan", "base_level": 2, "anomaly_score": 0.7,
                                        "confidence": 0.97, "explanation": "ml"})
            self.assertEqual(status, "updated")
            self.assertTrue(esc)
            self.assertEqual(a["severity_level"], 4 - 1)                 # 2 + 3 methods - 1 -> capped at CRITICAL
            rows = ae.fetch_alerts()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["severity"], "CRITICAL")
            self.assertEqual(rows[0]["event_count"], 2)
            ae.close()

    def test_alert_storm_cap(self):
        with tempfile.TemporaryDirectory() as d:
            ae = AlertEngine(Path(d) / "a.db")
            old = config.ALERT_MAX_NEW_PER_MINUTE
            config.ALERT_MAX_NEW_PER_MINUTE = 5
            try:
                for i in range(12):
                    ae.submit({"ts": 0, "eligible_ts": None, "src_ip": f"1.1.1.{i}", "dst_ip": "x", "src_port": 1,
                               "dst_port": 2, "protocol": "TCP", "methods": [METHOD_IF], "category": "Anomaly",
                               "base_level": 0, "anomaly_score": .5, "confidence": None, "explanation": "e"})
                self.assertEqual(len(ae.fetch_alerts()), 5)
                self.assertEqual(ae.suppressed, 7)
            finally:
                config.ALERT_MAX_NEW_PER_MINUTE = old
            ae.close()


if __name__ == "__main__":
    unittest.main()
