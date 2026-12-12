"""
End-to-end smoke test WITHOUT the real dataset or TShark.

    python tools/smoke_test.py                 # pipeline mechanics test
    python tools/smoke_test.py --benchmark 300000   # parser+flow+rules throughput

It fabricates a tiny CIC-IDS2017-shaped CSV set (RANDOM numbers, only for checking
that the code runs), runs preprocessing + training into a TEMP folder, then replays
synthetic TShark output (normal traffic, a port scan, a SYN flood) through the real
engine. Metrics produced here are meaningless; the point is that every stage works.
Your real models/ folder is never touched.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.feature_engineering import BASE_COLUMNS  # noqa: E402

FILES = {
    "Monday-WorkingHours.pcap_ISCX.csv": {"BENIGN": 6000},
    "Tuesday-WorkingHours.pcap_ISCX.csv": {"BENIGN": 1500, "FTP-Patator": 400, "SSH-Patator": 400},
    "Wednesday-workingHours.pcap_ISCX.csv": {"BENIGN": 1500, "DoS Hulk": 400, "DoS slowloris": 300},
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": {"BENIGN": 800, "Web Attack \x96 XSS": 200},
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": {"BENIGN": 800, "PortScan": 500},
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": {"BENIGN": 800, "DDoS": 500},
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": {"BENIGN": 800, "Bot": 300},
}


def write_synthetic_csvs(out: Path, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    centres: dict = {}
    for fname, spec in FILES.items():
        frames = []
        for label, n in spec.items():
            if label not in centres:
                centres[label] = rng.normal(3 if label == "BENIGN" else rng.uniform(1, 8), 1.2, len(BASE_COLUMNS))
            vals = np.exp(rng.normal(centres[label], 0.6, (n, len(BASE_COLUMNS))))
            df = pd.DataFrame(vals, columns=[" " + c.replace("_", " ").title() for c in BASE_COLUMNS])
            for c in df.columns:
                if "Count" in c or "Packets" in c:
                    df[c] = df[c].round()
            df[" Destination Port"] = rng.integers(1, 65535, n)
            df[" Label"] = label
            frames.append(df)
        pd.concat(frames).sample(frac=1, random_state=seed).to_csv(out / fname, index=False, encoding="latin1")


# ---------------------------------------------------------------- synthetic TShark lines
def tcp_line(ts, src, dst, sp, dp, flags, payload=0):
    return "\t".join([f"{ts:.6f}", str(54 + payload), src, dst, "", "", "6", "", str(sp), str(dp), "", "",
                      f"0x{flags:08x}", str(payload), "", str(40 + payload), "20", ""])


def udp_line(ts, src, dst, sp, dp, payload):
    return "\t".join([f"{ts:.6f}", str(42 + payload), src, dst, "", "", "17", "", "", "", str(sp), str(dp), "", "",
                      str(8 + payload), str(28 + payload), "20", ""])


def synthetic_lines(n_extra_benign: int = 0):
    t0 = 1_700_000_000.0
    rng = np.random.default_rng(3)
    lines = []
    for c in range(6):                                   # normal TCP conversations
        base, sp = t0 + c * 3.0, 50000 + c
        lines += [tcp_line(base, "192.168.1.10", "93.184.216.34", sp, 443, 0x02),
                  tcp_line(base + .02, "93.184.216.34", "192.168.1.10", 443, sp, 0x12),
                  tcp_line(base + .021, "192.168.1.10", "93.184.216.34", sp, 443, 0x10)]
        for k in range(20):
            lines.append(tcp_line(base + .1 + k * .3, "192.168.1.10", "93.184.216.34", sp, 443, 0x18, 300))
            lines.append(tcp_line(base + .15 + k * .3, "93.184.216.34", "192.168.1.10", 443, sp, 0x18, 1200))
        lines += [tcp_line(base + 8, "192.168.1.10", "93.184.216.34", sp, 443, 0x11),
                  tcp_line(base + 8.02, "93.184.216.34", "192.168.1.10", 443, sp, 0x11)]
    for k in range(10):
        lines.append(udp_line(t0 + k, "192.168.1.10", "8.8.8.8", 40000 + k, 53, 40))
        lines.append(udp_line(t0 + k + .02, "8.8.8.8", "192.168.1.10", 53, 40000 + k, 120))
    for i in range(60):                                  # port scan 192.168.1.66 -> 192.168.1.1
        lines.append(tcp_line(t0 + 40 + i * 0.05, "192.168.1.66", "192.168.1.1", 44000 + i, 1 + i, 0x02))
    for i in range(400):                                 # SYN flood 192.168.1.77 -> 192.168.1.1:80
        lines.append(tcp_line(t0 + 50 + i * 0.002, "192.168.1.77", "192.168.1.1", 10000 + i, 80, 0x02))
    t = t0 + 60
    for i in range(n_extra_benign):                      # benchmark filler
        c = int(rng.integers(0, 2000))
        lines.append(tcp_line(t + i * 0.0001, f"10.1.{c // 250}.{c % 250 + 1}", "10.9.9.9", 20000 + c, 443, 0x18, 500))
    lines.append(tcp_line(t0 + 300 + n_extra_benign * 0.0001, "192.168.1.10", "93.184.216.34", 61000, 443, 0x02))
    lines.sort(key=lambda s: float(s.split("\t", 1)[0]))
    return lines


def run_smoke() -> int:
    from src.engine import FalconXEngine
    from src.preprocessing import build_dataset
    from src.train_models import train_all

    tmp = Path(tempfile.mkdtemp(prefix="falconx_smoke_"))
    (tmp / "raw").mkdir()
    print(f"[1/4] writing synthetic CSVs in {tmp}")
    write_synthetic_csvs(tmp / "raw")
    print("[2/4] preprocessing")
    build_dataset(tmp / "raw", tmp / "clean.parquet", None, None, dist_path=tmp / "dist.csv")
    print("[3/4] training (tiny forests)")
    train_all(tmp / "clean.parquet", tmp / "models", {"trees": 20, "if_estimators": 50})
    print("[4/4] engine replay of synthetic TShark output")
    eng = FalconXEngine(models_dir=tmp / "models", db_path=tmp / "alerts.db")
    assert eng.detector.ml_available, eng.detector.ml.reason
    lines = synthetic_lines()
    ok, msg = eng.start(line_source=lambda: iter(lines), offline=True)
    assert ok, msg
    eng.wait_until_finished(60)
    s = eng.state.snapshot()
    alerts = eng.alerts.fetch_alerts()
    print(f"packets={s['packets_total']} flows={s['flows_total']} evaluated={s['flow_evals']} skipped={s['flows_skipped']} "
          f"parse={s['parse']}")
    for a in alerts:
        print(f"  {a['alert_id']} {a['severity']:<8} {a['category']:<12} {a['src_ip']:<14} -> {a['dst_ip']} "
              f"methods={a['methods']} events={a['event_count']}")
    assert s["packets_total"] == len(lines)
    assert s["flow_evals"] > 0, "ML layer produced no evaluations"
    assert any(a["src_ip"] == "192.168.1.66" and "PortScan" in a["category"] for a in alerts), "port scan not alerted"
    assert any(a["src_ip"] == "192.168.1.77" for a in alerts), "SYN flood not alerted"
    print("SMOKE TEST PASSED")
    return 0


def run_benchmark(n: int) -> int:
    from src.detector import RuleEngine
    from src.flow_builder import FlowBuilder
    from src.packet_parser import PacketParser

    lines = synthetic_lines(n)
    parser, fb, rules = PacketParser(), FlowBuilder(), RuleEngine()
    t0 = time.perf_counter()
    pkts = [p for p in (parser.parse(l) for l in lines) if p]
    t1 = time.perf_counter()
    last = 0.0
    for p in pkts:
        created, _ = fb.add_packet(p)
        rules.observe(p, created)
        if p.ts - last >= 1:
            fb.tick(p.ts)
            rules.evaluate(p.ts)
            last = p.ts
    t2 = time.perf_counter()
    print(f"packets: {len(pkts):,}\nparse:        {len(pkts) / (t1 - t0):>10,.0f} packets/s\n"
          f"flow+rules:   {len(pkts) / (t2 - t1):>10,.0f} packets/s (single thread)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", type=int, default=0)
    a = ap.parse_args()
    config.setup_logging()
    sys.exit(run_benchmark(a.benchmark) if a.benchmark else run_smoke())
