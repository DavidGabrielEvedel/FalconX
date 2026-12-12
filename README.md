# FalconX

A machine-learning network traffic monitor for Windows: it captures packets **live** with TShark, builds bidirectional
flows, scores them with an Isolation Forest (anomaly) and a Random Forest (known categories), runs behavioural rules,
raises correlated alerts into SQLite and shows everything in a Streamlit SOC dashboard.

Live monitoring is the primary mode. No PCAP upload is needed (a PCAP can be replayed for debugging).
Monitor only networks and devices you are authorised to monitor. With the default non-promiscuous capture FalconX sees
**only the traffic to and from the machine it runs on**, not the whole network.

## Architecture

```
TShark (child process, -T fields -l)
   |  one text line per packet
   v
CaptureThread --> PacketParser --> bounded queue (50k)  -- overflow => dropped & counted
                                      |
                                      v
ProcessingThread:  SharedState stats | FlowBuilder (bidirectional flows) | RuleEngine (sliding windows)
                                      |  FlowSnapshot = "window eligible for detection"
                                      v   bounded queue (20k)
DetectionThread:   preprocessing pipeline -> Isolation Forest + Random Forest -> alert candidates
                                      |
                                      v
AlertEngine (dedupe + correlate + severity) --> SQLite logs/falconx.db
                                      ^
Streamlit dashboard reads SharedState and the alert DB (thread-safe, no fake data)
```

Packet level = `packet_parser.py`. Flow level = `flow_builder.py`. The models never classify raw packets.

## Setup (PowerShell, from the project root)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install Wireshark with the **Npcap** option ticked, then check:

```powershell
& "C:\Program Files\Wireshark\tshark.exe" -D
python -m src.packet_capture          # FalconX's own interface listing
```

Live capture may need an Administrator PowerShell depending on your Npcap install options.

## Step 0: verify the install without the dataset (about 30 s)

```powershell
python -m unittest discover -s tests -t . -v
python tools\smoke_test.py
```

The smoke test fabricates random CIC-shaped data in a temp folder, trains tiny models there, replays synthetic TShark
output (normal traffic, a port scan, a SYN flood) and checks that alerts appear. Its metrics are meaningless; it only
proves the code path works. It never touches your `models\` folder.

## Milestone 1: data

1. Download CIC-IDS2017 from https://www.unb.ca/cic/datasets/ids-2017.html (the `MachineLearningCVE` CSV package, 8 files,
   about 2.8 M flows) and copy the CSVs into `dataset\raw\`.
2. Preprocess:

```powershell
python -m src.preprocessing                      # add --max-rows 50000 for a quick trial
```

Output: `dataset\processed\cicids2017_clean.parquet`, `class_distribution.csv` and printed per-file, per-class and
class-by-day tables. Cleaning: column-name normalisation, inf/NaN/negative removal, duplicate removal (per file and
across files, so identical rows cannot sit in both train and test), label mapping, BENIGN capped to 250k per file.

Label mapping: DoS Hulk/GoldenEye/slowloris/Slowhttptest -> DoS; DDoS; PortScan; FTP-/SSH-Patator -> BruteForce; Bot;
web attacks, Infiltration, Heartbleed -> Other.

### Feature set (40 features, `src/feature_engineering.py`)

Only features the live flow builder can compute the same way are used, because training and live inference must see
identical inputs: duration, forward/backward packet and byte counts, packet-length min/max/mean/std per direction and
overall, flow/forward/backward inter-arrival statistics, TCP flag counts, rates and down/up ratio. Rates and the ratio
are recomputed from base counts by the same function in both pipelines. Excluded on purpose: Destination Port (dataset
artefact the model would memorise), and CICFlowMeter internals (bulk, active/idle, init-window, header-length fields).
`models/metrics.json` stores the feature list and the live detector refuses to load models trained on a different one.

## Milestone 2: training

```powershell
python -m src.train_models                       # --trees 60 for a faster run
```

* **Isolation Forest**: trained on 70 % of Monday BENIGN only. `contamination="auto"`; the alert threshold is the
  99th percentile (target FPR 1 %, `IF_TARGET_FPR`) of anomaly scores on the held-out 30 % of Monday benign. Evaluated on
  everything it never saw: ROC-AUC, FPR on benign from other days, detection rate per attack class and variant.
* **Random Forest**: stratified 70/30 split after global de-duplication, `class_weight="balanced_subsample"`, per-class
  training cap 100k (test set never capped). Reports precision/recall/F1 per class, macro-F1, confusion matrix and
  feature importances. A second, smaller forest trained without SSH-Patator and DoS slowloris measures generalisation to
  unseen variants.
* Saved with Joblib to `models\`: `isolation_forest.pkl`, `random_forest.pkl`, `preprocessing_pipeline.pkl`
  (log1p + scaler fitted on Isolation-Forest training rows only) and `metrics.json`.

Expect a few minutes to tens of minutes depending on CPU. The random 70/30 split is optimistic (CIC-IDS2017 flows from one
attack run are near-identical); the unseen-variant table and the IF numbers on other days are the more honest signals.

## Milestone 3 and 4: live monitoring

Headless (console alerts, good for testing and benchmarking):

```powershell
python -m src.engine --list-interfaces
python -m src.engine --interface 1 --duration 120
```

Dashboard:

```powershell
streamlit run dashboard\app.py
```

Pick the interface, press Start. Tabs: overview, live packets, traffic analytics, threat detection, ML analysis
(scores, classifications, confidence, feature importance, confusion matrix, metrics), performance. Without trained models
the system runs in rules-only mode and says so.

### Detection layers

| Layer | What it does |
|---|---|
| Rules | per-source sliding window (10 s): port scan (>= 20 unique ports on a host), abnormal SYN (>= 100 SYN-only and >= 50 % of TCP packets), excessive new flows (>= 150), high connection frequency to one ip:port (>= 300), traffic burst (>= 5x 30 s baseline and >= 1000 pkt/s or 5 MB/s). One alert per source per sweep, priority scan > SYN > excessive. All thresholds in `config.py`. |
| Isolation Forest | per flow window, anomaly score vs the saved threshold. |
| Random Forest | per flow window, class + confidence; alerts only for non-BENIGN at >= 80 % confidence. |

Correlation: alerts with the same source and category group within 60 s merge (SYN/DoS/DDoS/high-frequency share the
"Flood" group). Severity = strongest single layer (IF LOW, RF MEDIUM or HIGH at >= 95 %, rule's own level) plus one level
per additional agreeing layer, capped at CRITICAL. An Isolation Forest hit alone is only LOW. Storm cap: 200 new alerts/min.

### Flow windows

A window becomes eligible when a flow ends (15 s idle, 120 s active timeout, FIN from both sides or RST plus 2 s grace,
TCP port reuse, memory bound of 50k flows) and every 5 s for long flows that have new packets. Flows with fewer than 2
packets are not ML-scored (rules only).

## Milestone 5: measuring performance

* `python tools\smoke_test.py --benchmark 300000` replays synthetic packets through parser, flow builder and rules.
* The dashboard Performance tab and the end-of-run summary of `python -m src.engine` report throughput, capture lag,
  queue drops, **window-to-verdict** latency and **window-to-alert** latency (time from a flow window becoming eligible to
  the verdict / alert creation).
* To generate test traffic on a machine and network you own: `ping -n 200 <your-router>`, browsing, downloads, and
  `nmap -sS -p 1-1000 <your-own-lab-VM>` for a port scan (only against hosts you are authorised to scan).

## Honest limitations

* **Train/live domain shift.** CIC-IDS2017 is a 2017 lab testbed. Modern traffic (QUIC, TLS 1.3, CDNs, Windows
  telemetry) differs, so expect false positives from both models on a real host. Watch the "flagged" counters on your own
  clean traffic, then adjust `IF_TARGET_FPR`, `IF_THRESHOLD_OVERRIDE`, `RF_ALERT_CONFIDENCE`, or retrain on your own baseline.
* **Features are approximations of CICFlowMeter.** Payload lengths come from TShark fields; checksum/segmentation offload
  on Windows can distort lengths. Direction is "first packet seen", so flows already in progress at start can be flipped.
* **Partial windows.** Models were trained on completed flows; scores for ongoing windows are less reliable.
* **Rules are the fast path.** Single-packet flows (SYN floods, scans) are caught by rules, not by the ML layers.
* **Only trained categories.** Random Forest knows DoS, DDoS, PortScan, BruteForce, Bot and a mixed "Other"
  (web attacks, infiltration, heartbleed). It cannot recognise anything else, and the Isolation Forest only says "unusual".
  Web-attack variants are hard to separate at flow level.
* **Visibility.** One Windows host, not the whole network. Kernel-level (Npcap) drops are not observable while running;
  FalconX reports queue drops, capture lag and parse skips instead.
* Throughput is bounded by TShark and by one Python process; the dashboard shows when it falls behind.

## Project layout

```
FalconX/
  config.py  requirements.txt  README.md
  src/ preprocessing.py feature_engineering.py train_models.py packet_capture.py packet_parser.py
       flow_builder.py detector.py alert_engine.py engine.py
  dashboard/app.py        .streamlit/config.toml
  tests/test_core.py      tools/smoke_test.py
  dataset/raw  dataset/processed  models  logs
```
