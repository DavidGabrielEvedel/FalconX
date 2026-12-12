# FalconX

A live network intrusion detection system for Windows, built with Python, TShark, Scikit-learn and Streamlit.

FalconX captures network traffic, groups packets into bidirectional flows, and analyses them using machine-learning models and behavioural rules. Alerts are stored in SQLite and displayed on a Streamlit dashboard.

**Live monitoring is the primary mode.** PCAP replay can be used for testing. By default, FalconX monitors traffic to and from the host running it, not every device on the network.

## How it works

```text
TShark → Packet Parser → Flow Builder
                            |
                    Rules + ML Detection
                     /             \
             Isolation Forest   Random Forest
                     \             /
                       Alert Engine
                            |
                       SQLite
                            |
                    Streamlit Dashboard
```

- **Isolation Forest:** identifies unusual flow behaviour.
- **Random Forest:** classifies traffic into known categories.
- **Rule engine:** looks for patterns such as port scans and abnormal SYN activity.
- **Alert engine:** combines related detections and manages alert severity.

Models analyse flow features, not individual packets.

## Requirements

- Windows
- Python 3.12 or later
- Wireshark with Npcap
- CIC-IDS2017 dataset for model training

## Setup

Run these commands from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check that TShark is installed:

```powershell
& "C:\Program Files\Wireshark\tshark.exe" -D
```

## Train the models

Download the CIC-IDS2017 MachineLearningCSV dataset and place its CSV files in `dataset/raw/`.

Then run:

```powershell
python -m src.preprocessing
python -m src.train_models
```

Trained models and evaluation results are saved in `models/`.

## Run FalconX

Start the dashboard:

```powershell
python -m streamlit run dashboard/app.py
```

Select a network interface and start monitoring.

For console-based monitoring:

```powershell
python -m src.engine --list-interfaces
python -m src.engine --interface 1 --duration 120
```

Live packet capture may require Administrator privileges, depending on the Npcap installation.

## Testing

Run the test suite:

```powershell
python -m unittest discover -s tests -t . -v
```

Run the smoke test:

```powershell
python tools/smoke_test.py
```

The smoke test uses synthetic traffic and temporary models. It checks the detection pipeline; its metrics do not represent real-world model performance.

## Limitations

- FalconX monitors the local Windows host by default, not an entire network.
- Detection depends on the traffic patterns represented in the training data.
- Unseen attacks may be missed or misclassified.
- Isolation Forest detects unusual behaviour; it does not identify attack types.
- Scores from incomplete flow windows are less reliable than scores from completed flows.
- Packet capture and processing performance depend on the system and network load.

Only monitor networks and devices you are authorised to inspect.