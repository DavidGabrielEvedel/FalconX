"""
FalconX SOC dashboard.   Run from the project root:   streamlit run dashboard/app.py

The engine (capture / processing / detection threads) lives in a cached resource, so it
keeps running across Streamlit reruns. Every number shown is read from the engine's
thread-safe SharedState or the SQLite alert store; nothing is simulated.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src.alert_engine import format_banner
from src.engine import FalconXEngine
from src.packet_capture import find_tshark, list_interfaces

st.set_page_config(page_title="FalconX", page_icon="🦅", layout="wide", initial_sidebar_state="expanded")

# FalconX — Degraded Instrumentation palette
BG = "#191B18"
PANEL = "#292C25"
CARD = "#303229"
BORDER = "#48483B"

IVORY = "#D5D0B9"
MUTED = "#A49F89"

GREEN = "#A0AD83"       # Faded phosphor
YELLOW = "#C19B58"      # Warning ochre
ORANGE = "#A47759"      # Oxidised copper
RED = "#A65348"         # Dried vermilion
CRIT = "#873D36"

SEV_COLOR = {
    "LOW": YELLOW,
    "MEDIUM": ORANGE,
    "HIGH": RED,
    "CRITICAL": CRIT,
}

PROTO_COLOR = {
    "TCP": GREEN,
    "UDP": "#A99A78",
    "ICMP": "#9B7765",
}

st.markdown("""
<style>

/*
   FALCONX — DEGRADED INSTRUMENTATION
   === */

:root {
    --fx-bg: #191B18;
    --fx-panel: #292C25;
    --fx-card: #303229;
    --fx-border: #48483B;
    --fx-ivory: #D5D0B9;
    --fx-muted: #A49F89;
    --fx-phosphor: #A0AD83;
    --fx-amber: #C19B58;
    --fx-copper: #A47759;
    --fx-red: #A65348;
}

/* Main application */

.stApp {
    background: var(--fx-bg);
    color: var(--fx-ivory);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1550px;
}

/* Typography */

html, body, [class*="css"] {
    font-family: "Segoe UI", sans-serif;
}

code, pre, .fx-value, .fx-label, .fx-sub {
    font-family: "Cascadia Code", "Consolas", monospace;
}

h1, h2, h3, h4 {
    color: var(--fx-ivory) !important;
    font-weight: 600;
}

/* Header */

.fx-title {
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 2rem;
    font-weight: 700;
    color: var(--fx-phosphor);
    letter-spacing: 0.07em;
    margin: 0;
}

.fx-tag {
    color: var(--fx-muted);
    font-size: 0.82rem;
    letter-spacing: 0.045em;
    margin-bottom: 1rem;
}

/* Metric cards */

.fx-card {
    background: var(--fx-card);
    border: 1px solid var(--fx-border);
    border-radius: 1px;
    padding: 13px 15px;
    margin-bottom: 10px;
    box-shadow: none;
}

.fx-label {
    color: var(--fx-muted);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    margin-bottom: 5px;
}

.fx-value {
    color: var(--fx-ivory);
    font-size: 1.65rem;
    font-weight: 600;
    line-height: 1.2;
}

.fx-sub {
    color: var(--fx-muted);
    font-size: 0.72rem;
    margin-top: 5px;
}

.fx-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 1px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--fx-bg);
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #22241F;
    border-right: 1px solid var(--fx-border);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--fx-ivory) !important;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
    color: var(--fx-muted);
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid var(--fx-border);
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: var(--fx-muted);
    border-radius: 0;
    padding: 11px 15px;
    font-size: 0.88rem;
}

.stTabs [aria-selected="true"] {
    color: var(--fx-phosphor) !important;
    border-bottom: 2px solid var(--fx-phosphor);
}

/* Buttons */

.stButton > button {
    background: #34362E;
    color: var(--fx-ivory);
    border: 1px solid #65614D;
    border-radius: 1px;
    font-weight: 600;
    transition: background 0.15s ease, border-color 0.15s ease;
}

.stButton > button:hover {
    background: #414337;
    color: #E5DFC8;
    border-color: var(--fx-phosphor);
}

.stButton > button:focus {
    box-shadow: 0 0 0 1px var(--fx-phosphor);
}

/* Inputs and selectors */

[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] {
    background: var(--fx-panel);
    border-color: var(--fx-border);
    border-radius: 1px;
    color: var(--fx-ivory);
}

[data-testid="stSlider"] [role="slider"] {
    background: var(--fx-phosphor);
}

/* Data tables */

[data-testid="stDataFrame"] {
    border: 1px solid var(--fx-border);
    border-radius: 1px;
}

/* Expanders */

[data-testid="stExpander"] {
    background: var(--fx-panel);
    border: 1px solid var(--fx-border);
    border-radius: 1px;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 1px;
    background: var(--fx-panel);
}

/* Dividers */

hr {
    border-color: var(--fx-border);
}

/* Captions */

.stCaption,
[data-testid="stCaptionContainer"] {
    color: var(--fx-muted);
}

/* Scrollbars */

::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: var(--fx-bg);
}

::-webkit-scrollbar-thumb {
    background: #555345;
    border-radius: 0;
}

</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading FalconX engine and models...")
def get_engine() -> FalconXEngine:
    config.setup_logging()
    return FalconXEngine()


@st.cache_data(ttl=20, show_spinner=False)
def cached_interfaces():
    return list_interfaces()


@st.cache_data(show_spinner=False)
def load_metrics(mtime: float):
    path = config.MODELS_DIR / config.METRICS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


engine = get_engine()


def card(label: str, value, sub: str = "", color: str = GREEN) -> str:
    return (
        f'<div class="fx-card" style="border-left:2px solid {color}">'
        f'<div class="fx-label">{label}</div>'
        f'<div class="fx-value">{value}</div>'
        f'<div class="fx-sub">{sub}</div>'
        f'</div>'
    )

def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024
    return str(n)

def style(fig, height=300):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(
            family="Cascadia Code, Consolas, monospace",
            color=IVORY,
            size=11,
        ),
        title=dict(
            font=dict(
                family="Segoe UI, sans-serif",
                size=15,
                color=IVORY,
            ),
            x=0.02,
        ),
        margin=dict(l=10, r=10, t=42, b=10),
        height=height,
        legend_title_text="",
        hoverlabel=dict(
            bgcolor=CARD,
            bordercolor=BORDER,
            font=dict(color=IVORY),
        ),
        xaxis=dict(
            gridcolor=BORDER,
            zerolinecolor=BORDER,
            linecolor=BORDER,
        ),
        yaxis=dict(
            gridcolor=BORDER,
            zerolinecolor=BORDER,
            linecolor=BORDER,
        ),
    )
    return fig



def fmt_ts(ts: float, ms: bool = True) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S.%f")[:-3 if ms else None]


# ----------------------------------------------------------------------------- sidebar
st.sidebar.markdown("### Capture controls")
ifaces, iface_err = cached_interfaces()
chosen_device = None
if iface_err:
    st.sidebar.error(iface_err)
    chosen_device = st.sidebar.text_input("Interface name (manual)", help="Device string or index from `tshark -D`") or None
else:
    labels = [f"{i['index']}. {i['name']}" for i in ifaces]
    pick = st.sidebar.selectbox("Network interface", labels, disabled=engine.running)
    chosen_device = ifaces[labels.index(pick)]["device"]
if st.sidebar.button("Rescan interfaces", disabled=engine.running):
    cached_interfaces.clear()
    st.rerun()

c1, c2 = st.sidebar.columns(2)
if c1.button("Start", type="primary", width="stretch", disabled=engine.running):
    ok, msg = engine.start(interface=chosen_device)
    (st.sidebar.success if ok else st.sidebar.error)(msg)
if c2.button("Stop", width="stretch", disabled=not engine.running):
    engine.stop()
    st.sidebar.info("Monitoring stopped.")

refresh = st.sidebar.slider("Refresh every (seconds)", 1, 10, 2)
if st.sidebar.button("Clear alert history"):
    engine.alerts.clear()
st.sidebar.markdown("---")
st.sidebar.caption("Monitors only this host's traffic on the selected interface (non-promiscuous). "
                   "Use it only on networks you are authorised to monitor.")
if not find_tshark():
    st.sidebar.warning("TShark was not found. Install Wireshark with Npcap.")

metrics = load_metrics((config.MODELS_DIR / config.METRICS_FILE).stat().st_mtime
                       if (config.MODELS_DIR / config.METRICS_FILE).exists() else 0.0)

st.markdown('<p class="fx-title">FalconX</p><p class="fx-tag">Machine-learning network traffic monitoring and anomaly detection</p>',
            unsafe_allow_html=True)
if not engine.detector.ml_available:
    st.warning(f"Rules-only mode: {engine.detector.ml.reason}")


# ----------------------------------------------------------------------------- tabs
def tab_overview(s):
    status_color = {"Running": GREEN, "Starting": YELLOW, "Stopping": ORANGE, "Error": RED}.get(s["status"], "#7f93a8")
    st.markdown(f'<span class="fx-pill" style="background:{status_color}">{s["status"]}</span> '
                f'&nbsp; <span class="fx-sub">{s["mode"]} &middot; {s["interface"] or "no interface"} &middot; '
                f'up {int(s["uptime"] // 60)}m {int(s["uptime"] % 60)}s</span>', unsafe_allow_html=True)
    if s["error"]:
        st.error(s["error"])
    cols = st.columns(4)
    cols[0].markdown(card("Packets processed", f'{s["packets_total"]:,}'), unsafe_allow_html=True)
    cols[1].markdown(card("Flows created", f'{s["flows_total"]:,}', f'{s["active_flows"]:,} active now'), unsafe_allow_html=True)
    cols[2].markdown(card("Traffic volume", human_bytes(s["bytes_total"])), unsafe_allow_html=True)
    cols[3].markdown(card("Packets / s", f'{s["pps_current"]:,}', f'{human_bytes(s["bps_current"])}/s last second'), unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].markdown(card("Normal flow windows", f'{s["flows_normal"]:,}', "evaluated, nothing flagged", GREEN), unsafe_allow_html=True)
    anom_color = ORANGE if s["flows_anomalous"] else GREEN
    cols[1].markdown(card("Flagged flow windows", f'{s["flows_anomalous"]:,}', "anomaly or known attack class", anom_color), unsafe_allow_html=True)
    cols[2].markdown(card("Skipped flows", f'{s["flows_skipped"]:,}', f'fewer than {config.ML_MIN_PACKETS} packets (rules only)', YELLOW), unsafe_allow_html=True)
    drops = s["pkt_queue_dropped"] + s["flow_queue_dropped"]
    cols[3].markdown(card("Dropped by FalconX", f'{drops:,}', "queue overflow, packets + flows", RED if drops else GREEN), unsafe_allow_html=True)
    if s["series"]:
        df = pd.DataFrame(s["series"], columns=["t", "packets", "bytes", "tcp", "udp", "icmp"])
        df["time"] = pd.to_datetime(df["t"], unit="s")
        left, right = st.columns(2)
        fig = px.area(df, x="time", y="packets", title="Packets per second")
        fig.update_traces(line_color=GREEN, fillcolor="rgba(160,173,131,0.16)")
        left.plotly_chart(style(fig, 260), width="stretch", key="ov_pps")
        fig = px.area(df, x="time", y="bytes", title="Traffic volume (bytes per second)")
        fig.update_traces(line_color="#A47759", fillcolor="rgba(164,119,89,0.16)")
        right.plotly_chart(style(fig, 260), width="stretch", key="ov_bps")
    else:
        st.info("No traffic yet. Select an interface in the sidebar and press Start.")


def tab_packets(s):
    st.caption("Newest first. Packet-level view only: the ML models score flows, not single packets.")
    rows = s["recent_packets"][-200:][::-1]
    if not rows:
        st.info("Waiting for packets.")
        return
    df = pd.DataFrame(rows, columns=["Time", "Source IP", "Destination IP", "Protocol", "Src port", "Dst port", "Size (B)"])
    df["Time"] = df["Time"].map(fmt_ts)
    st.dataframe(df, width="stretch", hide_index=True, height=520)


def tab_analytics(s):
    left, right = st.columns(2)
    if s["proto_counts"]:
        pc = pd.DataFrame({"protocol": list(s["proto_counts"]), "packets": list(s["proto_counts"].values())})
        fig = px.pie(pc, names="protocol", values="packets", hole=0.55, color="protocol", color_discrete_map=PROTO_COLOR,
                     title="Protocol distribution")
        left.plotly_chart(style(fig, 300), width="stretch", key="an_proto")
    if s["series"]:
        df = pd.DataFrame(s["series"], columns=["t", "packets", "bytes", "TCP", "UDP", "ICMP"])
        df["time"] = pd.to_datetime(df["t"], unit="s")
        fig = px.area(df, x="time", y=["TCP", "UDP", "ICMP"], title="Packets per second by protocol",
                      color_discrete_map=PROTO_COLOR)
        right.plotly_chart(style(fig, 300), width="stretch", key="an_series")
    left, right = st.columns(2)
    if s["top_ips"]:
        df = pd.DataFrame(s["top_ips"], columns=["ip", "bytes"])
        fig = px.bar(df, x="bytes", y="ip", orientation="h", title="Top communicating IPs (bytes, both directions)")
        fig.update_traces(marker_color="#A47759")
        fig.update_yaxes(autorange="reversed", title="")
        left.plotly_chart(style(fig, 330), width="stretch", key="an_ips")
    if s["top_ports"]:
        df = pd.DataFrame(s["top_ports"], columns=["port", "packets"])
        df["port"] = df["port"].astype(str)
        fig = px.bar(df, x="packets", y="port", orientation="h", title="Top destination ports (packets)")
        fig.update_traces(marker_color=ORANGE)
        fig.update_yaxes(autorange="reversed", title="", type="category")
        right.plotly_chart(style(fig, 330), width="stretch", key="an_ports")
    st.caption("Top-N lists are approximate: rarely seen entries are pruned to keep memory bounded.")


def tab_threats(s):
    alerts = engine.alerts.fetch_alerts(500)
    sev = engine.alerts.count_by_severity()
    cols = st.columns(5)
    for col, name in zip(cols[:4], ["CRITICAL", "HIGH", "MEDIUM", "LOW"]):
        col.markdown(card(f"{name.title()} alerts", sev.get(name, 0), "", SEV_COLOR[name] if sev.get(name, 0) else "#1f2d3b"), unsafe_allow_html=True)
    cols[4].markdown(card("Suppressed (storm cap)", engine.alerts.suppressed, f"max {config.ALERT_MAX_NEW_PER_MINUTE} new alerts/min", YELLOW if engine.alerts.suppressed else GREEN), unsafe_allow_html=True)
    if not alerts:
        st.success("No alerts so far.")
        return
    df = pd.DataFrame(alerts)
    df["methods"] = df["methods"].map(lambda m: ", ".join(m))
    now = datetime.now().timestamp()
    active = df[now - df["last_seen_ts"] <= 300]
    k = st.columns(4)
    k[0].markdown(card("Active alerts (5 min)", len(active)), unsafe_allow_html=True)
    k[1].markdown(card("Port scans", int((df["category"] == "PortScan").sum())), unsafe_allow_html=True)
    k[2].markdown(card("Traffic bursts", int((df["category"] == "TrafficBurst").sum())), unsafe_allow_html=True)
    k[3].markdown(card("ML anomalies / classes", int(df["methods"].str.contains("Forest").sum())), unsafe_allow_html=True)

    show = df.copy()
    show["First seen"] = show["created_ts"].map(lambda t: fmt_ts(t, False))
    show["Last seen"] = show["last_seen_ts"].map(lambda t: fmt_ts(t, False))
    show["Dst port"] = show["dst_port"].astype("Int64")
    show["Anomaly"] = show["anomaly_score"].astype(float).round(3)
    show["RF conf."] = show["rf_confidence"].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")
    show = show.rename(columns={"alert_id": "Alert", "severity": "Severity", "category": "Category", "src_ip": "Source",
                                "dst_ip": "Destination", "protocol": "Proto", "methods": "Detected by", "event_count": "Events"})
    cols = ["Alert", "Severity", "Category", "Source", "Destination", "Dst port", "Proto", "Detected by", "Anomaly",
            "RF conf.", "Events", "First seen", "Last seen"]
    st.dataframe(show[cols], width="stretch", hide_index=True, height=300)

    left, right = st.columns(2)
    cat = df["category"].value_counts().reset_index()
    cat.columns = ["category", "alerts"]
    fig = px.bar(cat, x="category", y="alerts", title="Alerts by category")
    fig.update_traces(marker_color=ORANGE)
    left.plotly_chart(style(fig, 280), width="stretch", key="th_cat")
    src = df.groupby("src_ip").agg(alerts=("id", "count"), events=("event_count", "sum"),
                                   worst=("severity_level", "max")).reset_index().sort_values(["worst", "events"], ascending=False).head(10)
    src["worst"] = src["worst"].map(lambda i: config.SEVERITIES[int(i)])
    right.markdown("**Suspicious source IPs**")
    right.dataframe(src.rename(columns={"src_ip": "Source", "alerts": "Alerts", "events": "Events", "worst": "Worst severity"}),
                    width="stretch", hide_index=True, height=250)
    with st.expander("Latest alert details"):
        for a in alerts[:5]:
            st.code(format_banner(a), language="text")


def tab_ml(s):
    dets = pd.DataFrame(s["detections"])
    left, right = st.columns(2)
    if dets.empty:
        st.info("No flow windows have been scored yet. Flows are scored when they complete, expire, or every "
                f"{config.FLOW_SNAPSHOT_INTERVAL:.0f} s while they stay active.")
    else:
        dets["time"] = pd.to_datetime(dets["t"], unit="s")
        dets["state"] = dets["anomaly"].map({True: "anomaly", False: "normal"})
        fig = px.scatter(dets, x="time", y="score", color="state", title="Isolation Forest anomaly scores per flow window",
                         color_discrete_map={"anomaly": RED, "normal": GREEN}, hover_data=["src", "dst", "dport", "rf_label"])
        if engine.detector.ml_available:
            fig.add_hline(y=engine.detector.ml.threshold, line_dash="dash", line_color=YELLOW, annotation_text="alert threshold")
        left.plotly_chart(style(fig, 320), width="stretch", key="ml_if")
        cls = dets["rf_label"].value_counts().reset_index()
        cls.columns = ["class", "windows"]
        fig = px.bar(cls, x="class", y="windows", title="Random Forest classifications (recent windows)")
        fig.update_traces(marker_color="#A47759")
        right.plotly_chart(style(fig, 320), width="stretch", key="ml_cls")
        fig = px.histogram(dets, x="rf_conf", nbins=20, title="Random Forest confidence")
        fig.update_traces(marker_color="#A99A78")
        st.plotly_chart(style(fig, 240), width="stretch", key="ml_conf")
    if not metrics:
        st.info("Train the models to see evaluation metrics: python -m src.train_models")
        return
    rf, iff = metrics["random_forest"], metrics["isolation_forest"]
    st.markdown("#### Training evaluation")
    st.caption(f"Trained {metrics['created']} on {metrics['dataset']['rows']:,} flows. Random Forest metrics come from a "
               "stratified random hold-out and are optimistic compared with unseen networks; see the generalisation table.")
    m = st.columns(4)
    m[0].markdown(card("RF macro-F1", f"{rf['macro_f1']:.3f}"), unsafe_allow_html=True)
    m[1].markdown(card("RF accuracy", f"{rf['accuracy']:.3f}"), unsafe_allow_html=True)
    auc = iff["roc_auc_attack_vs_benign"]
    m[2].markdown(card("IF ROC-AUC", "n/a" if auc is None else f"{auc:.3f}"), unsafe_allow_html=True)
    fpr = iff["fpr_other_days_benign"]
    m[3].markdown(card("IF false-positive rate", "n/a" if fpr is None else f"{fpr:.2%}", "benign from other days", ORANGE), unsafe_allow_html=True)
    rep = pd.DataFrame([{"Class": c, "Precision": rf["report"][c]["precision"], "Recall": rf["report"][c]["recall"],
                         "F1": rf["report"][c]["f1-score"], "Support": int(rf["report"][c]["support"])} for c in rf["labels"]])
    left, right = st.columns(2)
    left.markdown("**Per-class performance (Random Forest)**")
    left.dataframe(rep.round(4), width="stretch", hide_index=True)
    cm = pd.DataFrame(rf["confusion_matrix"], index=rf["labels"], columns=rf["labels"])
    norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    fig = px.imshow(norm, text_auto=".2f", color_continuous_scale="Greens", aspect="auto",
                    labels=dict(x="Predicted", y="True", color="Share"), title="Confusion matrix (row-normalised)")
    right.plotly_chart(style(fig, 360), width="stretch", key="ml_cm")
    imp = pd.DataFrame(rf["feature_importance"][:15])
    fig = px.bar(imp, x="importance", y="feature", orientation="h", title="Top 15 feature importances")
    fig.update_traces(marker_color=GREEN)
    fig.update_yaxes(autorange="reversed", title="")
    st.plotly_chart(style(fig, 420), width="stretch", key="ml_imp")
    gen = rf.get("holdout_generalisation")
    if gen:
        st.markdown("**Unseen attack variants** (held out from training)")
        st.dataframe(pd.DataFrame(gen).T.reset_index().rename(columns={"index": "variant"}), width="stretch", hide_index=True)
    st.markdown("**Isolation Forest detection rate by attack class** (at the saved threshold)")
    st.dataframe(pd.DataFrame([iff["detection_rate_by_class"]]).round(3), width="stretch", hide_index=True)


def tab_system(s):
    ev, al = s["eval_latency"], s["alert_latency"]
    cols = st.columns(4)
    cols[0].markdown(card("Average throughput", f'{s["avg_pps"]:,.0f} pkt/s', "since start"), unsafe_allow_html=True)
    cols[1].markdown(card("Capture lag", f'{s["lag_ms"]:.0f} ms', "packet time to processing time", GREEN if s["lag_ms"] < 500 else ORANGE), unsafe_allow_html=True)
    cols[2].markdown(card("Packet queue", f'{s["pkt_queue_depth"]:,} / {config.PACKET_QUEUE_SIZE:,}', "bounded"), unsafe_allow_html=True)
    cols[3].markdown(card("Dropped packets (queue)", f'{s["pkt_queue_dropped"]:,}', "measured exactly", RED if s["pkt_queue_dropped"] else GREEN), unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].markdown(card("Window to verdict (median)", f'{ev["p50"]:.1f} ms', f'p95 {ev["p95"]:.1f} ms, n={ev["n"]:,}'), unsafe_allow_html=True)
    cols[1].markdown(card("Window to alert (median)", f'{al["p50"]:.1f} ms', f'p95 {al["p95"]:.1f} ms, n={al["n"]:,}'), unsafe_allow_html=True)
    cols[2].markdown(card("Flow windows evaluated", f'{s["flow_evals"]:,}'), unsafe_allow_html=True)
    cols[3].markdown(card("Flow queue drops", f'{s["flow_queue_dropped"]:,}', "", RED if s["flow_queue_dropped"] else GREEN), unsafe_allow_html=True)
    st.markdown("**Parser counters**")
    st.json({**s["parse"], "rule_hits": s["rule_hits"], "rule_untracked_sources": s["rule_untracked"],
             "tshark_reported_at_exit": s["tshark_report"] or "not available (reported only if TShark exits gracefully)"})
    st.caption("Kernel-level capture drops (Npcap) are not observable while running. FalconX measures what it can: queue "
               "overflow, capture lag and parsing skips. If lag grows or drops appear, the machine cannot keep up. "
               "'Window to verdict' is the time from a flow window becoming eligible to its ML verdict; "
               "'window to alert' is the same measured at alert creation.")


@st.fragment(run_every=refresh)
def live_view():
    snap = engine.state.snapshot()
    tabs = st.tabs(["Overview", "Live packets", "Traffic analytics", "Threat detection", "ML analysis", "Performance"])
    with tabs[0]:
        tab_overview(snap)
    with tabs[1]:
        tab_packets(snap)
    with tabs[2]:
        tab_analytics(snap)
    with tabs[3]:
        tab_threats(snap)
    with tabs[4]:
        tab_ml(snap)
    with tabs[5]:
        tab_system(snap)


live_view()
