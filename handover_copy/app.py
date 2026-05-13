

from flask import Flask, jsonify, render_template_string
import pandas as pd
import numpy as np
import json
import os
import time
import threading
import random
from datetime import datetime

app = Flask(__name__)
# ── Simulated Time Clock ──────────────────────────────────────
# Cycles through 24 hours in SIM_DURATION_SECONDS
# So you can demo morning congestion, afternoon, evening peak
# all within a few minutes

SIM_DURATION_SECONDS = 480   # 480 seconds = 8 minutes for full 24hr cycle
                              # change to 240 for 4 min, 60 for 1 min

sim_start_real = time.time()  # when Flask started

def get_sim_hour():
    """
    Returns a simulated hour (0.0 to 24.0) that cycles
    through a full day every SIM_DURATION_SECONDS.
    """
    elapsed = time.time() - sim_start_real
    # progress through the day (0.0 to 1.0)
    progress = (elapsed % SIM_DURATION_SECONDS) / SIM_DURATION_SECONDS
    sim_hour = progress * 24
    return sim_hour

def get_sim_time_label():
    """Returns simulated time as HH:MM string for display."""
    sim_hour = get_sim_hour()
    h = int(sim_hour)
    m = int((sim_hour - h) * 60)
    return f"{h:02d}:{m:02d}"

# ── Load data once at startup ─────────────────────────────────
df = pd.read_csv("data/network_data.csv")
model_results = json.load(open("data/model_results.json"))

# ── Simulated live stream state ───────────────────────────────
live_buffer = []   # ring buffer of last 60 real-time samples
lock = threading.Lock()

SQ_LABELS = {0: "Poor", 1: "Fair", 2: "Good", 3: "Excellent"}

def simulate_sample():
    """
    Generate one live 5G sample using SIMULATED time.
    Cycles through full 24hr congestion pattern every 8 minutes.
    """
    sim_hour = get_sim_hour()   # ← simulated, not real clock

    # congestion peaks at 9am, 1pm, 7pm
    cf = (0.4 * np.exp(-0.5 * ((sim_hour - 9)  / 1.5)**2) +
          0.3 * np.exp(-0.5 * ((sim_hour - 13) / 1.0)**2) +
          0.5 * np.exp(-0.5 * ((sim_hour - 19) / 2.0)**2))
    cf = min(max(cf, 0), 1)

    rssi  = round(np.clip(-65 + cf*(-30) + random.gauss(0,5),  -120, -40),  2)
    rsrp  = round(np.clip(rssi - 10 + random.gauss(0,3),       -140, -44),  2)
    rsrq  = round(np.clip(-6 - cf*8 + random.gauss(0,1.5),      -20,  -3),  2)
    sinr  = round(np.clip(25 - cf*20 + random.gauss(0,3),       -10,  40),  2)
    lat   = round(np.clip(5 + cf*80 + abs(random.gauss(0,10)),    1, 200),  2)
    thr   = round(np.clip(800 - cf*600 + random.gauss(0,50),     10, 1000), 2)
    pl    = round(np.clip(cf*8 + abs(random.gauss(0,1.5)),         0,  15),  3)
    jit   = round(np.clip(lat*0.1 + abs(random.gauss(0,3)),        0,  30),  2)
    ue    = int(np.clip(50 + cf*200 + random.gauss(0,15),          1, 300))

    sq    = 3 if sinr>=20 else 2 if sinr>=10 else 1 if sinr>=0 else 0
    cong  = int((cf > 0.5) or (lat > 60) or (pl > 4))
    deg   = int(lat > 75 or rsrp < -115)
    band  = "n78_sub6" if rsrp > -90 else "n258_mmWave"
    ho    = int(random.random() < (0.02 + cf*0.15))

    return {
        "timestamp":           get_sim_time_label(),  # ← simulated HH:MM
        "real_timestamp":      datetime.now().strftime("%H:%M:%S"),
        "sim_hour":            round(sim_hour, 2),
        "rssi_dbm":            rssi,
        "rsrp_dbm":            rsrp,
        "rsrq_db":             rsrq,
        "sinr_db":             sinr,
        "latency_ms":          lat,
        "throughput_mbps":     thr,
        "packet_loss_pct":     pl,
        "jitter_ms":           jit,
        "ue_count":            ue,
        "band":                band,
        "handover_event":      ho,
        "congestion_label":    cong,
        "signal_quality_label": sq,
        "signal_quality_name": SQ_LABELS[sq],
        "degradation_alert":   deg,
        "congestion_factor":   round(cf, 3)
    }
def background_sampler():
    """Push a new sample every 2 seconds into live_buffer."""
    while True:
        s = simulate_sample()
        with lock:
            live_buffer.append(s)
            if len(live_buffer) > 120:
                live_buffer.pop(0)
        time.sleep(2)

# Start background thread
t = threading.Thread(target=background_sampler, daemon=True)
t.start()

from handover_engine import HandoverDecisionEngine
import random

ho_engine = HandoverDecisionEngine()
handover_log = ho_engine.generate_handover_log(200)

@app.route("/api/handover/decision")
def api_handover_decision():
    """
    Real-time handover decision for current network state.
    """
    # Get latest sample as serving cell
    with lock:
        if not live_buffer:
            return jsonify({"error": "No data yet"})
        serving = dict(live_buffer[-1])
        serving['cell_id'] = 'Cell_A'

    # Simulate 2 neighbour cells with different conditions
    hour = datetime.now().hour
    neighbours = [
        {
            'cell_id': 'Cell_B',
            'rsrp_dbm': round(serving['rsrp_dbm'] + random.uniform(-5, 15), 2),
            'sinr_db':  round(serving['sinr_db']  + random.uniform(-3, 10), 2),
            'latency_ms': round(max(1, serving['latency_ms'] - random.uniform(-10, 30)), 2),
            'throughput_mbps': round(serving['throughput_mbps'] + random.uniform(-50, 150), 2),
            'ue_count': random.randint(30, 180),
            'band': 'n78_sub6'
        },
        {
            'cell_id': 'Cell_C',
            'rsrp_dbm': round(serving['rsrp_dbm'] + random.uniform(5, 25), 2),
            'sinr_db':  round(serving['sinr_db']  + random.uniform(2, 15), 2),
            'latency_ms': round(max(1, serving['latency_ms'] - random.uniform(0, 50)), 2),
            'throughput_mbps': round(min(1000, serving['throughput_mbps'] + random.uniform(50, 300)), 2),
            'ue_count': random.randint(10, 120),
            'band': 'n258_mmWave'
        }
    ]

    # AI prediction for serving cell
    prediction = {
        'congestion': serving['congestion_label'],
        'degradation_alert': serving['degradation_alert']
    }

    decision = ho_engine.should_handover(serving, neighbours, prediction)
    decision['serving_cell'] = serving
    decision['neighbours'] = neighbours
    decision['timestamp'] = datetime.now().strftime("%H:%M:%S")

    return jsonify(decision)


@app.route("/api/handover/log")
def api_handover_log():
    """Historical handover events."""
    return jsonify(handover_log[-50:])  # last 50 events

@app.route("/api/simtime")
def api_simtime():
    """Current simulated time info for dashboard display."""
    sim_hour = get_sim_hour()
    cf = (0.4 * np.exp(-0.5 * ((sim_hour - 9)  / 1.5)**2) +
          0.3 * np.exp(-0.5 * ((sim_hour - 13) / 1.0)**2) +
          0.5 * np.exp(-0.5 * ((sim_hour - 19) / 2.0)**2))
    cf = min(max(cf, 0), 1)

    # label what period we are in
    if 7 <= sim_hour < 11:
        period = "Morning Peak 🔴"
    elif 11 <= sim_hour < 12:
        period = "Mid Morning 🟡"
    elif 12 <= sim_hour < 15:
        period = "Afternoon Peak 🔴"
    elif 15 <= sim_hour < 17:
        period = "Afternoon Quiet 🟢"
    elif 17 <= sim_hour < 21:
        period = "Evening Peak 🔴"
    elif 21 <= sim_hour < 23:
        period = "Evening Wind Down 🟡"
    else:
        period = "Off Peak 🟢"

    return jsonify({
        "sim_time":         get_sim_time_label(),
        "sim_hour":         round(sim_hour, 2),
        "period":           period,
        "congestion_factor": round(cf, 3),
        "congestion_pct":   round(cf * 100, 1)
    })

@app.route("/api/handover/stats")
def api_handover_stats():
    """Handover statistics summary."""
    total = len(handover_log)
    successful = sum(1 for e in handover_log if e['success'])
    avg_gain = np.mean([e['rsrp_gain_db'] for e in handover_log])
    avg_lat_imp = np.mean([
        e['latency_improvement_ms'] for e in handover_log
        if e['latency_improvement_ms'] > 0
    ])
    cell_counts = {}
    for e in handover_log:
        cell_counts[e['to_cell']] = cell_counts.get(e['to_cell'], 0) + 1

    return jsonify({
        'total_handovers': total,
        'successful': successful,
        'success_rate': round(successful/total*100, 1),
        'avg_rsrp_gain_db': round(avg_gain, 1),
        'avg_latency_improvement_ms': round(avg_lat_imp, 1),
        'handovers_per_cell': cell_counts
    })

# ── API ROUTES ────────────────────────────────────────────────

@app.route("/api/live")
def api_live():
    """Last 60 live samples."""
    with lock:
        data = list(live_buffer[-60:])
    return jsonify(data)

@app.route("/api/latest")
def api_latest():
    """Single latest sample for KPI cards."""
    with lock:
        if live_buffer:
            return jsonify(live_buffer[-1])
    return jsonify(simulate_sample())

@app.route("/api/stats")
def api_stats():
    """Aggregate stats from full dataset."""
    recent = df.tail(500)
    return jsonify({
        "total_samples": len(df),
        "avg_rsrp": round(df.rsrp_dbm.mean(), 1),
        "avg_throughput": round(df.throughput_mbps.mean(), 1),
        "avg_latency": round(df.latency_ms.mean(), 1),
        "avg_sinr": round(df.sinr_db.mean(), 1),
        "congestion_rate": round(df.congestion_label.mean() * 100, 1),
        "degradation_alerts": int(df.degradation_alert.sum()),
        "handovers": int(df.handover_event.sum()),
        "peak_throughput": round(df.throughput_mbps.max(), 1),
        "min_latency": round(df.latency_ms.min(), 1),
        "avg_packet_loss": round(df.packet_loss_pct.mean(), 2),
    })

@app.route("/api/hourly")
def api_hourly():
    """Hourly aggregates from dataset."""
    df2 = df.copy()
    df2["hour_int"] = df2["hour"].astype(int)
    h = df2.groupby("hour_int").agg(
        rssi=("rssi_dbm", "mean"), rsrp=("rsrp_dbm", "mean"),
        rsrq=("rsrq_db", "mean"), sinr=("sinr_db", "mean"),
        latency=("latency_ms", "mean"), throughput=("throughput_mbps", "mean"),
        packet_loss=("packet_loss_pct", "mean"),
        congestion=("congestion_label", "mean"),
        ue_count=("ue_count", "mean")
    ).reset_index().round(2)
    return jsonify(h.to_dict("records"))

@app.route("/api/signal_quality_dist")
def api_sq_dist():
    """Signal quality distribution."""
    dist = df["signal_quality_label"].value_counts().sort_index()
    return jsonify({str(k): int(v) for k, v in dist.items()})

@app.route("/api/models")
def api_models():
    """ML model results."""
    out = {}
    for task, res in model_results.items():
        out[task] = {k: v for k, v in res.items() if k != "classification_report"}
        # include per-class f1 from classification report
        if "classification_report" in res:
            cr = res["classification_report"]
            out[task]["per_class_f1"] = {
                k: round(v.get("f1-score", 0), 4)
                for k, v in cr.items()
                if k not in ("accuracy", "macro avg", "weighted avg")
                and isinstance(v, dict)
            }
    return jsonify(out)

@app.route("/")
def index():
    return render_template_string(open("dynamic_dashboard.html").read())

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  AI-Based 5G Network Optimization Dashboard")
    print("  JIIT Noida — ECE Department")
    print("="*55)
    print("  → Open in browser: http://localhost:5000")
    print("  → Press Ctrl+C to stop")
    print("="*55 + "\n")
    app.run(debug=False, port=5000, threaded=True)
