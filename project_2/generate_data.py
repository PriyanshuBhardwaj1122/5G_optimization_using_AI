"""
AI-Based 5G Network Optimization System
Synthetic Data Generator
Isha Sharma (23102097) | Priyanshu Bhardwaj (23102088)
JIIT Noida
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

random.seed(42)
np.random.seed(42)

def generate_5g_network_data(n_samples=5000):
    """
    Generate realistic synthetic 5G network telemetry data.
    Parameters follow 3GPP/ITU-T standards for NR (New Radio).
    """
    timestamps = [datetime(2025, 1, 1, 0, 0, 0) + timedelta(seconds=i*10) for i in range(n_samples)]

    # Time-of-day effect (congestion peaks 8-10am, 12-2pm, 6-9pm)
    hours = np.array([t.hour + t.minute/60 for t in timestamps])
    congestion_factor = (
        0.4 * np.exp(-0.5 * ((hours - 9) / 1.5)**2) +
        0.3 * np.exp(-0.5 * ((hours - 13) / 1.0)**2) +
        0.5 * np.exp(-0.5 * ((hours - 19) / 2.0)**2)
    )
    congestion_factor = (congestion_factor - congestion_factor.min()) / (congestion_factor.max() - congestion_factor.min())

    # RSSI: Received Signal Strength Indicator (dBm), range: -120 to -40
    rssi_base = -65 + congestion_factor * (-30)
    rssi = rssi_base + np.random.normal(0, 5, n_samples)
    rssi = np.clip(rssi, -120, -40)

    # RSRP: Reference Signal Received Power (dBm), range: -140 to -44
    rsrp = rssi - 10 + np.random.normal(0, 3, n_samples)
    rsrp = np.clip(rsrp, -140, -44)

    # RSRQ: Reference Signal Received Quality (dB), range: -20 to -3
    rsrq = -6 - congestion_factor * 8 + np.random.normal(0, 1.5, n_samples)
    rsrq = np.clip(rsrq, -20, -3)

    # SINR: Signal to Interference + Noise Ratio (dB), range: -10 to 40
    sinr = 25 - congestion_factor * 20 + np.random.normal(0, 3, n_samples)
    sinr = np.clip(sinr, -10, 40)

    # Latency (ms): lower is better, range: 1 to 200
    latency_base = 5 + congestion_factor * 80
    latency = latency_base + np.abs(np.random.normal(0, 10, n_samples))
    latency = np.clip(latency, 1, 200)

    # Throughput (Mbps): range 10 to 1000
    throughput_base = 800 - congestion_factor * 600
    throughput = throughput_base + np.random.normal(0, 50, n_samples)
    throughput = np.clip(throughput, 10, 1000)

    # Packet Loss (%): range 0 to 15
    packet_loss = (congestion_factor * 8) + np.abs(np.random.normal(0, 1.5, n_samples))
    packet_loss = np.clip(packet_loss, 0, 15)

    # Jitter (ms): variation in latency
    jitter = latency * 0.1 + np.abs(np.random.normal(0, 3, n_samples))
    jitter = np.clip(jitter, 0, 30)

    # Connected UEs (User Equipment count)
    ue_count = (50 + congestion_factor * 200 + np.random.normal(0, 15, n_samples)).astype(int)
    ue_count = np.clip(ue_count, 1, 300)

    # Band/Frequency (simulating mmWave vs sub-6GHz switching)
    band = np.where(rsrp > -90, 'n78_sub6', 'n258_mmWave')

    # Handover events (boolean, more likely during poor signal)
    handover_prob = np.clip(0.02 + (congestion_factor * 0.15) + (-rsrp - 90) * 0.005, 0, 0.5)
    handover = (np.random.random(n_samples) < handover_prob).astype(int)

    # === LABELS ===
    # Congestion label: 1 = congested, 0 = normal
    congestion_label = ((congestion_factor > 0.5) | (latency > 60) | (packet_loss > 4)).astype(int)

    # Signal Quality: 0=Poor, 1=Fair, 2=Good, 3=Excellent
    signal_quality = np.zeros(n_samples, dtype=int)
    signal_quality[(sinr >= 0) & (sinr < 10)] = 1
    signal_quality[(sinr >= 10) & (sinr < 20)] = 2
    signal_quality[sinr >= 20] = 3

    # Degradation alert: predict future degradation in next 5 mins
    degradation = np.zeros(n_samples, dtype=int)
    window = 30  # 30 samples = 5 minutes
    for i in range(n_samples - window):
        future_latency = latency[i+1:i+window+1].mean()
        future_rsrp = rsrp[i+1:i+window+1].mean()
        if future_latency > 80 or future_rsrp < -110:
            degradation[i] = 1

    df = pd.DataFrame({
        'timestamp': timestamps,
        'hour': hours,
        'rssi_dbm': np.round(rssi, 2),
        'rsrp_dbm': np.round(rsrp, 2),
        'rsrq_db': np.round(rsrq, 2),
        'sinr_db': np.round(sinr, 2),
        'latency_ms': np.round(latency, 2),
        'throughput_mbps': np.round(throughput, 2),
        'packet_loss_pct': np.round(packet_loss, 3),
        'jitter_ms': np.round(jitter, 2),
        'ue_count': ue_count,
        'band': band,
        'handover_event': handover,
        'congestion_label': congestion_label,
        'signal_quality_label': signal_quality,
        'degradation_alert': degradation
    })

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    print("Generating synthetic 5G network data...")
    df = generate_5g_network_data(5000)
    df.to_csv("data/network_data.csv", index=False)
    print(f"Generated {len(df)} samples → data/network_data.csv")
    print("\nSample stats:")
    print(df[['rssi_dbm','rsrp_dbm','sinr_db','latency_ms','throughput_mbps','packet_loss_pct']].describe().round(2))
    print(f"\nCongestion rate: {df['congestion_label'].mean()*100:.1f}%")
    print(f"Degradation alerts: {df['degradation_alert'].mean()*100:.1f}%")
    print(f"Handover events: {df['handover_event'].sum()}")
