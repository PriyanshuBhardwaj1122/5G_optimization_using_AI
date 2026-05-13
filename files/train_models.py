"""
AI-Based 5G Network Optimization System
Machine Learning Model Training & Evaluation
Isha Sharma (23102097) | Priyanshu Bhardwaj (23102088)
JIIT Noida
"""

import numpy as np
import pandas as pd
import json
import os
import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, f1_score)
from sklearn.pipeline import Pipeline

# ── Load data ────────────────────────────────────────────────────────────────
print("="*60)
print("AI-Based 5G Network Optimization — Model Training")
print("="*60)

df = pd.read_csv("data/network_data.csv")
print(f"\nLoaded {len(df)} samples.")

# ── Feature engineering ───────────────────────────────────────────────────────
le = LabelEncoder()
df['band_enc'] = le.fit_transform(df['band'])

FEATURES = [
    'rssi_dbm', 'rsrp_dbm', 'rsrq_db', 'sinr_db',
    'latency_ms', 'throughput_mbps', 'packet_loss_pct',
    'jitter_ms', 'ue_count', 'band_enc', 'handover_event', 'hour'
]

X = df[FEATURES].values

results = {}

# ═══════════════════════════════════════════════════════════════════
# TASK 1: Congestion Detection
# ═══════════════════════════════════════════════════════════════════
print("\n[1/3] Training: Congestion Detection Model")
y_cong = df['congestion_label'].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y_cong, test_size=0.2, random_state=42, stratify=y_cong)

pipe_cong = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1))
])
pipe_cong.fit(X_tr, y_tr)
y_pred = pipe_cong.predict(X_te)
y_prob = pipe_cong.predict_proba(X_te)[:, 1]

acc   = accuracy_score(y_te, y_pred)
f1    = f1_score(y_te, y_pred)
auc   = roc_auc_score(y_te, y_prob)
cv    = cross_val_score(pipe_cong, X, y_cong, cv=5, scoring='accuracy')

print(f"  Accuracy : {acc*100:.2f}%")
print(f"  F1 Score : {f1:.4f}")
print(f"  ROC-AUC  : {auc:.4f}")
print(f"  CV (5-fold): {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%")

feat_imp = pipe_cong.named_steps['clf'].feature_importances_
results['congestion'] = {
    'model': 'Random Forest',
    'accuracy': round(acc*100, 2),
    'f1_score': round(f1, 4),
    'roc_auc': round(auc, 4),
    'cv_mean': round(cv.mean()*100, 2),
    'cv_std': round(cv.std()*100, 2),
    'feature_importances': dict(zip(FEATURES, [round(v, 4) for v in feat_imp])),
    'classification_report': classification_report(y_te, y_pred, output_dict=True)
}

# ═══════════════════════════════════════════════════════════════════
# TASK 2: Signal Quality Classification (0-3)
# ═══════════════════════════════════════════════════════════════════
print("\n[2/3] Training: Signal Quality Classifier")
y_sq = df['signal_quality_label'].values
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y_sq, test_size=0.2, random_state=42, stratify=y_sq)

pipe_sq = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42))
])
pipe_sq.fit(X_tr2, y_tr2)
y_pred2 = pipe_sq.predict(X_te2)

acc2 = accuracy_score(y_te2, y_pred2)
f1_2 = f1_score(y_te2, y_pred2, average='weighted')
cv2  = cross_val_score(pipe_sq, X, y_sq, cv=5, scoring='accuracy')

print(f"  Accuracy : {acc2*100:.2f}%")
print(f"  F1 (weighted): {f1_2:.4f}")
print(f"  CV (5-fold): {cv2.mean()*100:.2f}% ± {cv2.std()*100:.2f}%")

results['signal_quality'] = {
    'model': 'Gradient Boosting',
    'accuracy': round(acc2*100, 2),
    'f1_score': round(f1_2, 4),
    'cv_mean': round(cv2.mean()*100, 2),
    'cv_std': round(cv2.std()*100, 2),
    'classification_report': classification_report(y_te2, y_pred2, output_dict=True)
}

# ═══════════════════════════════════════════════════════════════════
# TASK 3: Degradation Alert Prediction
# ═══════════════════════════════════════════════════════════════════
print("\n[3/3] Training: Degradation Alert Predictor")
y_deg = df['degradation_alert'].values
X_tr3, X_te3, y_tr3, y_te3 = train_test_split(X, y_deg, test_size=0.2, random_state=42, stratify=y_deg)

pipe_deg = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=6, random_state=42))
])
pipe_deg.fit(X_tr3, y_tr3)
y_pred3 = pipe_deg.predict(X_te3)
y_prob3 = pipe_deg.predict_proba(X_te3)[:, 1]

acc3 = accuracy_score(y_te3, y_pred3)
f1_3 = f1_score(y_te3, y_pred3)
auc3 = roc_auc_score(y_te3, y_prob3)
cv3  = cross_val_score(pipe_deg, X, y_deg, cv=5, scoring='accuracy')

print(f"  Accuracy : {acc3*100:.2f}%")
print(f"  F1 Score : {f1_3:.4f}")
print(f"  ROC-AUC  : {auc3:.4f}")
print(f"  CV (5-fold): {cv3.mean()*100:.2f}% ± {cv3.std()*100:.2f}%")

results['degradation'] = {
    'model': 'Gradient Boosting',
    'accuracy': round(acc3*100, 2),
    'f1_score': round(f1_3, 4),
    'roc_auc': round(auc3, 4),
    'cv_mean': round(cv3.mean()*100, 2),
    'cv_std': round(cv3.std()*100, 2),
    'classification_report': classification_report(y_te3, y_pred3, output_dict=True)
}

# ── Save models & results ─────────────────────────────────────────
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

with open("models/congestion_model.pkl", "wb") as f:
    pickle.dump(pipe_cong, f)
with open("models/signal_quality_model.pkl", "wb") as f:
    pickle.dump(pipe_sq, f)
with open("models/degradation_model.pkl", "wb") as f:
    pickle.dump(pipe_deg, f)

# Save results as JSON for dashboard
with open("data/model_results.json", "w") as f:
    # Remove non-serializable nested dicts from classification_report keys
    json.dump(results, f, indent=2, default=str)

print("\n" + "="*60)
print("All models trained and saved to /models/")
print("Results saved to data/model_results.json")
print("="*60)
print("\nSummary:")
print(f"  Congestion Detection  → {results['congestion']['accuracy']}% accuracy")
print(f"  Signal Quality        → {results['signal_quality']['accuracy']}% accuracy")
print(f"  Degradation Alert     → {results['degradation']['accuracy']}% accuracy")
