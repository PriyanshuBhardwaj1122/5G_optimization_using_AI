"""
Handover Decision Engine
Decides WHEN to handover and WHICH cell to handover to
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# ── A3 Event — the standard 3GPP handover trigger ─────────────
# Handover happens when:
# Neighbour RSRP > Serving RSRP + Hysteresis + Offset
# We replace this fixed rule with an AI decision

HYSTERESIS = 3      # dB — standard 3GPP value
TIME_TO_TRIGGER = 5 # seconds — how long condition must hold

class HandoverDecisionEngine:

    def __init__(self):
        self.model = None
        self.le = LabelEncoder()

    def compute_handover_score(self, serving, neighbour):
        """
        Score each candidate cell from 0-100.
        Higher = better candidate for handover.
        """
        score = 0

        # Signal strength component (40% weight)
        rsrp_diff = neighbour['rsrp_dbm'] - serving['rsrp_dbm']
        score += min(40, max(0, (rsrp_diff + 20) * 2))

        # Signal quality component (25% weight)
        sinr_diff = neighbour['sinr_db'] - serving['sinr_db']
        score += min(25, max(0, (sinr_diff + 10) * 1.25))

        # Load / congestion component (20% weight)
        load_diff = serving['ue_count'] - neighbour['ue_count']
        score += min(20, max(0, load_diff * 0.1))

        # Latency component (15% weight)
        lat_diff = serving['latency_ms'] - neighbour['latency_ms']
        score += min(15, max(0, lat_diff * 0.2))

        return round(score, 2)

    def should_handover(self, serving_cell, neighbour_cells,
                        current_prediction):
        """
        Main decision function.
        Returns: decision dict with target cell and reason.
        """
        # Don't handover if everything is fine
        if (current_prediction['congestion'] == 0 and
            current_prediction['degradation_alert'] == 0 and
            serving_cell['rsrp_dbm'] > -95):
            return {
                'decision': 'STAY',
                'target_cell': serving_cell['cell_id'],
                'reason': 'Current cell performing well',
                'confidence': 95,
                'scores': {}
            }

        # Score all neighbour cells
        scores = {}
        for cell in neighbour_cells:
            score = self.compute_handover_score(serving_cell, cell)
            # Only consider cells significantly better
            # (A3 event: neighbour must be better by hysteresis)
            rsrp_gain = cell['rsrp_dbm'] - serving_cell['rsrp_dbm']
            if rsrp_gain > HYSTERESIS or score > 60:
                scores[cell['cell_id']] = {
                    'score': score,
                    'rsrp': cell['rsrp_dbm'],
                    'sinr': cell['sinr_db'],
                    'latency': cell['latency_ms'],
                    'band': cell['band']
                }

        if not scores:
            return {
                'decision': 'STAY',
                'target_cell': serving_cell['cell_id'],
                'reason': 'No better cell available',
                'confidence': 60,
                'scores': {}
            }

        # Pick best scoring cell
        best_cell = max(scores, key=lambda x: scores[x]['score'])
        best_score = scores[best_cell]['score']

        # Determine reason
        reasons = []
        if serving_cell['rsrp_dbm'] < -100:
            reasons.append('Weak signal on serving cell')
        if current_prediction['congestion']:
            reasons.append('Serving cell congested')
        if current_prediction['degradation_alert']:
            reasons.append('Degradation predicted in 5 min')
        if serving_cell['sinr_db'] < 5:
            reasons.append('High interference on serving cell')

        return {
            'decision': 'HANDOVER',
            'target_cell': best_cell,
            'reason': ' + '.join(reasons),
            'confidence': min(99, int(best_score)),
            'expected_rsrp_gain': round(
                scores[best_cell]['rsrp'] - serving_cell['rsrp_dbm'], 1),
            'expected_latency_improvement': round(
                serving_cell['latency_ms'] - scores[best_cell]['latency'], 1),
            'scores': scores
        }

    def generate_handover_log(self, n=200):
        """Generate synthetic handover event history for dashboard."""
        events = []
        cells = ['Cell_A','Cell_B','Cell_C']
        reasons = [
            'Serving cell congested',
            'Weak signal on serving cell',
            'Degradation predicted in 5 min',
            'High interference on serving cell',
            'Load balancing'
        ]
        for i in range(n):
            from_cell = np.random.choice(cells)
            to_cell = np.random.choice([c for c in cells if c != from_cell])
            success = np.random.random() > 0.05  # 95% success rate
            events.append({
                'event_id': i+1,
                'from_cell': from_cell,
                'to_cell': to_cell,
                'reason': np.random.choice(reasons),
                'rsrp_gain_db': round(np.random.uniform(3, 20), 1),
                'latency_improvement_ms': round(np.random.uniform(-5, 40), 1),
                'success': success,
                'ping_interruption_ms': round(np.random.uniform(20,50), 1)
                                        if success else None
            })
        return events


engine = HandoverDecisionEngine()