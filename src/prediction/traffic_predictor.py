"""Transparent moving-average baseline; no trained model is implied."""
from collections import defaultdict, deque
import numpy as np


class TrafficPredictor:
    def __init__(self, model_type="rolling_average", window=5, trend_weight=.25, config=None):
        self.model_type = "baseline_rolling_average"
        self.window = int(window)
        self.trend_weight = float(trend_weight)
        self.history = defaultdict(lambda: deque(maxlen=self.window))

    def observe(self, lane_id, value):
        self.history[lane_id].append(float(value))

    def predict(self, lane_id):
        values = list(self.history[lane_id])
        if not values: return 0.0
        trend = values[-1] - values[-2] if len(values) > 1 else 0.0
        return max(0.0, float(np.mean(values) + self.trend_weight * trend))

    def prepare_features(self, history_data):
        return np.asarray(history_data, dtype=float).reshape(1, -1)
