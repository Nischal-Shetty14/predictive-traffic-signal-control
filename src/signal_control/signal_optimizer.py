"""Starvation-aware recommendations for configured non-conflicting phases."""
import numpy as np


class SignalOptimizer:
    def __init__(self, config=None):
        cfg = config or {}
        self.min_green = int(cfg.get("min_green", 10)); self.max_green = int(cfg.get("max_green", 60))
        self.weights = cfg.get("weights", {"density": .4, "queue": .3, "waiting": .3})
        total = sum(float(v) for v in self.weights.values())
        if total <= 0: raise ValueError("Optimization weights must sum to a positive value")
        self.weights = {k: float(v) / total for k, v in self.weights.items()}
        self.starvation_threshold_s = float(cfg.get("starvation_threshold_s", 90))
        self.starvation_bonus = float(cfg.get("starvation_bonus", .5))
        self.phases = cfg.get("phases", [])
        self.last_served = {}

    @staticmethod
    def _normalize(values):
        maximum = max((float(v) for v in values.values()), default=0.0)
        return {k: (float(v) / maximum if maximum > 0 else 0.0) for k, v in values.items()}

    def recommend(self, lane_metrics, video_time_s=0.0):
        if not self.phases:
            phases = [{"id": lane, "lanes": [lane]} for lane in lane_metrics]
        else:
            phases = self.phases
        lane_ids = list(lane_metrics)
        density = self._normalize({k: lane_metrics[k].get("weighted_density", lane_metrics[k].get("density", 0)) for k in lane_ids})
        queue = self._normalize({k: lane_metrics[k].get("queue_length", 0) for k in lane_ids})
        waiting = self._normalize({k: lane_metrics[k].get("max_wait_time", lane_metrics[k].get("avg_wait_time", 0)) for k in lane_ids})
        results = {}
        for phase in phases:
            members = [lane for lane in phase.get("lanes", []) if lane in lane_metrics]
            if not members: continue
            lane_scores = {}
            urgent = []
            for lane in members:
                m = lane_metrics[lane]
                score = self.weights.get("density", 0) * density[lane] + self.weights.get("queue", 0) * queue[lane] + self.weights.get("waiting", 0) * waiting[lane]
                wait = float(m.get("max_wait_time", m.get("avg_wait_time", 0)))
                if wait >= self.starvation_threshold_s:
                    score += self.starvation_bonus * min(wait / self.starvation_threshold_s, 2.0)
                    urgent.append((wait, lane))
                lane_scores[lane] = score
            score = max(lane_scores.values())
            results[phase["id"]] = {"phase_id": phase["id"], "lanes": members, "priority_score": score,
                "green_duration_s": int(np.clip(self.min_green + score * (self.max_green - self.min_green), self.min_green, self.max_green)),
                "starvation_warning": bool(urgent), "reason": (f"Starvation threshold exceeded by {max(urgent)[1]}" if urgent else "Highest normalized density, queue and waiting priority"),
                "lane_scores": lane_scores}
        if not results: return None
        selected = max(results.values(), key=lambda x: (x["starvation_warning"], x["priority_score"]))
        # Oldest waiting lane wins whenever any lane crosses the starvation limit.
        over = [(float(lane_metrics[l].get("max_wait_time", lane_metrics[l].get("avg_wait_time", 0))), l, p)
                for p in results.values() for l in p["lanes"]
                if float(lane_metrics[l].get("max_wait_time", lane_metrics[l].get("avg_wait_time", 0))) >= self.starvation_threshold_s]
        if over:
            _, oldest_lane, selected = max(over, key=lambda item: (item[0], item[1]))
            selected["reason"] = f"Oldest waiting vehicle in {oldest_lane}; starvation protection applied"
            selected["starvation_warning"] = True
        self.last_served[selected["phase_id"]] = float(video_time_s)
        return selected

    def optimize_phase_times(self, lane_metrics):
        """Compatibility helper: return bounded duration recommendations keyed by phase."""
        selected = self.recommend(lane_metrics)
        return {selected["phase_id"]: selected["green_duration_s"]} if selected else {}

    def _apply_fairness(self, optimized_times):
        """Retained compatibility hook; duration bounds are enforced in recommend()."""
        for phase, seconds in list(optimized_times.items()):
            optimized_times[phase] = int(np.clip(seconds, self.min_green, self.max_green))
        return optimized_times

    def get_emergency_override(self, lane_id):
        """Not used unless an explicitly configured emergency model emits an event."""
        return {lane_id: self.max_green}
