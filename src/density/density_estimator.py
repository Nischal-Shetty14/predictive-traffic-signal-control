"""Lane counts and weighted vehicle density (not physical road occupancy)."""


class DensityEstimator:
    VEHICLE_TYPES = ("car", "motorcycle", "bus", "truck", "bicycle")

    def __init__(self, weights=None, thresholds=None):
        self.weights = {"motorcycle": 1, "car": 2, "bus": 3, "truck": 3, "bicycle": 1}
        self.weights.update(weights or {})
        self.thresholds = {"medium": 8, "high": 18}
        self.thresholds.update(thresholds or {})

    def traffic_condition(self, value):
        if value >= self.thresholds["high"]: return "High"
        if value >= self.thresholds["medium"]: return "Medium"
        return "Low"

    def calculate_lane_stats(self, detections, lane_ids):
        stats = {lane: {"lane_id": lane, "vehicle_count": 0, "weighted_density": 0.0,
                        **{kind: 0 for kind in self.VEHICLE_TYPES}} for lane in lane_ids}
        for det in detections:
            lane = det.get("lane_id")
            if lane not in stats: continue
            kind = det.get("vehicle_type", "")
            stats[lane]["vehicle_count"] += 1
            if kind in self.VEHICLE_TYPES:
                stats[lane][kind] += 1
                stats[lane]["weighted_density"] += float(self.weights.get(kind, 1))
        for row in stats.values():
            row["traffic_condition"] = self.traffic_condition(row["weighted_density"])
        return stats

    def calculate_weighted_density(self, detections):
        result = {}
        for d in detections:
            lane = d.get("lane_id")
            if lane and lane != "unassigned": result[lane] = result.get(lane, 0.0) + self.weights.get(d.get("vehicle_type"), 1)
        return result
