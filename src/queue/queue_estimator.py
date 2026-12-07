"""Queue-region counts and approximate pixel-speed waiting-time tracking.

Limitations:
- Speed is measured in image pixels per video second (px/s), not physical km/h or m/s.
- Pixel displacement varies with camera height, lens focal length, perspective angle,
  and camera zoom/drift. Stationary thresholds therefore require camera-specific tuning.
"""
import math


class QueueEstimator:
    """Tracks per-ID stationary waiting time in video time and counts queue-region occupancy."""

    def __init__(self, stationary_speed_px_s=8.0, queue_distance_threshold=20.0, occlusion_grace_s=1.5):
        self.stationary_speed_px_s = float(stationary_speed_px_s)
        self.queue_distance_threshold = float(queue_distance_threshold)
        self.occlusion_grace_s = float(occlusion_grace_s)
        self.tracks = {}

    def update_tracks(
        self,
        detections,
        video_time_s,
        fps,
        lane_mapper,
        frame_shape,
        sample_interval_s=None,
    ):
        """Update per-track pixel speeds and video-time waiting durations across sampled frames."""
        dt_floor = 1.0 / max(float(fps), 1.0)
        grace_s = self.occlusion_grace_s
        if sample_interval_s is not None:
            grace_s = max(grace_s, 1.5 * float(sample_interval_s))

        seen = set()
        for det in detections:
            track_id = det.get("vehicle_id")
            if track_id is None:
                point = (det["bounding_box"][0] + det["bounding_box"][2]) / 2.0, det["bounding_box"][3]
                lane_id = det.get("lane_id")
                det.update(
                    speed_px_s=None,
                    wait_time_s=0.0,
                    total_wait_s=0.0,
                    stationary=False,
                    in_queue=(
                        lane_mapper.in_queue_region(lane_id, point, frame_shape)
                        if lane_id and lane_id != "unassigned"
                        else False
                    ),
                )
                continue

            track_id = int(track_id)
            seen.add(track_id)
            x1, y1, x2, y2 = det["bounding_box"]
            centroid = ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)
            point = ((float(x1) + float(x2)) / 2.0, float(y2))
            lane_id = det.get("lane_id")
            in_queue = (
                lane_mapper.in_queue_region(lane_id, point, frame_shape)
                if lane_id and lane_id != "unassigned"
                else False
            )

            state = self.tracks.get(track_id)
            if state is None:
                # First observation has no prior position to compute velocity; record candidate wait start.
                state = {
                    "centroid": centroid,
                    "time": float(video_time_s),
                    "last_seen": float(video_time_s),
                    "stationary_since": float(video_time_s),
                    "total_wait_s": 0.0,
                    "speed_px_s": None,
                }
                self.tracks[track_id] = state
                det.update(
                    speed_px_s=None,
                    stationary=False,
                    wait_time_s=0.0,
                    total_wait_s=0.0,
                    in_queue=in_queue,
                )
                continue

            elapsed = max(float(video_time_s) - state["time"], dt_floor)
            speed = math.dist(centroid, state["centroid"]) / elapsed

            # A track returning within the grace window retains its active wait across brief occlusion.
            if float(video_time_s) - state["last_seen"] > grace_s:
                if state["stationary_since"] is not None:
                    state["total_wait_s"] += max(0.0, state["last_seen"] - state["stationary_since"])
                state["stationary_since"] = None

            stationary = speed <= self.stationary_speed_px_s
            if stationary and state["stationary_since"] is None:
                state["stationary_since"] = float(video_time_s)
            elif not stationary and state["stationary_since"] is not None:
                state["total_wait_s"] += max(0.0, state["last_seen"] - state["stationary_since"])
                state["stationary_since"] = None

            wait = (
                max(0.0, float(video_time_s) - state["stationary_since"])
                if state["stationary_since"] is not None
                else 0.0
            )
            state.update(
                centroid=centroid,
                time=float(video_time_s),
                last_seen=float(video_time_s),
                speed_px_s=speed,
            )
            det.update(
                speed_px_s=speed,
                stationary=stationary,
                wait_time_s=wait,
                total_wait_s=state["total_wait_s"] + wait,
                in_queue=in_queue,
            )

        # Keep missing tracks briefly for occlusion recovery; close active waits on expiry.
        expired = []
        for track_id, state in self.tracks.items():
            if track_id not in seen and float(video_time_s) - state["last_seen"] > grace_s:
                if state["stationary_since"] is not None:
                    state["total_wait_s"] += max(0.0, state["last_seen"] - state["stationary_since"])
                expired.append(track_id)
        for track_id in expired:
            del self.tracks[track_id]

    def estimate_queue_length(self, detections):
        """Aggregate per-lane queue-region occupancy and waiting-time metrics."""
        stats = {}
        lane_waits = {}
        for det in detections:
            lane = det.get("lane_id")
            if not lane or lane == "unassigned":
                continue
            row = stats.setdefault(
                lane,
                {
                    "queue_length": 0,
                    "avg_wait_time": 0.0,
                    "max_wait_time": 0.0,
                    "total_wait_time": 0.0,
                    "stopped_vehicles": 0,
                },
            )
            wait = float(det.get("wait_time_s", 0.0))
            if det.get("stationary"):
                row["stopped_vehicles"] += 1
            if det.get("in_queue"):
                row["queue_length"] += 1
            lane_waits.setdefault(lane, []).append(wait)
            row["max_wait_time"] = max(row["max_wait_time"], wait)
            row["total_wait_time"] += float(det.get("total_wait_s", wait))
        for lane, row in stats.items():
            waits = lane_waits.get(lane, [])
            row["avg_wait_time"] = sum(waits) / len(waits) if waits else 0.0
        return stats
