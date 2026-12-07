"""Map vehicle bottom-centres to non-overlapping configured lane and queue polygons."""
import cv2
import numpy as np


class LaneMapper:
    """Assigns detections to configured lane polygons and stop-line queue polygons."""

    def __init__(self, lanes_config=None):
        self.lanes = lanes_config or []

    @staticmethod
    def _parse_polygon(poly):
        if not isinstance(poly, (list, tuple, np.ndarray)) or len(poly) < 3:
            raise ValueError(f"Polygon must have at least 3 [x, y] vertices, got {poly!r}.")
        rows = []
        for vertex in poly:
            if not isinstance(vertex, (list, tuple, np.ndarray)) or len(vertex) != 2:
                raise ValueError(f"Each polygon vertex must be a [x, y] pair, got {vertex!r}.")
            try:
                x = float(vertex[0])
                y = float(vertex[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Polygon coordinates must be numeric, got {vertex!r}.") from exc
            if not (np.isfinite(x) and np.isfinite(y)):
                raise ValueError(f"Polygon coordinates must be finite, got {vertex!r}.")
            rows.append([x, y])
        return np.asarray(rows, dtype=float)

    @classmethod
    def _scaled_polygon(cls, poly, width, height, pixel_coords=False):
        pts = cls._parse_polygon(poly)
        if not pixel_coords and np.nanmin(pts) >= 0.0 and np.nanmax(pts) <= 1.0:
            pts = pts.copy()
            pts[:, 0] *= float(width)
            pts[:, 1] *= float(height)
        return pts

    def _polygon_for_test(self, lane, key, frame_shape):
        poly = lane[key]
        pixel_coords = bool(lane.get("_pixel_coords"))
        if frame_shape is not None:
            pts = self._scaled_polygon(poly, frame_shape[1], frame_shape[0], pixel_coords=pixel_coords)
        else:
            pts = self._parse_polygon(poly)
        return pts.astype(np.float32)

    def assign_vehicle_to_lane(self, vehicle_bbox, frame_shape=None):
        """Assign a vehicle bbox using its bottom-centre point; returns ('unassigned', 0.0) if outside all polygons."""
        x1, _, x2, y2 = vehicle_bbox
        point = ((float(x1) + float(x2)) / 2.0, float(y2))
        for lane in self.lanes:
            poly = self._polygon_for_test(lane, "polygon", frame_shape)
            if cv2.pointPolygonTest(poly, point, False) >= 0:
                return lane["id"], self._distance_to_queue_region(point, lane, frame_shape)
        return "unassigned", 0.0

    def _distance_to_queue_region(self, point, lane, frame_shape):
        if not lane.get("queue_polygon"):
            return float("inf")
        poly = self._polygon_for_test(lane, "queue_polygon", frame_shape)
        return 0.0 if cv2.pointPolygonTest(poly, point, False) >= 0 else 1.0

    def in_queue_region(self, lane_id, point, frame_shape=None):
        """Return True when point falls inside the configured stop-line queue polygon for lane_id."""
        lane = next((item for item in self.lanes if item["id"] == lane_id), None)
        if not lane or not lane.get("queue_polygon"):
            return False
        poly = self._polygon_for_test(lane, "queue_polygon", frame_shape)
        return cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False) >= 0

    @staticmethod
    def _polygon_area(pts):
        x = pts[:, 0]
        y = pts[:, 1]
        return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @classmethod
    def validate_lanes(cls, lanes_config, frame_shape=None, normalized_only=False):
        """Validate lane IDs, coordinates, area, pairwise overlap, and queue containment."""
        issues = []
        if not lanes_config:
            issues.append("No lanes are configured.")
            return issues

        seen_ids = set()
        grid_h, grid_w = (frame_shape[0], frame_shape[1]) if frame_shape else (1000, 1000)
        lane_masks = []
        kernel = np.ones((3, 3), dtype=np.uint8)

        for idx, lane in enumerate(lanes_config):
            lane_id = str(lane.get("id", "")).strip()
            if not lane_id:
                issues.append(f"Lane at index {idx} is missing a non-empty 'id'.")
                lane_id = f"#{idx}"
            elif lane_id in seen_ids:
                issues.append(f"Duplicate lane ID '{lane_id}'.")
            seen_ids.add(lane_id)

            try:
                raw_pts = cls._parse_polygon(lane.get("polygon", []))
                if float(raw_pts.min()) < 0.0:
                    raise ValueError("coordinates cannot be negative.")
                if normalized_only and float(raw_pts.max()) > 1.0:
                    raise ValueError("normalized coordinates must be within [0.0, 1.0].")
                pts = cls._scaled_polygon(raw_pts, grid_w, grid_h)
                if cls._polygon_area(pts) <= 1e-3:
                    issues.append(f"Lane '{lane_id}' polygon has zero area.")
                    continue
                mask = np.zeros((grid_h, grid_w), dtype=np.uint8)
                cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
                if int(mask.sum()) == 0:
                    issues.append(f"Lane '{lane_id}' polygon has zero area.")
                    continue
                eroded = cv2.erode(mask, kernel, iterations=1)
                lane_masks.append((lane_id, mask, eroded))
            except ValueError as exc:
                issues.append(f"Lane '{lane_id}': {exc}")
                continue

            q_poly = lane.get("queue_polygon")
            if q_poly is not None:
                try:
                    raw_q = cls._parse_polygon(q_poly)
                    if float(raw_q.min()) < 0.0:
                        raise ValueError("coordinates cannot be negative.")
                    if normalized_only and float(raw_q.max()) > 1.0:
                        raise ValueError("normalized coordinates must be within [0.0, 1.0].")
                    q_pts = cls._scaled_polygon(raw_q, grid_w, grid_h)
                    if cls._polygon_area(q_pts) <= 1e-3:
                        issues.append(f"Lane '{lane_id}' queue_polygon has zero area.")
                        continue
                    q_mask = np.zeros((grid_h, grid_w), dtype=np.uint8)
                    cv2.fillPoly(q_mask, [np.round(q_pts).astype(np.int32)], 1)
                    q_area = int(q_mask.sum())
                    if q_area == 0:
                        issues.append(f"Lane '{lane_id}' queue_polygon has zero area.")
                    else:
                        inside_lane = int(np.logical_and(q_mask > 0, mask > 0).sum())
                        outside_eroded = int(np.logical_and(cv2.erode(q_mask, kernel, iterations=1) > 0, mask == 0).sum())
                        if inside_lane == 0:
                            issues.append(
                                f"Lane '{lane_id}' queue_polygon lies completely outside its lane polygon."
                            )
                        elif outside_eroded > 0:
                            issues.append(
                                f"Lane '{lane_id}' queue_polygon extends outside its lane polygon."
                            )
                except ValueError as exc:
                    issues.append(f"Lane '{lane_id}' queue_polygon: {exc}")

        for i in range(len(lane_masks)):
            id_a, _, eroded_a = lane_masks[i]
            for j in range(i + 1, len(lane_masks)):
                id_b, _, eroded_b = lane_masks[j]
                if np.any(np.logical_and(eroded_a > 0, eroded_b > 0)):
                    issues.append(f"Lane polygons '{id_a}' and '{id_b}' overlap.")
        return issues

    @staticmethod
    def draw_calibration_grid(frame, step=0.1):
        """Draw a 0..1 normalized coordinate grid on frame to assist polygon calibration."""
        h, w = frame.shape[:2]
        out = frame.copy()
        ticks = np.arange(step, 1.0, step)
        for t in ticks:
            x = int(round(t * w))
            y = int(round(t * h))
            cv2.line(out, (x, 0), (x, h), (180, 180, 180), 1)
            cv2.line(out, (0, y), (w, y), (180, 180, 180), 1)
            cv2.putText(out, f"{t:.1f}", (x + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(out, f"{t:.1f}", (8, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        return out

    @staticmethod
    def _draw_label(frame, text, anchor_xy, bg_color, text_color=(255, 255, 255), font_scale=0.6):
        h, w = frame.shape[:2]
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        x = max(4, min(w - tw - 10, int(anchor_xy[0]) - tw // 2))
        y = max(th + 8, min(h - baseline - 4, int(anchor_xy[1])))
        cv2.rectangle(frame, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 2), bg_color, -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 2)

    def draw_lanes(self, frame, show_grid=False):
        """Draw lane polygons in blue and stop-line queue polygons in yellow with clear labels."""
        h, w = frame.shape[:2]
        out = self.draw_calibration_grid(frame) if show_grid else frame
        lane_color = (255, 150, 30)   # BGR -> bright blue
        queue_color = (0, 220, 255)   # BGR -> bright yellow
        for lane in self.lanes:
            pixel_coords = bool(lane.get("_pixel_coords"))
            polygon = np.round(self._scaled_polygon(lane["polygon"], w, h, pixel_coords=pixel_coords)).astype(np.int32)
            cv2.polylines(out, [polygon], True, lane_color, 2)
            center = polygon.mean(axis=0).astype(int)
            self._draw_label(out, str(lane["id"]), center, lane_color, text_color=(255, 255, 255), font_scale=0.6)
            if lane.get("queue_polygon"):
                queue = np.round(
                    self._scaled_polygon(lane["queue_polygon"], w, h, pixel_coords=pixel_coords)
                ).astype(np.int32)
                cv2.polylines(out, [queue], True, queue_color, 2)
                q_center = queue.mean(axis=0).astype(int)
                q_anchor = (q_center[0], q_center[1] + 24 if abs(q_center[1] - center[1]) < 24 else q_center[1])
                self._draw_label(out, f"{lane['id']} Q", q_anchor, queue_color, text_color=(20, 20, 20), font_scale=0.5)
        return out
