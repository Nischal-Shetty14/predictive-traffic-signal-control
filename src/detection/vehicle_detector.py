"""Ultralytics vehicle detection with persistent ByteTrack IDs, trail history, and safe label mapping."""
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


_TILE_INFERENCE_BATCH_SIZE = 8


DEFAULT_LABEL_ALIASES = {
    "car": "car",
    "cars": "car",
    "automobile": "car",
    "auto": "car",
    "sedan": "car",
    "suv": "car",
    "van": "car",
    "minivan": "car",
    "pickup": "car",
    "pickup truck": "truck",
    "taxi": "car",
    "vehicle": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "motor": "motorcycle",
    "scooter": "motorcycle",
    "two wheeler": "motorcycle",
    "bus": "bus",
    "coach": "bus",
    "truck": "truck",
    "lorry": "truck",
    "semi": "truck",
    "trailer": "truck",
    "heavy vehicle": "truck",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "cycle": "bicycle",
}

# BGR colors chosen to stay visually distinct from Lane Blue (255, 150, 30) and Queue Yellow (0, 220, 255).
TRACK_COLOR_PALETTE = (
    (60, 220, 90),    # green
    (20, 140, 255),   # orange
    (210, 80, 240),   # magenta
    (210, 210, 40),   # teal
    (80, 95, 255),    # coral red
    (40, 245, 175),   # lime
    (235, 90, 150),   # purple
    (160, 240, 120),  # mint
)
UNTRACKED_COLOR = (195, 195, 195)


def color_for_track_id(track_id):
    """Return a consistent BGR color for a numeric tracking ID, or UNTRACKED_COLOR if None."""
    if track_id is None:
        return UNTRACKED_COLOR
    return TRACK_COLOR_PALETTE[int(track_id) % len(TRACK_COLOR_PALETTE)]


class TrackTrailHistory:
    """Maintains bounded recent centroid trails in video time with occlusion grace and expiry."""

    def __init__(self, max_points=15, max_age_s=2.5, occlusion_grace_s=1.5):
        self.max_points = max(1, int(max_points))
        self.max_age_s = max(0.0, float(max_age_s))
        self.occlusion_grace_s = max(0.0, float(occlusion_grace_s))
        self._tracks = {}
        self._last_time_s = None

    def clear(self):
        self._tracks.clear()
        self._last_time_s = None

    def update(self, detections, video_time_s, sample_interval_s=None):
        """Record current tracked centroids, prune aged points, and expire lost tracks."""
        t = float(video_time_s)
        if self._last_time_s is not None and t < self._last_time_s:
            self.clear()
        self._last_time_s = t

        grace_s = self.occlusion_grace_s
        if sample_interval_s is not None:
            grace_s = max(grace_s, 1.5 * float(sample_interval_s))

        seen = set()
        for det in detections:
            track_id = det.get("vehicle_id")
            if track_id is None:
                continue
            tid = int(track_id)
            seen.add(tid)
            x1, y1, x2, y2 = det["bounding_box"]
            cx = (float(x1) + float(x2)) / 2.0
            cy = (float(y1) + float(y2)) / 2.0
            entry = self._tracks.get(tid)
            if entry is None:
                entry = {"points": deque(), "last_seen": t}
                self._tracks[tid] = entry
            entry["points"].append((t, cx, cy))
            entry["last_seen"] = t

        expired = []
        for tid, entry in self._tracks.items():
            pts = entry["points"]
            while pts and (len(pts) > self.max_points or (self.max_age_s > 0 and t - pts[0][0] > self.max_age_s)):
                pts.popleft()
            if tid not in seen and (t - entry["last_seen"] > grace_s or not pts):
                expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

    def get_trail(self, track_id):
        """Return list of (x, y) centroid tuples for an active track ID, or [] if absent/None."""
        if track_id is None:
            return []
        entry = self._tracks.get(int(track_id))
        if not entry:
            return []
        return [(cx, cy) for _, cx, cy in entry["points"]]

    @property
    def active_track_ids(self):
        return sorted(self._tracks)


def _normalize_label(label):
    return " ".join(str(label).strip().lower().replace("_", " ").replace("-", " ").split())


def normalize_model_names(model_names):
    """Normalize Ultralytics model.names (dict or sequence) into {int: str}."""
    if isinstance(model_names, dict):
        return {int(k): str(v) for k, v in model_names.items()}
    if isinstance(model_names, (list, tuple)):
        return {int(i): str(v) for i, v in enumerate(model_names)}
    return {}


def generate_tiles(frame_width, frame_height, tile_size, overlap):
    """Return overlapping (x1, y1, x2, y2) windows covering a frame."""
    width, height, size = int(frame_width), int(frame_height), int(tile_size)
    overlap = float(overlap)
    if width <= 0 or height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    if size < 32:
        raise ValueError(f"detection.tile_size must be >= 32, got {size}.")
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"detection.tile_overlap must be in [0, 1), got {overlap}.")

    def starts(length):
        span = min(size, length)
        final_start = length - span
        step = max(1, int(round(size * (1.0 - overlap))))
        positions = list(range(0, final_start + 1, step))
        if not positions or positions[-1] != final_start:
            positions.append(final_start)
        return [(start, start + span) for start in positions]

    return [
        (x1, y1, x2, y2)
        for y1, y2 in starts(height)
        for x1, x2 in starts(width)
    ]


def tile_box_to_frame(box, tile_origin, frame_shape):
    """Translate a crop-local xyxy box into clipped full-frame coordinates."""
    x_offset, y_offset = tile_origin
    frame_height, frame_width = frame_shape[:2]
    x1, y1, x2, y2 = map(float, box)
    return [
        max(0.0, min(float(frame_width), x1 + x_offset)),
        max(0.0, min(float(frame_height), y1 + y_offset)),
        max(0.0, min(float(frame_width), x2 + x_offset)),
        max(0.0, min(float(frame_height), y2 + y_offset)),
    ]


def _box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def suppress_duplicate_boxes(
    detections, iou_threshold=0.5, cross_class_iou_threshold=0.6, containment_threshold=0.85
):
    """Suppress overlapping crop duplicates, including boxes with conflicting class labels."""
    ordered = sorted(detections, key=lambda row: float(row["confidence"]), reverse=True)
    kept = []
    for candidate in ordered:
        x1, y1, x2, y2 = candidate["bounding_box"]
        candidate_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        duplicate = False
        for chosen in kept:
            same_type = candidate.get("vehicle_type") == chosen.get("vehicle_type")
            threshold = iou_threshold if same_type else cross_class_iou_threshold
            if _box_iou(candidate["bounding_box"], chosen["bounding_box"]) >= threshold:
                duplicate = True
                break
            cx1, cy1, cx2, cy2 = chosen["bounding_box"]
            intersection = max(0.0, min(x2, cx2) - max(x1, cx1)) * max(
                0.0, min(y2, cy2) - max(y1, cy1)
            )
            chosen_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
            smaller_area = min(candidate_area, chosen_area)
            area_ratio = (
                max(candidate_area, chosen_area) / smaller_area if smaller_area else float("inf")
            )
            if (
                smaller_area
                and same_type
                and area_ratio <= 4.0
                and intersection / smaller_area >= containment_threshold
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


class _TileTrackAssociator:
    """Associate merged tiled detections in full-frame coordinates across processed frames."""

    def __init__(self, max_lost=30):
        self.max_lost = max(0, int(max_lost))
        self._tracks = {}
        self._next_id = 1

    def update(self, detections):
        candidates = []
        for track_id, track in self._tracks.items():
            for index, detection in enumerate(detections):
                if detection["vehicle_type"] != track["vehicle_type"]:
                    continue
                previous = track["bounding_box"]
                current = detection["bounding_box"]
                px = (previous[0] + previous[2]) / 2.0
                py = (previous[1] + previous[3]) / 2.0
                cx = (current[0] + current[2]) / 2.0
                cy = (current[1] + current[3]) / 2.0
                distance = float(np.hypot(cx - px, cy - py))
                previous_diagonal = float(
                    np.hypot(previous[2] - previous[0], previous[3] - previous[1])
                )
                current_diagonal = float(
                    np.hypot(current[2] - current[0], current[3] - current[1])
                )
                min_diagonal = min(
                    previous_diagonal,
                    current_diagonal,
                )
                overlap = _box_iou(previous, current)
                previous_area = max(0.0, previous[2] - previous[0]) * max(
                    0.0, previous[3] - previous[1]
                )
                current_area = max(0.0, current[2] - current[0]) * max(
                    0.0, current[3] - current[1]
                )
                smaller_area = min(previous_area, current_area)
                area_ratio = (
                    max(previous_area, current_area) / smaller_area
                    if smaller_area
                    else float("inf")
                )
                distance_limit = max(24.0, 1.5 * min_diagonal)
                if area_ratio <= 4.0 and (overlap >= 0.05 or distance <= distance_limit):
                    candidates.append((distance / max(distance_limit, 1.0) - overlap, track_id, index))

        used_tracks = set()
        used_detections = set()
        for _, track_id, index in sorted(candidates):
            if track_id in used_tracks or index in used_detections:
                continue
            detections[index]["vehicle_id"] = track_id
            self._tracks[track_id]["bounding_box"] = detections[index]["bounding_box"]
            self._tracks[track_id]["missed"] = 0
            used_tracks.add(track_id)
            used_detections.add(index)

        for track_id in list(self._tracks):
            if track_id not in used_tracks:
                self._tracks[track_id]["missed"] += 1
                if self._tracks[track_id]["missed"] > self.max_lost:
                    del self._tracks[track_id]

        for index, detection in enumerate(detections):
            if index in used_detections:
                continue
            track_id = self._next_id
            self._next_id += 1
            detection["vehicle_id"] = track_id
            self._tracks[track_id] = {
                "vehicle_type": detection["vehicle_type"],
                "bounding_box": detection["bounding_box"],
                "missed": 0,
            }
        return detections


def resolve_class_mapping(model_names, class_mapping=None, model_path="model"):
    """Resolve {class_id: canonical_vehicle_type} safely from model labels or explicit mapping."""
    names_by_id = normalize_model_names(model_names)
    if not names_by_id:
        raise ValueError(
            f"Loaded YOLO model '{model_path}' does not expose class labels (model.names is empty)."
        )

    if class_mapping:
        if not isinstance(class_mapping, dict):
            raise ValueError("detection.class_mapping must be a dictionary of {class_id_or_label: vehicle_type}.")
        norm_to_ids = {}
        for cid, raw_name in names_by_id.items():
            norm_to_ids.setdefault(_normalize_label(raw_name), []).append(cid)

        resolved = {}
        for key, target in class_mapping.items():
            if target is None or target is False or str(target).strip() == "":
                continue
            target_type = _normalize_label(target)
            key_str = str(key).strip()
            if isinstance(key, int) or key_str.isdigit():
                cid = int(key_str)
                if cid not in names_by_id:
                    raise ValueError(
                        f"Configured class ID {cid} in detection.class_mapping is not present in '{model_path}' "
                        f"labels {names_by_id}."
                    )
                resolved[cid] = target_type
            else:
                matched_ids = norm_to_ids.get(_normalize_label(key_str))
                if not matched_ids:
                    raise ValueError(
                        f"Configured label '{key}' in detection.class_mapping was not found in '{model_path}' "
                        f"labels {names_by_id}."
                    )
                for cid in matched_ids:
                    resolved[cid] = target_type
        if not resolved:
            raise ValueError(
                f"Configured detection.class_mapping for '{model_path}' produced no active vehicle classes."
            )
        return resolved

    resolved = {}
    for cid, raw_name in names_by_id.items():
        canonical = DEFAULT_LABEL_ALIASES.get(_normalize_label(raw_name))
        if canonical:
            resolved[cid] = canonical

    if not resolved:
        raise ValueError(
            f"Model '{model_path}' labels {names_by_id} do not match any default vehicle classes "
            f"(car, motorcycle, bus, truck, bicycle, van, etc.). Configure detection.class_mapping in config.yaml "
            "or supply compatible vehicle weights."
        )
    return resolved


def _draw_dashed_rect(frame, pt1, pt2, color, thickness=2, dash_len=10):
    x1, y1 = pt1
    x2, y2 = pt2
    for (sx, sy), (ex, ey) in (
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ):
        dx, dy = ex - sx, ey - sy
        dist = float(np.hypot(dx, dy))
        if dist < 1.0:
            continue
        steps = max(1, int(dist // dash_len))
        for i in range(0, steps, 2):
            t0 = i / steps
            t1 = min(1.0, (i + 1) / steps)
            p0 = (int(round(sx + dx * t0)), int(round(sy + dy * t0)))
            p1 = (int(round(sx + dx * t1)), int(round(sy + dy * t1)))
            cv2.line(frame, p0, p1, color, thickness)


class VehicleDetector:
    """Run full-frame YOLO tracking or merged tiled inference with persistent IDs."""

    def __init__(
        self,
        model_path="models/yolov8n.pt",
        confidence=0.25,
        tracker="bytetrack.yaml",
        imgsz=1280,
        class_mapping=None,
        overhead_model_path=None,
        model_instance=None,
        inference_mode="full_frame",
        tile_size=1280,
        tile_overlap=0.25,
        tile_tracker_buffer=30,
        multi_orientation=False,
    ):
        chosen_path = overhead_model_path or model_path
        if not chosen_path:
            raise FileNotFoundError(
                "No YOLO model path configured. Set detection.model_path or detection.overhead_model_path in config.yaml."
            )
        self.model_path = str(chosen_path)
        self.using_overhead_model = bool(overhead_model_path)
        self.confidence = float(confidence)
        if not (0.0 < self.confidence <= 1.0):
            raise ValueError(f"detection.confidence must be in (0, 1], got {self.confidence}.")
        self.imgsz = int(imgsz) if imgsz is not None else 1280
        if self.imgsz < 32:
            raise ValueError(f"detection.imgsz must be >= 32, got {self.imgsz}.")
        self.tracker = tracker
        self.inference_mode = str(inference_mode).strip().lower()
        if self.inference_mode not in {"full_frame", "tiled"}:
            raise ValueError(
                f"detection.inference_mode must be 'full_frame' or 'tiled', got {inference_mode!r}."
            )
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.tile_tracker_buffer = int(tile_tracker_buffer)
        self.multi_orientation = bool(multi_orientation)
        if self.tile_size < 32:
            raise ValueError(f"detection.tile_size must be >= 32, got {self.tile_size}.")
        if not 0.0 <= self.tile_overlap < 1.0:
            raise ValueError(f"detection.tile_overlap must be in [0, 1), got {self.tile_overlap}.")
        if self.tile_tracker_buffer < 0:
            raise ValueError(
                f"detection.tile_tracker_buffer must be >= 0, got {self.tile_tracker_buffer}."
            )

        if model_instance is not None:
            self.model = model_instance
        else:
            if not Path(self.model_path).is_file():
                label = "Overhead YOLO weights" if self.using_overhead_model else "YOLO weights"
                raise FileNotFoundError(
                    f"{label} not found: {self.model_path}. Supply a valid Ultralytics .pt file or update "
                    "detection.model_path / detection.overhead_model_path in config.yaml."
                )
            try:
                self.model = YOLO(self.model_path)
            except Exception as exc:
                raise RuntimeError(f"Failed to load YOLO model '{self.model_path}': {exc}") from exc

        self.model_names = normalize_model_names(getattr(self.model, "names", {}))
        self.class_id_to_type = resolve_class_mapping(
            self.model_names, class_mapping=class_mapping, model_path=self.model_path
        )
        self.target_class_ids = sorted(self.class_id_to_type)
        self._tile_tracker = _TileTrackAssociator(max_lost=self.tile_tracker_buffer)
        self._tiled_frame_index = 0

    def detect(self, frame):
        if self.inference_mode == "tiled":
            return self._detect_tiled(frame)

        results = self.model.track(
            frame,
            conf=self.confidence,
            imgsz=self.imgsz,
            persist=True,
            tracker=self.tracker,
            classes=self.target_class_ids,
            verbose=False,
        )
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                vehicle_type = self.class_id_to_type.get(cls_id)
                if not vehicle_type:
                    continue
                track_id = int(box.id[0].item()) if box.id is not None else None
                detections.append(
                    {
                        "vehicle_id": track_id,
                        "vehicle_type": vehicle_type,
                        "raw_label": self.model_names.get(cls_id, vehicle_type),
                        "bounding_box": box.xyxy[0].cpu().tolist(),
                        "confidence": float(box.conf[0].item()),
                    }
                )
        return detections

    def _predict_tiled_pass(self, image, frame_shape, rotate_90_cw=False):
        src_img = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE) if rotate_90_cw else image
        orig_h, orig_w = frame_shape[:2]
        src_h, src_w = src_img.shape[:2]
        detections = []
        tiles = generate_tiles(src_w, src_h, self.tile_size, self.tile_overlap)
        for start in range(0, len(tiles), _TILE_INFERENCE_BATCH_SIZE):
            batch_tiles = tiles[start : start + _TILE_INFERENCE_BATCH_SIZE]
            crops = [src_img[y1:y2, x1:x2] for x1, y1, x2, y2 in batch_tiles]
            results = self.model.predict(
                crops,
                conf=self.confidence,
                imgsz=self.imgsz,
                classes=self.target_class_ids,
                verbose=False,
            )
            if len(results) != len(batch_tiles):
                raise RuntimeError(
                    f"YOLO returned {len(results)} results for {len(batch_tiles)} tile crops."
                )
            for (x1, y1, _, _), result in zip(batch_tiles, results):
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    vehicle_type = self.class_id_to_type.get(class_id)
                    if not vehicle_type:
                        continue
                    mapped = tile_box_to_frame(box.xyxy[0].cpu().tolist(), (x1, y1), src_img.shape)
                    if rotate_90_cw:
                        rx1, ry1, rx2, ry2 = mapped
                        mapped = [
                            max(0.0, min(float(orig_w), ry1)),
                            max(0.0, min(float(orig_h), orig_h - rx2)),
                            max(0.0, min(float(orig_w), ry2)),
                            max(0.0, min(float(orig_h), orig_h - rx1)),
                        ]
                    detections.append(
                        {
                            "vehicle_id": None,
                            "vehicle_type": vehicle_type,
                            "raw_label": self.model_names.get(class_id, vehicle_type),
                            "bounding_box": mapped,
                            "confidence": float(box.conf[0].item()),
                        }
                    )
        return detections

    def _detect_tiled(self, frame):
        self._tiled_frame_index += 1
        detections = self._predict_tiled_pass(frame, frame.shape, rotate_90_cw=False)
        # Rotation is expensive, so supplement every other analyzed frame. The
        # global associator keeps IDs alive between those richer detection passes.
        if self.multi_orientation and self._tiled_frame_index % 2 == 1:
            detections.extend(self._predict_tiled_pass(frame, frame.shape, rotate_90_cw=True))
        merged = suppress_duplicate_boxes(detections)
        # At very low confidence the COCO model sometimes calls a whole cluster of
        # adjacent aerial cars one giant truck/bus. Keep low-confidence small cars,
        # but drop these implausibly large group boxes in tiled overhead inference.
        frame_area = max(1.0, float(frame.shape[0] * frame.shape[1]))
        merged = [
            det for det in merged
            if (
                (float(det["bounding_box"][2]) - float(det["bounding_box"][0]))
                * (float(det["bounding_box"][3]) - float(det["bounding_box"][1]))
                <= frame_area * 0.006
                or float(det["confidence"]) >= 0.12
            )
        ]
        return self._tile_tracker.update(merged)

    @staticmethod
    def draw_legend(frame):
        """Draw a compact visual key distinguishing lane polygons, queue polygons, tracked IDs, and untracked boxes."""
        h, w = frame.shape[:2]
        font_scale = max(0.42, min(0.65, w / 2200.0))
        thick = max(1, int(round(w / 1800.0)))
        items = [
            ("Lane", (255, 150, 30)),
            ("Queue", (0, 220, 255)),
            ("Tracked + trail", TRACK_COLOR_PALETTE[0]),
            ("No ID (untracked)", UNTRACKED_COLOR),
        ]
        pad = 8
        swatch = max(10, int(round(14 * font_scale / 0.5)))
        total_w = pad
        text_sizes = []
        for text, _ in items:
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            text_sizes.append((tw, th))
            total_w += swatch + 6 + tw + 14
        bar_h = max(24, int(max(th for _, th in text_sizes) + 14))
        if total_w > w or bar_h > h:
            return frame

        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (min(w - 8, 8 + total_w), 8 + bar_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, dst=frame)

        x = 8 + pad
        cy = 8 + bar_h // 2
        for (text, color), (tw, th) in zip(items, text_sizes):
            cv2.rectangle(frame, (x, cy - swatch // 2), (x + swatch, cy + swatch // 2), color, -1)
            x += swatch + 6
            cv2.putText(frame, text, (x, cy + th // 2 - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (245, 245, 245), thick)
            x += tw + 14
        return frame

    @staticmethod
    def draw_detections(frame, detections, trail_history=None, draw_legend=False):
        """Draw boxes, class/ID/confidence labels, and optional centroid trails for active tracks."""
        h, w = frame.shape[:2]
        box_thick = max(1, int(round(w / 1280.0 * 1.5)))
        trail_thick = max(1, int(round(w / 1280.0 * 1.5)))
        font_scale = max(0.45, min(0.85, w / 1920.0 * 0.65))
        font_thick = max(1, int(round(w / 1600.0 * 1.4)))
        dot_radius = max(3, int(round(w / 960.0 * 3)))

        for det in detections:
            x1, y1, x2, y2 = map(int, det["bounding_box"])
            track_id = det.get("vehicle_id")
            conf = float(det.get("confidence", 0.0))
            vtype = det.get("vehicle_type", "vehicle")

            if track_id is not None:
                color = color_for_track_id(track_id)
                label = f"{vtype} #{track_id} {conf:.2f}"
                if trail_history is not None:
                    trail = trail_history.get_trail(track_id)
                    if len(trail) >= 2:
                        pts = np.round(np.asarray(trail, dtype=float)).astype(np.int32).reshape(-1, 1, 2)
                        cv2.polylines(frame, [pts], False, color, trail_thick)
                    cx = int(round((x1 + x2) / 2.0))
                    cy = int(round((y1 + y2) / 2.0))
                    cv2.circle(frame, (cx, cy), dot_radius, color, -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick)
            else:
                color = UNTRACKED_COLOR
                label = f"{vtype} [NO ID] {conf:.2f}"
                _draw_dashed_rect(frame, (x1, y1), (x2, y2), color, thickness=box_thick, dash_len=max(6, box_thick * 4))

            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
            lx = max(2, min(w - tw - 6, x1))
            ly = max(th + 6, y1 - 4)
            cv2.rectangle(frame, (lx - 2, ly - th - 4), (lx + tw + 4, ly + baseline + 1), color, -1)
            text_color = (15, 15, 15) if track_id is not None else (20, 20, 20)
            cv2.putText(frame, label, (lx, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, font_thick)

        if draw_legend:
            VehicleDetector.draw_legend(frame)
        return frame
