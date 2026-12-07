"""Unit tests using clearly synthetic geometries, mock models, and synthetic frames (not real traffic results)."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from src.database.db_manager import DBManager
from src.density.density_estimator import DensityEstimator
from src.detection.vehicle_detector import (
    TRACK_COLOR_PALETTE,
    UNTRACKED_COLOR,
    TrackTrailHistory,
    VehicleDetector,
    color_for_track_id,
    resolve_class_mapping,
)
from src.lane_mapping.lane_mapper import LaneMapper
from src.lane_mapping.view_tracker import CameraViewTracker, select_keyframe_lanes
from src.queue.queue_estimator import QueueEstimator
from src.signal_control.signal_optimizer import SignalOptimizer
from src.utils.config import Config


class _SyntheticBox:
    def __init__(self, cls_id, track_id, xyxy, conf):
        import torch

        self.cls = torch.tensor([float(cls_id)])
        self.id = torch.tensor([float(track_id)]) if track_id is not None else None
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.conf = torch.tensor([float(conf)])


class _SyntheticYOLO:
    def __init__(self, names, boxes):
        self.names = names
        self._boxes = boxes
        self.last_kwargs = None

    def track(self, frame, **kwargs):
        self.last_kwargs = kwargs
        return [SimpleNamespace(boxes=self._boxes)]


def _synthetic_textured_frame(width=320, height=180):
    """Build a synthetic static landmark image with crisp corners for camera-motion unit tests."""
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    rng = np.random.default_rng(42)
    for _ in range(90):
        x = int(rng.integers(20, width - 20))
        y = int(rng.integers(20, height - 20))
        r = int(rng.integers(4, 12))
        col = int(rng.integers(140, 250))
        cv2.rectangle(img, (x - r, y - r), (x + r, y + r), (col, col, col), -1)
    return img


class AnalyticsTests(unittest.TestCase):
    def test_custom_overhead_class_mapping_does_not_assume_coco_ids(self):
        # Synthetic custom overhead model labels where class 0 is car and class 1 is bus (unlike COCO).
        custom_names = {0: "car", 1: "bus", 2: "truck", 3: "motor", 4: "pedestrian"}
        resolved = resolve_class_mapping(custom_names)
        self.assertEqual(resolved, {0: "car", 1: "bus", 2: "truck", 3: "motorcycle"})

        synthetic_model = _SyntheticYOLO(
            custom_names,
            [_SyntheticBox(cls_id=0, track_id=12, xyxy=[10, 20, 50, 60], conf=0.81)],
        )
        detector = VehicleDetector(
            model_path="synthetic_overhead.pt",
            confidence=0.2,
            imgsz=1280,
            model_instance=synthetic_model,
        )
        dets = detector.detect(frame=None)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["vehicle_type"], "car")
        self.assertEqual(dets[0]["vehicle_id"], 12)
        self.assertEqual(synthetic_model.last_kwargs["imgsz"], 1280)
        self.assertEqual(synthetic_model.last_kwargs["classes"], [0, 1, 2, 3])

    def test_missing_weights_and_incompatible_labels_raise_clear_errors(self):
        with self.assertRaises(FileNotFoundError):
            VehicleDetector(model_path="models/nonexistent_overhead_weights.pt")

        with self.assertRaises(ValueError):
            resolve_class_mapping({0: "cat", 1: "dog"}, model_path="bad_model.pt")

        with self.assertRaises(ValueError):
            resolve_class_mapping({0: "car"}, class_mapping={5: "car"}, model_path="bad_map.pt")

    def test_polygon_lane_mapping_scaling_and_strict_validation(self):
        lanes = [
            {"id": "A", "polygon": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], "queue_polygon": [[0, 0.8], [0.5, 0.8], [0.5, 1], [0, 1]]},
            {"id": "B", "polygon": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]], "queue_polygon": [[0.5, 0.8], [1, 0.8], [1, 1], [0.5, 1]]},
        ]
        self.assertEqual(LaneMapper.validate_lanes(lanes, normalized_only=True), [])

        mapper = LaneMapper(lanes)
        self.assertEqual(mapper.assign_vehicle_to_lane([100, 100, 300, 700], (1000, 1000, 3))[0], "A")
        self.assertFalse(mapper.in_queue_region("A", (200, 700), (1000, 1000, 3)))
        self.assertTrue(mapper.in_queue_region("A", (200, 900), (1000, 1000, 3)))

        # Point outside configured lane polygons stays unassigned.
        partial_mapper = LaneMapper([{"id": "N1", "polygon": [[0.2, 0.0], [0.4, 0.0], [0.4, 0.2], [0.2, 0.2]]}])
        self.assertEqual(partial_mapper.assign_vehicle_to_lane([700, 500, 800, 600], (1000, 1000, 3))[0], "unassigned")

        # Overlapping lanes
        overlapping = [
            {"id": "L1", "polygon": [[0.0, 0.0], [0.6, 0.0], [0.6, 1.0], [0.0, 1.0]]},
            {"id": "L2", "polygon": [[0.4, 0.0], [1.0, 0.0], [1.0, 1.0], [0.4, 1.0]]},
        ]
        self.assertTrue(any("overlap" in msg.lower() for msg in LaneMapper.validate_lanes(overlapping)))

        # Duplicate lane ID
        dup_id = [
            {"id": "L1", "polygon": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0]]},
            {"id": "L1", "polygon": [[0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]},
        ]
        self.assertTrue(any("duplicate" in msg.lower() for msg in LaneMapper.validate_lanes(dup_id)))

        # Queue region extending outside its parent lane
        queue_outside = [
            {"id": "L1", "polygon": [[0.0, 0.0], [0.4, 0.0], [0.4, 0.5], [0.0, 0.5]],
             "queue_polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.5], [0.2, 0.5]]},
        ]
        self.assertTrue(any("outside" in msg.lower() for msg in LaneMapper.validate_lanes(queue_outside)))

        # Zero area and invalid out-of-range coordinates
        zero_area = [{"id": "Z1", "polygon": [[0.2, 0.2], [0.2, 0.2], [0.2, 0.2]]}]
        self.assertTrue(any("zero area" in msg.lower() for msg in LaneMapper.validate_lanes(zero_area)))
        out_of_range = [{"id": "O1", "polygon": [[0.0, 0.0], [1.5, 0.0], [1.5, 0.5], [0.0, 0.5]]}]
        self.assertTrue(any("[0.0, 1.0]" in msg for msg in LaneMapper.validate_lanes(out_of_range, normalized_only=True)))

    def test_camera_view_tracker_fixed_warning_auto_zoom_and_keyframes(self):
        # Synthetic textured frame zoomed 1.2x around centre.
        base = _synthetic_textured_frame(320, 180)
        h, w = base.shape[:2]
        zoom = 1.2
        mat = np.array([[zoom, 0.0, (1.0 - zoom) * w / 2.0], [0.0, zoom, (1.0 - zoom) * h / 2.0]], dtype=np.float32)
        zoomed = cv2.warpAffine(base, mat, (w, h))

        synthetic_lanes = [
            {"id": "W1", "polygon": [[0.10, 0.30], [0.40, 0.30], [0.40, 0.70], [0.10, 0.70]],
             "queue_polygon": [[0.20, 0.40], [0.40, 0.40], [0.40, 0.70], [0.20, 0.70]]}
        ]

        # Fixed mode warns when camera zooms.
        fixed_tracker = CameraViewTracker(mode="fixed", work_width=320)
        fixed_tracker.update(base)
        fixed_tracker.update(zoomed)
        fixed_summary = fixed_tracker.summary()
        self.assertTrue(fixed_summary["view_changed"])
        self.assertFalse(fixed_summary["alignment_reliable"])
        self.assertTrue(len(fixed_summary["warnings"]) > 0)

        # Auto mode tracks zoom and scales polygons.
        auto_tracker = CameraViewTracker(mode="auto", work_width=320)
        auto_tracker.update(base)
        state = auto_tracker.update(zoomed)
        self.assertAlmostEqual(state["scale"], zoom, delta=0.08)
        transformed, _ = auto_tracker.transform_lanes(synthetic_lanes, base.shape)
        self.assertTrue(transformed[0].get("_pixel_coords"))
        # Scaled polygon width should grow ~1.2x over base width (0.3 * 320 = 96px -> ~115px).
        xs = [pt[0] for pt in transformed[0]["polygon"]]
        self.assertGreater(max(xs) - min(xs), 105.0)

        # Keyframe segment selection
        kfs = [
            {"frame_index": 0, "lanes": [{"id": "K0"}]},
            {"frame_index": 120, "lanes": [{"id": "K120"}]},
        ]
        chosen_0, ref_0 = select_keyframe_lanes(synthetic_lanes, kfs, 50)
        chosen_120, ref_120 = select_keyframe_lanes(synthetic_lanes, kfs, 150)
        self.assertEqual((chosen_0[0]["id"], ref_0), ("K0", 0))
        self.assertEqual((chosen_120[0]["id"], ref_120), ("K120", 120))

    def test_weighted_density_counts(self):
        calc = DensityEstimator({"car": 2, "bus": 3}, {"medium": 3, "high": 6})
        rows = calc.calculate_lane_stats(
            [{"lane_id": "A", "vehicle_type": "car"}, {"lane_id": "A", "vehicle_type": "bus"}],
            ["A", "B"],
        )
        self.assertEqual(rows["A"]["weighted_density"], 5)
        self.assertEqual(rows["A"]["vehicle_count"], 2)
        self.assertEqual(rows["A"]["traffic_condition"], "Medium")
        self.assertEqual(rows["B"]["vehicle_count"], 0)

    def test_queue_requires_queue_region_flag(self):
        estimator = QueueEstimator()
        rows = estimator.estimate_queue_length(
            [
                {"lane_id": "A", "stationary": True, "in_queue": True, "wait_time_s": 4, "total_wait_s": 4},
                {"lane_id": "A", "stationary": False, "in_queue": False, "wait_time_s": 0, "total_wait_s": 2},
            ]
        )
        self.assertEqual(rows["A"]["queue_length"], 1)
        self.assertEqual(rows["A"]["stopped_vehicles"], 1)
        self.assertEqual(rows["A"]["avg_wait_time"], 2)

    def test_video_time_wait_accumulates_with_stride_and_occlusion_grace(self):
        class SyntheticMapper:
            @staticmethod
            def in_queue_region(lane_id, point, frame_shape):
                return True

        estimator = QueueEstimator(stationary_speed_px_s=5.0, occlusion_grace_s=1.5)

        def det(x):
            return {"vehicle_id": 7, "lane_id": "A", "bounding_box": [x, 0, x + 10, 20]}

        first = [det(0)]
        estimator.update_tracks(first, 0.0, 24.0, SyntheticMapper(), (100, 100, 3), sample_interval_s=0.5)
        self.assertFalse(first[0]["stationary"])

        second = [det(0)]
        estimator.update_tracks(second, 1.0, 24.0, SyntheticMapper(), (100, 100, 3), sample_interval_s=0.5)
        self.assertTrue(second[0]["stationary"])
        self.assertAlmostEqual(second[0]["wait_time_s"], 1.0)

        estimator.update_tracks([], 1.5, 24.0, SyntheticMapper(), (100, 100, 3), sample_interval_s=0.5)
        reappeared = [det(0)]
        estimator.update_tracks(reappeared, 2.0, 24.0, SyntheticMapper(), (100, 100, 3), sample_interval_s=0.5)
        self.assertAlmostEqual(reappeared[0]["wait_time_s"], 2.0)

        moving = [det(30)]
        estimator.update_tracks(moving, 3.0, 24.0, SyntheticMapper(), (100, 100, 3), sample_interval_s=0.5)
        self.assertFalse(moving[0]["stationary"])
        self.assertAlmostEqual(moving[0]["total_wait_s"], 2.0)

    def test_starvation_priority_and_green_bounds(self):
        optimizer = SignalOptimizer(
            {
                "min_green": 10,
                "max_green": 30,
                "starvation_threshold_s": 20,
                "weights": {"density": 0.4, "queue": 0.3, "waiting": 0.3},
                "phases": [{"id": "P1", "lanes": ["A"]}, {"id": "P2", "lanes": ["B"]}],
            }
        )
        rec = optimizer.recommend(
            {
                "A": {"weighted_density": 15, "queue_length": 8, "max_wait_time": 1},
                "B": {"weighted_density": 1, "queue_length": 0, "max_wait_time": 25},
            }
        )
        self.assertEqual(rec["phase_id"], "P2")
        self.assertTrue(rec["starvation_warning"])
        self.assertGreaterEqual(rec["green_duration_s"], 10)
        self.assertLessEqual(rec["green_duration_s"], 30)

        ew_only = SignalOptimizer({"min_green": 10, "max_green": 30, "phases": [{"id": "EW", "lanes": ["E1", "W1"]}]})
        rec_ew = ew_only.recommend({"E1": {"weighted_density": 4, "queue_length": 1, "max_wait_time": 3},
                                    "W1": {"weighted_density": 2, "queue_length": 0, "max_wait_time": 0}})
        self.assertEqual(rec_ew["phase_id"], "EW")

    def test_database_persists_profile_and_view_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            db = DBManager(f"sqlite:///{db_path}")
            sid = db.create_session(
                "synthetic.mp4",
                30.0,
                1920,
                1080,
                camera_profile="video2_overhead",
                model_path="models/yolov8n.pt",
                config_snapshot={"imgsz": 1920, "confidence": 0.15},
            )
            dets = [
                {"vehicle_id": 1, "lane_id": "E1", "vehicle_type": "car", "confidence": 0.6, "bounding_box": [1, 2, 3, 4], "wait_time_s": 1.0},
                {"vehicle_id": None, "lane_id": "unassigned", "vehicle_type": "truck", "confidence": 0.4, "bounding_box": [5, 6, 7, 8], "wait_time_s": 0.0},
            ]
            lane_stats = {
                "E1": {"vehicle_count": 1, "car": 1, "motorcycle": 0, "bus": 0, "truck": 0, "bicycle": 0,
                       "weighted_density": 2.0, "queue_length": 1, "stopped_vehicles": 1,
                       "avg_wait_time": 1.0, "max_wait_time": 1.0, "total_wait_time": 1.0, "traffic_condition": "Low"},
            }
            db.save_frame(sid, 0.5, dets, lane_stats, {"phase_id": "EW", "lanes": ["E1"], "priority_score": 0.5, "green_duration_s": 20, "starvation_warning": False, "reason": "Synthetic"}, "EW")
            db.finish_session(sid, "complete", config_snapshot={"imgsz": 1920, "view_summary": {"view_changed": True, "max_scale": 1.5}})

            session = db.get_session(sid)
            self.assertEqual(session["camera_profile"], "video2_overhead")
            self.assertTrue(session["config_snapshot"]["view_summary"]["view_changed"])
            summary = db.get_detection_summary(sid)
            self.assertEqual(summary["total_observations"], 2)
            self.assertEqual(summary["distinct_tracking_ids"], 1)
            self.assertEqual(summary["untracked_observations"], 1)
            self.assertEqual(summary["assigned_observations"], 1)
            self.assertEqual(summary["unassigned_observations"], 1)
            self.assertEqual(summary["class_counts"], {"car": 1, "truck": 1})

    def test_config_resolves_multiple_camera_profiles(self):
        cfg = Config("config.yaml")
        profiles = cfg.list_camera_profiles()
        self.assertEqual(cfg.get("detection.inference_mode"), "tiled")
        self.assertEqual(cfg.get("detection.tile_size"), 1280)
        self.assertEqual(cfg.get("detection.confidence"), 0.02)
        self.assertEqual(cfg.get("detection.imgsz"), 1280)
        self.assertTrue(cfg.get("detection.multi_orientation"))
        self.assertEqual(cfg.get("detection.frame_stride"), 5)
        self.assertIn("video1_overhead", profiles)
        self.assertIn("video2_overhead", profiles)
        pid2, prof2 = cfg.get_camera_profile("video2_overhead")
        self.assertEqual(pid2, "video2_overhead")
        self.assertEqual([l["id"] for l in prof2["lanes"]], ["E1", "W1"])
        self.assertEqual([p["id"] for p in prof2["phases"]], ["EW"])

    def test_track_trail_history_updates_pruning_occlusion_and_missing_ids(self):
        # Synthetic track sequence (not real traffic output).
        history = TrackTrailHistory(max_points=3, max_age_s=2.0, occlusion_grace_s=1.0)
        det_t0 = [
            {"vehicle_id": 5, "vehicle_type": "car", "confidence": 0.75, "bounding_box": [10, 10, 30, 30]},
            {"vehicle_id": None, "vehicle_type": "truck", "confidence": 0.35, "bounding_box": [60, 10, 80, 30]},
        ]
        history.update(det_t0, video_time_s=0.0)
        self.assertEqual(history.active_track_ids, [5])
        self.assertEqual(history.get_trail(5), [(20.0, 20.0)])
        self.assertEqual(history.get_trail(None), [])

        # Add more points; max_points=3 and max_age_s=2.0 prune older centroids.
        for t, x in [(0.5, 20), (1.0, 30), (2.5, 40)]:
            history.update(
                [{"vehicle_id": 5, "vehicle_type": "car", "confidence": 0.8, "bounding_box": [x, 10, x + 20, 30]}],
                video_time_s=t,
            )
        trail = history.get_trail(5)
        self.assertLessEqual(len(trail), 3)
        # At t=2.5, points at t=0.0 and t=0.5 are > 2.0s old except t=0.5 (2.5 - 0.5 = 2.0s).
        self.assertEqual(trail[-1], (50.0, 20.0))

        # Brief occlusion (0.8s <= 1.0s grace) keeps track 5 alive; >1.0s expires it.
        history.update([], video_time_s=3.3)
        self.assertIn(5, history.active_track_ids)
        history.update([], video_time_s=3.6)
        self.assertNotIn(5, history.active_track_ids)
        self.assertEqual(history.get_trail(5), [])

        # Distinct colors for tracked IDs vs untracked detections, distinct from lane blue & queue yellow.
        c5 = color_for_track_id(5)
        self.assertIn(c5, TRACK_COLOR_PALETTE)
        self.assertNotIn(c5, ((255, 150, 30), (0, 220, 255)))
        self.assertEqual(color_for_track_id(None), UNTRACKED_COLOR)

        # Render overlay onto synthetic blank frame without error.
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        history.update(det_t0, video_time_s=4.0)
        annotated = VehicleDetector.draw_detections(frame, det_t0, trail_history=history, draw_legend=True)
        self.assertEqual(annotated.shape, (120, 160, 3))
        self.assertGreater(int(annotated.sum()), 0)

    def test_streamlit_dashboard_renders_in_process(self):
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "dashboard" / "dashboard_app.py"
        at = AppTest.from_file(str(app_path)).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)
        page_choice = next(radio for radio in at.sidebar.radio if radio.label == "Open section")
        page_choice.set_value("Simulation")
        at.run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)
        self.assertTrue(any("Traffic signal what-if simulation" in item.value for item in at.subheader))
        self.assertTrue(any("independent of your videos" in item.value for item in at.warning))
        next(button for button in at.button if button.label == "Run next signal phase").click()
        at.run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)
        self.assertTrue(any("simulated seconds" in item.value for item in at.success))
        overlay_boxes = [cb for cb in at.sidebar.checkbox if "tracking overlay" in cb.label.lower()]
        self.assertEqual(len(overlay_boxes), 1)
        self.assertFalse(overlay_boxes[0].value)
        inference_modes = [box for box in at.sidebar.selectbox if box.label == "Inference mode"]
        self.assertEqual(len(inference_modes), 1)
        self.assertEqual(inference_modes[0].value, "tiled")


if __name__ == "__main__":
    unittest.main()
