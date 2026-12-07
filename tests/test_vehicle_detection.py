"""Synthetic-only unit tests for tiled vehicle detection and frame association."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from src.detection.vehicle_detector import (
    VehicleDetector,
    _TileTrackAssociator,
    generate_tiles,
    suppress_duplicate_boxes,
    tile_box_to_frame,
)


class _Box:
    def __init__(self, xyxy, confidence=0.8, class_id=0):
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.conf = torch.tensor([confidence], dtype=torch.float32)
        self.cls = torch.tensor([class_id], dtype=torch.float32)


class _SyntheticTiledModel:
    names = {0: "car"}

    def __init__(self):
        self.calls = 0
        self.kwargs = []
        self.crop_shapes = []
        self.predict_batch_sizes = []

    def predict(self, crops, **kwargs):
        self.predict_batch_sizes.append(len(crops))
        results = []
        for crop in crops:
            self.kwargs.append(kwargs)
            self.crop_shapes.append(crop.shape[:2])
            self.calls += 1
            # Two adjacent synthetic crops produce the same full-frame car box.
            xyxy = [90, 20, 110, 40] if self.calls % 2 else [10, 20, 30, 40]
            results.append(SimpleNamespace(boxes=[_Box(xyxy)]))
        return results


class TiledVehicleDetectionTests(unittest.TestCase):
    def test_rotated_detection_pass_runs_every_other_frame(self):
        detector = VehicleDetector(
            model_path="synthetic.pt",
            model_instance=_SyntheticTiledModel(),
            inference_mode="tiled",
            multi_orientation=True,
        )
        rotations = []

        def record_pass(_image, _shape, rotate_90_cw=False):
            rotations.append(rotate_90_cw)
            return []

        detector._predict_tiled_pass = record_pass
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        detector._detect_tiled(frame)
        detector._detect_tiled(frame)
        detector._detect_tiled(frame)
        self.assertEqual(rotations, [False, True, False, False, True])

    def test_tile_grid_overlaps_and_covers_frame_edges(self):
        tiles = generate_tiles(250, 140, 120, 0.25)
        self.assertEqual(tiles[0], (0, 0, 120, 120))
        self.assertEqual(tiles[-1], (130, 20, 250, 140))
        self.assertTrue(any(left[2] > right[0] for left, right in zip(tiles, tiles[1:])))
        self.assertEqual(generate_tiles(80, 60, 120, 0.25), [(0, 0, 80, 60)])

    def test_crop_box_coordinates_are_translated_and_clipped(self):
        converted = tile_box_to_frame([-5, 10, 40, 70], (100, 50), (100, 160, 3))
        self.assertEqual(converted, [95.0, 60.0, 140.0, 100.0])

    def test_duplicate_suppression_keeps_best_same_class_box(self):
        rows = [
            {"vehicle_type": "car", "confidence": 0.6, "bounding_box": [10, 10, 30, 30]},
            {"vehicle_type": "car", "confidence": 0.9, "bounding_box": [11, 10, 31, 30]},
            {"vehicle_type": "truck", "confidence": 0.7, "bounding_box": [70, 10, 90, 30]},
        ]
        kept = suppress_duplicate_boxes(rows)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0]["confidence"], 0.9)
        self.assertEqual({row["vehicle_type"] for row in kept}, {"car", "truck"})

    def test_cross_class_duplicate_from_adjacent_tiles_is_not_counted_twice(self):
        rows = [
            {"vehicle_type": "car", "confidence": 0.7, "bounding_box": [10, 10, 40, 30]},
            {"vehicle_type": "truck", "confidence": 0.8, "bounding_box": [11, 10, 41, 30]},
        ]
        kept = suppress_duplicate_boxes(rows)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["vehicle_type"], "truck")

    def test_large_group_box_does_not_suppress_smaller_overlapping_vehicle(self):
        rows = [
            {"vehicle_type": "car", "confidence": 0.9, "bounding_box": [0, 0, 200, 200]},
            {"vehicle_type": "car", "confidence": 0.8, "bounding_box": [50, 50, 70, 70]},
        ]
        self.assertEqual(len(suppress_duplicate_boxes(rows)), 2)

    def test_ids_persist_when_detection_moves_between_tiles(self):
        associator = _TileTrackAssociator(max_lost=2)
        first = associator.update(
            [{"vehicle_type": "car", "bounding_box": [90, 20, 110, 40], "confidence": 0.8}]
        )
        moved = associator.update(
            [{"vehicle_type": "car", "bounding_box": [105, 20, 125, 40], "confidence": 0.8}]
        )
        self.assertEqual(first[0]["vehicle_id"], moved[0]["vehicle_id"])
        self.assertEqual(moved[0]["vehicle_id"], 1)

    def test_large_false_box_does_not_steal_a_small_vehicle_track(self):
        associator = _TileTrackAssociator(max_lost=2)
        first = associator.update(
            [{"vehicle_type": "car", "bounding_box": [580, 1280, 700, 1340], "confidence": 0.8}]
        )
        next_frame = associator.update(
            [{"vehicle_type": "car", "bounding_box": [100, 900, 700, 1320], "confidence": 0.8}]
        )
        self.assertNotEqual(first[0]["vehicle_id"], next_frame[0]["vehicle_id"])

    def test_tiled_detector_merges_overlap_and_keeps_id_on_next_frame(self):
        model = _SyntheticTiledModel()
        detector = VehicleDetector(
            model_path="synthetic.pt",
            confidence=0.2,
            imgsz=640,
            model_instance=model,
            inference_mode="tiled",
            tile_size=120,
            tile_overlap=0.25,
        )
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        first = detector.detect(frame)
        second = detector.detect(frame)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(first[0]["bounding_box"], [90.0, 20.0, 110.0, 40.0])
        self.assertEqual(first[0]["raw_label"], "car")
        self.assertAlmostEqual(first[0]["confidence"], 0.8, places=5)
        self.assertEqual(first[0]["vehicle_id"], second[0]["vehicle_id"])
        self.assertTrue(all(call["conf"] == 0.2 for call in model.kwargs))
        self.assertTrue(all(call["imgsz"] == 640 for call in model.kwargs))
        self.assertEqual(model.crop_shapes[:2], [(100, 120), (100, 120)])
        self.assertEqual(model.predict_batch_sizes, [2, 2])


if __name__ == "__main__":
    unittest.main()
