"""Synthetic-only tests for manually labeled frame metric calculations."""
import unittest

from src.detection.evaluation import match_frame_detections, summarize_detection_counts


class DetectionEvaluationTests(unittest.TestCase):
    def test_synthetic_boxes_report_true_false_and_missed_counts(self):
        counts = match_frame_detections(
            [
                {"class": "car", "bbox": [0, 0, 20, 20]},
                {"class": "truck", "bbox": [40, 40, 60, 60]},
            ],
            [
                {"class": "car", "bbox": [1, 1, 21, 21]},
                {"class": "car", "bbox": [80, 80, 100, 100]},
            ],
        )
        self.assertEqual(
            counts,
            {"true_positives": 1, "false_positives": 1, "missed_vehicles": 1},
        )
        summary = summarize_detection_counts(counts)
        self.assertAlmostEqual(summary["precision"], 0.5)
        self.assertAlmostEqual(summary["recall"], 0.5)

    def test_recall_is_not_returned_without_ground_truth(self):
        with self.assertRaisesRegex(ValueError, "ground-truth vehicle"):
            summarize_detection_counts(
                {"true_positives": 0, "false_positives": 2, "missed_vehicles": 0}
            )

    def test_class_mismatch_does_not_count_as_true_positive(self):
        counts = match_frame_detections(
            [{"class": "car", "bbox": [0, 0, 10, 10]}],
            [{"class": "truck", "bbox": [0, 0, 10, 10]}],
        )
        self.assertEqual(counts["true_positives"], 0)
        self.assertEqual(counts["false_positives"], 1)
        self.assertEqual(counts["missed_vehicles"], 1)


if __name__ == "__main__":
    unittest.main()
