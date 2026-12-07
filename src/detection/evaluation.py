"""Ground-truth matching utilities for frame-level vehicle detection evaluation."""


def box_iou(box_a, box_b):
    """Calculate intersection-over-union for xyxy boxes."""
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def match_frame_detections(ground_truth, predictions, iou_threshold=0.5):
    """Greedily match same-class boxes and return TP, FP, and missed-object counts."""
    if not 0.0 < float(iou_threshold) <= 1.0:
        raise ValueError("IoU threshold must be in (0, 1].")

    candidates = []
    for gt_index, gt in enumerate(ground_truth):
        for pred_index, prediction in enumerate(predictions):
            if str(gt["class"]).strip().lower() != str(prediction["class"]).strip().lower():
                continue
            overlap = box_iou(gt["bbox"], prediction["bbox"])
            if overlap >= iou_threshold:
                candidates.append((overlap, gt_index, pred_index))

    matched_gt = set()
    matched_predictions = set()
    for _, gt_index, pred_index in sorted(candidates, reverse=True):
        if gt_index in matched_gt or pred_index in matched_predictions:
            continue
        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)

    true_positives = len(matched_gt)
    false_positives = len(predictions) - len(matched_predictions)
    missed = len(ground_truth) - true_positives
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "missed_vehicles": missed,
    }


def summarize_detection_counts(counts):
    """Calculate precision and recall from accumulated, manually labeled frame counts."""
    ground_truth_count = int(counts["true_positives"]) + int(counts["missed_vehicles"])
    predicted_count = int(counts["true_positives"]) + int(counts["false_positives"])
    if ground_truth_count == 0:
        raise ValueError("Recall requires at least one manually labeled ground-truth vehicle.")
    return {
        **counts,
        "ground_truth_vehicles": ground_truth_count,
        "predictions": predicted_count,
        "precision": (
            float(counts["true_positives"]) / predicted_count if predicted_count else 0.0
        ),
        "recall": float(counts["true_positives"]) / ground_truth_count,
    }
