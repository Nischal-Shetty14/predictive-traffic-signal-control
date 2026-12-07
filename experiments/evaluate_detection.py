"""Compare full-frame and tiled vehicle detection against manually labeled video frames."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.evaluation import match_frame_detections, summarize_detection_counts
from src.detection.vehicle_detector import VehicleDetector
from src.utils.config import Config


def _read_annotations(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Ground-truth file not found: {path}. Create labels with "
            "`python -m experiments.annotate_frames videos/video1.mp4 --frames 0,100,200`."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(
            f"No labeled frames in {path}; recall cannot be calculated from detector output alone."
        )
    for row in frames:
        if not isinstance(row.get("vehicles"), list):
            raise ValueError("Each annotated frame must include a 'vehicles' list (empty is allowed).")
        for vehicle in row["vehicles"]:
            if (
                not isinstance(vehicle.get("class"), str)
                or not isinstance(vehicle.get("bbox"), list)
                or len(vehicle["bbox"]) != 4
            ):
                raise ValueError("Each vehicle must have a string 'class' and xyxy 'bbox' with four values.")
    return frames


def _frame_from_video(video_path, frame_index):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open labeled video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Could not read frame {frame_index} from {video_path}.")
    return frame


def evaluate_mode(annotations, detector):
    totals = {"true_positives": 0, "false_positives": 0, "missed_vehicles": 0}
    for row in annotations:
        video_path = Path(row["video"])
        if not video_path.is_absolute():
            video_path = PROJECT_ROOT / video_path
        if not video_path.is_file():
            raise FileNotFoundError(f"Labeled video does not exist: {video_path}")
        frame = _frame_from_video(video_path, row["frame_index"])
        detections = detector.detect(frame)
        predictions = [
            {"class": detection["vehicle_type"], "bbox": detection["bounding_box"]}
            for detection in detections
        ]
        counts = match_frame_detections(row["vehicles"], predictions)
        for key in totals:
            totals[key] += counts[key]
    return summarize_detection_counts(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--annotations", help="JSON ground-truth file; defaults to evaluation.annotations_path")
    parser.add_argument("--model", help="Override the model weights path")
    parser.add_argument("--confidence", type=float, help="Override the detection confidence threshold")
    parser.add_argument("--imgsz", type=int, help="Override YOLO inference size")
    parser.add_argument("--tile-size", type=int, help="Override tile size")
    parser.add_argument("--tile-overlap", type=float, help="Override fractional tile overlap")
    parser.add_argument("--output", help="JSON report path; defaults to evaluation.report_path")
    args = parser.parse_args()

    config = Config(args.config)
    detection_cfg = config.get("detection", {}) or {}
    evaluation_cfg = config.get("evaluation", {}) or {}
    annotations_path = Path(args.annotations or evaluation_cfg.get(
        "annotations_path", "data/detection_ground_truth.json"
    ))
    if not annotations_path.is_absolute():
        annotations_path = PROJECT_ROOT / annotations_path
    annotations = _read_annotations(annotations_path)

    model_path = (
        args.model
        or detection_cfg.get("overhead_model_path")
        or detection_cfg.get("model_path")
    )
    confidence = (
        float(detection_cfg.get("confidence", 0.15))
        if args.confidence is None
        else args.confidence
    )
    imgsz = int(detection_cfg.get("imgsz", 1920)) if args.imgsz is None else args.imgsz
    tile_size = (
        int(detection_cfg.get("tile_size", 1280))
        if args.tile_size is None
        else args.tile_size
    )
    tile_overlap = (
        float(detection_cfg.get("tile_overlap", 0.25))
        if args.tile_overlap is None
        else args.tile_overlap
    )
    if not model_path:
        raise FileNotFoundError(
            "No detection weights configured. Set detection.model_path or detection.overhead_model_path."
        )

    results = {}
    resolved_class_mapping = None
    for mode in ("full_frame", "tiled"):
        detector = VehicleDetector(
            model_path=model_path,
            confidence=confidence,
            tracker=detection_cfg.get("tracker", "bytetrack.yaml"),
            imgsz=imgsz,
            class_mapping=detection_cfg.get("class_mapping"),
            inference_mode=mode,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            tile_tracker_buffer=detection_cfg.get("tile_tracker_buffer", 30),
        )
        resolved_class_mapping = {
            str(class_id): vehicle_type
            for class_id, vehicle_type in detector.class_id_to_type.items()
        }
        results[mode] = evaluate_mode(annotations, detector)

    ground_truth_count = sum(len(row["vehicles"]) for row in annotations)
    report = {
        "model_path": str(Path(model_path).resolve()),
        "model_sha256": hashlib.sha256(Path(model_path).resolve().read_bytes()).hexdigest(),
        "class_mapping": resolved_class_mapping,
        "confidence": confidence,
        "imgsz": imgsz,
        "tile_size": tile_size,
        "tile_overlap": tile_overlap,
        "ground_truth_frames": len(annotations),
        "ground_truth_vehicles": ground_truth_count,
        "annotations_sha256": hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
        "iou_threshold": 0.5,
        "results": results,
    }

    output_path = Path(args.output or evaluation_cfg.get(
        "report_path", "data/detection_evaluation.json"
    ))
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Model: {report['model_path']}")
    print(
        f"Settings: imgsz={imgsz}, confidence={confidence}, tile_size={tile_size}, "
        f"tile_overlap={tile_overlap}, IoU threshold=0.5"
    )
    print(
        f"Ground truth: {ground_truth_count} vehicles in {len(annotations)} labeled frames "
        f"from {len({row['video'] for row in annotations})} video(s)"
    )
    for mode, metrics in results.items():
        print(
            f"{mode}: TP={metrics['true_positives']} FP={metrics['false_positives']} "
            f"missed={metrics['missed_vehicles']} precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f}"
        )
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()
