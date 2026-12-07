"""Interactively label vehicle boxes in selected video frames for detector evaluation."""
import argparse
import json
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("car", "motorcycle", "bus", "truck", "bicycle")


def _read_frame(video_path, frame_index):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Could not read frame {frame_index} from {video_path}.")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Video path, preferably relative to the repository root")
    parser.add_argument("--frames", required=True, help="Comma-separated frame indices to label")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data/detection_ground_truth.json"),
        help="Annotation JSON output path",
    )
    parser.add_argument("--display-width", type=int, default=1280)
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = PROJECT_ROOT / video_path
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    frame_indices = sorted({int(value.strip()) for value in args.frames.split(",") if value.strip()})
    if not frame_indices or frame_indices[0] < 0:
        raise ValueError("--frames must contain one or more non-negative frame indices.")

    try:
        video_label = str(video_path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        video_label = str(video_path.resolve())

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    payload = {"format_version": 1, "frames": []}
    if output_path.is_file():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    frame_rows = {
        (row["video"], int(row["frame_index"])): row
        for row in payload.get("frames", [])
    }

    class_index = 0
    boxes = []
    drag_start = None
    drag_end = None
    current_frame = None
    scale = 1.0
    saved = False

    def on_mouse(event, x, y, _flags, _userdata):
        nonlocal drag_start, drag_end, boxes
        if event == cv2.EVENT_LBUTTONDOWN:
            drag_start = (x, y)
            drag_end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drag_start is not None:
            drag_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag_start is not None:
            drag_end = (x, y)
            x1, x2 = sorted((int(drag_start[0] / scale), int(drag_end[0] / scale)))
            y1, y2 = sorted((int(drag_start[1] / scale), int(drag_end[1] / scale)))
            if x2 > x1 and y2 > y1:
                height, width = current_frame.shape[:2]
                boxes.append(
                    {
                        "class": CLASSES[class_index],
                        "bbox": [
                            max(0, min(width, x1)),
                            max(0, min(height, y1)),
                            max(0, min(width, x2)),
                            max(0, min(height, y2)),
                        ],
                    }
                )
            drag_start = None
            drag_end = None

    window_name = "Vehicle labels"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    try:
        for frame_index in frame_indices:
            current_frame = _read_frame(video_path, frame_index)
            height, width = current_frame.shape[:2]
            scale = min(1.0, args.display_width / width, 900 / height)
            existing = frame_rows.get((video_label, frame_index), {})
            boxes = list(existing.get("vehicles", []))
            while True:
                display = cv2.resize(
                    current_frame,
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                )
                for vehicle in boxes:
                    x1, y1, x2, y2 = [int(round(value * scale)) for value in vehicle["bbox"]]
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    cv2.putText(
                        display,
                        vehicle["class"],
                        (x1, max(18, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 220, 0),
                        2,
                    )
                if drag_start is not None and drag_end is not None:
                    cv2.rectangle(display, drag_start, drag_end, (0, 180, 255), 2)
                instructions = (
                    f"{video_label} frame {frame_index} | class {class_index + 1}: {CLASSES[class_index]} | "
                    "1-5 class, drag box, u undo, n next/save, q save/quit"
                )
                cv2.putText(
                    display,
                    instructions[:150],
                    (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (20, 20, 240),
                    2,
                )
                cv2.imshow(window_name, display)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                    class_index = key - ord("1")
                elif key == ord("u") and boxes:
                    boxes.pop()
                elif key in (ord("n"), ord("q")):
                    frame_rows[(video_label, frame_index)] = {
                        "video": video_label,
                        "frame_index": frame_index,
                        "vehicles": boxes,
                    }
                    saved = True
                    break
                elif key == 27:
                    break
            if key == ord("q") or key == 27:
                break
    finally:
        cv2.destroyAllWindows()

    if saved:
        payload["format_version"] = 1
        payload["frames"] = [
            frame_rows[key]
            for key in sorted(frame_rows, key=lambda item: (item[0], item[1]))
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(payload['frames'])} labeled frames to {output_path}")
    else:
        print("No changes saved.")


if __name__ == "__main__":
    main()
