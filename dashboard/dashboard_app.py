"""Streamlit UI for measured video results, SQLite history, and per-camera polygon calibration."""
import importlib
import hashlib
import html
import json
import math
from pathlib import Path
import sys
import tempfile
import cv2
import pandas as pd
import streamlit as st

# Streamlit may put dashboard/ rather than the repository root on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Reload previously cached local modules if their source files changed during a live Streamlit session.
_LOCAL_MODULES = (
    "src.utils.config",
    "src.detection.vehicle_detector",
    "src.lane_mapping.lane_mapper",
    "src.lane_mapping.view_tracker",
    "src.density.density_estimator",
    "src.queue.queue_estimator",
    "src.prediction.traffic_predictor",
    "src.signal_control.signal_optimizer",
    "src.database.db_manager",
    "src.emergency.emergency_detector",
    "main",
)
for _mod_name in _LOCAL_MODULES:
    _mod = sys.modules.get(_mod_name)
    _mod_file = getattr(_mod, "__file__", None) if _mod is not None else None
    if _mod is not None and _mod_file and Path(_mod_file).is_file():
        _mtime = Path(_mod_file).stat().st_mtime
        if getattr(_mod, "_loaded_mtime", None) != _mtime:
            _mod = importlib.reload(_mod)
        _mod._loaded_mtime = _mtime

from main import process_video
from src.database.db_manager import DBManager
from src.detection.vehicle_detector import TrackTrailHistory, VehicleDetector
from src.lane_mapping.lane_mapper import LaneMapper
from src.lane_mapping.view_tracker import CameraViewTracker, select_keyframe_lanes
from src.signal_control.signal_optimizer import SignalOptimizer
from src.utils.config import Config


UNSELECTED_PROFILE = "__uncalibrated__"

st.set_page_config(page_title="Traffic Signal Analysis", page_icon="🚦", layout="wide")


def _extract_preview_frame(video_path, frame_index):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target = max(0, min(int(frame_index), max(0, total - 1))) if total else max(0, int(frame_index))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, frame = cap.read()
    cap.release()
    return (frame if ok else None), total


def _estimate_view_transform_to_frame(video_path, ref_frame_idx, target_frame_idx, stride=6):
    """Estimate cumulative scale/shift from ref_frame_idx to target_frame_idx for calibration preview."""
    if target_frame_idx == ref_frame_idx:
        return None, {"scale": 1.0, "shift_norm": 0.0, "view_changed": False, "tracked_ok": True}
    cache_key = (str(video_path), int(ref_frame_idx), int(target_frame_idx), int(stride))
    cached = st.session_state.get("cal_transform_cache", {})
    if cache_key in cached:
        return cached[cache_key]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, None
    tracker = CameraViewTracker(mode="auto")
    start = min(int(ref_frame_idx), int(target_frame_idx))
    end = max(int(ref_frame_idx), int(target_frame_idx))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    idx = start
    state = None
    while idx <= end:
        ok, frame = cap.read()
        if not ok:
            break
        if idx == start or idx == end or (idx - start) % max(1, int(stride)) == 0:
            state = tracker.update(frame)
        idx += 1
    cap.release()
    cache = st.session_state.setdefault("cal_transform_cache", {})
    if len(cache) > 12:
        cache.clear()
    cache[cache_key] = (tracker, state)
    return tracker, state


def _is_axis_aligned_rect(poly):
    if not isinstance(poly, list) or len(poly) != 4:
        return False
    xs = {round(float(p[0]), 6) for p in poly}
    ys = {round(float(p[1]), 6) for p in poly}
    return len(xs) == 2 and len(ys) == 2


def _rect_bounds(poly):
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _rect_to_poly(x_min, y_min, x_max, y_max):
    return [
        [round(float(x_min), 4), round(float(y_min), 4)],
        [round(float(x_max), 4), round(float(y_min), 4)],
        [round(float(x_max), 4), round(float(y_max), 4)],
        [round(float(x_min), 4), round(float(y_max), 4)],
    ]


def _parse_phases_text(text, valid_lane_ids):
    phases = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        pid, rhs = line.split(":", 1)
        pid = pid.strip()
        lanes = [item.strip() for item in rhs.split(",") if item.strip() in valid_lane_ids]
        if pid and lanes:
            phases.append({"id": pid, "lanes": lanes})
    return phases


def _format_phases_text(phases):
    return "\n".join(f"{ph['id']}: {', '.join(ph.get('lanes', []))}" for ph in (phases or []))


def _draw_stored_tracking_overlay(frame, rows, sample_times, target_time_s, snapshot, lanes, fps):
    """Draw stored detections/trails only when the selected frame matches an analyzed sample."""
    stride = max(1, int(snapshot.get("frame_stride", 1)))
    sample_interval_s = stride / max(float(fps), 1.0)
    if not sample_times:
        return None, None, None
    sampled_time = min(sample_times, key=lambda t: abs(float(t) - target_time_s))
    if abs(float(sampled_time) - target_time_s) > sample_interval_s * 0.51 + 1e-4:
        return None, None, sampled_time

    by_time = {}
    for row in rows:
        rt = round(float(row["video_time_s"]), 4)
        if rt <= sampled_time + 1e-4:
            by_time.setdefault(rt, []).append(
                {
                    "vehicle_id": row["tracking_id"],
                    "vehicle_type": row["vehicle_type"],
                    "confidence": float(row["confidence"]),
                    "bounding_box": [row["x1"], row["y1"], row["x2"], row["y2"]],
                }
            )

    history = TrackTrailHistory(
        max_points=int(snapshot.get("trail_max_points", 15)),
        max_age_s=float(snapshot.get("trail_max_age_s", 2.5)),
        occlusion_grace_s=float(snapshot.get("occlusion_grace_s", 1.5)),
    )
    for rt in sorted(by_time):
        history.update(by_time[rt], rt, sample_interval_s=sample_interval_s)

    current_detections = by_time.get(round(float(sampled_time), 4), [])
    canvas = LaneMapper(lanes or []).draw_lanes(frame.copy()) if lanes else frame.copy()
    canvas = VehicleDetector.draw_detections(
        canvas, current_detections, trail_history=history, draw_legend=True
    )
    return canvas, current_detections, sampled_time


def _read_matching_detection_evaluation(config, session_meta, snapshot):
    """Return a labeled evaluation report only when its data and detector settings match."""
    evaluation_cfg = config.get("evaluation", {}) or {}
    annotations_path = PROJECT_ROOT / evaluation_cfg.get(
        "annotations_path", "data/detection_ground_truth.json"
    )
    report_path = PROJECT_ROOT / evaluation_cfg.get(
        "report_path", "data/detection_evaluation.json"
    )
    if not annotations_path.is_file() or not report_path.is_file():
        return None

    try:
        annotations_digest = hashlib.sha256(annotations_path.read_bytes()).hexdigest()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        model_path = Path(session_meta.get("model_path") or snapshot["model_path"]).resolve()
        model_digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    except (KeyError, OSError, json.JSONDecodeError):
        return None

    try:
        report_matches = (
            report["annotations_sha256"] == annotations_digest
            and report["model_path"] == str(model_path)
            and report["model_sha256"] == model_digest
            and report["class_mapping"]
            == {str(key): value for key, value in snapshot["class_mapping"].items()}
            and float(report["confidence"]) == float(snapshot["confidence"])
            and int(report["imgsz"]) == int(snapshot["imgsz"])
            and int(report["tile_size"]) == int(snapshot["tile_size"])
            and float(report["tile_overlap"]) == float(snapshot["tile_overlap"])
        )
    except (KeyError, TypeError, ValueError):
        return None
    return report if report_matches else None


def _show_detection_evaluation_status(config, session_meta, snapshot):
    report = _read_matching_detection_evaluation(config, session_meta, snapshot)
    if report is None or int(report.get("ground_truth_vehicles", 0)) == 0:
        st.warning(
            "Detection recall has not been established for this model/settings: no matching manually labeled "
            "ground-truth evaluation is available. Detector misses are unknown, and lane counts, queue metrics, "
            "and signal recommendations are experimental outputs—not reliable traffic measurements."
        )
        return

    st.info(
        f"Limited labeled-frame evaluation: {report['ground_truth_vehicles']} ground-truth vehicles across "
        f"{report['ground_truth_frames']} frames. This does not establish accuracy on other footage or conditions."
    )
    st.dataframe(
        [
            {
                "Mode": mode,
                "TP": metrics["true_positives"],
                "FP": metrics["false_positives"],
                "Missed vehicles": metrics["missed_vehicles"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
            }
            for mode, metrics in report.get("results", {}).items()
        ],
        hide_index=True,
        width="stretch",
    )


def _render_static_bar_chart(labels, series, axis_max=None, unit="", colors=None):
    """Render a fixed-size, non-interactive horizontal bar chart as SVG."""
    labels = [str(label) for label in labels]
    series = [(str(name), [float(value or 0) for value in values]) for name, values in series]
    all_values = [value for _, values in series for value in values]
    max_value = float(axis_max) if axis_max is not None else max(all_values, default=0.0)
    if max_value <= 0:
        max_value = 1.0
    palette = colors or ["#38bdf8", "#fb7185", "#fbbf24", "#4ade80"]
    width, left, right = 760, 112, 710
    group_height, bar_height = 44, 13
    legend_height = 30 if len(series) > 1 else 8
    height = 40 + group_height * len(labels) + legend_height
    svg = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Static bar chart" '
        'style="width:100%;height:auto;background:#17191d;border-radius:10px;font-family:Arial,sans-serif">',
    ]
    for tick in range(6):
        x = left + (right - left) * tick / 5
        tick_value = max_value * tick / 5
        svg.append(f'<line x1="{x:.1f}" y1="26" x2="{x:.1f}" y2="{height-legend_height-5}" stroke="#4b5563" opacity=".6"/>')
        svg.append(f'<text x="{x:.1f}" y="18" text-anchor="middle" fill="#cbd5e1" font-size="11">{tick_value:g}</text>')
    for row_index, label in enumerate(labels):
        base_y = 35 + row_index * group_height
        svg.append(f'<text x="{left-10}" y="{base_y+17}" text-anchor="end" fill="#f3f4f6" font-size="12">{html.escape(label)}</text>')
        for series_index, (name, values) in enumerate(series):
            value = values[row_index] if row_index < len(values) else 0.0
            y = base_y + series_index * (bar_height + 2)
            bar_width = max(0.0, min(1.0, value / max_value)) * (right - left)
            color = palette[series_index % len(palette)]
            svg.append(f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="{bar_height}" rx="3" fill="{color}"/>')
            text_x = min(right - 2, left + bar_width + 5)
            anchor = "end" if text_x >= right - 8 else "start"
            svg.append(f'<text x="{text_x:.1f}" y="{y+11}" text-anchor="{anchor}" fill="#f3f4f6" font-size="10">{value:g}</text>')
    if len(series) > 1:
        legend_y = height - 12
        legend_x = left
        for index, (name, _) in enumerate(series):
            color = palette[index % len(palette)]
            svg.append(f'<rect x="{legend_x}" y="{legend_y-9}" width="10" height="10" fill="{color}"/>')
            svg.append(f'<text x="{legend_x+15}" y="{legend_y}" fill="#e5e7eb" font-size="11">{html.escape(name)}</text>')
            legend_x += 22 + len(name) * 7
    svg.append("</svg>")
    st.markdown("".join(svg), unsafe_allow_html=True)
    if unit:
        st.caption(f"Static chart · horizontal scale 0–{max_value:g} {unit}.")


def _render_static_line_chart(data, x_max=None):
    """Render a non-interactive multi-lane time series with a stable 0-based x-axis."""
    if data.empty:
        st.info("No time-series measurements are available.")
        return
    times = [float(value) for value in data.index]
    raw_values = [
        float(value) for column in data.columns for value in data[column].dropna().tolist()
    ]
    y_max = max(raw_values, default=0.0)
    y_max = max(1.0, float(math.ceil(y_max / 5.0) * 5))
    x_max = max(float(x_max or 0.0), max(times, default=0.0), 1.0)
    width, height = 900, 330
    left, right, top, bottom = 65, 870, 25, 265
    palette = ["#38bdf8", "#f87171", "#4ade80", "#fbbf24", "#c084fc", "#fb923c"]
    svg = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Weighted density over video time" '
        'style="width:100%;height:auto;background:#17191d;border-radius:10px;font-family:Arial,sans-serif">',
    ]
    for tick in range(6):
        y_value = y_max * tick / 5
        y = bottom - (bottom - top) * tick / 5
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#4b5563" opacity=".6"/>')
        svg.append(f'<text x="{left-9}" y="{y+4:.1f}" text-anchor="end" fill="#cbd5e1" font-size="11">{y_value:g}</text>')
        x_value = x_max * tick / 5
        x = left + (right - left) * tick / 5
        svg.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="#374151" opacity=".45"/>')
        svg.append(f'<text x="{x:.1f}" y="{bottom+18}" text-anchor="middle" fill="#cbd5e1" font-size="11">{x_value:g}</text>')
    for series_index, column in enumerate(data.columns):
        points = []
        for time_s, value in data[column].items():
            if pd.isna(value):
                continue
            x = left + (right - left) * float(time_s) / x_max
            y = bottom - (bottom - top) * float(value) / y_max
            points.append(f"{x:.1f},{y:.1f}")
        if points:
            color = palette[series_index % len(palette)]
            svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
            legend_x = left + series_index * 120
            svg.append(f'<rect x="{legend_x}" y="300" width="10" height="10" fill="{color}"/>')
            svg.append(f'<text x="{legend_x+15}" y="309" fill="#e5e7eb" font-size="11">{html.escape(str(column))}</text>')
    svg.append("</svg>")
    st.markdown("".join(svg), unsafe_allow_html=True)
    st.caption(f"Static chart · video time 0–{x_max:g} seconds · weighted density 0–{y_max:g}.")


def _render_analysis_tab(config, db):
    sessions = db.get_sessions()
    if not sessions:
        st.warning(
            "No ground-truth labels/evaluation report are available yet. Detection misses and recall are unknown; "
            "do not interpret lane counts or recommendations as reliable."
        )
        st.info(
            "No processed sessions exist in SQLite yet. Select a video and matching camera profile in the sidebar "
            "and click **Start processing** (or run `python main.py ...`)."
        )
        return

    session_options = {row["id"]: row for row in sessions}
    current = st.session_state.get("session_id")
    default_index = list(session_options).index(current) if current in session_options else 0
    selected_id = st.selectbox(
        "Measurements from SQLite session",
        list(session_options),
        index=default_index,
        format_func=lambda sid: (
            f"#{sid} · {session_options[sid]['source']} · "
            f"profile={session_options[sid].get('camera_profile') or 'legacy'} · "
            f"{session_options[sid]['status']}"
        ),
    )
    st.session_state["session_id"] = selected_id
    session_meta = db.get_session(selected_id) or session_options[selected_id]
    snapshot = session_meta.get("config_snapshot") or {}
    view_summary = snapshot.get("view_summary") or {}

    meta_parts = [
        f"Source: `{session_meta['source']}`",
        f"Profile: `{session_meta.get('camera_profile') or 'legacy/unrecorded'}`",
        f"Motion mode: `{snapshot.get('camera_motion_mode') or 'static'}`",
        f"Model: `{session_meta.get('model_path') or snapshot.get('model_path') or 'unrecorded'}`",
        f"Inference: `{snapshot.get('inference_mode') or 'full_frame (legacy/unrecorded)'}`",
    ]
    if snapshot.get("imgsz"):
        meta_parts.append(f"imgsz: `{snapshot['imgsz']}`")
    if snapshot.get("confidence") is not None:
        meta_parts.append(f"conf: `{snapshot['confidence']}`")
    if snapshot.get("frame_stride"):
        meta_parts.append(f"stride: `{snapshot['frame_stride']}`")
    if session_meta.get("frame_width") and session_meta.get("frame_height"):
        meta_parts.append(
            f"Resolution: `{session_meta['frame_width']}x{session_meta['frame_height']}` @ "
            f"`{float(session_meta.get('fps') or 0):.2f} fps`"
        )
    st.caption(" · ".join(meta_parts))

    last_video_time_s = snapshot.get("last_video_time_s")
    last_lane_time_s = snapshot.get("last_lane_measurement_time_s")
    legacy_unverifiable_view = last_video_time_s is None and bool(view_summary.get("off_frame_lanes"))
    lane_measurements_stale = (
        last_video_time_s is not None
        and last_lane_time_s is not None
        and float(last_video_time_s) - float(last_lane_time_s) > 0.75
    ) or (
        last_video_time_s is not None
        and last_lane_time_s is None
        and float(last_video_time_s) > 0.0
    ) or legacy_unverifiable_view

    # Saved-run warnings are useful for review, but they are diagnostics rather
    # than a live processing failure. Keep them tucked into a separate section.
    with st.expander("Session logs & data quality", expanded=False):
        _show_detection_evaluation_status(config, session_meta, snapshot)
        if view_summary:
            if view_summary.get("warnings"):
                for warn in view_summary["warnings"]:
                    st.warning(warn)
                if view_summary.get("off_frame_lanes"):
                    st.warning(
                        "Some lane regions leave the camera image during this clip. Their zero values in older saved runs "
                        "may mean ‘not visible’, not ‘empty’. Reprocess with the corrected app to omit those invalid measurements."
                    )
            elif view_summary.get("view_changed"):
                st.info(
                    f"Camera zoom/shift detected (`{view_summary.get('min_scale', 1.0):.2f}x–"
                    f"{view_summary.get('max_scale', 1.0):.2f}x`, max shift `{view_summary.get('max_shift_norm', 0.0):.1%}`); "
                    f"polygons were transformed via `{view_summary.get('mode')}` tracking."
                )
            if not view_summary.get("alignment_reliable", True):
                st.warning(
                    "Camera view change exceeded reliable static/tracking bounds during this session; "
                    "treat lane-level assignments and queue values with caution."
                )
        if lane_measurements_stale:
            if legacy_unverifiable_view:
                st.warning(
                    "This saved run records lane regions leaving the camera view, but does not record when. "
                    "Its final lane values and recommendation cannot be validated. Reprocess the video with this app version."
                )
            else:
                st.warning(
                    f"Lane counts stop at video time {float(last_lane_time_s or 0.0):.2f}s, but the video continues to "
                    f"{float(last_video_time_s):.2f}s. The camera view moved lane regions out of frame, so the final "
                    "interval has no valid lane measurements. The old recommendation is hidden."
                )

    if (
        st.session_state.get("latest_preview") is not None
        and st.session_state.get("latest_preview_session_id") == selected_id
    ):
        overlay_used = bool(snapshot.get("tracking_overlay"))
        with st.expander("Final annotated frame from this run", expanded=overlay_used):
            caption_txt = "Blue = Lane polygon · Yellow = Queue polygon"
            if overlay_used:
                caption_txt += (
                    " · Colored solid box + centroid trail = Tracked vehicle (#ID) · "
                    "Dashed gray box [NO ID] = Detection without tracking ID"
                )
            st.image(
                cv2.cvtColor(st.session_state["latest_preview"], cv2.COLOR_BGR2RGB),
                caption=caption_txt,
                width="stretch",
            )
            if overlay_used:
                st.caption(
                    "Visual diagnostic only: trails and IDs reflect tracker output and do not guarantee "
                    "that an ID never switched or that every vehicle was detected."
                )

    history = db.get_history(session_id=selected_id)
    det_summary = db.get_detection_summary(selected_id)
    recommendations = db.get_recommendations(selected_id, limit=1)

    if not history:
        st.info(
            f"Session #{selected_id} has no stored lane statistics yet (status: `{session_meta['status']}`). "
            "Run a video to populate measurements and charts."
        )
        return

    df = pd.DataFrame(history)
    latest = df.sort_values("video_time_s").groupby("lane_id", as_index=False).tail(1)
    latest_time_s = float(latest["video_time_s"].max()) if not latest.empty else 0.0
    if lane_measurements_stale:
        recommendations = []

    peak = df.groupby("lane_id", as_index=False).agg(
        peak_vehicles=("vehicle_count", "max"),
        peak_weighted_density=("weighted_density", "max"),
        peak_queue_length=("queue_length", "max"),
        peak_avg_wait_s=("avg_wait_time", "max"),
        peak_max_wait_s=("max_wait_time", "max"),
    )

    st.subheader("Session summary (all sampled frames)")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Detection observations", det_summary["total_observations"])
    s2.metric(
        "Detected: with ID / no ID",
        f"{det_summary['total_observations'] - det_summary['untracked_observations']} / "
        f"{det_summary['untracked_observations']}",
    )
    s3.metric(
        "Assigned / Unassigned",
        f"{det_summary['assigned_observations']} / {det_summary['unassigned_observations']}",
    )
    s4.metric("Peak vehicles (lane)", int(peak["peak_vehicles"].max()) if not peak.empty else 0)
    s5.metric("Peak queue (lane)", int(peak["peak_queue_length"].max()) if not peak.empty else 0)
    s6.metric("Peak max wait (s)", f"{float(peak['peak_max_wait_s'].max()):.2f}" if not peak.empty else "0.00")
    st.caption(
        f"Distinct tracker IDs: {det_summary['distinct_tracking_ids']}. "
        "A detection without an ID is not a detector miss; misses are countable only against labeled ground truth. "
        "Lane IDs are polygon-based estimates; without lane labels, wrong-lane assignments are unknown."
    )

    if det_summary["avg_confidence"] is not None:
        st.caption(
            f"Detection confidence across `{det_summary['total_observations']}` observations: "
            f"min `{det_summary['min_confidence']:.3f}` · avg `{det_summary['avg_confidence']:.3f}` · "
            f"max `{det_summary['max_confidence']:.3f}`."
        )

    if det_summary["total_observations"] == 0:
        st.warning(
            "0 vehicle detections were recorded across all sampled frames in this session. "
            "Check whether the configured YOLO weights suit this camera view (ground-level COCO weights "
            "often miss nadir overhead vehicles) or adjust `imgsz` and `confidence`."
        )
        with st.expander("Stored empty lane rows"):
            st.dataframe(df.sort_values("video_time_s", ascending=False), width="stretch")
        return

    if det_summary["assigned_observations"] == 0 and det_summary["unassigned_observations"] > 0:
        st.warning(
            f"All {det_summary['unassigned_observations']} vehicle detections fell outside the "
            "configured lane polygons (`unassigned`). Calibrate a matching camera profile before interpreting lane metrics."
        )
    elif int(peak["peak_queue_length"].max()) == 0 and float(peak["peak_max_wait_s"].max()) == 0.0:
        st.info(
            "No vehicles were recorded inside stop-line queue polygons or below the stationary speed threshold during this session."
        )

    st.subheader(f"Latest valid lane measurements (video time {latest_time_s:.2f}s)")
    l1, l2, l3, l4, l5 = st.columns(5)
    latest_total_vehicles = int(latest["vehicle_count"].sum())
    l1.metric("Vehicles in latest frame", latest_total_vehicles)
    l2.metric("Configured lanes", len(latest))
    l3.metric("Highest latest density", str(latest.loc[latest["weighted_density"].idxmax(), "lane_id"]))
    l4.metric("Latest queue total", int(latest["queue_length"].sum()))
    total_density = float(latest["weighted_density"].sum())
    thresholds = config.get("traffic.density_thresholds", {"medium": 8, "high": 18})
    overall = (
        "High"
        if total_density >= thresholds["high"]
        else "Medium" if total_density >= thresholds["medium"] else "Low"
    )
    l5.metric("Latest frame traffic", overall)

    if latest_total_vehicles == 0:
        st.info(
            "0 assigned vehicles appeared in the final sampled frame; "
            "the peak columns and charts below reflect activity recorded earlier in this session."
        )

    merged_lanes = peak.merge(
        latest[
            ["lane_id", "vehicle_count", "weighted_density", "queue_length", "avg_wait_time", "max_wait_time", "traffic_condition"]
        ],
        on="lane_id",
        how="left",
    )
    merged_lanes = merged_lanes.rename(
        columns={
            "lane_id": "Lane",
            "peak_vehicles": "Peak vehicles",
            "peak_weighted_density": "Peak density",
            "peak_queue_length": "Peak queue",
            "peak_avg_wait_s": "Peak avg wait (s)",
            "peak_max_wait_s": "Peak max wait (s)",
            "vehicle_count": "Final frame vehicles",
            "weighted_density": "Final frame density",
            "queue_length": "Final frame queue",
            "avg_wait_time": "Final frame avg wait (s)",
            "max_wait_time": "Final frame max wait (s)",
            "traffic_condition": "Final frame traffic",
        }
    )
    st.subheader("Lane-wise measurements (session peak vs final sampled frame)")
    st.dataframe(merged_lanes, width="stretch", hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Session vehicle class observations")
        if det_summary["class_counts"]:
            cls_df = pd.DataFrame(
                [{"Vehicle class": k, "Observations": v} for k, v in det_summary["class_counts"].items()]
            )
            _render_static_bar_chart(
                cls_df["Vehicle class"].tolist(),
                [("Observations", cls_df["Observations"].tolist())],
                unit="observations",
            )
        with st.expander("Session lane assignment counts (including unassigned)"):
            assign_df = pd.DataFrame(
                [{"Lane": k, "Observations": v} for k, v in det_summary["lane_assignment_counts"].items()]
            )
            st.dataframe(assign_df, width="stretch", hide_index=True)
    with c_right:
        st.subheader("Session peak weighted density by lane")
        _render_static_bar_chart(
            peak["lane_id"].tolist(),
            [("Weighted density", peak["peak_weighted_density"].tolist())],
            unit="weighted count",
        )
        with st.expander("Latest sampled frame class counts by lane"):
            st.dataframe(
                latest[["lane_id", "car_count", "motorcycle_count", "bus_count", "truck_count", "bicycle_count"]].rename(
                    columns={
                        "lane_id": "Lane",
                        "car_count": "Cars",
                        "motorcycle_count": "Motorcycles",
                        "bus_count": "Buses",
                        "truck_count": "Trucks",
                        "bicycle_count": "Bicycles",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    plots = st.columns(2)
    with plots[0]:
        st.subheader("Session peak vehicles by lane")
        _render_static_bar_chart(
            peak["lane_id"].tolist(),
            [("Vehicles", peak["peak_vehicles"].tolist())],
            unit="vehicles",
        )
        st.subheader("Session peak queue-region count by lane")
        _render_static_bar_chart(
            peak["lane_id"].tolist(),
            [("Queue vehicles", peak["peak_queue_length"].tolist())],
            unit="vehicles",
        )
    with plots[1]:
        st.subheader("Session peak waiting time by lane (s)")
        _render_static_bar_chart(
            peak["lane_id"].tolist(),
            [
                ("Avg wait", peak["peak_avg_wait_s"].tolist()),
                ("Max wait", peak["peak_max_wait_s"].tolist()),
            ],
            unit="seconds",
            colors=["#38bdf8", "#f87171"],
        )
        st.subheader("Weighted density over video time")
        trend = df.pivot_table(index="video_time_s", columns="lane_id", values="weighted_density", aggfunc="last")
        _render_static_line_chart(trend, x_max=last_video_time_s)

    st.caption(
        "Queue length counts tracked detections inside each lane's configured stop-line queue polygon, "
        "not every vehicle in the lane. Weighted density is a vehicle-size-weighted count, not physical road occupancy."
    )

    st.subheader("Latest signal timing recommendation (from SQLite)")
    if recommendations:
        rec = recommendations[0]
        st.warning(
            "Experimental recommendation from unvalidated detector measurements; not suitable for operational "
            "signal control or claims of congestion reduction."
        )
        st.write(
            f"Experimental priority phase: **{rec['phase_id']}** · lanes `{rec['lanes']}` · "
            f"priority `{rec['priority_score']:.3f}` · video time `{rec['video_time_s']:.2f}s`"
        )
        st.metric("Recommended green duration", f"{rec['green_duration_s']} s")
        st.write(rec["reason"])
        if rec["starvation_warning"]:
            st.warning("A configured lane exceeded the starvation waiting threshold.")
        st.caption("Recommendation only; no physical traffic signal hardware is operated.")
    else:
        st.info("No signal recommendations stored for this session.")

    st.subheader("Historical lane records")
    st.dataframe(df.sort_values("video_time_s", ascending=False), width="stretch")
    st.download_button(
        "Export lane measurements as CSV",
        df.to_csv(index=False),
        file_name=f"traffic_session_{selected_id}.csv",
        mime="text/csv",
    )


def _simulation_car_svg(x, y, vehicle_type="car", direction="vertical"):
    """Small top-down vehicle icon for the saved-data intersection diagram."""
    colors = {
        "car": "#35b7ff", "motorcycle": "#a78bfa", "bus": "#ffb547",
        "truck": "#fb7185", "bicycle": "#4ade80",
    }
    color = colors.get(str(vehicle_type).lower(), "#d1d5db")
    rotation = 90 if direction == "horizontal" else 0
    return (
        f'<g transform="translate({x} {y}) rotate({rotation})">'
        f'<rect x="-9" y="-15" width="18" height="30" rx="5" fill="{color}" stroke="#101827" stroke-width="2"/>'
        '<rect x="-6" y="-8" width="12" height="8" rx="2" fill="#dff5ff" opacity=".9"/>'
        '<rect x="-6" y="3" width="12" height="6" rx="2" fill="#172b3c" opacity=".8"/>'
        '<circle cx="-7" cy="-9" r="1.5" fill="#fff4b8"/><circle cx="7" cy="-9" r="1.5" fill="#fff4b8"/>'
        '</g>'
    )


def _render_intersection_simulation(lane_rows, detections, caption):
    """Draw a schematic intersection from explicitly labeled lane and vehicle data."""
    directions = {"N": [], "S": [], "E": [], "W": [], "Other": []}
    for row in sorted(lane_rows, key=lambda item: str(item.get("lane_id", ""))):
        lane_id = str(row.get("lane_id", ""))
        approach = lane_id[:1].upper()
        directions[approach if approach in directions and approach != "Other" else "Other"].append(row)
    by_lane = {}
    for det in detections:
        lane_id = det.get("lane_id")
        if lane_id and lane_id != "unassigned":
            by_lane.setdefault(str(lane_id), []).append(det)

    svg = [
        '<svg viewBox="0 0 900 560" role="img" aria-label="Schematic intersection showing saved detected vehicles" '
        'style="width:100%;height:auto;border-radius:14px;background:#122033;font-family:Arial,sans-serif">',
        '<rect width="900" height="560" fill="#122033"/>',
        '<rect x="325" y="0" width="250" height="560" fill="#344252"/>',
        '<rect x="0" y="155" width="900" height="250" fill="#344252"/>',
        '<rect x="325" y="155" width="250" height="250" fill="#344252"/>',
        '<g stroke="#e8edf2" stroke-width="3" stroke-dasharray="14 13" opacity=".7">',
        '<path d="M450 0V155 M450 405V560 M0 280H325 M575 280H900"/></g>',
        '<g fill="#f8fafc" font-size="16" font-weight="700">',
        '<text x="450" y="24" text-anchor="middle">NORTH APPROACH</text>',
        '<text x="450" y="548" text-anchor="middle">SOUTH APPROACH</text>',
        '<text x="14" y="178">WEST</text><text x="824" y="178">EAST</text>',
        '</g>',
    ]
    # Draw up to five vehicles in each lane and count any overflow in a badge.
    for direction in ("N", "S", "W", "E"):
        rows = directions[direction]
        for lane_index, lane in enumerate(rows):
            lane_id = str(lane.get("lane_id", ""))
            cars = by_lane.get(lane_id, [])
            shown = cars[:5]
            if direction in ("N", "S"):
                x = 365 + lane_index * 44
                y_label = 52 if direction == "N" else 430
                svg.append(f'<text x="{x}" y="{y_label}" text-anchor="middle" fill="#d9e8f5" font-size="12">{html.escape(lane_id)}</text>')
                for car_index, det in enumerate(shown):
                    y = (78 if direction == "N" else 468) + (car_index * (25 if direction == "N" else 16))
                    svg.append(_simulation_car_svg(x, y, det.get("vehicle_type", "car")))
                badge_y = 205 if direction == "N" else 414
                if len(cars) > len(shown):
                    svg.append(f'<text x="{x}" y="{badge_y}" text-anchor="middle" fill="#fff" font-size="11">+{len(cars)-len(shown)} more</text>')
            else:
                y = 220 + lane_index * 44
                x_label = 28 if direction == "W" else 872
                anchor = "start" if direction == "W" else "end"
                svg.append(f'<text x="{x_label}" y="{y-20}" text-anchor="{anchor}" fill="#d9e8f5" font-size="12">{html.escape(lane_id)}</text>')
                for car_index, det in enumerate(shown):
                    x = (95 + car_index * 36) if direction == "W" else (805 - car_index * 36)
                    svg.append(_simulation_car_svg(x, y, det.get("vehicle_type", "car"), "horizontal"))
                badge_x = 300 if direction == "W" else 600
                if len(cars) > len(shown):
                    svg.append(f'<text x="{badge_x}" y="{y+5}" text-anchor="middle" fill="#fff" font-size="11">+{len(cars)-len(shown)} more</text>')
    svg.append('<rect x="340" y="210" width="220" height="140" rx="8" fill="#263647" stroke="#94a3b8" stroke-dasharray="6 5"/>')
    svg.append('<text x="450" y="278" text-anchor="middle" fill="#f8fafc" font-size="16" font-weight="700">INTERSECTION</text>')
    svg.append('<text x="450" y="302" text-anchor="middle" fill="#cbd5e1" font-size="12">recommended phase only</text>')
    if directions["Other"]:
        other_count = sum(len(by_lane.get(str(row.get("lane_id")), [])) for row in directions["Other"])
        svg.append(f'<text x="450" y="535" text-anchor="middle" fill="#fbbf24" font-size="12">Other configured lanes: {other_count} detected vehicle(s)</text>')
    svg.append('</svg>')
    st.markdown("".join(svg), unsafe_allow_html=True)
    st.caption(caption)


def _scenario_metrics(queues, config):
    """Calculate demonstration metrics from simulated queues; every vehicle is a car."""
    car_weight = float((config.get("traffic.vehicle_weights", {}) or {}).get("car", 2))
    thresholds = config.get("traffic.density_thresholds", {"medium": 8, "high": 18}) or {}
    medium, high = float(thresholds.get("medium", 8)), float(thresholds.get("high", 18))
    metrics, rows = {}, []
    for lane_id, ages in queues.items():
        count = len(ages)
        density = count * car_weight
        traffic = "High" if density >= high else "Medium" if density >= medium else "Low"
        metrics[lane_id] = {
            "vehicle_count": count,
            "weighted_density": density,
            "queue_length": count,
            "avg_wait_time": sum(ages) / count if count else 0.0,
            "max_wait_time": max(ages, default=0.0),
        }
        rows.append({"lane_id": lane_id, **metrics[lane_id], "traffic_condition": traffic})
    return metrics, rows


def _advance_educational_scenario(state, arrivals, flow_rate, config):
    """Run one recommended green phase; this is not a calibrated traffic-flow model."""
    queues = state["queues"]
    before = {lane: len(ages) for lane, ages in queues.items()}
    optimizer = SignalOptimizer(config.get("optimization", {}) or {})
    lane_metrics, _ = _scenario_metrics(queues, config)
    recommendation = optimizer.recommend(lane_metrics, video_time_s=state["time_s"])
    if recommendation:
        interval_s = int(recommendation["green_duration_s"])
    else:
        interval_s = int((config.get("optimization", {}) or {}).get("min_green", 10))

    # Arrival controls are rates per 10 seconds; arrivals are placed at the start
    # of this illustrative green phase to keep the arithmetic easy to follow.
    interval_arrivals = {
        lane: int(round(int(arrivals.get(lane, 0)) * interval_s / 10.0))
        for lane in queues
    }
    for lane, ages in queues.items():
        ages[:] = [age + interval_s for age in ages]
        ages.extend([0.0] * interval_arrivals[lane])

    served = {lane: 0 for lane in queues}
    if recommendation:
        per_lane_capacity = int(float(recommendation["green_duration_s"]) * float(flow_rate))
        for lane in recommendation["lanes"]:
            if lane not in queues:
                continue
            queues[lane].sort(reverse=True)
            number = min(len(queues[lane]), per_lane_capacity)
            queues[lane] = queues[lane][number:]
            served[lane] = number

    state["time_s"] += interval_s
    state["last_step"] = {
        "before": before,
        "arrivals": interval_arrivals,
        "served": served,
        "after": {lane: len(ages) for lane, ages in queues.items()},
        "recommendation": recommendation,
        "elapsed_s": interval_s,
    }
    return state


def _render_simple_simulation_tab(config):
    """Show an explicitly illustrative, video-independent intersection simulation."""
    st.subheader("Traffic signal what-if simulation")
    st.warning(
        "This is an educational simulation, independent of your videos. Values come from the scenario controls, "
        "not YOLO or camera measurements. It illustrates the algorithm and is not a prediction of real traffic."
    )
    st.write(
        "Set the starting queues and arrival rates. Each run advances through one recommended green phase, "
        "so the clock moves by that phase's green duration."
    )

    lanes = ["N1", "S1", "E1", "W1"]
    defaults = {"N1": 6, "S1": 3, "E1": 10, "W1": 2}
    default_arrivals = {"N1": 1, "S1": 1, "E1": 2, "W1": 0}
    state_key = "educational_traffic_sim_state"
    if state_key not in st.session_state:
        st.session_state[state_key] = {
            "time_s": 0,
            "queues": {lane: [0.0] * defaults[lane] for lane in lanes},
            "last_step": None,
        }

    with st.form("educational_simulation_setup"):
        st.markdown("**Starting cars** and **new cars arriving per 10 seconds**")
        start_cols = st.columns(4)
        starting = {
            lane: start_cols[i].number_input(
                f"{lane} starting cars", min_value=0, max_value=40, value=defaults[lane], key=f"sim_start_{lane}"
            )
            for i, lane in enumerate(lanes)
        }
        arrival_cols = st.columns(4)
        arrivals = {
            lane: arrival_cols[i].number_input(
                f"{lane} arrivals / 10s", min_value=0, max_value=20, value=default_arrivals[lane], key=f"sim_arrival_{lane}"
            )
            for i, lane in enumerate(lanes)
        }
        flow_rate = st.slider(
            "Cars served per green second (simple assumption)",
            min_value=0.1, max_value=1.0, value=0.35, step=0.05,
        )
        reset_scenario = st.form_submit_button("Apply values / reset simulation", type="primary")

    if reset_scenario:
        st.session_state[state_key] = {
            "time_s": 0,
            "queues": {lane: [0.0] * int(starting[lane]) for lane in lanes},
            "last_step": None,
        }
    state = st.session_state[state_key]
    action_col, time_col = st.columns([1, 3])
    with action_col:
        advance = st.button("Run next signal phase", key="advance_educational_sim", width="stretch")
    if advance:
        st.session_state[state_key] = _advance_educational_scenario(state, arrivals, flow_rate, config)
        state = st.session_state[state_key]
    time_col.metric("Simulated time", f"{state['time_s']} s")
    if state["time_s"] == 0:
        st.caption("The clock starts at 0 s. Click **Run next signal phase** once to see the first timing and traffic update.")

    metrics, rows = _scenario_metrics(state["queues"], config)
    demo_detections = [
        {"lane_id": lane, "vehicle_type": "car"}
        for lane, ages in state["queues"].items() for _ in ages
    ]
    _render_intersection_simulation(
        rows,
        demo_detections,
        "Each car icon is one car in this user-controlled example. The drawing is schematic, not a real intersection map.",
    )

    if state["last_step"]:
        outcome = state["last_step"]
        rec = outcome["recommendation"]
        served_total = sum(outcome["served"].values())
        if rec:
            st.success(
                f"During the last {outcome['elapsed_s']} simulated seconds, phase {rec['phase_id']} got green; "
                f"the simple model served {served_total} cars."
            )
        st.dataframe(
            pd.DataFrame([
                {"Approach": lane, "Before": outcome["before"][lane], "Arrived": outcome["arrivals"][lane],
                 "Served": outcome["served"][lane], "Now waiting": outcome["after"][lane]}
                for lane in lanes
            ]),
            hide_index=True, width="stretch",
        )

    st.markdown("### Values right now")
    priority = SignalOptimizer(config.get("optimization", {}) or {}).recommend(metrics, video_time_s=state["time_s"])
    scores = (priority or {}).get("lane_scores", {})
    metric_table = pd.DataFrame([
        {"Lane": row["lane_id"], "Cars waiting": row["vehicle_count"],
         "Weighted density": row["weighted_density"], "Queue": row["queue_length"],
         "Average wait (s)": round(row["avg_wait_time"], 1), "Longest wait (s)": round(row["max_wait_time"], 1),
         "Traffic": row["traffic_condition"], "Priority score": round(scores.get(row["lane_id"], 0.0), 3)}
        for row in rows
    ])
    st.dataframe(metric_table, hide_index=True, width="stretch")
    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.markdown("**Cars waiting by approach**")
        _render_static_bar_chart(
            [row["lane_id"] for row in rows],
            [("Cars waiting", [row["vehicle_count"] for row in rows])],
            axis_max=50,
            unit="cars",
        )
    with chart_cols[1]:
        st.markdown("**Priority score by approach**")
        _render_static_bar_chart(
            [row["lane_id"] for row in rows],
            [("Priority score", [scores.get(row["lane_id"], 0.0) for row in rows])],
            axis_max=2,
            unit="score",
        )
    if priority:
        st.info(
            f"Next suggested phase: **{priority['phase_id']}**, green **{priority['green_duration_s']} seconds**. "
            f"Reason: {priority['reason']}"
        )

    with st.expander("How the values are calculated", expanded=True):
        weights = config.get("traffic.vehicle_weights", {}) or {"car": 2}
        car_weight = float(weights.get("car", 2))
        st.markdown(
            f"- **Cars waiting:** cars remaining in that approach's demo queue.\n"
            f"- **Weighted density:** cars × car weight ({car_weight:g}); this example assumes every vehicle is a car.\n"
            "- **Queue:** in this simplified simulation, every waiting car is in the queue. The video system instead uses the lane's queue polygon.\n"
            "- **Waiting time:** each waiting car gains the selected green duration; cars served leave oldest-first.\n"
            "- **Priority:** configured weights combine normalized density, queue, and longest wait. Starvation protection boosts a lane past its wait threshold.\n"
            "- **Green time:** minimum green + priority × (maximum green − minimum green), clipped to configured limits.\n"
            "- **Cars served:** green seconds × the service-rate assumption, rounded down, for each lane in the selected compatible phase.\n"
            "- **New arrivals:** the arrival rate per 10 seconds is scaled to the selected green duration and added at the start of that phase."
        )
    st.caption(
        "The simulation uses user-entered illustrative numbers and advances by the recommended green duration. It demonstrates the project logic; "
        "it does not forecast actual congestion or prove real-world travel-time improvement."
    )


def _render_calibration_tab(
    config, selected_profile_id, video_path_for_preview, db, available_videos=None,
    preview_source_label=None,
):
    st.subheader("Camera Profile & Polygon Calibration")
    st.caption(
        "For the two project videos, the matching camera setup is selected automatically. "
        "You do not need to upload a separate image: the middle video frame is shown automatically. "
        "Only open the advanced editor if the blue/yellow regions visibly miss the road or stop line."
    )

    profiles = config.list_camera_profiles()
    profile_ids = list(profiles.keys())

    top_c1, top_c2 = st.columns([3, 1])
    with top_c1:
        if st.session_state.get("cal_profile_select") not in profile_ids:
            st.session_state["cal_profile_select"] = (
                selected_profile_id if selected_profile_id in profile_ids else (profile_ids[0] if profile_ids else "default")
            )
        edit_id = st.selectbox(
            "Profile to edit",
            profile_ids,
            format_func=lambda pid: f"{pid} — {profiles[pid].get('name', pid)}",
            key="cal_profile_select",
        )
    with top_c2:
        if st.button("+ New blank profile", width="stretch"):
            new_pid = f"camera_{len(profile_ids) + 1}"
            while new_pid in profiles:
                new_pid += "_new"
            blank_profile = {
                "name": f"New Camera ({new_pid})",
                "description": "Custom camera profile calibrated in dashboard.",
                "camera_motion_mode": "fixed",
                "lanes": [
                    {
                        "id": "L1",
                        "approach": "North",
                        "polygon": [[0.35, 0.05], [0.65, 0.05], [0.65, 0.35], [0.35, 0.35]],
                        "queue_polygon": [[0.35, 0.15], [0.65, 0.15], [0.65, 0.35], [0.35, 0.35]],
                    }
                ],
                "phases": [{"id": "P1", "lanes": ["L1"]}],
                "keyframes": [],
            }
            config.save_camera_profile(new_pid, blank_profile)
            st.session_state["_pending_profile_selection"] = {
                "cal_profile_select": new_pid,
                "sidebar_camera_profile": new_pid,
            }
            st.rerun()

    _, profile = config.get_camera_profile(edit_id)
    draft_key = f"cal_lanes_draft_{edit_id}"
    if draft_key not in st.session_state:
        st.session_state[draft_key] = json.loads(json.dumps(profile.get("lanes", [])))
    draft_lanes = st.session_state[draft_key]

    col_left, col_right = st.columns([3, 2])
    edited_lanes = []
    with col_right, st.expander("Advanced: edit lane and queue regions", expanded=False):
        profile_name = st.text_input("Profile display name", value=profile.get("name", edit_id), key=f"pname_{edit_id}")
        profile_desc = st.text_input("Description", value=profile.get("description", ""), key=f"pdesc_{edit_id}")
        motion_options = ["auto", "fixed", "keyframes"]
        cur_motion = profile.get("camera_motion_mode", "auto")
        motion_mode = st.selectbox(
            "Camera motion mode",
            motion_options,
            index=motion_options.index(cur_motion) if cur_motion in motion_options else 0,
            key=f"pmotion_{edit_id}",
            help="`fixed`: static polygons (warns if camera moves); `auto`: ORB+RANSAC zoom/shift tracking; `keyframes`: explicit frame-segment calibrations.",
        )
        show_grid = st.checkbox("Overlay 0.1 normalized coordinate grid", value=True)
        preview_tracked = st.checkbox(
            "Preview tracked/keyframe polygons at inspected frame",
            value=True,
            help="When scrubbing later in a zooming video, shows how `auto` tracking or `keyframes` adjust polygons.",
        )

        btn_add, btn_reset = st.columns(2)
        if btn_add.button("+ Add lane", key=f"add_lane_{edit_id}", width="stretch"):
            idx_num = len(draft_lanes) + 1
            draft_lanes.append(
                {
                    "id": f"L{idx_num}",
                    "approach": "Custom",
                    "polygon": [[0.40, 0.40], [0.60, 0.40], [0.60, 0.60], [0.40, 0.60]],
                    "queue_polygon": [[0.40, 0.45], [0.60, 0.45], [0.60, 0.60], [0.40, 0.60]],
                }
            )
            st.rerun()
        if btn_reset.button("Reset edits", key=f"reset_lane_{edit_id}", width="stretch"):
            st.session_state[draft_key] = json.loads(json.dumps(profile.get("lanes", [])))
            st.rerun()

        remove_idx = None
        for idx, lane in enumerate(draft_lanes):
            lid = lane.get("id", f"L{idx + 1}")
            with st.expander(f"Lane {lid} ({lane.get('approach', '')})", expanded=(idx == 0)):
                c_id, c_app, c_del = st.columns([2, 2, 1])
                new_id = c_id.text_input("Lane ID", value=lid, key=f"lid_{edit_id}_{idx}").strip()
                new_app = c_app.text_input("Approach", value=lane.get("approach", ""), key=f"app_{edit_id}_{idx}").strip()
                if len(draft_lanes) > 1 and c_del.button("Del", key=f"del_{edit_id}_{idx}"):
                    remove_idx = idx
                poly = lane.get("polygon", [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]])
                q_poly = lane.get("queue_polygon") or poly

                if _is_axis_aligned_rect(poly):
                    x0, y0, x1, y1 = _rect_bounds(poly)
                    r1, r2 = st.columns(2)
                    x0 = r1.number_input("Lane x_min", 0.0, 1.0, float(x0), 0.01, key=f"lx0_{edit_id}_{idx}")
                    x1 = r2.number_input("Lane x_max", 0.0, 1.0, float(x1), 0.01, key=f"lx1_{edit_id}_{idx}")
                    y0 = r1.number_input("Lane y_min", 0.0, 1.0, float(y0), 0.01, key=f"ly0_{edit_id}_{idx}")
                    y1 = r2.number_input("Lane y_max", 0.0, 1.0, float(y1), 0.01, key=f"ly1_{edit_id}_{idx}")
                    new_poly = _rect_to_poly(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                else:
                    poly_txt = st.text_area("Lane polygon JSON", value=json.dumps(poly), key=f"lpoly_{edit_id}_{idx}")
                    try:
                        new_poly = json.loads(poly_txt)
                    except json.JSONDecodeError:
                        new_poly = poly

                if _is_axis_aligned_rect(q_poly):
                    qx0, qy0, qx1, qy1 = _rect_bounds(q_poly)
                    q1, q2 = st.columns(2)
                    qx0 = q1.number_input("Queue x_min", 0.0, 1.0, float(qx0), 0.01, key=f"qx0_{edit_id}_{idx}")
                    qx1 = q2.number_input("Queue x_max", 0.0, 1.0, float(qx1), 0.01, key=f"qx1_{edit_id}_{idx}")
                    qy0 = q1.number_input("Queue y_min", 0.0, 1.0, float(qy0), 0.01, key=f"qy0_{edit_id}_{idx}")
                    qy1 = q2.number_input("Queue y_max", 0.0, 1.0, float(qy1), 0.01, key=f"qy1_{edit_id}_{idx}")
                    new_q_poly = _rect_to_poly(min(qx0, qx1), min(qy0, qy1), max(qx0, qx1), max(qy0, qy1))
                else:
                    q_txt = st.text_area("Queue polygon JSON", value=json.dumps(q_poly), key=f"qpoly_{edit_id}_{idx}")
                    try:
                        new_q_poly = json.loads(q_txt)
                    except json.JSONDecodeError:
                        new_q_poly = q_poly

                edited_lanes.append(
                    {
                        "id": new_id or lid,
                        "approach": new_app,
                        "polygon": new_poly,
                        "queue_polygon": new_q_poly,
                    }
                )

        if remove_idx is not None:
            draft_lanes.pop(remove_idx)
            st.rerun()

        st.session_state[draft_key] = edited_lanes
        phases_txt = st.text_area(
            "Compatible phases (`PHASE_ID: LANE1, LANE2`)",
            value=_format_phases_text(profile.get("phases", [])),
            height=80,
            key=f"phases_{edit_id}",
        )
        save_as = st.text_input("Save as profile ID", value=edit_id, key=f"save_id_{edit_id}").strip()
        issues = LaneMapper.validate_lanes(edited_lanes, normalized_only=True)
        if issues:
            for msg in issues:
                st.error(msg)
        else:
            st.success("Polygons are valid, non-overlapping, and queue regions lie inside their lanes.")

        if st.button("Save camera profile to config.yaml", disabled=bool(issues) or not save_as, width="stretch"):
            valid_lane_ids = {l["id"] for l in edited_lanes}
            parsed_phases = _parse_phases_text(phases_txt, valid_lane_ids)
            if not parsed_phases and edited_lanes:
                parsed_phases = [{"id": l["id"], "lanes": [l["id"]]} for l in edited_lanes]
            config.save_camera_profile(
                save_as,
                {
                    "name": profile_name,
                    "description": profile_desc,
                    "camera_motion_mode": motion_mode,
                    "lanes": edited_lanes,
                    "phases": parsed_phases,
                    "keyframes": profile.get("keyframes", []),
                },
            )
            st.session_state["_pending_profile_selection"] = {
                "cal_profile_select": save_as,
                "sidebar_camera_profile": save_as,
            }
            st.rerun()

    with col_left:
        effective_preview = video_path_for_preview
        if not effective_preview and available_videos:
            vid_strs = [str(p) for p in available_videos]
            stem = edit_id.replace("_overhead", "").lower()
            matched = next((v for v in vid_strs if stem and stem in v.lower()), vid_strs[0])
            effective_preview = st.selectbox(
                "Preview frame from ./videos",
                vid_strs,
                index=vid_strs.index(matched),
                key=f"cal_preview_vid_{edit_id}",
            )
        if effective_preview and Path(str(effective_preview)).is_file():
            cap_meta = cv2.VideoCapture(str(effective_preview))
            preview_fps = float(cap_meta.get(cv2.CAP_PROP_FPS) or 0.0)
            cap_meta.release()
            _, total_frames = _extract_preview_frame(effective_preview, 0)
            max_idx = max(0, total_frames - 1)
            # A stored overlay is only valid for the same source and camera profile.
            label = str(preview_source_label or effective_preview)
            source_key = Path(label.removeprefix("uploaded:")).name.lower()
            matching_sessions = [
                row for row in db.get_sessions()
                if row.get("camera_profile") == edit_id
                and Path(str(row.get("source", "")).removeprefix("uploaded:")).name.lower() == source_key
            ]
            st.markdown("**Stored detector and tracker overlay**")
            show_stored_overlay = st.checkbox(
                "Show detections and tracking IDs on this calibration frame",
                value=bool(matching_sessions),
                key=f"cal_stored_overlay_{edit_id}",
                help="Uses saved detections from this exact video and camera profile. An empty box area means YOLO did not detect that visible vehicle.",
            )
            selected_session = None
            if show_stored_overlay and matching_sessions:
                sess_by_id = {int(row["id"]): row for row in matching_sessions}
                default_sid = next(
                    (int(row["id"]) for row in matching_sessions
                     if int(row["id"]) == st.session_state.get("session_id")),
                    int(matching_sessions[0]["id"]),
                )
                selected_sid = st.selectbox(
                    "Processed run to overlay",
                    list(sess_by_id),
                    index=list(sess_by_id).index(default_sid),
                    format_func=lambda sid: (
                        f"#{sid} · {sess_by_id[sid]['status']} · "
                        f"{float(sess_by_id[sid].get('fps') or 0):.1f} fps · "
                        f"{sess_by_id[sid].get('model_path') or 'model unknown'}"
                    ),
                    key=f"cal_overlay_session_{edit_id}_{source_key}",
                )
                selected_session = db.get_session(selected_sid) or sess_by_id[selected_sid]
                st.session_state["session_id"] = selected_sid
                selected_snapshot = selected_session.get("config_snapshot") or {}
                selected_mode = selected_snapshot.get("inference_mode")
                st.info(
                    f"Preview video: **{Path(str(effective_preview)).name}** · "
                    f"Detection data from session **#{selected_sid}** "
                    f"({Path(str(selected_session.get('source', 'unknown'))).name}, "
                    f"started {selected_session.get('started_at', 'time unknown')}) · "
                    f"camera profile: **{selected_session.get('camera_profile') or 'unknown'}**"
                )
                st.caption(
                    f"Model: `{selected_session.get('model_path') or 'unknown'}` · "
                    f"inference: `{selected_mode or 'legacy full-frame (not recorded)'}` · "
                    f"image size: `{selected_snapshot.get('imgsz', 'unknown')}` · "
                    f"confidence: `{selected_snapshot.get('confidence', 'unknown')}`. "
                    "The frame slider changes the preview frame; the run selector changes which saved detections are drawn."
                )
                if not selected_mode:
                    st.warning(
                        "This is a legacy stored full-frame result, not a fresh tiled-inference run. "
                        "Start processing this video again to save detections from the currently selected mode."
                    )
            elif show_stored_overlay:
                st.info(
                    "No stored run matches this video and camera profile. Process this video with the selected profile first; "
                    "the calibration overlay will then use its real detections."
                )
            slider_key = f"cal_frame_idx_{edit_id}"
            if slider_key not in st.session_state:
                # The middle is usually a useful overview frame and avoids an empty opening frame.
                st.session_state[slider_key] = max_idx // 2

            frame_idx = st.slider(
                "Preview frame (move this only if the camera view changes)",
                min_value=0,
                max_value=max_idx,
                step=1,
                key=slider_key,
            )
            frame, _ = _extract_preview_frame(effective_preview, frame_idx)
            if frame is not None:
                keyframes = profile.get("keyframes") or []
                active_lanes, anchor_frame = select_keyframe_lanes(edited_lanes, keyframes, frame_idx)
                draw_lanes = active_lanes
                view_note = "Static frame-0 calibration"
                if preview_tracked and motion_mode == "auto" and frame_idx != anchor_frame:
                    tracker, view_state = _estimate_view_transform_to_frame(
                        effective_preview, anchor_frame, frame_idx
                    )
                    if tracker is not None and view_state is not None:
                        draw_lanes, vis = tracker.transform_lanes(active_lanes, frame.shape)
                        view_note = (
                            f"Auto-tracked from frame {anchor_frame}: "
                            f"scale={view_state['scale']:.2f}x, shift={view_state['shift_norm']:.1%}"
                        )
                        low_vis = [lid for lid, vf in vis.items() if vf < 0.25]
                        if low_vis:
                            st.warning(
                                f"At frame {frame_idx}, camera zoom shifted lane(s) {', '.join(low_vis)} mostly outside the viewport."
                            )
                elif motion_mode == "fixed" and frame_idx > 0:
                    tracker, view_state = _estimate_view_transform_to_frame(effective_preview, 0, frame_idx)
                    if view_state and view_state.get("view_changed"):
                        st.warning(
                            f"Camera view changed between frame 0 and frame {frame_idx} "
                            f"(scale={view_state['scale']:.2f}x, shift={view_state['shift_norm']:.1%}). "
                            "Switch motion mode to `auto` or save a keyframe below."
                        )

                preview_mapper = LaneMapper(draw_lanes)
                overlay = preview_mapper.draw_lanes(frame.copy(), show_grid=show_grid)
                overlay_caption = (
                    f"Frame {frame_idx}/{max_idx} ({effective_preview}) · {view_note} · "
                    "Blue = Lane polygon · Yellow = Queue polygon"
                )
                if show_stored_overlay and selected_session:
                    history_rows = db.get_history(session_id=selected_session["id"])
                    sample_times = sorted({round(float(row["video_time_s"]), 4) for row in history_rows})
                    detection_rows = db.get_detections(selected_session["id"], limit=100000)
                    session_fps = float(selected_session.get("fps") or preview_fps or 0.0)
                    if session_fps <= 0:
                        st.warning("The stored run has no valid frame-rate metadata, so its detections cannot be aligned to this frame.")
                    else:
                        aligned_overlay, current_detections, sample_time = _draw_stored_tracking_overlay(
                            frame, detection_rows, sample_times,
                            frame_idx / session_fps,
                            selected_session.get("config_snapshot") or {},
                            draw_lanes, session_fps,
                        )
                        if aligned_overlay is None:
                            st.caption("This frame is outside the stored analyzed samples; move the slider to a nearby sampled frame.")
                        else:
                            overlay = aligned_overlay
                            tracked_count = sum(d.get("vehicle_id") is not None for d in current_detections)
                            no_id_count = len(current_detections) - tracked_count
                            overlay_caption += (
                                f" · Stored sample t={sample_time:.2f}s · {len(current_detections)} detections: "
                                f"{tracked_count} tracked, {no_id_count} detected without ID"
                            )
                st.image(
                    cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                    caption=overlay_caption,
                    width="stretch",
                )
                if show_stored_overlay and selected_session:
                    st.caption(
                        "Solid colored box + trail = detection with tracking ID. Dashed gray [NO ID] = YOLO detected "
                        "the vehicle but the tracker did not assign an ID. A visible vehicle with no box was missed by "
                        "YOLO, so the tracker had nothing to track. Detection coverage depends on model, resolution, "
                        "camera angle, and confidence threshold."
                    )
                else:
                    st.caption("Enable the stored overlay after processing this exact video/profile to inspect real detections and track IDs here.")

                kf_c1, kf_c2 = st.columns([2, 1])
                kf_c1.caption(f"Saved calibration keyframes in profile: {len(keyframes)}")
                if kf_c2.button(f"Save keyframe @ frame {frame_idx}", disabled=bool(issues), width="stretch"):
                    new_kfs = [kf for kf in keyframes if int(kf.get("frame_index", -1)) != int(frame_idx)]
                    new_kfs.append({"frame_index": int(frame_idx), "lanes": edited_lanes})
                    new_kfs.sort(key=lambda kf: int(kf["frame_index"]))
                    updated_prof = dict(profile)
                    updated_prof["keyframes"] = new_kfs
                    config.save_camera_profile(edit_id, updated_prof)
                    st.success(f"Saved keyframe at frame {frame_idx} to profile '{edit_id}'.")
            else:
                st.warning("Could not decode the selected frame for preview.")
        else:
            st.info(
                "Upload a video or select one from `./videos` in the sidebar to preview polygons over a real frame."
            )


def _ensure_uploaded_temp(uploaded):
    """Persist uploaded video bytes across reruns in a managed temp file for preview and processing."""
    if uploaded is None:
        return None
    sig = (uploaded.name, uploaded.size)
    cached = st.session_state.get("uploaded_video_cache")
    if cached and cached.get("sig") == sig and Path(cached["path"]).is_file():
        return cached["path"]
    if cached and cached.get("path") and Path(cached["path"]).is_file():
        try:
            Path(cached["path"]).unlink()
        except OSError:
            pass
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix or ".mp4") as tmp:
        tmp.write(uploaded.getbuffer())
        temp_path = tmp.name
    st.session_state["uploaded_video_cache"] = {"sig": sig, "path": temp_path, "name": uploaded.name}
    return temp_path


def _suggest_profile_for_source(source_name, profile_ids):
    """Return matching profile ID only when filename matches; never silently pick an unrelated camera."""
    lower = str(source_name or "").lower()
    for pid in profile_ids:
        stem = pid.replace("_overhead", "").lower()
        if stem and stem in lower:
            return pid
    return UNSELECTED_PROFILE


def _apply_pending_profile_selection():
    """Apply profile widget values before Streamlit instantiates those widgets."""
    pending = st.session_state.pop("_pending_profile_selection", None)
    if not isinstance(pending, dict):
        return
    for key in ("sidebar_camera_profile", "cal_profile_select"):
        if key in pending:
            st.session_state[key] = pending[key]


def _run_processing_job(
    process_source,
    source_label,
    selected_profile,
    selected_model,
    max_frames,
    stride,
    confidence,
    imgsz,
    stationary_speed_px_s,
    show_live_preview,
    motion_mode=None,
    tracking_overlay=False,
    trail_max_points=15,
    trail_max_age_s=2.5,
    inference_mode="tiled",
    tile_size=1280,
    tile_overlap=0.25,
):
    progress_bar = st.progress(0.0, text=f"Loading configured YOLO model for `{source_label}`…")
    status_line = st.empty()
    preview = st.empty() if show_live_preview else None
    if show_live_preview:
        legend_txt = "Blue = Lane · Yellow = Queue"
        if tracking_overlay:
            legend_txt += (
                " · Colored box + trail = Tracked (#ID) · Dashed gray box [NO ID] = Untracked detection "
                "(visual diagnostic only; ID switches/misses can occur)"
            )
        st.caption(legend_txt)

    def update(state):
        total = state["total_frames"]
        frac = min(1.0, (state["frame_index"] + 1) / total) if total else 0.0
        vs = state.get("view_state") or {}
        view_txt = (
            f" · scale {vs.get('scale', 1.0):.2f}x"
            if vs.get("view_changed")
            else ""
        )
        progress_bar.progress(
            frac,
            text=(
                f"Analyzing {source_label} · frame {state['frame_index'] + 1}"
                + (f"/{total}" if total else "")
                + f" · video time {state['video_time_s']:.1f}s{view_txt}"
            ),
        )
        tracked_n = state.get("tracked_count", 0)
        untracked_n = state.get("untracked_count", 0)
        det_detail = (
            f"{len(state['detections'])} ({tracked_n} with ID, {untracked_n} no ID)"
            if state["detections"]
            else "0"
        )
        status_line.caption(
            f"Profile `{selected_profile}` · sampled frames: {state['processed_count']} · "
            f"latest sampled frame: {det_detail} detections"
        )
        if state.get("measurement_warning"):
            status_line.warning(state["measurement_warning"])
        if preview is not None and state.get("frame") is not None:
            p_frame = state["frame"]
            if p_frame.shape[1] > 960:
                p_h = max(1, int(round(p_frame.shape[0] * 960.0 / p_frame.shape[1])))
                p_frame = cv2.resize(p_frame, (960, p_h))
            preview.image(
                cv2.cvtColor(p_frame, cv2.COLOR_BGR2RGB),
                caption=f"Video time {state['video_time_s']:.1f}s",
                width="stretch",
            )

    last = process_video(
        process_source,
        on_frame=update,
        model_path=selected_model,
        max_frames=int(max_frames) or None,
        frame_stride=int(stride),
        camera_profile=selected_profile,
        confidence=float(confidence),
        imgsz=int(imgsz),
        stationary_speed_px_s=float(stationary_speed_px_s),
        source_label=source_label,
        camera_motion_mode=motion_mode,
        tracking_overlay=bool(tracking_overlay),
        trail_max_points=int(trail_max_points),
        trail_max_age_s=float(trail_max_age_s),
        render_preview=bool(show_live_preview),
        inference_mode=inference_mode,
        tile_size=int(tile_size),
        tile_overlap=float(tile_overlap),
    )
    progress_bar.progress(1.0, text=f"Complete: {source_label}")
    return last


def main():
    # Apply button-triggered changes before creating either keyed profile widget.
    _apply_pending_profile_selection()

    config = Config("config.yaml")
    db = DBManager(config.get("database.url"))
    detection_cfg = config.get("detection", {}) or {}
    traffic_cfg = config.get("traffic", {}) or {}

    st.title("🚦 Traffic Signal Analysis")
    st.caption(
        "Simple workflow: choose one video, click **Analyze this video**, then review the results below. "
        "The matching camera setup is selected by the video name."
    )

    page = st.sidebar.radio(
        "Open section",
        ["Results", "Simulation", "Camera setup"],
        key="dashboard_page",
        help="Simulation shows a visual replay of stored measurements and explains the calculations.",
    )
    st.sidebar.header("1. Choose a video")
    video_dir = Path("videos")
    existing = (
        sorted([*video_dir.glob("*.mp4"), *video_dir.glob("*.mov"), *video_dir.glob("*.avi")])
        if video_dir.exists()
        else []
    )
    source_mode = st.sidebar.radio(
        "Video source",
        ["Project video", "Upload new video"] if existing else ["Upload new video"],
        help="Choose one source. The videos already in ./videos are ready to use.",
    )
    uploaded = None
    choice = ""
    if source_mode == "Project video" and existing:
        choice = st.sidebar.selectbox(
            "Choose a project video",
            [str(p) for p in existing],
            format_func=lambda path: Path(path).name,
            help="Choose the video you want to analyze. Its matching camera setup is selected automatically.",
        )
    else:
        uploaded = st.sidebar.file_uploader("Choose an MP4, MOV, AVI, or MKV video", type=["mp4", "mov", "avi", "mkv"])

    uploaded_path = _ensure_uploaded_temp(uploaded)
    source = None
    source_label = None
    preview_video_path = None
    if uploaded is not None and uploaded_path:
        source = uploaded_path
        source_label = f"uploaded:{uploaded.name}"
        preview_video_path = uploaded_path
    elif choice:
        source = choice
        source_label = choice
        preview_video_path = choice
    profiles = config.list_camera_profiles()
    profile_ids = list(profiles.keys())
    profile_choices = [UNSELECTED_PROFILE, *profile_ids]

    if source_label and st.session_state.get("last_selected_source") != source_label:
        st.session_state["last_selected_source"] = source_label
        st.session_state["sidebar_camera_profile"] = _suggest_profile_for_source(source_label, profile_ids)
    elif source_label is None:
        st.session_state["last_selected_source"] = None

    with st.sidebar.expander("Advanced settings (usually leave these unchanged)"):
        camera = st.checkbox("Use webcam instead of a video", value=False)
        current_prof = st.session_state.get("sidebar_camera_profile")
        if current_prof not in profile_choices:
            st.session_state["sidebar_camera_profile"] = (
                profile_ids[0] if (source_label is None and profile_ids) else UNSELECTED_PROFILE
            )
        selected_profile = st.selectbox(
            "Camera profile",
            profile_choices,
            key="sidebar_camera_profile",
            format_func=lambda pid: (
                "Choose a camera profile"
                if pid == UNSELECTED_PROFILE
                else profiles[pid].get("name", pid)
            ),
        )
        model_files = sorted(str(p) for p in Path("models").glob("*.pt")) if Path("models").exists() else []
        active_default_model = detection_cfg.get("overhead_model_path") or detection_cfg.get("model_path", "models/yolov8n.pt")
        model_choices = list(dict.fromkeys([active_default_model, *model_files]))
        selected_model = st.selectbox("YOLO model weights", model_choices, index=0)
        inference_mode_options = ["tiled", "full_frame"]
        configured_mode = detection_cfg.get("inference_mode", "tiled")
        inference_mode = st.selectbox(
            "Inference mode",
            inference_mode_options,
            index=inference_mode_options.index(configured_mode if configured_mode in inference_mode_options else "full_frame"),
            format_func=lambda mode: "Overlapping image tiles (recommended for small vehicles)" if mode == "tiled" else "Whole frame",
        )
        confidence = st.slider("Confidence threshold", 0.01, 0.90, float(detection_cfg.get("confidence", 0.15)), 0.01)
        imgsz_options = [640, 960, 1280, 1920]
        cfg_imgsz = int(detection_cfg.get("imgsz", 1920))
        if cfg_imgsz not in imgsz_options:
            imgsz_options.append(cfg_imgsz)
            imgsz_options.sort()
        imgsz = st.selectbox("Model image size", imgsz_options, index=imgsz_options.index(cfg_imgsz))
        tile_size_options = [640, 960, 1280, 1600]
        configured_tile_size = int(detection_cfg.get("tile_size", 1280))
        if configured_tile_size not in tile_size_options:
            tile_size_options.append(configured_tile_size)
            tile_size_options.sort()
        tile_size = st.selectbox("Tile size", tile_size_options, index=tile_size_options.index(configured_tile_size), disabled=inference_mode != "tiled")
        tile_overlap = st.slider("Tile overlap", 0.0, 0.5, float(detection_cfg.get("tile_overlap", 0.15)), 0.05, disabled=inference_mode != "tiled")
        stationary_speed = st.number_input("Stationary threshold (px/s)", 1.0, 100.0, float(traffic_cfg.get("stationary_speed_px_s", 15.0)), 1.0)
        stride = st.number_input("Analyze every Nth frame", min_value=1, max_value=30, value=int(detection_cfg.get("frame_stride", 3)))
        max_frames = st.number_input("Maximum frames (0 means the whole video)", min_value=0, value=0, step=100)
        show_live_preview = st.checkbox("Show preview while processing", value=False)
        show_tracking_overlay = st.checkbox(
            "Show vehicle-tracking overlay (save boxes, IDs, and trails)",
            value=bool(detection_cfg.get("tracking_overlay", False)),
        )
        trail_max_points = int(detection_cfg.get("trail_max_points", 15))
        trail_max_age_s = float(detection_cfg.get("trail_max_age_s", 2.5))
        if show_tracking_overlay:
            trail_c1, trail_c2 = st.columns(2)
            trail_max_points = trail_c1.number_input("Trail points", min_value=2, max_value=60, value=trail_max_points, step=1)
            trail_max_age_s = trail_c2.number_input("Trail window (s)", min_value=0.5, max_value=10.0, value=trail_max_age_s, step=0.5)

    if source_label and not camera:
        suggested = _suggest_profile_for_source(source_label, profile_ids)
        if suggested != UNSELECTED_PROFILE:
            st.sidebar.caption(f"Camera setup selected automatically: **{profiles[suggested].get('name', suggested)}**")
        elif selected_profile == UNSELECTED_PROFILE:
            st.sidebar.warning("This video needs a camera profile. Open Camera Profile & Calibration to set one up.")

    if camera:
        source, source_label, preview_video_path = 0, "webcam:0", None
    needs_calibration = source is not None and selected_profile == UNSELECTED_PROFILE
    start_clicked = st.sidebar.button(
        "2. Analyze this video",
        type="primary",
        disabled=(source is None or needs_calibration),
        width="stretch",
    )
    if source is None:
        st.sidebar.caption("Choose a project video or upload one above to begin.")
    if source is not None:
        st.sidebar.caption("Analysis saves measured detections and lane results to the project database.")
    preanalyze_clicked = False

    if needs_calibration:
        warn_col, btn_col = st.columns([4, 1])
        warn_col.warning(
            f"Video `{source_label}` has no matching camera profile selected. "
            "Pick an existing profile if this clip uses the same fixed camera, or create a dedicated profile to calibrate it."
        )
        if btn_col.button("Create profile for this video", type="primary", width="stretch"):
            raw_stem = Path(str(source_label).replace("uploaded:", "")).stem.lower()
            safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in raw_stem).strip("_") or "custom_cam"
            new_pid = safe_stem
            suffix_n = 2
            while new_pid in profiles:
                new_pid = f"{safe_stem}_{suffix_n}"
                suffix_n += 1
            starter_profile = {
                "name": f"Custom · {raw_stem}",
                "description": f"Calibrated for {source_label}",
                "camera_motion_mode": "auto",
                "lanes": [
                    {
                        "id": "L1",
                        "approach": "Approach 1",
                        "polygon": [[0.10, 0.25], [0.40, 0.25], [0.40, 0.75], [0.10, 0.75]],
                        "queue_polygon": [[0.20, 0.30], [0.40, 0.30], [0.40, 0.70], [0.20, 0.70]],
                    },
                    {
                        "id": "L2",
                        "approach": "Approach 2",
                        "polygon": [[0.60, 0.25], [0.90, 0.25], [0.90, 0.75], [0.60, 0.75]],
                        "queue_polygon": [[0.60, 0.30], [0.80, 0.30], [0.80, 0.70], [0.60, 0.70]],
                    },
                ],
                "phases": [{"id": "P1", "lanes": ["L1", "L2"]}],
                "keyframes": [],
            }
            config.save_camera_profile(new_pid, starter_profile)
            st.session_state["_pending_profile_selection"] = {
                "sidebar_camera_profile": new_pid,
                "cal_profile_select": new_pid,
            }
            st.session_state["last_selected_source"] = source_label
            st.rerun()

    if start_clicked and source is not None and not needs_calibration:
        try:
            last = _run_processing_job(
                source,
                source_label,
                selected_profile,
                selected_model,
                max_frames,
                stride,
                confidence,
                imgsz,
                stationary_speed,
                show_live_preview,
                tracking_overlay=show_tracking_overlay,
                trail_max_points=trail_max_points,
                trail_max_age_s=trail_max_age_s,
                inference_mode=inference_mode,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
            )
            if last:
                st.session_state["session_id"] = last["session_id"]
                st.session_state["latest_preview"] = last["frame"]
                st.session_state["latest_preview_session_id"] = last["session_id"]
            st.rerun()
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

    if preanalyze_clicked and existing:
        try:
            last = None
            for vid_path in existing:
                vid_profile = _suggest_profile_for_source(str(vid_path), profile_ids)
                if vid_profile == UNSELECTED_PROFILE:
                    continue
                last = _run_processing_job(
                    str(vid_path),
                    str(vid_path),
                    vid_profile,
                    selected_model,
                    max_frames,
                    stride,
                    confidence,
                    imgsz,
                    stationary_speed,
                    show_live_preview,
                    tracking_overlay=show_tracking_overlay,
                    trail_max_points=trail_max_points,
                    trail_max_age_s=trail_max_age_s,
                    inference_mode=inference_mode,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                )
            if last:
                st.session_state["session_id"] = last["session_id"]
                st.session_state["latest_preview"] = last["frame"]
                st.session_state["latest_preview_session_id"] = last["session_id"]
            st.rerun()
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Batch pre-analysis failed: {exc}")

    if page == "Results":
        _render_analysis_tab(config, db)
    elif page == "Simulation":
        _render_simple_simulation_tab(config)
    else:
        cal_prof = selected_profile if selected_profile != UNSELECTED_PROFILE else (profile_ids[0] if profile_ids else "default")
        _render_calibration_tab(
            config, cal_prof, preview_video_path, db,
            available_videos=existing, preview_source_label=source_label,
        )

    st.divider()
    st.caption(
        "Waiting time uses tracked pixel displacement and video timestamps. It is approximate; "
        "physical speed requires camera calibration. Queue length counts tracked detections inside "
        "configured stop-line queue polygons."
    )


if __name__ == "__main__":
    main()
