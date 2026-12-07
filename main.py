"""Video processing entry point. Produces recommendations only; controls no hardware."""
import cv2
from src.utils.config import Config
from src.detection.vehicle_detector import TrackTrailHistory, VehicleDetector
from src.lane_mapping.lane_mapper import LaneMapper
from src.lane_mapping.view_tracker import CameraViewTracker, select_keyframe_lanes
from src.density.density_estimator import DensityEstimator
from src.queue.queue_estimator import QueueEstimator
from src.prediction.traffic_predictor import TrafficPredictor
from src.signal_control.signal_optimizer import SignalOptimizer
from src.database.db_manager import DBManager
from src.emergency.emergency_detector import EmergencyDetector


def build_pipeline(
    config_path="config.yaml",
    model_path=None,
    db_url=None,
    camera_profile=None,
    confidence=None,
    imgsz=None,
    class_mapping=None,
    stationary_speed_px_s=None,
    camera_motion_mode=None,
    inference_mode=None,
    tile_size=None,
    tile_overlap=None,
):
    """Instantiate pipeline modules and resolved camera profile/model settings."""
    config = Config(config_path)
    detection = config.get("detection", {}) or {}
    traffic = config.get("traffic", {}) or {}
    emergency_cfg = config.get("emergency", {}) or {}

    profile_id, profile = config.get_camera_profile(camera_profile)
    lanes = profile.get("lanes", [])
    lane_issues = LaneMapper.validate_lanes(lanes)
    if lane_issues:
        raise ValueError(
            f"Invalid lane configuration in camera profile '{profile_id}': " + "; ".join(lane_issues)
        )

    for kf in profile.get("keyframes", []) or []:
        kf_issues = LaneMapper.validate_lanes(kf.get("lanes", []))
        if kf_issues:
            raise ValueError(
                f"Invalid keyframe (frame {kf.get('frame_index')}) in profile '{profile_id}': "
                + "; ".join(kf_issues)
            )

    overhead_path = detection.get("overhead_model_path") if not model_path else None
    base_model_path = model_path or detection.get("model_path")
    conf_value = detection.get("confidence", 0.15) if confidence is None else confidence
    imgsz_value = detection.get("imgsz", 1920) if imgsz is None else imgsz
    mapping_value = detection.get("class_mapping") if class_mapping is None else class_mapping
    motion_mode = camera_motion_mode or profile.get("camera_motion_mode", "auto")
    inference_mode_value = inference_mode or detection.get("inference_mode", "full_frame")
    tile_size_value = detection.get("tile_size", 1280) if tile_size is None else tile_size
    tile_overlap_value = detection.get("tile_overlap", 0.25) if tile_overlap is None else tile_overlap

    detector = VehicleDetector(
        model_path=base_model_path,
        confidence=conf_value,
        tracker=detection.get("tracker", "bytetrack.yaml"),
        imgsz=imgsz_value,
        class_mapping=mapping_value,
        overhead_model_path=overhead_path,
        inference_mode=inference_mode_value,
        tile_size=tile_size_value,
        tile_overlap=tile_overlap_value,
        tile_tracker_buffer=detection.get("tile_tracker_buffer", 30),
        multi_orientation=detection.get("multi_orientation", False),
    )

    opt_cfg = dict(config.get("optimization", {}) or {})
    if profile.get("phases"):
        opt_cfg["phases"] = profile["phases"]

    return {
        "config": config,
        "profile_id": profile_id,
        "profile": profile,
        "camera_motion_mode": motion_mode,
        "detector": detector,
        "mapper": LaneMapper(lanes),
        "view_tracker": CameraViewTracker(mode=motion_mode),
        "density": DensityEstimator(traffic.get("vehicle_weights"), traffic.get("density_thresholds")),
        "queue": QueueEstimator(
            traffic.get("stationary_speed_px_s", 15)
            if stationary_speed_px_s is None
            else float(stationary_speed_px_s),
            occlusion_grace_s=traffic.get("occlusion_grace_s", 1.5),
        ),
        "predictor": TrafficPredictor(
            window=config.get("prediction.window", 5),
            trend_weight=config.get("prediction.trend_weight", 0.25),
        ),
        "optimizer": SignalOptimizer(opt_cfg),
        "db": DBManager(db_url or config.get("database.url")),
        "emergency_detector": EmergencyDetector(
            emergency_cfg.get("model_path"),
            emergency_cfg.get("class_names"),
            emergency_cfg.get("confidence", 0.4),
        ),
    }


def create_pipeline(
    config_path="config.yaml",
    model_path=None,
    db_url=None,
    camera_profile=None,
    confidence=None,
    imgsz=None,
    inference_mode=None,
    tile_size=None,
    tile_overlap=None,
):
    """Compatibility helper returning the 9 pipeline components."""
    p = build_pipeline(
        config_path=config_path,
        model_path=model_path,
        db_url=db_url,
        camera_profile=camera_profile,
        confidence=confidence,
        imgsz=imgsz,
        inference_mode=inference_mode,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )
    return (
        p["config"],
        p["detector"],
        p["mapper"],
        p["density"],
        p["queue"],
        p["predictor"],
        p["optimizer"],
        p["db"],
        p["emergency_detector"],
    )


def process_video(
    source,
    on_frame=None,
    config_path="config.yaml",
    model_path=None,
    db_url=None,
    max_frames=None,
    frame_stride=1,
    camera_profile=None,
    confidence=None,
    imgsz=None,
    class_mapping=None,
    stationary_speed_px_s=None,
    source_label=None,
    camera_motion_mode=None,
    tracking_overlay=None,
    trail_max_points=None,
    trail_max_age_s=None,
    render_preview=True,
    inference_mode=None,
    tile_size=None,
    tile_overlap=None,
):
    """Process a path or webcam index; return session ID and most recent measured state."""
    p = build_pipeline(
        config_path=config_path,
        model_path=model_path,
        db_url=db_url,
        camera_profile=camera_profile,
        confidence=confidence,
        imgsz=imgsz,
        class_mapping=class_mapping,
        stationary_speed_px_s=stationary_speed_px_s,
        camera_motion_mode=camera_motion_mode,
        inference_mode=inference_mode,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )
    detector = p["detector"]
    base_mapper = p["mapper"]
    view_tracker = p["view_tracker"]
    density = p["density"]
    queue = p["queue"]
    predictor = p["predictor"]
    optimizer = p["optimizer"]
    db = p["db"]
    emergency_detector = p["emergency_detector"]
    profile_id = p["profile_id"]
    profile = p["profile"]
    keyframes = profile.get("keyframes") or []
    detection_cfg = p["config"].get("detection", {}) or {}
    use_overlay = bool(
        detection_cfg.get("tracking_overlay", False) if tracking_overlay is None else tracking_overlay
    )
    max_pts = int(detection_cfg.get("trail_max_points", 15) if trail_max_points is None else trail_max_points)
    max_age = float(detection_cfg.get("trail_max_age_s", 2.5) if trail_max_age_s is None else trail_max_age_s)
    trail_history = (
        TrackTrailHistory(
            max_points=max_pts,
            max_age_s=max_age,
            occlusion_grace_s=queue.occlusion_grace_s,
        )
        if use_overlay
        else None
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(frame_stride))
    sample_interval_s = stride / max(float(fps), 1.0)

    config_snapshot = {
        "camera_profile": profile_id,
        "profile_name": profile.get("name", profile_id),
        "camera_motion_mode": view_tracker.mode,
        "lanes": profile.get("lanes", []),
        "keyframes_count": len(keyframes),
        "phases": optimizer.phases,
        "model_path": detector.model_path,
        "using_overhead_model": detector.using_overhead_model,
        "confidence": detector.confidence,
        "imgsz": detector.imgsz,
        "inference_mode": detector.inference_mode,
        "tile_size": detector.tile_size,
        "tile_overlap": detector.tile_overlap,
        "tile_tracker_buffer": detector.tile_tracker_buffer,
        "multi_orientation": detector.multi_orientation,
        "class_mapping": {str(k): v for k, v in detector.class_id_to_type.items()},
        "frame_stride": stride,
        "stationary_speed_px_s": queue.stationary_speed_px_s,
        "occlusion_grace_s": queue.occlusion_grace_s,
        "tracking_overlay": use_overlay,
        "trail_max_points": max_pts,
        "trail_max_age_s": max_age,
    }
    session_id = db.create_session(
        str(source_label or source),
        fps,
        width,
        height,
        camera_profile=profile_id,
        model_path=detector.model_path,
        config_snapshot=config_snapshot,
    )
    lane_ids = [lane["id"] for lane in base_mapper.lanes]
    frame_index = processed = 0
    last_lane_measurement_time_s = None
    latest = {}
    last_render_inputs = None

    try:
        while max_frames is None or processed < max_frames:
            # Advance the decoder without materializing a BGR image for frames
            # that will be skipped by the configured stride. `retrieve()` on
            # sampled indices returns the same decoded frame as `read()`, so
            # detector/tracker inputs and the improved annotations stay intact.
            current_index = frame_index
            ok = cap.grab()
            if not ok:
                break
            frame_index += 1
            if current_index % stride != 0:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break

            video_time_s = current_index / max(float(fps), 1.0)
            detections = detector.detect(frame)

            active_lanes, anchor_frame = select_keyframe_lanes(base_mapper.lanes, keyframes, current_index)
            view_state = view_tracker.update(
                frame,
                exclude_boxes=[d["bounding_box"] for d in detections],
                anchor_id=anchor_frame if keyframes else 0,
            )
            transformed_lanes, lane_visibility = view_tracker.transform_lanes(active_lanes, frame.shape)
            frame_mapper = LaneMapper(transformed_lanes)
            visible_lane_ids = [
                lane["id"] for lane in active_lanes
                if lane_visibility.get(lane["id"], 1.0) >= 0.25
            ]
            all_lanes_visible = all(
                lane_visibility.get(lane_id, 1.0) >= 0.25 for lane_id in lane_ids
            )

            for det in detections:
                lane_id, _ = frame_mapper.assign_vehicle_to_lane(det["bounding_box"], frame.shape)
                det["lane_id"] = (
                    lane_id
                    if lane_id in visible_lane_ids and lane_visibility.get(lane_id, 1.0) >= 0.25
                    else "unassigned"
                )

            queue.update_tracks(
                detections,
                video_time_s,
                fps,
                frame_mapper,
                frame.shape,
                sample_interval_s=sample_interval_s,
            )
            # Do not write zeros for lanes that the moving camera no longer shows.
            # Missing visibility is not evidence of an empty lane.
            lane_stats = density.calculate_lane_stats(detections, visible_lane_ids)
            if lane_stats:
                last_lane_measurement_time_s = video_time_s
            queue_stats = queue.estimate_queue_length(detections)
            for lane in visible_lane_ids:
                lane_stats[lane].update(
                    queue_stats.get(
                        lane,
                        {
                            "queue_length": 0,
                            "stopped_vehicles": 0,
                            "avg_wait_time": 0.0,
                            "max_wait_time": 0.0,
                            "total_wait_time": 0.0,
                        },
                    )
                )
                predictor.observe(lane, lane_stats[lane]["weighted_density"])
                lane_stats[lane]["predicted_density_baseline"] = predictor.predict(lane)

            # Recommendations require a complete view of all configured approaches.
            recommendation = (
                optimizer.recommend(lane_stats, video_time_s)
                if all_lanes_visible and len(visible_lane_ids) == len(lane_ids)
                else None
            )
            emergency_events = emergency_detector.detect_frame(frame, frame_mapper)
            if emergency_events and recommendation:
                emergency_lane = emergency_events[0].get("lane_id")
                phase = next((ph for ph in optimizer.phases if emergency_lane in ph.get("lanes", [])), None)
                if phase:
                    recommendation.update(
                        phase_id=phase["id"],
                        lanes=phase["lanes"],
                        green_duration_s=optimizer.max_green,
                        starvation_warning=False,
                        reason=f"Configured emergency model detected {emergency_events[0]['vehicle_type']} in {emergency_lane}",
                    )

            if trail_history is not None:
                trail_history.update(detections, video_time_s, sample_interval_s=sample_interval_s)

            db.save_frame(
                session_id,
                video_time_s,
                detections,
                lane_stats,
                recommendation,
                recommendation["phase_id"] if recommendation else None,
            )

            def _render_frame(raw_frame, f_mapper, f_dets):
                canvas = f_mapper.draw_lanes(raw_frame.copy())
                if use_overlay:
                    canvas = detector.draw_detections(
                        canvas, f_dets, trail_history=trail_history, draw_legend=True
                    )
                return canvas

            annotated = _render_frame(frame, frame_mapper, detections) if render_preview else None
            last_render_inputs = (frame, frame_mapper, detections)
            processed += 1
            tracked_count = sum(1 for d in detections if d.get("vehicle_id") is not None)
            latest = {
                "session_id": session_id,
                "camera_profile": profile_id,
                "frame_index": current_index,
                "processed_count": processed,
                "video_time_s": video_time_s,
                "detections": detections,
                "tracked_count": tracked_count,
                "untracked_count": len(detections) - tracked_count,
                "tracking_overlay": use_overlay,
                "lane_stats": lane_stats,
                "recommendation": recommendation,
                "view_state": view_state,
                "lane_visibility": lane_visibility,
                "measurement_warning": (
                    "Lane measurements unavailable: one or more configured lane regions are mostly outside the camera view."
                    if not all_lanes_visible else None
                ),
                "frame": annotated,
                "fps": fps,
                "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            }
            if on_frame:
                on_frame(latest)

        if last_render_inputs is not None and latest.get("frame") is None:
            raw_f, f_map, f_dets = last_render_inputs
            canvas = f_map.draw_lanes(raw_f.copy())
            if use_overlay:
                canvas = detector.draw_detections(
                    canvas, f_dets, trail_history=trail_history, draw_legend=True
                )
            latest["frame"] = canvas

        view_summary = view_tracker.summary()
        config_snapshot["last_video_time_s"] = float(latest.get("video_time_s", 0.0))
        config_snapshot["last_lane_measurement_time_s"] = last_lane_measurement_time_s
        config_snapshot["view_summary"] = view_summary
        if latest:
            latest["view_summary"] = view_summary
        db.finish_session(session_id, "complete", config_snapshot=config_snapshot)
        return latest
    except Exception:
        config_snapshot["view_summary"] = view_tracker.summary()
        db.finish_session(session_id, "failed", config_snapshot=config_snapshot)
        raise
    finally:
        cap.release()


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Traffic video path or webcam index (for example 0)")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--profile", "--camera-profile", dest="camera_profile", help="Camera profile ID from config.yaml")
    parser.add_argument("--motion-mode", choices=["auto", "fixed", "keyframes"], help="Camera motion handling mode")
    parser.add_argument("--model", dest="model_path", help="Override YOLO weights path")
    parser.add_argument("--conf", type=float, dest="confidence", help="Override detection confidence (0..1]")
    parser.add_argument("--imgsz", type=int, help="Override YOLO inference image size")
    parser.add_argument(
        "--inference-mode",
        choices=["full_frame", "tiled"],
        help="Override detection.inference_mode",
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--tracking-overlay", action="store_true", help="Draw boxes, IDs, confidence, and centroid trails on the final frame")
    parser.add_argument("--trail-points", type=int, help="Maximum recent centroid points per trail")
    parser.add_argument("--trail-age-s", type=float, help="Maximum trail history age in video seconds")
    args = parser.parse_args()
    source = int(args.video) if args.video.isdigit() else args.video
    result = process_video(
        source,
        config_path=args.config,
        model_path=args.model_path,
        max_frames=args.max_frames,
        frame_stride=args.stride,
        camera_profile=args.camera_profile,
        confidence=args.confidence,
        imgsz=args.imgsz,
        camera_motion_mode=args.motion_mode,
        inference_mode=args.inference_mode,
        tracking_overlay=True if args.tracking_overlay else None,
        trail_max_points=args.trail_points,
        trail_max_age_s=args.trail_age_s,
        render_preview=False,
    )
    if not result:
        print("No frames were processed.")
        return
    print(
        f"Processed session {result['session_id']} (profile={result['camera_profile']}) "
        f"through video time {result['video_time_s']:.1f}s"
    )
    vs = result.get("view_summary") or {}
    if vs:
        print(
            f"Camera view: mode={vs.get('mode')}, view_changed={vs.get('view_changed')}, "
            f"scale={vs.get('min_scale')}x..{vs.get('max_scale')}x, reliable={vs.get('alignment_reliable')}"
        )
        for w in vs.get("warnings", []):
            print(f"View warning: {w}")
    print("Recommendation:", result["recommendation"])


if __name__ == "__main__":
    main()
