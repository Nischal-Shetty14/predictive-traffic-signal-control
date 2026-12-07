"""Camera view-change detection, landmark zoom/shift tracking, and calibration keyframe selection."""
import cv2
import numpy as np


def fit_scale_translation_ransac(src_pts, dst_pts, iters=200, thresh=2.5, min_inliers=6):
    """Estimate isotropic scale + 2D translation via RANSAC, rejecting moving foreground objects."""
    n = len(src_pts)
    if n < min_inliers:
        return None, 0
    rng = np.random.default_rng(0)
    best_mask = None
    best_inliers = 0
    for _ in range(iters):
        idx = rng.choice(n, size=2, replace=False)
        p1, p2 = src_pts[idx[0]], src_pts[idx[1]]
        q1, q2 = dst_pts[idx[0]], dst_pts[idx[1]]
        d_src = p2 - p1
        denom = float(np.dot(d_src, d_src))
        if denom < 1.0:
            continue
        d_dst = q2 - q1
        scale = float(np.dot(d_dst, d_src) / denom)
        if not (0.8 <= scale <= 1.25):
            continue
        tx, ty = q1 - scale * p1
        pred = scale * src_pts + np.array([tx, ty])
        err = np.linalg.norm(pred - dst_pts, axis=1)
        mask = err <= thresh
        count = int(mask.sum())
        if count > best_inliers:
            best_inliers = count
            best_mask = mask
    if best_mask is None or best_inliers < min_inliers:
        return None, 0

    si = src_pts[best_mask]
    di = dst_pts[best_mask]
    s_mean = si.mean(axis=0)
    d_mean = di.mean(axis=0)
    sc = si - s_mean
    dc = di - d_mean
    denom = float(np.sum(sc * sc))
    if denom < 1e-6:
        return None, 0
    scale = float(np.sum(sc * dc) / denom)
    if not (0.8 <= scale <= 1.25):
        return None, 0
    tx, ty = d_mean - scale * s_mean
    mat = np.array([[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mat, best_inliers


def select_keyframe_lanes(base_lanes, keyframes, frame_index, reference_frame=0):
    """Return (active_lanes, active_ref_frame) for the latest calibration keyframe <= frame_index."""
    if not keyframes:
        return base_lanes, int(reference_frame)
    valid = sorted(
        (kf for kf in keyframes if int(kf.get("frame_index", 0)) <= int(frame_index)),
        key=lambda kf: int(kf.get("frame_index", 0)),
    )
    if not valid:
        earliest = min(keyframes, key=lambda kf: int(kf.get("frame_index", 0)))
        return earliest.get("lanes") or base_lanes, int(earliest.get("frame_index", 0))
    chosen = valid[-1]
    return chosen.get("lanes") or base_lanes, int(chosen.get("frame_index", 0))


class CameraViewTracker:
    """Monitors camera scale/shift across frames and optionally transforms lane/queue polygons."""

    def __init__(
        self,
        mode="auto",
        work_width=640,
        scale_change_threshold=0.05,
        shift_change_threshold=0.03,
        min_inliers=8,
    ):
        self.mode = str(mode or "auto").lower()
        if self.mode not in ("fixed", "auto", "keyframes"):
            raise ValueError(f"Unsupported camera motion mode '{mode}'. Use 'fixed', 'auto', or 'keyframes'.")
        self.work_width = int(work_width)
        self.scale_change_threshold = float(scale_change_threshold)
        self.shift_change_threshold = float(shift_change_threshold)
        self.min_inliers = int(min_inliers)

        self._orb = cv2.ORB_create(800)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._prev_gray = None
        self._prev_kp = None
        self._prev_des = None
        self._work_size = None
        self._M_cum = np.eye(3, dtype=np.float64)

        self.frames_observed = 0
        self.tracked_frames = 0
        self.low_inlier_frames = 0
        self.max_scale = 1.0
        self.min_scale = 1.0
        self.max_shift_norm = 0.0
        self.view_changed = False
        self.off_frame_lanes = set()
        self._last_anchor_frame = None

    def _to_work_gray(self, frame):
        h, w = frame.shape[:2]
        scale = min(1.0, self.work_width / max(float(w), 1.0))
        sw = max(64, int(round(w * scale)))
        sh = max(64, int(round(h * scale)))
        resized = cv2.resize(frame, (sw, sh)) if (sw != w or sh != h) else frame
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
        return gray, (sw, sh)

    def _build_static_mask(self, frame_shape, work_size, exclude_boxes=None):
        h, w = frame_shape[:2]
        sw, sh = work_size
        mask = np.full((sh, sw), 255, dtype=np.uint8)
        if not exclude_boxes:
            return mask
        sx = sw / max(float(w), 1.0)
        sy = sh / max(float(h), 1.0)
        for box in exclude_boxes:
            x1, y1, x2, y2 = box
            mx1 = max(0, int(np.floor(x1 * sx)) - 4)
            my1 = max(0, int(np.floor(y1 * sy)) - 4)
            mx2 = min(sw, int(np.ceil(x2 * sx)) + 4)
            my2 = min(sh, int(np.ceil(y2 * sy)) + 4)
            if mx2 > mx1 and my2 > my1:
                mask[my1:my2, mx1:mx2] = 0
        return mask

    def reset_anchor(self, frame, exclude_boxes=None, anchor_id=None):
        """Reset cumulative tracking reference (for example, when entering a new calibration keyframe)."""
        gray, work_size = self._to_work_gray(frame)
        mask = self._build_static_mask(frame.shape, work_size, exclude_boxes)
        kp, des = self._orb.detectAndCompute(gray, mask)
        self._prev_gray = gray
        self._prev_kp = kp
        self._prev_des = des
        self._work_size = work_size
        self._M_cum = np.eye(3, dtype=np.float64)
        self._last_anchor_frame = anchor_id

    def update(self, frame, exclude_boxes=None, anchor_id=None):
        """Update cumulative camera transform for frame and return view state metrics."""
        self.frames_observed += 1
        if self._prev_gray is None or (anchor_id is not None and anchor_id != self._last_anchor_frame):
            self.reset_anchor(frame, exclude_boxes=exclude_boxes, anchor_id=anchor_id)
            return self._current_state(inliers=len(self._prev_kp or []), tracked_ok=True)

        gray, work_size = self._to_work_gray(frame)
        if work_size != self._work_size:
            self.reset_anchor(frame, exclude_boxes=exclude_boxes, anchor_id=anchor_id)
            return self._current_state(inliers=0, tracked_ok=False)

        mask = self._build_static_mask(frame.shape, work_size, exclude_boxes)
        kp, des = self._orb.detectAndCompute(gray, mask)

        inliers = 0
        tracked_ok = False
        if self._prev_des is not None and des is not None and len(self._prev_kp) >= self.min_inliers and len(kp) >= self.min_inliers:
            matches = sorted(self._matcher.match(self._prev_des, des), key=lambda m: m.distance)[:450]
            if len(matches) >= self.min_inliers:
                src = np.float32([self._prev_kp[m.queryIdx].pt for m in matches])
                dst = np.float32([kp[m.trainIdx].pt for m in matches])
                mat, inliers = fit_scale_translation_ransac(src, dst, min_inliers=self.min_inliers)
                if mat is not None:
                    self._M_cum = mat @ self._M_cum
                    tracked_ok = True

        self._prev_gray = gray
        self._prev_kp = kp
        self._prev_des = des

        if tracked_ok:
            self.tracked_frames += 1
        else:
            self.low_inlier_frames += 1

        return self._current_state(inliers=inliers, tracked_ok=tracked_ok)

    def _current_state(self, inliers=0, tracked_ok=True):
        sw, sh = self._work_size or (960, 540)
        scale = float(self._M_cum[0, 0])
        # Displacement of frame centre in normalized [0..1] coordinates.
        cx, cy = sw / 2.0, sh / 2.0
        tx_norm = float((scale * cx + self._M_cum[0, 2] - cx) / max(float(sw), 1.0))
        ty_norm = float((scale * cy + self._M_cum[1, 2] - cy) / max(float(sh), 1.0))
        shift_norm = float(np.hypot(tx_norm, ty_norm))

        self.max_scale = max(self.max_scale, scale)
        self.min_scale = min(self.min_scale, scale)
        self.max_shift_norm = max(self.max_shift_norm, shift_norm)
        if abs(scale - 1.0) > self.scale_change_threshold or shift_norm > self.shift_change_threshold:
            self.view_changed = True

        return {
            "scale": scale,
            "shift_norm": shift_norm,
            "tx_norm": float(self._M_cum[0, 2] / max(float(sw), 1.0)),
            "ty_norm": float(self._M_cum[1, 2] / max(float(sh), 1.0)),
            "inliers": int(inliers),
            "tracked_ok": bool(tracked_ok),
            "view_changed": bool(self.view_changed),
        }

    def transform_lanes(self, lanes, frame_shape):
        """Apply cumulative normalized transform to lane and queue polygons and audit viewport visibility."""
        if not lanes:
            return [], {}
        h, w = frame_shape[:2]
        sw, sh = self._work_size or (w, h)
        scale = float(self._M_cum[0, 0])
        tx_norm = float(self._M_cum[0, 2] / max(float(sw), 1.0))
        ty_norm = float(self._M_cum[1, 2] / max(float(sh), 1.0))

        # Fast-path when camera hasn't moved materially.
        apply_transform = self.mode == "auto" and (abs(scale - 1.0) > 1e-3 or abs(tx_norm) > 1e-3 or abs(ty_norm) > 1e-3)

        transformed = []
        visibility = {}
        for lane in lanes:
            item = dict(lane)
            for key in ("polygon", "queue_polygon"):
                poly = lane.get(key)
                if not poly:
                    continue
                pts = np.asarray(poly, dtype=float).copy()
                if pts.ndim != 2 or pts.shape[0] < 3:
                    continue
                is_norm = np.nanmin(pts) >= 0.0 and np.nanmax(pts) <= 1.0
                if not is_norm:
                    pts[:, 0] /= max(float(w), 1.0)
                    pts[:, 1] /= max(float(h), 1.0)
                if apply_transform:
                    pts[:, 0] = scale * pts[:, 0] + tx_norm
                    pts[:, 1] = scale * pts[:, 1] + ty_norm
                # Store pixel coordinates so negative/out-of-frame vertices don't break normalized heuristic.
                pts[:, 0] *= float(w)
                pts[:, 1] *= float(h)
                item[key] = pts.tolist()
            item["_pixel_coords"] = True

            vis_frac = self._polygon_visibility(item.get("polygon"), w, h)
            visibility[item["id"]] = vis_frac
            if vis_frac < 0.25:
                self.off_frame_lanes.add(item["id"])
            transformed.append(item)
        return transformed, visibility

    @staticmethod
    def _polygon_visibility(poly_px, width, height):
        if not poly_px:
            return 0.0
        pts = np.asarray(poly_px, dtype=float)
        xs, ys = pts[:, 0], pts[:, 1]
        bx1, by1, bx2, by2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        area = max(0.0, (bx2 - bx1) * (by2 - by1))
        if area <= 0.0:
            return 0.0
        ix1, iy1 = max(0.0, bx1), max(0.0, by1)
        ix2, iy2 = min(float(width), bx2), min(float(height), by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        return float(inter / area)

    def summary(self):
        """Return an honest summary of camera stability, transform reliability, and warnings."""
        tracking_ratio = (
            self.tracked_frames / max(self.frames_observed - 1, 1)
            if self.frames_observed > 1
            else 1.0
        )
        warnings = []
        reliable = True

        if self.view_changed and self.mode == "fixed":
            reliable = False
            warnings.append(
                f"Camera view changed (scale {self.min_scale:.2f}x–{self.max_scale:.2f}x, "
                f"shift {self.max_shift_norm:.1%}) while set to fixed mode; static polygons likely drifted off the roadway."
            )
        elif self.view_changed and self.mode == "auto":
            if tracking_ratio < 0.75 or self.low_inlier_frames > max(5, int(0.25 * self.frames_observed)):
                reliable = False
                warnings.append(
                    f"Camera view changed (scale {self.min_scale:.2f}x–{self.max_scale:.2f}x), and landmark tracking "
                    f"lost lock on {self.low_inlier_frames} frame(s); lane assignments may be misaligned."
                )
        if self.off_frame_lanes:
            warnings.append(
                f"Camera zoom/pan pushed lane(s) {', '.join(sorted(self.off_frame_lanes))} mostly outside the viewport (<25% visible)."
            )

        return {
            "mode": self.mode,
            "frames_observed": self.frames_observed,
            "tracked_frames": self.tracked_frames,
            "low_inlier_frames": self.low_inlier_frames,
            "view_changed": bool(self.view_changed),
            "min_scale": round(self.min_scale, 4),
            "max_scale": round(self.max_scale, 4),
            "max_shift_norm": round(self.max_shift_norm, 4),
            "off_frame_lanes": sorted(self.off_frame_lanes),
            "alignment_reliable": bool(reliable),
            "warnings": warnings,
        }
