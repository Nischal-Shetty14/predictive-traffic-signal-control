# Predictive Traffic Signal Control

A prototype that analyzes overhead/stationary intersection videos, tracks common vehicle classes with Ultralytics YOLO and ByteTrack, measures per-lane activity, and recommends sequential signal phase timing. It produces recommendations only; it does not operate physical traffic lights or establish real-world congestion reduction.

## Features

- **Multiple camera profiles (`camera_profiles` in `config.yaml`)**: Configure, select, create, and reuse per-camera lane polygons, stop-line queue polygons, compatible signal phases, and camera motion modes (`auto`, `fixed`, `keyframes`). Unmatched videos prompt for calibration rather than silently applying another camera's polygons.
- **Interactive polygon & multi-frame calibration**: Inspect any frame index (with `0.1` normalized coordinate grid and Start / Middle / Late quick jumps), add/remove individual lanes, validate against duplicate IDs, invalid/out-of-range coordinates, zero area, overlapping lanes, and queue regions outside their parent lane, and save profiles or calibration keyframes to `config.yaml`.
- **Camera zoom/movement detection & tracking (`src/lane_mapping/view_tracker.py`)**: Detects scale/shift changes across frames (`ORB` + vehicle-masked scale/translation `RANSAC`), keeps fixed cameras stable while warning if an expected-fixed view drifts, transforms polygons during zoom (`auto`) or switches across user-defined `keyframes`, and flags lanes pushed out of the viewport.
- **Configurable vehicle detection (`src/detection/vehicle_detector.py`)**: Supports full-frame YOLO + ByteTrack and overlapping tiled inference, global-coordinate box merging, duplicate suppression, and frame-to-frame ID association for tiled detections. Model paths, mode, tile size, overlap, `imgsz`, confidence, and class mapping are configurable.
- **Ground-truth evaluation workflow**: A small OpenCV box-labeling tool and an evaluator compare full-frame and tiled precision/recall against manually labeled video frames. Detector output alone is never used as ground truth.
- **Honest SQLite-backed measurements**: Stores sessions (with camera profile, model, parameters, and `view_summary`), detections, lane statistics, recommendations, and digital-twin snapshots. Separates detection counts from lane assignments (`unassigned` outside polygons), counts queue length strictly inside stop-line `queue_polygon`s, labels weighted vehicle counts as **weighted density** (not road occupancy), and separates latest-frame metrics from session peaks.

## Project layout

```text
main.py                           Video processing entry point (CLI & pipeline)
dashboard/dashboard_app.py        Streamlit dashboard and polygon calibration UI
config.yaml                       Detection settings, camera profiles, thresholds, phases
src/detection/                    YOLO + ByteTrack wrapper and class label mapping
src/lane_mapping/lane_mapper.py   Polygon scaling, bottom-centre mapping, strict validation
src/lane_mapping/view_tracker.py  View-change detection, ORB+RANSAC tracking, keyframes
src/density/                      Counts and weighted vehicle density
src/queue/                        Queue-region occupancy and video-time waiting estimates
src/prediction/                 Rolling-average baseline
src/signal_control/             Normalized phase priority and starvation rule
src/database/                     SQLite repository and schema migrations
src/digital_twin/               Digital-twin interface
src/emergency/                  Optional separate emergency-model interface
experiments/annotate_frames.py     Interactive manual frame/vehicle box labeling
experiments/evaluate_detection.py  Full-frame vs tiled detection metrics against labels
experiments/evaluate_system.py    Summary metrics from stored SQLite measurements
tests/                            Unit tests (clearly labeled synthetic inputs)
```

## Setup

Python 3.10–3.13 is recommended. From the repository root:

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Model-weight requirements

The local `models/yolov8n.pt` is a generic COCO model, not an overhead-trained model. Model weight files are large and may be supplied outside git. To download the generic baseline:

```bash
mkdir -p models
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
mv yolov8n.pt models/yolov8n.pt
```

### Important note for overhead / drone footage

The available `models/yolov8n.pt` exposes the standard COCO labels (`car`, `motorcycle`, `bus`, `truck`, etc.). No overhead-trained weights or labeled aerial dataset are included in this workspace. Tiled inference raises the effective scale of small objects, but does not remove this model-domain gap and can introduce false positives (including oversized boxes). Do not describe the generic COCO weights as aerial-trained.

If you provide suitable overhead/aerial vehicle weights:

1. Put the `.pt` file under `models/` and configure `detection.overhead_model_path`, or select the path in the dashboard. Verify the model's training dataset and class definitions independently.
2. Leave `detection.class_mapping: null` to derive supported vehicle types from `model.names`, or configure `detection.class_mapping` explicitly when its labels differ.
3. Missing weights or incompatible labels raise an explicit error. The application does not silently substitute another model.

### Tiled inference

The config defaults to a higher-coverage preview: `detection.inference_mode: tiled`, `tile_size: 960`, `tile_overlap: 0.25`, `imgsz: 1920`, and `confidence: 0.10`. Smaller crops make overhead vehicles larger to YOLO, but can also create false/group-sized boxes. This mode is for visual inspection, not trustworthy counts. Overlapping crops are inferred in batches of four without changing the model, image size, or confidence threshold; crop coordinates are translated to full-frame pixels, overlapping duplicate boxes (including high-overlap conflicting class predictions) are suppressed, then merged detections are associated in full-frame coordinates. Batching reduces per-call overhead, but each processing run still performs inference on every tile of every sampled frame. The dashboard prominently warns that precision/recall is unmeasured and counts/recommendations are experimental. Select `full_frame` for the original full-image `model.track(..., persist=True)` path:

```yaml
detection:
  model_path: models/yolov8n.pt
  inference_mode: tiled # higher-coverage preview; not ground-truth validated
  tile_size: 960
  tile_overlap: 0.25
  imgsz: 1920
  confidence: 0.10
```

Tiling uses more model calls per frame and is slower. Its simple association is based on class, box overlap, and center distance; abrupt motion, occlusion, close crossings, bad detections, and sparse sampling can still cause ID switches or new IDs. IDs do not prove that a detection is a real vehicle.

## Camera-profile calibration steps

1. Launch the dashboard:
   ```bash
   streamlit run dashboard/dashboard_app.py
   ```
2. Upload a video or select one from `./videos` in the sidebar. If no existing profile matches the video, select an existing fixed-camera profile (if it uses the same stationary camera) **or** open the **Camera Profile & Calibration** tab.
3. Click **+ New blank profile** (or choose a profile to edit), then adjust lanes using **+ Add lane** / **Del** and edit each lane's `polygon` (blue box) and `queue_polygon` (yellow stop-line box inside the lane) plus compatible `phases`.
4. Scrub across multiple points in the video (**Start (0%)**, **Middle (50%)**, **Late (80%)**) to verify whether the camera zooms or shifts:
   - For stationary cameras, set **Camera motion mode** to `fixed`.
   - For zooming/panning clips, set **Camera motion mode** to `auto` (tracks static road landmarks with vehicle-masked `ORB + RANSAC`) or use **Save keyframe @ frame N** with mode `keyframes`.
5. Confirm validation passes (no duplicate IDs, invalid coordinates, zero-area shapes, lane overlaps, or queue regions outside their parent lane) and click **Save camera profile to config.yaml**.

## Exact run commands

**Dashboard:**

```bash
streamlit run dashboard/dashboard_app.py
```

**Backend CLI:**

```bash
python main.py videos/video1.mp4 --profile video1_overhead --stride 3
python main.py videos/video2.mp4 --profile video2_overhead --stride 3
python main.py videos/video1.mp4 --profile video1_overhead --motion-mode fixed --stride 3
python main.py 0 --profile video1_overhead --max-frames 300
```

CLI overrides: `--profile`, `--motion-mode {auto,fixed,keyframes}`, `--model`, `--conf`, `--imgsz`, `--inference-mode {full_frame,tiled}`, `--max-frames`, `--stride`, `--tracking-overlay`, `--trail-points`, `--trail-age-s`.

## Optional vehicle-tracking overlay

- In the dashboard sidebar, **Show vehicle-tracking overlay (boxes, IDs, trails)** is **off by default** so previews remain uncluttered.
- When enabled, it renders on the live preview (when **Show live annotated preview** is also checked) and on the final annotated frame (never saving a separate image for every frame):
  - **Tracked vehicles (`vehicle_id` present):** Consistent per-ID color box, `class #ID confidence` label, centroid dot, and short centroid trail bounded by `detection.trail_max_points` (default `15`) and `detection.trail_max_age_s` (default `2.5s` in video time).
  - **Untracked detections (`vehicle_id` missing):** Distinct gray dashed box labeled `class [NO ID] confidence` with no trail or tracked badge.
  - **Stored calibration overlays:** These visualize detections saved by the selected SQLite run; changing the current inference mode does not rewrite old results. The dashboard identifies legacy runs without an inference-mode snapshot; process the video again to save a new tiled/full-frame run.
  - **Lane & queue separation:** Lane polygons remain **blue** and stop-line queue polygons remain **yellow**, distinct from the tracking color palette, with a compact color legend on the frame and caption.
  - **Lost tracks & brief occlusions:** Tracks missing within `traffic.occlusion_grace_s` (`1.5s`) retain non-expired trail points so brief occlusions can resume; tracks missing longer are expired so stale trails do not linger.
  - **Limitation:** The overlay is a visual diagnostic only—it reflects raw tracker output and does not guarantee that an ID never switched under occlusion or that every vehicle was detected.
- During processing, the progress timestamp is **video time**, not wall-clock elapsed time. “Latest sampled frame” reports only detections on the current sampled frame; it is not the cumulative vehicle count for the clip.

**SQLite evaluation:**

```bash
python experiments/evaluate_system.py --session-id 4
python experiments/prediction_accuracy.py --session-id 4
```

### Label and evaluate detection recall

No manually labeled frames or aerial ground-truth dataset are currently included. Until labels are created, the dashboard warns that misses/recall are unknown and lane counts and recommendations are experimental. Create labels on representative frames from **each video**, including clear negatives and edge/occlusion cases:

```bash
python -m experiments.annotate_frames videos/video1.mp4 --frames 0,448,717
python -m experiments.annotate_frames videos/video2.mp4 --frames 0,467,748
```

In the labeling window, choose a class with `1` car, `2` motorcycle, `3` bus, `4` truck, or `5` bicycle, then drag a tight box around each visible vehicle. Press `u` to undo, `n` to save and move to the next requested frame, or `q` to save and quit. Empty frames are valid and should have an empty `vehicles` list. Keep labels exhaustive for the whole frame; do not label only objects the model detected. The output JSON stores each `video`, `frame_index`, canonical `class`, and source-pixel `[x1,y1,x2,y2]` box at `data/detection_ground_truth.json`.

Run the same weights, confidence, and image size on both detector modes:

```bash
python -m experiments.evaluate_detection
# Optional overrides, applied equally to both modes:
python -m experiments.evaluate_detection --model models/your_vehicle_model.pt --confidence 0.20 --imgsz 1920
```

The evaluator uses same-class box matching at IoU `>= 0.5`, and writes a report to `data/detection_evaluation.json`. Precision is `TP/(TP+FP)` and recall is `TP/(TP+missed)`. A zero-ground-truth annotation set is rejected rather than assigned a recall. Evaluate a sufficiently large, representative and held-out set before treating results as generalizable; a few selected frames are only a limited sample. Lane assignment correctness needs separate manually labeled lane IDs and is not measured by this box evaluation.

## Tests and observed video-frame comparison

### Unit tests (synthetic inputs only)

```bash
python -m unittest discover -s tests -v
```

Unit tests use synthetic boxes/frames and do not establish detector accuracy. Repository-video comparison used a fresh detector instance per mode and sampled frame: `models/yolov8n.pt`, `imgsz=1920`, `confidence=0.10`; tiled mode used `tile_size=960`, `tile_overlap=0.25`. `full_frame` uses the existing YOLO + ByteTrack path:

| Video | Frame | Full-frame boxes | Tiled boxes |
|---|---:|---:|---:|
| `videos/video1.mp4` (3840×2160) | 0 | 3 | 7 |
|  | 156 (screenshot frame) | 1 | 12 |
|  | 448 | 4 | 4 |
|  | 717 | 3 | 5 |
| `videos/video2.mp4` (1920×1080) | 0 | 3 | 6 |
|  | 467 | 5 | 6 |
|  | 748 | 3 | 4 |

Tiled labels/confidences by sample: video1 frame 0 `truck` (.270, .176, .160, .118), `car` (.252, .225, .189); frame 156 `truck` (.387, .225, .210, .193, .102), `car` (.288, .261, .169, .154, .150, .131), `bus` (.100); frame 448 `truck` (.267), `car` (.151, .138), `bus` (.145); frame 717 `car` (.284, .211, .105), `bus` (.245, .120). Video2 frame 0 `car` (.399, .313, .276, .212), `bus` (.202, .118); frame 467 `truck` (.564), `motorcycle` (.470, .202), `car` (.256, .106, .102); frame 748 `car` (.204, .162, .161), `motorcycle` (.138). Full-frame outputs: video1 frame 0 `car` (.407, .339, .252), frame 156 `truck` (.301), frame 448 `bus` (.719), `car` (.574, .384, .288), frame 717 `car` (.438, .396, .271); video2 frame 0 `car` (.630, .412, .289), frame 467 `car` (.733, .390, .269), `motorcycle` (.402), `truck` (.392), frame 748 `car` (.434, .403), `truck` (.402).

These are **detections, not precision or recall**. The frame-156 saved legacy run remains unchanged and has one box; reprocess the video to use the current tiled defaults. Tiling returns more boxes in these samples, but visual inspection still shows clear false positives on a building and boxes spanning multiple adjacent cars; it does not yet meet a defensible "majority detected" claim. The linked [article](https://thepythoncode.com/article/real-time-vehicle-tracking-and-counting-with-yolov8-opencv) demonstrates generic COCO YOLOv8s on a different, 1280×720 oblique road view with much larger cars, not overhead footage. Testing its generic `yolov8s.pt` on these videos did not close the gap: at `imgsz=1920`, `conf=0.15`, full-frame counts were 3/0/0 on video1 frame 156/frame 448/video2 frame 467, and `tile_size=640` counts were 8/7/6. No independent lane labels exist, so wrong-lane assignment has not been measured. No manually labeled frames are available yet: **ground-truth vehicles evaluated = 0; missed ground-truth vehicles = not measurable; precision/recall = not established**.

On consecutive processed samples at frames `0, 3, 6`, tiled tracking returned detections/IDs `7/7, 8/8, 3/3` for video1 and `6/6, 4/4, 5/5` for video2. Shared ID counts between those samples were `3, 3` and `3, 2`, respectively. This reveals substantial ID turnover; without labeled identities, it does not validate that reused IDs belong to the same physical vehicle.

The application now defaults to the tiled higher-coverage preview so the user sees more candidates rather than the single full-frame box on frame 156. It remains experimental: counts, tracking identities, lane assignments, precision, recall, and signal recommendations are **not validated**. Create exhaustive labels and run the evaluation above before making accuracy claims.

## Zoom, movement, and system limitations

- **Camera zoom & viewport exit:** `auto` mode uses `ORB + RANSAC` scale/translation tracking (no rotation term) and assumes background road texture remains trackable; if a camera rotates sharply, experiences heavy occlusion/blur, or zooms an approach out of frame (`<25%` visible), lane results are flagged as partial or unreliable.
- **Detection quality:** The available weights are generic COCO, not overhead-trained. Tiling may find more small objects but may add false positives; ground-truth evaluation is required before claiming recall or reliable counts. Do not claim every vehicle is detected.
- **Tracking:** Tiled mode merges crop detections before frame association; IDs can still switch or reset when detections move abruptly, overlap, disappear, or are sampled sparsely. A box without an ID is a detected object lacking tracker assignment. A visible object with no box is a detector miss, which can only be counted against ground truth.
- **Lane mapping:** No ground-truth lane IDs are supplied; wrong-lane rates are unknown. `unassigned` means a detected box did not map to a configured lane, not a detector miss.
- **Pixel-based speed:** Waiting time uses pixel displacement per video second (`px/s`), which varies with altitude and resolution without homography calibration.
- **Recommendations only:** Unvalidated detector outputs make lane counts and recommendations experimental. No physical traffic signal hardware or counterfactual congestion-reduction validation is included; do not claim congestion was reduced.
- **College presentation:** Name the exact weights as generic COCO unless you verify a different training source; show labeled-frame count, IoU threshold, precision, recall, and misses (or state they are not yet available); disclose false positives, missed vehicles, lane-label limitations, and ID-switch risk. Do not claim full coverage or congestion reduction.
