# Ring-Road Lane & Vehicle-Edge Detector (v3)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-green.svg)
![NumPy](https://img.shields.io/badge/NumPy-1.26+-orange.svg)
![Status](https://img.shields.io/badge/Status-Verified-success.svg)

An auditable, classical computer-vision pipeline for real-time ego-lane tracking, curved bird's-eye-view (BEV) lane overlay, and leading-vehicle rear-edge proximity estimation. Engineered with OpenCV and NumPy—requiring no deep learning or GPU acceleration—this project is tailored for Cairo Ring-Road-style conditions as well as general highway dashcam footage across day, dusk, and night lighting.

---

## Table of Contents

- [Project Description](#project-description)
- [Features & Architecture](#features--architecture)
- [Extras Built Beyond Core Requirements](#extras-built-beyond-core-requirements)
- [Challenges We Faced & How We Solved Them](#challenges-we-faced--how-we-solved-them)
- [Results & Benchmarks](#results--benchmarks)
- [Quick Start (Google Colab & Local)](#quick-start-google-colab--local)
- [Configuration & ROI Calibration](#configuration--roi-calibration)
- [Output Files](#output-files)
- [Limitations & Future Work](#limitations--future-work)

---

## Project Description

Standard lane-detection tutorials rely on simple grayscale Canny edge detection and hardcoded pixel coordinates, which frequently break down under real-world driving conditions such as sun glare, harsh bridge shadows, faded paint, dusty asphalt, night driving, and varying camera mounts.

**Ring-Road Lane & Vehicle-Edge Detector v3** addresses these issues with an end-to-end, resolution-independent OpenCV pipeline packaged in a self-contained Jupyter/Colab notebook (`Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb`). For every video frame, the system:

1. **Classifies ambient road lighting** (`DAY`, `DUSK`, or `NIGHT`) inside the asphalt ROI (excluding sky brightness) and applies adaptive contrast enhancement (`LAB` CLAHE) when needed.
2. **Extracts color-guided lane edges** using HLS/HSV thresholding, red taillight suppression, gradient filtering, and resolution-scaled `cv2.HoughLinesP`.
3. **Filters and clusters ego-lane boundaries**, rejecting outer guardrails, exit ramps, and adjacent lane markings.
4. **Tracks lanes smoothly over time** via EMA-smoothed linear fits ($x = my + b$) for straightaways and 2nd-order bird's-eye-view sliding-window polynomials ($x = ay^2 + by + c$) for curved roads, with bounded `COASTING` during paint dropouts.
5. **Detects leading vehicles** inside the tracked ego corridor using horizontal bumper-edge + under-chassis shadow cues (and red taillight-pair matching at night).
6. **Logs full frame-by-frame telemetry** to auditable CSV files and renders browser-safe H.264 MP4 videos.

---

## Features & Architecture

```text
Input Frame (BGR)
   │
   ├─► Optional Camera Undistortion (CFG.camera_mtx / camera_dist)
   ├─► ROI Lighting Classifier (DAY / DUSK / NIGHT) + Adaptive CLAHE
   ├─► Color-Guided Binary Mask (HLS White + HSV Yellow + Sobel + Taillight Suppression)
   ├─► detect_raw_lanes()
   │      ├─► Canny Edge Detection + ROI Trapezoid Mask
   │      ├─► cv2.HoughLinesP ──► normalize_hough_segments()  [shape-safe (N, 4)]
   │      └─► Slope Gating + Ego-Lane Clustering + MAD-Robust Fit (x = my + b)
   ├─► LaneTracker
   │      ├─► Jump Guard + EMA Smoothing + Bounded Coasting (DUAL_LOCKED / COASTING / LOST)
   │      └─► Bird's-Eye Perspective Warp + Sliding-Window 2nd-Order Polynomial Fit
   ├─► VehicleEdgeDetector
   │      ├─► Night: Taillight-Pair Matching inside Ego Corridor
   │      └─► Day/Fallback: Horizontal Bumper Edge (|Sobel-Y|) + Shadow Base
   └─► render_frame() (5 selectable HUD styles) + Audit CSV Export + H.264 MP4
```

---

## Extras Built Beyond Core Requirements

In addition to basic lane-line detection, this project includes several production-style engineering additions:

* **Leading-Vehicle Rear-Edge Proximity Detector:** A classical `VehicleEdgeDetector` operating strictly inside the tracked ego-lane corridor. Outputs debounced proximity states (`CLEAR`, `DETECTED_FAR`, `CLOSING_CAUTION`, `CLOSE_ALERT`) with bounding boxes and bottom-$y$ progression tracking.
* **5 Selectable Visualization Styles (`CFG.render_style`):**
  * `advanced_hud` *(default)* — Curved green lane fill, red/blue lane borders, 4-panel top diagnostic strip (`original`/`undistorted`, `binary`, `birdseye`, `birdseye lanes`), curvature radius, and lateral offset.
  * `safe_zone` — Flat-top green safe-zone polygon, orange borders, directional command (`TURN RIGHT` / `GO STRAIGHT` / `TURN LEFT`), and estimated steering angle.
  * `dual_lines` — Raw orange Hough segments, thick white smoothed inner lines, and an open blue outer trapezoid border.
  * `clean_lines` — Minimal, high-contrast orange-red straight lane overlays (no fill or HUD).
  * `ring_road_hud` — Full auditable telemetry bar showing lighting mode, lane lock status, center offset, segment count, and the lead-vehicle proximity box.
* **Interactive `ipywidgets` ROI & Style Calibrator:** Live sliders inside Colab/Jupyter to adjust the red perspective trapezoid and preview any of the 5 render styles on any frame before running the full video export.
* **Deterministic Synthetic Stress-Test Suite:** Built-in `DAY` and `NIGHT` video generators featuring perspective-projected dashed/solid ego lanes, outer guardrail distractors, sweeping bridge shadows, headlight cones, simulated paint dropouts (frames `45–54` left, `95–102` right), and a closing lead vehicle (frames `20–140`).
* **Auditable CSV Telemetry & Contact Sheet Export:** Generates per-frame CSV logs (`frame_idx`, `time_s`, `lighting_mode`, `mean_luma`, `hough_raw_shape`, `hough_segments`, `left_status`, `right_status`, `dual_state`, angles, curvature, offset, steering, vehicle state, `processing_ms`), a summary benchmark CSV, and a 5-style comparison contact sheet (`real_clip_styles_preview.png`).
* **Smart Video Auto-Discovery & Optional Undistortion Hook:** Automatically detects dashcam clips in `.` or `/content/` (falling back to Colab upload only if missing) and includes a plug-and-play hook for chessboard camera calibration (`CFG.camera_mtx`, `CFG.camera_dist`).
* **Cross-Version OpenCV Unit Tests:** Startup probe printing the runtime's OpenCV version and raw `cv2.HoughLinesP` shape, paired with assertions verifying segment normalization across all possible return formats.

---

## Challenges We Faced & How We Solved Them

### 1. `cv2.HoughLinesP` Output Shape Mismatch (`IndexError`)
* **Challenge:** Running `detect_raw_lanes()` crashed with:
  ```text
  IndexError: too many indices for array: array is 2-dimensional, but 3 were indexed
  ```
  at `for seg in lines[:, 0, :]:`. Under newer OpenCV builds/conditions—or when only a single segment is detected—`cv2.HoughLinesP` can return a 2D array of shape `(N, 4)` or `(1, 4)` instead of the legacy 3D `(N, 1, 4)` array.
* **How We Solved It:** First fixed via `lines.reshape(-1, 4)`, then permanently hardened in **v3** with `normalize_hough_segments()`, which safely converts `None`/empty arrays, legacy 3D `(N, 1, 4)`, newer 2D `(N, 4)`, and single 1D `(4,)` outputs into a consistent `int32` array of shape `(N, 4)`. Unit assertions run automatically on cell execution.

### 2. Determining the Right Region of Interest (ROI) Per Video
* **Challenge:** Default ROI fractions (`roi_top_y = 0.56` in v2, `0.62` in v3, and wide lower bounds) did not transfer across real dashcam clips with different camera pitch, mount height, field of view, and dashboard/hood placement. Sky, horizon clutter, hood edges, guardrails, and adjacent lanes leaked into the mask while ego-lane markings were missed.
* **How We Solved It:** Replaced hardcoded pixel coordinates with resolution-independent fractional ROI bounds calibrated per clip using the interactive slider tool. On `lane-detection-test-video-01-ytmp4.savetube.vip.mp4` ($640 \times 360$), tuning to `top_y=0.74, bot_y=0.95, tl_x=0.46, tr_x=0.54, bl_x=0.29, br_x=0.67` raised dual-lock rate from **75.6% to 95.6%** (vs. **63.3%** with v2 defaults) and reduced average noisy segments from **62.8 to 13.6**.

### 3. Inaccurate, Noisy, or Drifting Lane Lines
* **Challenge:** Early line fits were unstable because:
  * Raw Hough segments in wide ROIs latched onto outer markings (such as a solid far-left yellow shoulder line instead of the dashed white ego divider), exit ramps, and road shadows.
  * Steep vertical fitting ($y = mx + b$) amplified slope noise near the lane center.
  * In bird's-eye sliding-window mode, a continuous outer shoulder line pulled the left polynomial outward (`BEV_L` drifting to `0.10`, or `0.02` when `bl_x = 0.27`), while dashed gaps caused single-frame jitter.
* **How We Solved It:** Switched to perspective-safe **$x = my + b$** fitting with length weighting and **MAD outlier rejection**, added bottom-$x$ ego-lane clustering to reject outer barriers, introduced jump-guarded EMA smoothing with bounded `COASTING` (`max_coast_frames = 15`), and tightened `roi_top_y` (`0.75–0.77`) / `roi_bl_x` (`0.29`) to keep bird's-eye polynomials anchored to the ego lane.

### 4. Resolution-Dependent Geometry & HUD Layouts
* **Challenge:** Fixed pixel constants for Hough lengths, morphological kernels, jitter gates, and text overlays broke across `360p`, `720p`, `1080p`, and `4K` footage.
* **How We Solved It:** Expressed Hough thresholds, window margins, line thicknesses, font scales, and ROI boundaries as fractions of frame width/height inside `PipelineConfig`.

### 5. Dusty Asphalt, Glare, Shadows & Night Lighting Variations
* **Challenge:** Plain grayscale + fixed Canny failed under harsh shadows, sun glare, and faded paint, while ungated color masks falsely triggered on bright sky, concrete barriers, and red taillights.
* **How We Solved It:** Added ROI-only `DAY` / `DUSK` / `NIGHT` luminance classification, `LAB` `L`-channel CLAHE for low-light frames, combined HLS white + HSV yellow + Sobel gradient masks, and explicit **red taillight mask suppression** so brake lights do not pollute the lane binary mask.

### 6. Sharp Road Curvature
* **Challenge:** Linear $x = my + b$ fitting handles straightaways well but deviates on tight bends and exit ramps.
* **How We Solved It:** Added bird's-eye-view perspective warping with sliding-window 2nd-order polynomial fitting ($x = ay^2 + by + c$) for curved overlays (`advanced_hud` and `safe_zone`).

### 7. Vehicle Occlusion & False-Positive Shadow Edges
* **Challenge:** Brief occlusions and dash gaps break Hough continuity, while single horizontal edge cues cause false vehicle alerts on flat asphalt shadows and night noise.
* **How We Solved It:** Used bounded temporal coasting (`LOCKED` $\rightarrow$ `COASTING` $\rightarrow$ `SEARCHING`) for lane continuity, paired horizontal `|Sobel-Y|` bumper edges with under-chassis shadow gating (or red taillight pairs at night), and added holdover smoothing (`veh_hold_frames = 6`).

### 8. Uncalibrated Monocular Distance Estimates
* **Challenge:** Without camera calibration or radar depth, metric lateral offset and curvature readings are approximations.
* **How We Solved It:** Explicitly parameterized nominal highway lane width (`lane_width_m = 3.7`) and visible road depth (`visible_depth_m = 30.0`), provided an optional `camera_mtx`/`camera_dist` undistortion hook, and framed vehicle states as image-plane proximity cues rather than radar distances or time-to-collision (TTC).

---

## Results & Benchmarks

### 1. Synthetic Stress-Test Benchmark (`Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb`)

Executed on **Python 3.10.16 | OpenCV 4.9.0 | NumPy 1.26.3** (150 frames per clip at $640 \times 360$, 25 FPS, including simulated paint dropouts, outer guardrails, shadows, and a closing lead vehicle):

| Scenario | Frames | Dominant Mode | Dual `LOCKED` | Dual `LOCKED + COASTING` | Mean $|\Delta\text{angle}|$ (L / R) | Vehicle States Seen | `CLOSE_ALERT` Frames | Avg Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Synthetic Day** | 150 | `DAY` | **88.0%** | **100.0%** | `0.0962°` / `0.0541°` | 4 / 4 | 35 | 59.26 ms (**16.9 FPS**) |
| **Synthetic Night** | 150 | `NIGHT` | **87.3%** | **100.0%** | `0.0987°` / `0.0466°` | 4 / 4 | 30 | 69.82 ms (**14.3 FPS**) |

### 2. Real Dashcam Clip ROI Calibration (`lane-detection-test-video-01-ytmp4.savetube.vip.mp4`)

Evaluated across 90 sampled frames (step = 10) from the 891-frame ($640 \times 360$, `29.97 fps`) test clip:

| Preset | `top_y, bot_y, tl_x, tr_x, bl_x, br_x` | `Lraw%` | `Rraw%` | `Dual%` | Avg Segs | L / R Jitter (°) | `BEV_L` / `BEV_R` | `VehFP` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3` default** | `0.62, 0.96, 0.41, 0.59, 0.12, 0.88` | 93.3% | 100.0% | 75.6% | 62.8 | `0.61` / `0.67` | `0.17` / `0.81` | 0 |
| **Recommended** | `0.74, 0.95, 0.46, 0.54, 0.29, 0.67` | 97.8% | 98.9% | **95.6%** | **13.6** | `0.52` / `0.69` | `0.10` / `0.73` | 0 |
| **Max dual-lock** | `0.74, 0.95, 0.45, 0.55, 0.27, 0.69` | 100.0% | 97.8% | **96.7%** | 14.8 | `0.43` / `0.68` | `0.02` / `0.73` | 0 |
| **Tighter BEV** | `0.75, 0.95, 0.46, 0.54, 0.29, 0.67` | 96.7% | 96.7% | 92.2% | 11.3 | `0.44` / `0.63` | **`0.15` / `0.73`** | 0 |

*Zero false-positive vehicle detections (`VehFP = 0`) across all tested presets on the empty-lane real clip.*

---

## Quick Start (Google Colab & Local)

### Google Colab (Recommended)
1. Open **`Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb`** in Google Colab.
2. Upload your dashcam video (e.g., `lane-detection-test-video-01-ytmp4.savetube.vip.mp4`) to `/content/`.
3. Run **Cells 1–7** to verify OpenCV compatibility, pass the `normalize_hough_segments` unit tests, and run the synthetic Day/Night benchmarks.
4. Run **Cell 8** to align the red ROI trapezoid and pick your preferred render style using the interactive sliders.
5. Run **Cell 9** to generate the 5-style contact sheet, export the audit CSV, render the H.264 MP4, and download the result.

### Local Environment
```bash
pip install opencv-python numpy pandas matplotlib ipywidgets
# Optional for browser-safe H.264 MP4 transcoding:
# Ubuntu/Debian: sudo apt-get install ffmpeg
# macOS:         brew install ffmpeg
jupyter notebook Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb
```

---

## Configuration & ROI Calibration

For `lane-detection-test-video-01-ytmp4.savetube.vip.mp4` (`640×360`), set the following in Cell 2 (`PipelineConfig`):

```python
CFG.roi_top_y = 0.74   # Just below the horizon / vanishing point (~0.725)
CFG.roi_bot_y = 0.95   # Cleanly above the hood edge (~0.972–0.983)
CFG.roi_tl_x  = 0.46
CFG.roi_tr_x  = 0.54
CFG.roi_bl_x  = 0.29   # Hugs left dashed white divider; excludes far-left yellow line
CFG.roi_br_x  = 0.67   # Hugs right ego line; trims exit-ramp clutter
```

> **Tip:** If your clip has a lower horizon or higher dashboard, adjust `roi_top_y` and `roi_bot_y` first using Cell 8 so the sky and car hood are excluded, then tuck `roi_bl_x` and `roi_br_x` onto the ego-lane markings.

---

## Output Files

All artifacts are written to `CFG.output_dir` (`/content/ring_road_v3_outputs` in Colab, `./ring_road_v3_outputs` locally):

| File | Description |
| :--- | :--- |
| `synthetic_day.mp4` / `synthetic_night.mp4` | Generated stress-test input clips |
| `synthetic_day_<style>.mp4` / `synthetic_night_<style>.mp4` | Annotated synthetic benchmark videos |
| `audit_synthetic_day.csv` / `audit_synthetic_night.csv` | Frame-by-frame synthetic benchmark telemetry |
| `benchmark_summary.csv` | Aggregated lock rates, jitter, vehicle states, and FPS |
| `real_clip_styles_preview.png` | Side-by-side contact sheet comparing all 5 render styles |
| `audit_real_<style>.csv` | Frame-by-frame audit log for the real dashcam clip |
| `lane_output_<style>.mp4` | Final rendered output video (H.264 `yuv420p` when `ffmpeg` is available) |

---

## Limitations & Future Work

* **Monocular Estimation:** Without stereo cameras, LiDAR, or intrinsic/extrinsic camera calibration, offset (m), curvature (m), and proximity labels are approximate.
* **Heavy Rain / Extreme Glare / Unmarked Roads:** Pure classical filtering degrades when lane markings are fully submerged or absent; adding a lightweight segmentation fallback (e.g., ENet/SCNN) for low-confidence frames is a natural next step.
* **Real-Time Optimization:** Profiling frame-level Python loops (`VehicleEdgeDetector` row scan) and vectorizing them with NumPy can significantly boost FPS above real-time 30 FPS on CPU.
