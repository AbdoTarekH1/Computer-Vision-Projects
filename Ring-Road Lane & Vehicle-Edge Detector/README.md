<div align="center">

# 🛣️ Ring-Road Lane & Vehicle-Edge Detector

**An auditable, real-time classical computer-vision pipeline for Cairo Ring-Road-style dashcam footage.**  
*No black-box neural networks. No GPU required. Every decision is inspectable, tunable, and logged.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26+-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Google Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Status](https://img.shields.io/badge/Benchmark-Verified-2EA043?style=for-the-badge)](#5-verified-results--benchmarks)

**Author:** Abdelrahman &nbsp;|&nbsp; **Primary Notebook:** `Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb` &nbsp;|&nbsp; **Baseline / Ablation:** `RingRoad_Lane_Detector_v4.ipynb`

</div>

---

## 📑 Table of Contents

1. [Project Overview](#-1-project-overview)
2. [Pipeline & Architecture](#-2-pipeline--architecture)
3. [5 Selectable Render Styles](#-3-5-selectable-render-styles)
4. [Extras Built Beyond Core Requirements](#-4-extras-built-beyond-core-requirements)
5. [Verified Results & Benchmarks](#-5-verified-results--benchmarks)
6. [Challenges Faced & How I Solved Them](#-6-challenges-faced--how-i-solved-them)
7. [Quick Start (Colab & Local)](#-7-quick-start-colab--local)
8. [Verified ROI Calibration Guide](#-8-verified-roi-calibration-guide)
9. [Repository Structure & Output Artifacts](#-9-repository-structure--output-artifacts)
10. [Limitations & Future Roadmap](#-10-limitations--future-roadmap)

---

## 🎯 1. Project Overview

**The Problem:**  
Standard lane-detection tutorials rely on simple grayscale Canny edge detection and hardcoded pixel coordinates—which break down quickly under harsh bridge shadows, dusty asphalt, sun glare, night driving, dashed paint dropouts, and different dashcam mounts. Meanwhile, deep-learning lane detectors are accurate but opaque: when they fail, it is hard to explain why to a regulator or safety reviewer.

**The Solution:**  
**Ring-Road Lane & Vehicle-Edge Detector** is a fully explainable, resolution-independent OpenCV pipeline packaged in a self-contained Jupyter/Colab notebook (`Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb`, evolved from `RingRoad_Lane_Detector_v4.ipynb`). Every tunable threshold lives inside a single `PipelineConfig` (`CFG`) dataclass, and every frame outputs auditable telemetry alongside browser-safe H.264 MP4 video.

| Core Project Requirements | Stretch Goals | Production Additions |
| :--- | :--- | :--- |
| Grayscale + blur → Canny → ROI → `HoughLinesP` | Lane-Departure Warning (LDW) via centre offset | Bird's-eye 2nd-order polynomial curve fitting |
| Slope-based left/right lane separation | Day vs. Night robustness benchmark | Lead-vehicle rear-edge & night taillight detector |
| Temporal smoothing across frames | Quantitative jitter & lock-rate metrics | Interactive `ipywidgets` ROI & 5-style calibrator |

---

## 🏗️ 2. Pipeline & Architecture

```text
Input Frame (BGR)
   │
   ├─► [1] Optional Camera Undistortion   (CFG.camera_mtx / CFG.camera_dist)
   ├─► [2] ROI Lighting Classifier        (DAY / DUSK / NIGHT — excludes sky)
   │        └─► Adaptive Contrast         (LAB L-channel CLAHE for DUSK/NIGHT)
   ├─► [3] Color-Guided Binary Mask       (HLS White + HSV Yellow + Sobel + Red Taillight Suppression)
   ├─► [4] detect_raw_lanes()
   │        ├─► Gaussian Blur + Adaptive Canny + Fractional Trapezoid ROI Mask
   │        ├─► cv2.HoughLinesP ──► normalize_hough_segments()   [shape-safe int32 (N, 4)]
   │        └─► Slope Gating + Ego-Lane Clustering + MAD-Robust Linear Fit (x = m·y + b)
   ├─► [5] LaneTracker
   │        ├─► Jump Guard + EMA Smoothing + Bounded Coasting (DUAL_LOCKED / COASTING / LOST)
   │        └─► Bird's-Eye Perspective Warp + Sliding-Window 2nd-Order Poly (x = a·y² + b·y + c)
   ├─► [6] VehicleEdgeDetector
   │        ├─► NIGHT: Red Taillight-Pair Matching inside Ego Corridor
   │        └─► DAY / Fallback: Horizontal Bumper Edge (|Sobel-Y|) + Under-Chassis Shadow Base
   └─► [7] render_frame() [5 HUD Styles] + Audit CSV Export + H.264 MP4 (ffmpeg)
```

| Stage | Key Function / Class | What It Does | Core `CFG` Parameters |
| :--- | :--- | :--- | :--- |
| **Lighting & Contrast** | `classify_lighting()`, `enhance_road_contrast()` | Measures mean grayscale luminance inside the asphalt ROI (ignoring bright sky) and applies `LAB` `L`-channel CLAHE in `DUSK`/`NIGHT`. | `night_luma_thresh`, `dusk_luma_thresh`, `clahe_clip_limit` |
| **Color-Guided Mask** | `build_lane_binary_mask()` | Fuses HLS white + HSV yellow thresholds with bright-gated Sobel gradients; actively suppresses red taillight blobs. | `roi_top_y`, `roi_bot_y` |
| **Shape-Safe Hough** | `normalize_hough_segments()` | Normalizes `cv2.HoughLinesP` outputs across OpenCV versions (`None`, `(N,1,4)`, `(N,4)`, `(4,)`) into `int32 (N, 4)`. | `hough_rho`, `hough_thresh_frac`, `hough_min_len_frac`, `hough_max_gap_frac` |
| **Ego-Lane Clustering** | `detect_raw_lanes()`, `robust_fit_line_x_of_y()` | Rejects non-lane slopes and outer guardrails via bottom-$x$ anchoring; fits $x = my + b$ with length weights + MAD outlier rejection. | `slope_min/max`, `ego_center_margin`, `ego_xbot_min/max_frac` |
| **Temporal Tracking** | `LaneTracker` | Jump-guarded EMA smoothing with bounded `COASTING` through paint dropouts; adds bird's-eye sliding-window polynomial fitting for curves. | `ema_alpha`, `max_coast_frames`, `max_angle_jump_deg`, `nwindows` |
| **Vehicle Proximity** | `VehicleEdgeDetector` | Detects leading vehicles strictly inside the tracked ego corridor using night taillight pairs or bumper-edge + shadow cues with holdover. | `veh_sobel_thresh`, `veh_far/caution/close_y_frac`, `veh_hold_frames` |
| **Rendering & Export** | `render_frame()`, `transcode_web_mp4()` | Draws any of 5 selectable HUD overlays and transcodes `mp4v` output to browser-safe H.264 (`yuv420p`) via `ffmpeg`. | `render_style`, `output_dir` |

---

## 🎨 3. 5 Selectable Render Styles

Switch instantly using `CFG.render_style` (or live in the Cell 8 `ipywidgets` dropdown):

| Style | Visual Layout | Best For |
| :--- | :--- | :--- |
| **`advanced_hud`** *(default)* | Curved green lane fill, red/blue lane borders, 4-panel top diagnostic strip (`original`/`undistorted`, `binary`, `birdseye`, `birdseye lanes`), curvature radius & center offset. | Presentations, debugging, and curved highways |
| **`safe_zone`** | Flat-top green safe-zone polygon, orange borders, top-left action badge (`TURN RIGHT` / `GO STRAIGHT` / `TURN LEFT`) + `Steering: ±X.XX degree`. | Driver-assistance style demos |
| **`dual_lines`** | Raw orange Hough segments, thick white smoothed inner lines, and an open blue outer trapezoid border. | Comparing raw detections vs. smoothed fits |
| **`clean_lines`** | Minimal, high-contrast orange-red straight lane lines (no fill, no HUD). | Clean dashcam overlays |
| **`ring_road_hud`** | Full auditable telemetry bar (mode, luma, lock state, offset, segment count, frame) + tracked ego corridor + lead-vehicle rear-edge bounding box & proximity alert. | Regulatory auditing & vehicle-proximity demos |

---

## 🚀 4. Extras Built Beyond Core Requirements

1. **Leading-Vehicle Rear-Edge Proximity Detector (`VehicleEdgeDetector`):** Debounced image-plane proximity states (`CLEAR` → `DETECTED_FAR` → `CLOSING_CAUTION` → `CLOSE_ALERT`) with bounding boxes and bottom-$y$ progression tracking.
2. **Interactive `ipywidgets` ROI & Style Calibrator (Cell 8):** Live sliders in Colab/Jupyter to drag the red perspective trapezoid and preview any of the 5 render styles on any frame before rendering the full video.
3. **Deterministic Synthetic Stress-Test Suite (Cell 6):** Built-in `DAY` and `NIGHT` video generators featuring dashed/solid ego lanes, outer guardrail distractors, sweeping bridge shadows, headlight cones, simulated paint dropouts (frames `45–54` left, `95–102` right), and a closing lead vehicle (frames `20–140`).
4. **Full Audit CSV & Contact Sheet Export (Cells 7 & 9):** Logs per-frame `frame_idx`, `time_s`, `lighting_mode`, `mean_luma`, `hough_raw_shape`, `hough_segments`, `left_status`, `right_status`, `dual_state`, angles, `center_offset_m`, `curvature_m`, `steering_deg`, `veh_detected`, `veh_state`, `veh_bottom_y_frac`, `veh_edge_score`, and `processing_ms`—plus a 5-style comparison sheet (`real_clip_styles_preview.png`).
5. **Cross-Version OpenCV Probe & Unit Tests (Cells 1 & 3):** Automatically prints your runtime's OpenCV version and raw `cv2.HoughLinesP` return shape, then asserts `normalize_hough_segments()` passes all 6 possible array shapes.
6. **Smart Video Auto-Discovery & Undistortion Hook (Cells 8 & 10):** Auto-locates `lane-detection-test-video-01-ytmp4.savetube.vip.mp4` (in `.` or `/content/`), falls back to any other `.mp4`, only prompts Colab upload if missing, and supports plug-and-play chessboard calibration (`CFG.camera_mtx`, `CFG.camera_dist`).

---

## 📊 5. Verified Results & Benchmarks

### 5.1 Synthetic Stress-Test Benchmark (`Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb`)

*Environment: Python 3.10.16 · OpenCV 4.9.0 · NumPy 1.26.3 · 150 frames per clip @ $640 \times 360$, 25 FPS*

| Scenario | Frames | Mode | Dual `LOCKED` | Dual `LOCKED + COASTING` | Mean $\|\Delta\text{angle}\|$ (L / R) | Vehicle States Seen | `CLOSE_ALERT` Frames | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Synthetic Day** | 150 | `DAY` | **88.0%** | **100.0%** | `0.0962°` / `0.0541°` | 4 / 4 | 35 | 59.26 ms (**16.9 FPS**) |
| **Synthetic Night** | 150 | `NIGHT` | **87.3%** | **100.0%** | `0.0987°` / `0.0466°` | 4 / 4 | 30 | 69.82 ms (**14.3 FPS**) |

### 5.2 Real Dashcam Clip ROI Calibration (`lane-detection-test-video-01-ytmp4.savetube.vip.mp4`)

*Evaluated across 90 sampled frames (step = 10) from the 891-frame ($640 \times 360$, `29.97 fps`) test clip:*

| Preset | `top_y, bot_y, tl_x, tr_x, bl_x, br_x` | `Lraw%` | `Rraw%` | `Dual%` | Avg Segs | L / R Jitter (°) | `BEV_L` / `BEV_R` | `VehFP` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3` default** | `0.62, 0.96, 0.41, 0.59, 0.12, 0.88` | 93.3% | 100.0% | 75.6% | 62.8 | `0.61` / `0.67` | `0.17` / `0.81` | 0 |
| **Recommended** | `0.74, 0.95, 0.46, 0.54, 0.29, 0.67` | 97.8% | 98.9% | **95.6%** | **13.6** | `0.52` / `0.69` | `0.10` / `0.73` | 0 |
| **Max dual-lock** | `0.74, 0.95, 0.45, 0.55, 0.27, 0.69` | 100.0% | 97.8% | **96.7%** | 14.8 | `0.43` / `0.68` | `0.02` / `0.73` | 0 |
| **Tighter BEV** | `0.75, 0.95, 0.46, 0.54, 0.29, 0.67` | 96.7% | 96.7% | 92.2% | 11.3 | `0.44` / `0.63` | **`0.15` / `0.73`** | 0 |

*Zero false-positive vehicle detections (`VehFP = 0`) across all tested presets on the empty-lane real clip.*

### 5.3 Ablation Study Insights (`RingRoad_Lane_Detector_v4.ipynb` Baseline → Full Pipeline)

| Variant | What Changed | Both Lanes Available (Day / Night) | Jitter (Day / Night) |
| :--- | :--- | :---: | :---: |
| **0. Baseline** | grayscale → blur → Canny → ROI → Hough → fit | ≈ 76% / ≈ 76% | `3.3` / `3.6 px` |
| **1. + CLAHE** | local contrast enhancement | `78%` / `94%` | `3.6` / **`26.7 px`** |
| **2. + Colour mask** | paint-only edges | `77%` / `76%` | `3.6` / `3.5 px` |
| **3. + Night mode** | gamma on dark frames | `77%` / `76%` | `3.6` / `3.4 px` |
| **4. + Smoothing (full)** | EMA + jump gate + hold-last-lane | **100%** / **100%** | **`2.6` / `2.6 px`** |

* **Key insight:** Temporal smoothing is the single biggest stability boost (`~76% → 100%`). CLAHE alone raised night recall to `94%` but spiked jitter to `26.7 px` until paired with colour masking and smoothing.
* **Honest vehicle-edge note:** In the earlier baseline, heuristic vehicle candidates had strong night recall (`~100%`, `~7%` false boxes) but low daylight recall on flat-coloured vehicles (`~5%` false boxes)—motivating the dual taillight + bumper/shadow approach in v3 and future learned detectors.

---

## 🛠️ 6. Challenges Faced & How I Solved Them

| # | Challenge | Solution |
| :---: | :--- | :--- |
| **1** | **`cv2.HoughLinesP` `IndexError`** (`too many indices for array: array is 2-dimensional, but 3 were indexed`) | Newer OpenCV versions (or single-line outputs) return `(N, 4)` / `(1, 4)` instead of legacy `(N, 1, 4)`. Fixed permanently in `detect_raw_lanes()` via `normalize_hough_segments()`, converting all shapes to `int32 (N, 4)` with startup unit assertions. |
| **2** | **Wrong ROI across different dashcams** | Default `roi_top_y` (`0.56` / `0.62`) leaked bright sky, guardrails, and hood edges. Built resolution-independent fractional ROI bounds + interactive `ipywidgets` sliders (Cell 8), boosting real-clip dual-lock from **75.6% → 95.6%**. |
| **3** | **Inaccurate / drifting lane lines** | Wide ROIs latched onto outer shoulder lines, and $y = mx + b$ magnified near-vertical noise. Switched to length-weighted $x = my + b$ fitting with MAD outlier rejection, bottom-$x$ ego-lane clustering, jump-guarded EMA smoothing, and tighter BEV bounds (`top_y = 0.75–0.77`). |
| **4** | **Night asphalt, glare, shadows & red taillights** | Added asphalt-only `DAY` / `DUSK` / `NIGHT` classification, `LAB` CLAHE, HLS white + HSV yellow mask fusion, and explicit **red taillight suppression**. |
| **5** | **Dashed markings & brief occlusions** | Used larger `hough_max_gap_frac` and bounded `COASTING` (`max_coast_frames = 15`) before decaying cleanly to `SEARCHING`. |
| **6** | **Resolution-dependent constants** | Scaled Hough thresholds, line widths, window margins, and HUD fonts dynamically as fractions of frame width/height inside `PipelineConfig`. |
| **7** | **Sharp road curvature** | Added bird's-eye perspective warping with sliding-window 2nd-order polynomial fitting ($x = ay^2 + by + c$) in `advanced_hud` and `safe_zone`. |
| **8** | **Browser video playback & ground truth** | Re-encoded OpenCV `mp4v` outputs to H.264 (`yuv420p`) via `ffmpeg` and built a deterministic synthetic generator with true lane positions for measurable metrics. |

---

## ⚡ 7. Quick Start (Colab & Local)

### Google Colab *(Recommended)*
1. Open **`Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb`** in Google Colab.
2. Upload your dashcam clip (e.g., `lane-detection-test-video-01-ytmp4.savetube.vip.mp4`) to `/content/`.
3. Run **Cells 1–7** to check OpenCV shape diagnostics, pass `normalize_hough_segments` unit tests, and run synthetic Day/Night benchmarks.
4. Run **Cell 8** to align the red ROI trapezoid and choose your render style with the interactive sliders.
5. Run **Cell 9** to export the 5-style contact sheet, audit CSV, and H.264 MP4 video.

### Local Environment
```bash
pip install opencv-python numpy pandas matplotlib ipywidgets

# Optional (recommended for browser-safe H.264 MP4 transcoding):
# Ubuntu/Debian: sudo apt-get install ffmpeg
# macOS:         brew install ffmpeg

jupyter notebook Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb
```

---

## 📐 8. Verified ROI Calibration Guide

For **`lane-detection-test-video-01-ytmp4.savetube.vip.mp4`** (`640×360`, `29.97 fps`), set these exact fractions in **Cell 2 (`PipelineConfig`)** or the **Cell 8** sliders:

```python
CFG.roi_top_y = 0.74   # 266 px — just below the horizon / vanishing point (~0.725)
CFG.roi_bot_y = 0.95   # 342 px — cleanly above the car hood edge (~0.972–0.983)
CFG.roi_tl_x  = 0.46   # 294 px
CFG.roi_tr_x  = 0.54   # 346 px
CFG.roi_bl_x  = 0.29   # 186 px — hugs left dashed white; excludes far-left yellow shoulder line
CFG.roi_br_x  = 0.67   # 429 px — hugs right ego line; trims exit-ramp clutter
```

> **Tip:** If your bird's-eye overlay (`advanced_hud` / `safe_zone`) drifts toward the far-left solid yellow shoulder line, nudge `CFG.roi_top_y` to **`0.75`** (or `0.77, 0.94, 0.45, 0.55, 0.28, 0.66`).

---

## 📂 9. Repository Structure & Output Artifacts

```text
.
├── Ring_Road_Lane_Vehicle_Edge_Detector_v3.ipynb   # Final v3 pipeline, benchmarks & interactive calibrator
├── RingRoad_Lane_Detector_v4.ipynb                 # Baseline & ablation study notebook
├── README.md                                       # This documentation
├── docs/                                           # Optional screenshots for README
└── ring_road_v3_outputs/                           # Auto-created on run
    ├── synthetic_day.mp4 / synthetic_night.mp4
    ├── synthetic_day_<style>.mp4 / synthetic_night_<style>.mp4
    ├── audit_synthetic_day.csv / audit_synthetic_night.csv
    ├── benchmark_summary.csv
    ├── real_clip_styles_preview.png                # 5-style comparison contact sheet
    ├── audit_real_<style>.csv                      # Per-frame real-clip audit log
    └── lane_output_<style>.mp4                     # Final H.264 yuv420p MP4 (when ffmpeg is available)
```

---

## 🔭 10. Limitations & Future Roadmap

* **Uncalibrated monocular estimates:** Lateral offset (`m`), curvature (`m`), and proximity badges assume nominal highway lane width (`lane_width_m = 3.7`) and flat pavement (`visible_depth_m = 30.0`) until calibrated via Cell 10 (`CFG.camera_mtx`, `CFG.camera_dist`).
* **Adverse weather & unmarked roads:** Heavy rain, extreme glare, or missing paint degrade classical edge/colour cues—future work can add a lightweight segmentation fallback for low-confidence frames.
* **Vehicle-edge detector:** Classical edge/shadow heuristics are less accurate than learned detectors on flat-coloured daylight vehicles; replacing this stage with HOG+SVM or a compact YOLO head is a planned benchmark comparison.
* **CPU vectorization:** Vectorizing `VehicleEdgeDetector`'s row scan in NumPy will push throughput well above 30 FPS on CPU.
* **Real-world ground truth:** Hand-labeling 20–30 real Ring-Road frames will enable exact real-footage pixel and metre error reporting.
