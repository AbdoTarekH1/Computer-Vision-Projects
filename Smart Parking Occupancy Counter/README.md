# Smart Parking Occupancy Counter (Classical Computer Vision)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Classical%20CV-5C3EE8?logo=opencv&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Approach](https://img.shields.io/badge/Approach-Explainable%20%7C%20No%20DL%20Required-2E7D32)

An explainable, real-time **classical Computer Vision** system that monitors a fixed overhead or angled parking-lot camera feed to determine which marked bays are **FREE** or **OCCUPIED**, reject real-world disturbances (shadows, clouds, headlight glare, oil stains, passing cars, pedestrians/carts), log arrival/departure events with dwell times, and generate an executive daily utilization dashboard.

Built in **Google Colab** using **Python 3**, **OpenCV**, **NumPy**, **Pandas**, **Matplotlib**, and **scikit-learn**, with zero deep-learning weights or GPU requirements.

---

## Table of Contents

- [Project Description](#project-description)
- [Pipeline Architecture](#pipeline-architecture)
- [Extra Features Beyond Baseline Requirements](#extra-features-beyond-baseline-requirements)
- [Challenges & How I Faced Them](#challenges--how-i-faced-them)
- [Results & Quantitative Evaluation](#results--quantitative-evaluation)
- [Generated Outputs & Visuals](#generated-outputs--visuals)
- [Key Configuration (`CONFIG`)](#key-configuration-config)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Switching to Real-World Footage](#switching-to-real-world-footage)
- [Future Improvements](#future-improvements)

---

## Project Description

Given a single fixed camera overlooking a car park, the pipeline transforms raw angled frames into a uniform **Bird's-Eye View (BEV)** plane, isolates each parking bay's interior region, extracts **four complementary classical cues**, fuses them into an interpretable occupancy score in $[0, 1]$, and debounces the output with a **temporal smoothing state machine** (Exponential Moving Average + Dual-Threshold Hysteresis).

It outputs:
- An **annotated Smart-City HUD video** (`smart_parking_output.mp4`) with perspective-projected bay overlays, telemetry header, live BEV mini-map, and scrolling occupancy sparkline.
- Structured **CSV logs** for per-frame occupancy (`parking_occupancy_log.csv`), entry/exit turnover with dwell times (`parking_events.csv`), and ablation benchmarks (`ablation_metrics.csv`).
- A **5-stage ablation study** proving the contribution of each module.
- A **4-panel daily analytics dashboard** (`parking_analytics_dashboard.png`) ready for operations review.

---

## Pipeline Architecture

```text
  Fixed Camera Feed (Video / Time-Lapse Images / Built-in Synthetic Demo)
         │
         ▼
  [Step 1] One-Time Camera Calibration
           • Optional Lens Undistortion (cv2.undistort)
           • 4-Point Perspective Homography → Bird's-Eye View (BEV, 900×520)
           • Optional ORB + RANSAC Micro-Drift Stabilization
         │
         ▼
  [Step 2] One-Time Bay ROI Definition (JSON Persistence)
           • Rotated 4-Point Polygon ROIs + 12 px Interior Erosion Margin
           • HiDPI-Safe Interactive Colab HTML5 Canvas Annotator (or Auto-Load JSON)
         │
         ▼
  [Step 3] Multi-Cue Feature Extraction (Per Bay, Per Frame)
           • CLAHE Local Contrast + Lane-Anchored Brightness Normalization
           • Canny Edge Density & Adaptive Threshold Density
           • Shadow-Aware Frozen MOG2 Foreground Ratio (retains 255, excludes 127)
           • Texture Variance & Empty-Reference CIE L*a*b* Color Delta (ΔE > 18)
         │
         ▼
  [Step 4] Per-Bay Occupancy Classification & 5-Stage Ablation
           • #1 Naive MOG2 (default adaptive learning)
           • #2 Edge Density Only
           • #3 Shadow-Suppressed Frozen MOG2
           • #4 Hybrid Multi-Cue Fusion (Raw)
           • #5 Hybrid + EMA + Hysteresis (Final)
         │
         ▼
  [Step 5] Temporal Smoothing & Dwell-Time State Machine
           • Exponential Moving Average (EMA, α = 0.45)
           • Dual-Threshold Hysteresis / Schmitt Trigger (T_high = 0.50, T_low = 0.32)
           • Persistence Filtering (k_occ = 3, k_free = 3) & Event/Dwell Logging
         │
         ▼
  [Outputs] H.264 Smart-City HUD Video · CSV Logs · Ablation Study
            · 4-Panel Daily Analytics Dashboard · Exportable GitHub ZIP
```

---

## Extra Features Beyond Baseline Requirements

| Feature Area | Baseline Requirement | Extra Portfolio Improvements Implemented |
| :--- | :--- | :--- |
| **Camera Calibration** | One-time camera calibration | **Bird's-Eye View Homography** (`cv2.getPerspectiveTransform`) eliminating foreshortening bias + optional `cv2.undistort` hook + optional **ORB + RANSAC drift stabilizer** for wind/tripod vibration |
| **ROI Definition** | Simple bay ROI boxes | **4-point rotated polygon ROIs** (supports diagonal/angled stalls) with **interior erosion margin** (`roi_inset_px = 12`) + native **HiDPI-safe Colab HTML5 Canvas click annotator** + `config/parking_bays.json` persistence |
| **Feature Extraction** | MOG2 *or* edge density | **4-cue explainable fusion**: shadow-aware frozen MOG2 (`255` only, discards gray `127` shadows) + Canny edges + grayscale texture std + illumination-compensated CIE $L^*a^*b^*$ color delta (with automatic fallback reweighting if no empty reference is available) |
| **Illumination Robustness** | None | **CLAHE local contrast normalization** (`clipLimit=2.0`, `8×8` tiles) + **lane-anchored median brightness compensation** + post-warmup **frozen MOG2** (`learningRate=0.0`) to prevent stationary-car absorption |
| **Temporal Smoothing** | Basic smoothing | **EMA filter + dual-threshold Hysteresis (Schmitt Trigger)** with consecutive-frame confirmation (`k_occ=3`, `k_free=3`) + `VERIFYING_IN` / `VERIFYING_OUT` HUD states |
| **Evaluation** | Visual inspection | **5-stage quantitative ablation study** covering Accuracy, Precision, Recall, F1-Score, Confusion Matrix, Latency (ms/frame & FPS), and **Excess Flicker Count** |
| **Analytics & Stretch Goal** | Occupancy log + simple chart | **Executive 4-panel dashboard** (occupancy curve with 80% alert line & peak callout, per-bay Gantt heatmap, utilization ranking, hourly arrivals vs. departures) + `parking_events.csv` dwell times |
| **Data Modes & Packaging** | Self-captured clip or dataset | **4 input workflows** (`synthetic`, `upload`, `drive_path`, `images_to_video` for PKLot/CNRPark+EXT), automatic **H.264 `ffmpeg` re-encoding** for inline Colab playback, **Smart-City HUD** (BEV mini-map + live sparkline), and one-click **GitHub export ZIP** |

---

## Challenges & How I Faced Them

### 1. Lack of Real-World Parking Footage to Test On
- **Challenge:** I did not have access to real-world fixed-camera parking-lot footage (or a labeled campus video) during development to test, tune, and quantitatively benchmark the pipeline.
- **How I Solved It:**
  - Engineered a **realistic 12-bay angled-camera synthetic benchmark** (`data/demo_parking.mp4`, `960×540`, `480` frames @ `10 FPS`, simulating `08:00`–`20:00`) complete with **exact frame-by-frame ground truth** (`data/demo_ground_truth.json`).
  - Deliberately injected hard real-world failure cases into the scene: perspective foreshortening (`Row A` smaller than `Row B`), a global daylight ramp (`0.85 → 1.08 → 1.00 → 0.78`), rotating cast sun shadows, a drifting cloud shadow (`frames 220–290`), low-contrast **Charcoal** (`A2`, `B6`) and **Pearl Gray** (`B2`) cars blending into asphalt, a long-term stationary car (`B4`, occupied ~82.5% of the day), a permanent **oil stain inside empty bay `A4`**, two passing aisle vehicles (`frames 130–165` and `340–375`), and six 2-frame transient distractors (carts and headlight glare flashes).
  - Built **three real-footage input modes** (`upload`, `drive_path`, and `images_to_video` for PKLot/CNRPark+EXT) plus a HiDPI-safe interactive Colab corner/bay annotator so the pipeline is drop-in ready the moment real video is available—with no code rewrite needed.

### 2. Perspective Foreshortening & Neighbor Overhang
- **Challenge:** In an angled camera view, distant stalls contain far fewer pixels than near stalls, and painted divider lines or neighboring bumpers leak into axis-aligned bounding boxes.
- **How I Solved It:** Mapped 4 ground-plane corners to a canonical **900×520 Bird's-Eye View (BEV)** plane using homography $H$, then eroded every 4-point stall polygon inward by `12 px`. Every bay ended up with a uniform effective area (**13,064 px²** across both rows `A` and `B`).

### 3. Stationary-Car Absorption & False Shadow Triggers in MOG2
- **Challenge:** Default adaptive MOG2 gradually absorbs parked cars into the background model (dropping Naive MOG2 recall to **8.84%**), while standard foreground masks also treat cast shadows as cars.
- **How I Solved It:** Enabled `detectShadows=True`, strictly kept only true foreground pixels (`fg_raw == 255`, discarding shadow label `127`) followed by `3×3` elliptical morphological opening, warmed up MOG2 on the empty reference frames, and **froze the post-warmup learning rate (`0.0`)**. Recall jumped from **8.84%** to **98.71%**.

### 4. Low-Contrast Cars, Oil Stains & Illumination Drift
- **Challenge:** Smooth dark roofs (Charcoal/Pearl Gray) produce weak Canny edges, oil stains create false pavement contrast, and moving clouds or daylight shifts alter pixel brightness across the lot.
- **How I Solved It:** Applied **CLAHE** local contrast enhancement before edge/MOG2 extraction, compensated global brightness drift in **CIE $L^*a^*b^*$** using the median luminance of the driving lane (`LANE_MASK`), and fused 4 complementary cues (`edge`, `mog2`, `texture`, `color_diff`). If no empty-lot reference image exists (`empty_ref_mode="none"`), the pipeline automatically switches to `weights_no_ref` without failing.

### 5. Transient Distractors (Carts, Pedestrians & Headlight Glare)
- **Challenge:** Single-frame thresholding spiked on brief 2-frame crossings and glare flashes, causing **+12 excess state toggles** even on the high-accuracy hybrid raw score.
- **How I Solved It:** Added **`BayTemporalTracker`** combining an EMA low-pass filter (`α = 0.45`) with a dual-threshold **Schmitt Trigger** (`T_high = 0.50`, `T_low = 0.32`) requiring 3 consecutive frames before committing any transition. Excess flickers dropped to **0** (matching the exact 34 ground-truth transitions).

### 6. Afternoon Dimming + Frozen MOG2 Dead-Band Lag *(Discovered in Ablation!)*
- **Challenge:** Running the full diagnostic revealed that **Hybrid + Hysteresis** scored `95.23%` accuracy vs. `99.79%` for **Hybrid Raw**—specifically generating `230` false positives concentrated on bays `B5`, `A5`, `A6`, and `B1` after vehicles departed during afternoon dimming.
- **Root Cause:** With `learningRate = 0.0`, the frozen MOG2 model drifted as global scene brightness dropped from `1.08` (midday) toward `0.78` (evening). For example, in bay `B5` at frame `366` (immediately after departure), `edge = 0.008` and `color_diff = 0.000`, yet frozen `mog2 = 0.808`, pushing the raw score to `0.333`—just inside the hysteresis dead-band `[0.32, 0.50]`. Because the Schmitt Trigger holds its prior state inside the dead-band, `B5` remained locked `OCCUPIED` until frame `431–433` (`raw = 0.282`, `ema = 0.297 ≤ 0.32`).
- **How to Address on Real Footage:** Documented directly in the notebook's tuning table—either allow a tiny drift rate (`0.0001`), slightly raise `hysteresis_low` (e.g., `0.35–0.38`) or reduce `mog2` weight relative to brightness-compensated `color_diff` when a clean empty reference exists.

### 7. Interactive Annotation & Inline Video Playback in Colab
- **Challenge:** Desktop OpenCV GUIs (`cv2.selectROI`) don't work inside headless Colab notebooks, and raw `mp4v` videos do not play inline in HTML5 `<video>` tags.
- **How I Solved It:** Built custom **HiDPI-safe HTML5 Canvas JavaScript widgets** embedded directly in Colab output cells (with Undo/Reset/Delete controls) and added automatic **`ffmpeg` H.264 (`libx264`, `yuv420p`, `+faststart`)** re-encoding with graceful MP4V fallback.

---

## Results & Quantitative Evaluation

All metrics below were measured by running the exact `Smart_Parking_Occupancy_Counter.ipynb` pipeline on the built-in **12-bay synthetic benchmark** (`480` frames × `12` bays = **`5,760` bay-frames**, **`34` ground-truth arrival/departure transitions**, OpenCV `4.9.0`, NumPy `1.26.3`, Pandas `2.0.0`, scikit-learn `1.4.0`).

> **Note:** Real-world footage results are pending once a campus or public dataset clip (PKLot / CNRPark+EXT) is recorded or downloaded. Per-frame CPU latency varies by machine (`71.15 ms/frame` / `14.1 FPS` CV-core latency observed in a single-threaded CPU benchmark environment, excluding video encoding).

### 1. Five-Stage Ablation Study

| Pipeline Stage | Accuracy | Precision | Recall | F1-Score | Total Flips | Excess Flickers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Naive MOG2 (Default LR)** | 41.35% | 70.63% | 8.84% | 15.72% | 94 | +60 |
| **2. Edge Density Only** | 85.95% | 100.00% | 77.29% | 87.19% | 50 | +16 |
| **3. Shadow-Suppr. Frozen MOG2** | 93.11% | 90.92% | 98.71% | 94.66% | 76 | +42 |
| **4. Hybrid Multi-Cue (Raw)** | **99.79%** | **99.66%** | **100.00%** | **99.83%** | 46 | +12 |
| **5. Hybrid + Hysteresis (Final)** | 95.23% | 93.86% | 98.74% | 96.24% | **34** | **0** |

**Key Takeaways:**
- Freezing MOG2 and removing shadows lifted F1 from **0.157 → 0.947** (+78.9 points).
- Fusing all 4 cues achieved **99.79% raw frame-level accuracy** and **100% recall** (catching both Charcoal and Pearl Gray low-contrast cars while ignoring the `A4` oil stain).
- Adding EMA + Hysteresis eliminated **100% of spurious flicker alarms** (`+60 → 0` excess flickers, **5/5** empty-bay 2-frame cart/glare transients completely suppressed). The 6th transient (`B5` glare at `frames 410–411`) occurred while `B5` was already held `OCCUPIED` in the hysteresis dead-band due to afternoon MOG2 drift.

### 2. Final Pipeline Confusion Matrix (`5,760` bay-frames)

| | Predicted `FREE` | Predicted `OCCUPIED` |
| :--- | :---: | :---: |
| **Actual `FREE`** | **1,968** (TN) | 230 (FP — mostly dead-band lag) |
| **Actual `OCCUPIED`** | 45 (FN — 3-frame confirmation delay) | **3,517** (TP) |

### 3. Daily Utilization KPI Summary (Simulated `08:00` – `20:00`)

| Metric | Value |
| :--- | :--- |
| Total Parking Bays | `12` (`A1–A6`, `B1–B6`, avg eroded area `13,064 px²`) |
| Average Occupancy | **65.1%** |
| Peak Occupancy | **100.0%** (`12/12` bays at `13:26`) |
| Minimum Occupancy | **0.0%** (`0/12` bays at `08:00`) |
| Turnover Events | **17 Arrivals** / **17 Departures** (exact match to GT) |
| Completed Dwell Time | Mean **5.52 hrs** · Min **2.81 hrs** · Max **9.92 hrs** |
| Most / Least Used Bay | **`A5`** (`84.0%`) / **`B3`** (`38.1%`) |

### 4. Per-Bay Final Pipeline Breakdown

| Bay | Accuracy | F1-Score | Utilization | Notes |
| :---: | :---: | :---: | :---: | :--- |
| `A1` | 97.50% | 98.39% | 77.9% | Rejected 2-frame cart transient (`frames 315–316`) |
| `A2` | 98.75% | 99.18% | 76.2% | Hard case: **Charcoal** car on dark asphalt |
| `A3` | 97.71% | 98.25% | 65.6% | Two parking cycles tracked cleanly |
| `A4` | **98.96%** | 98.82% | 44.2% | Oil stain ignored; cart & glare rejected |
| `A5` | 89.58% | 93.49% | **84.0%** | Most utilized; slight exit lag |
| `A6` | 90.00% | 90.04% | 54.4% | Dead-band release lag under afternoon dimming |
| `B1` | 91.67% | 94.49% | 78.5% | Slight exit lag on second departure |
| `B2` | 98.54% | 98.84% | 62.9% | Hard case: **Pearl Gray** car on asphalt |
| `B3` | 98.75% | 98.35% | 38.1% | Rejected 2-frame cart transient (`frames 75–76`) |
| `B4` | 98.75% | **99.24%** | 82.5% | Long-term stationary car (no MOG2 absorption) |
| `B5` | 85.42% | 80.98% | 45.2% | Cart rejected; longest evening MOG2 drift hold |
| `B6` | 97.08% | 97.94% | 71.0% | Hard case: **Charcoal** car on second visit |

---

## Generated Outputs & Visuals

After running the notebook (and unpacking `outputs/smart_parking_bundle.zip` into this folder), the following artifacts are available:

| Artifact | Description |
| :--- | :--- |
| `outputs/smart_parking_output.mp4` | Annotated HUD video (H.264 if `ffmpeg` is available) with BEV mini-map & live sparkline |
| `outputs/parking_analytics_dashboard.png` | 4-panel executive dashboard (occupancy curve, Gantt timeline, utilization ranking, hourly turnover) |
| `outputs/ablation_comparison.png` | Accuracy/F1 bars, excess flicker comparison, and final confusion matrix |
| `outputs/parking_preview_grid.png` | 6-frame storyboard spanning morning to evening |
| `outputs/feature_extraction_decomposition.png` | BEV frame, CLAHE grayscale, Canny edges, adaptive mask, raw vs. shadow-suppressed MOG2 |
| `outputs/score_separation_histogram.png` | `EMPTY` vs. `OCCUPIED` score distributions and hysteresis dead-band |
| `outputs/temporal_smoothing_demo.png` | Bay `A4` raw vs. EMA trace showing cart & glare rejection |
| `outputs/calibration_bev_comparison.png` | Angled camera view vs. rectified Bird's-Eye View |
| `outputs/bay_roi_verification.png` | Eroded BEV masks & inverse-projected camera overlays |
| `outputs/parking_occupancy_log.csv` | Per-frame bay states, occupied/free counts, and occupancy % |
| `outputs/parking_events.csv` | Debounced `ARRIVAL` / `DEPARTURE` log with dwell times (minutes) |
| `outputs/ablation_metrics.csv` | Tabular export of the 5-stage ablation metrics |
| `config/parking_bays.json` | Persisted homography matrices, corners, and 4-point bay polygons |

---

## Key Configuration (`CONFIG`)

All tunable parameters live in one centralized dictionary in Cell 1:

| Parameter | Default | Purpose |
| :--- | :---: | :--- |
| `data_mode` | `"synthetic"` | Input mode: `"synthetic"`, `"upload"`, `"drive_path"`, or `"images_to_video"` |
| `bev_width` / `bev_height` | `900` / `520` | Canonical Bird's-Eye View canvas dimensions |
| `roi_inset_px` | `12` | Interior erosion margin (px) to exclude lines & neighbor overhang |
| `enable_stabilization` | `False` | Toggle ORB + RANSAC frame alignment for shaky cameras |
| `empty_ref_mode` | `"first_n_frames"` | `"first_n_frames"`, `"upload_image"`, or `"none"` |
| `mog2_var_threshold` | `28` | Variance threshold for shadow-aware MOG2 |
| `mog2_learning_rate_after_warmup` | `0.0` | Frozen post-warmup learning rate (prevents car absorption) |
| `lab_diff_threshold` | `18.0` | CIE $L^*a^*b^*$ color-difference threshold vs. empty reference |
| `weights_with_ref` | `0.25 / 0.30 / 0.15 / 0.30` | Fusion weights: `edge / mog2 / texture / color_diff` |
| `weights_no_ref` | `0.38 / 0.37 / 0.25 / 0.00` | Automatic fallback weights when no empty reference exists |
| `ema_alpha` | `0.45` | Exponential Moving Average smoothing factor |
| `hysteresis_high` / `hysteresis_low` | `0.50` / `0.32` | Schmitt Trigger entry/exit thresholds |
| `confirm_occ_frames` / `confirm_free_frames` | `3` / `3` | Consecutive frames required to confirm a transition |

---

## Repository Structure

```text
Smart-Parking-Occupancy-Counter/
├── Smart_Parking_Occupancy_Counter.ipynb   # Full end-to-end Colab notebook
├── README.md
├── config/
│   └── parking_bays.json                   # Saved homography & polygon ROIs
├── data/
│   ├── demo_parking.mp4                    # Generated synthetic benchmark clip
│   └── demo_ground_truth.json              # Exact per-frame synthetic GT labels
└── outputs/
    ├── smart_parking_output.mp4
    ├── parking_analytics_dashboard.png
    ├── ablation_comparison.png
    ├── parking_preview_grid.png
    ├── feature_extraction_decomposition.png
    ├── score_separation_histogram.png
    ├── temporal_smoothing_demo.png
    ├── calibration_bev_comparison.png
    ├── bay_roi_verification.png
    ├── parking_occupancy_log.csv
    ├── parking_events.csv
    ├── ablation_metrics.csv
    └── smart_parking_bundle.zip
```

---

## How to Run

### Option 1: Google Colab (Recommended — Zero Setup)
1. Open `Smart_Parking_Occupancy_Counter.ipynb` in **Google Colab**.
2. Click **`Runtime → Run all`**.
3. With the default `data_mode = "synthetic"`, the notebook generates the 12-bay demo clip, executes all stages, displays plots and the inline HUD video, and builds `outputs/smart_parking_bundle.zip`.

### Option 2: Local Python / Jupyter
```bash
pip install opencv-python numpy pandas matplotlib scikit-learn
jupyter notebook Smart_Parking_Occupancy_Counter.ipynb
```
*(Optional: install `ffmpeg` on your `PATH` for H.264 video re-encoding; otherwise the notebook saves MP4V directly.)*

---

## Switching to Real-World Footage

1. Record a steady overhead/angled clip (e.g., from an upper-floor window overlooking a campus parking lot such as MSA University) with locked focus/exposure, **or** download **PKLot** / **CNRPark+EXT** image sequences.
2. Update `CONFIG["data_mode"]` to `"upload"`, `"drive_path"`, or `"images_to_video"`.
3. If the lot is already occupied at the start of filming, set `CONFIG["empty_ref_mode"] = "none"` (auto-reweights seamlessly).
4. If the mount vibrates in the wind, set `CONFIG["enable_stabilization"] = True`.
5. Run Steps 1–2 once in Colab to click **4 ground-plane corners** and **4 corners per bay** in the interactive canvas. Settings persist automatically to `config/parking_bays.json`.
6. *(Optional)* Pass a labeled CSV (`frame_idx,bay_id,occupied`) to `CONFIG["ground_truth_csv"]` to re-run the 5-stage ablation study on real footage.

---

## Future Improvements

- **Real-world benchmark validation** on PKLot, CNRPark+EXT, and self-recorded campus footage (day, overcast, and dusk).
- **Adaptive dead-band mitigation:** test gentle MOG2 drift (`learningRate = 0.0001`), slightly higher `hysteresis_low` (`0.35–0.38`), or lower `mog2` weight relative to illumination-compensated `color_diff` to eliminate evening holdover false positives.
- **Night-mode tuning:** evaluate specular headlight reflection filtering and wet-asphalt suppression.
- **Optional lightweight ML comparison:** benchmark the explainable 4-cue classical model against a tiny CNN/MobileNet patch classifier to quantify the accuracy-vs-interpretability trade-off.
