# Egyptian Currency Coin Counter & Sorter

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)

An end-to-end **Computer Vision** pipeline built with **OpenCV and Python** that detects, measures, classifies, and totals scattered Egyptian coins (**25 Piastres**, **50 Piastres**, and **1 Pound**) from a single overhead smartphone photo—complete with perspective rectification, illumination normalization, bimetallic texture analysis, calibrated confidence scoring, and quantitative benchmarking.

---

## Visual Results (`coins6.jpeg` Real-World Test)

![Annotated Coin Detection Dashboard](Egyptian%20Currency%20Coin%20Counter%20%26%20Sorter/Result.png)

> *Left:* Annotated output with denomination rings, confidence badges, measured diameters (mm), and top HUD total (**14.75 EGP | 24 Coins**).  
> *Middle:* Per-denomination value and count breakdown.  
> *Right:* Measured diameter histogram overlaid against nominal Egyptian coin specifications (`21.0`, `23.0`, and `25.0 mm`).

---

## Project Description

Traditional coin-counting tutorials rely on a fragile baseline:
```text
Grayscale -> Gaussian Blur -> HoughCircles -> Nearest-Diameter Bin -> Total Value
```
In real indoor photos, that naive approach breaks down quickly due to camera tilt, warm lighting casts, drop shadows, specular glare, and the bimetallic structure of the **1 EGP** coin.

This project upgrades the classic baseline into a robust **hybrid geometric + photometric pipeline**:

```text
Input Photo
    │
    ▼
[1] Reference Card Detection + 4-Point Homography (or Fallback Calibration)
    │
    ▼
[2] Background-Patch White Balance
    │
    ▼
[3] LAB-CLAHE + Bilateral Filtering
    │
    ▼
[4] Physically Bounded HoughCircles + Card Exclusion Mask
    │
    ▼
[5] Edge-Support Verification + Concentric NMS + Radial Outer-Rim Snapping
    │
    ▼
[6] Zonal LAB/HSV Color + Bimetallic Seam Extraction + Hole Detection
    │
    ▼
[7] Hybrid Gaussian Log-Likelihood Fusion (Softmax Confidence + Unknown Rejection)
    │
    ▼
Annotated Dashboard + CSV/JSON Export + Automated Benchmarking
```

### Supported Denominations

| Denomination | Value (EGP) | Nominal Diameter | Visual Profile | Key Distinguishing Feature |
|---|---:|---:|---|---|
| **25 Piastres (`25_PT`)** | `0.25` | `~21.0 mm` | Uniform silver / cupronickel | Smallest; low `LAB b*` in core & ring |
| **50 Piastres (`50_PT`)** | `0.50` | `~23.0 mm` | Uniform brass / gold | Medium; high `LAB b*` in core & ring (`Δb* ≈ 0`) |
| **1 Pound (`1_EGP`)** | `1.00` | `~25.0 mm` | Bimetallic (gold core, silver ring) | Largest; strong positive `Δb*`, `ΔS`, and radial seam at `~0.60r` |
| **Anomaly / Foreign (`UNKNOWN`)** | `0.00` | Out of range / Holed | Flagged for safety | Prevents corrupting the EGP total (e.g., older holed `25 PT` coins) |

---

## Challenges Faced & How I Solved Them

### 1. Cardless Scale Calibration & Chain-Reaction Errors
* **Challenge:** When testing on a real photo (`coins6.jpeg`) with no ISO ID-1 reference card in frame, the fallback `manual_px_per_mm = 4.60` was ~29% smaller than the true scale (`~6.45 px/mm` at `working_width=1280`). This shrank `maxRadius` so `HoughCircles` locked onto the inner brass cores of **7 of the 9 `1_EGP` coins**, misclassifying them as `50_PT` (`3.50 EGP` total instead of `14.75 EGP`).
* **Solution:** Calibrated the fallback scale, added an automated **scale-mismatch sanity warning** in Step 8 (alerting whenever median diameter falls outside `20.0–26.5 mm`), and hardened the `reference_coin` fallback with LAB luminance contrast filtering and the 90th-percentile radius to reject empty background shadow circles.

### 2. Drop-Shadow Overshoot During Outer-Rim Snapping
* **Challenge:** `HoughCircles` often locks onto a coin's inset inner lip. An initial rim-refinement pass searching up to `1.18 × r_init` and selecting the outermost peak (`peaks[-1]`) got pulled outward by soft drop shadows, inflating coin diameters by `2–3.3 mm` (`29–33 mm` → `UNKNOWN`).
* **Solution:** Tightened the radial search band to **`0.95–1.10 × r_init`** and switched to the **strongest radial gradient peak** (`argmax` with threshold `≥ 40.0`), snapping accurately to the true metallic rim while ignoring softer shadows.

### 3. Stamped Relief Breaking Grayscale Seam Detection
* **Challenge:** Grayscale Sobel edge ratios around the `1_EGP` bimetallic boundary (`0.56r–0.65r`) failed to separate `1_EGP` from uniform coins because stamped artwork elevated the reference band gradient.
* **Solution:** Replaced the grayscale-only metric with a **radial `LAB b*` color-drop seam score** comparing the inner brass zone (`0.35r–0.50r`) against the outer silver zone (`0.63r–0.78r`), combined via `max(sobel_seam, color_seam)`. Every `1_EGP` coin achieved a clear seam score (`0.571–1.000`), while all `25_PT` and `50_PT` coins scored `0.000`.

### 4. Warm Indoor Lighting & Synthetic Color Priors
* **Challenge:** Warm room lighting shifted real white-balanced silver coins warmer (`b* ≈ 12–18`) than idealized neutral gray (`b* ≈ 1.0`), causing synthetic priors to struggle on real photos.
* **Solution:** Implemented **background-patch white balance** using bright, low-saturation paper pixels (excluding the reference card), applied **glare/shadow percentile trimming** with **median** statistics, calibrated `COIN_SPECS` to real white-balanced coins, and incorporated **HSV saturation delta (`ΔS`)** into the hybrid classifier.

### 5. Older Holed Coins & Unknown Object Safety
* **Challenge:** Two coins in `coins6.jpeg` were older **holed `25 Piastres`** coins (`~24.4–24.6 mm`) whose bright neutral center holes exposed the background paper, risking misclassification.
* **Solution:** Added an explicit **`is_holed` detector** (checking center-to-mid-ring luminance jump `> 45.0` and low center saturation `S < 35.0`) so these coins are safely flagged as **`UNK (HOLE)`** instead of silently distorting the total.

---

## Extra Features Built Beyond Project Requirements

| Feature | Benefit |
|---|---|
| **ISO ID-1 Reference Card Homography** | Automatically detects a standard `85.60 × 53.98 mm` card, flattens camera tilt via 4-point perspective warp (preserving the full frame), and refines corners with `cornerSubPix`. |
| **Background-Patch White Balance** | Neutralizes tungsten/LED color casts automatically before color feature extraction. |
| **LAB-CLAHE + Bilateral Filtering** | Equalizes uneven shadows while keeping metallic outer rims crisp. |
| **Concentric NMS & Edge-Support Filtering** | Drops phantom shadow/glare circles and prevents double-counting the inner brass core of `1_EGP` coins. |
| **Probabilistic Fusion & Softmax Confidence** | Replaces brittle `if/else` thresholds with Gaussian log-likelihoods fusing size, `core_b`, `ring_b`, `Δb*`, `ΔS`, and seam score into a `0–100%` confidence score. |
| **Synthetic Stress-Test Benchmark Suite** | Built-in generator simulating clean scenes, warm uneven light, perspective tilt + glare, and `size_drift_ambiguity` with greedy nearest-neighbor evaluation and confusion matrices. |
| **Batch Real-Photo Evaluator & CSV Template** | Includes `evaluate_real_folder()` and `ground_truth_template.csv` for scaling evaluation across a full dataset. |
| **Structured Portfolio Exports** | Automatically saves `annotated_result.png`, `coin_detections.csv`, `summary_report.json`, and `README_snippet.md`. |

---

## Quantitative Results

### 1. Real-World Photo Test (`coins6.jpeg`)

| Pipeline | Total Detected | `1_EGP` | `50_PT` | `25_PT` | `UNK (HOLE)` | Total Value (EGP) | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** (Size Only) | `24` | `12` | `7` | `5` | `0` | `16.75 EGP` | `68.3 ms` |
| **Improved** (Hybrid) | `24` | **`9`** *(99.8–100%)* | **`10`** *(97.0–100%)* | **`3`** *(99.5–99.9%)* | **`2`** | **`14.75 EGP`** | `329.4 ms` |

> *Note:* Excluding the 2 safely flagged older holed `25 PT` coins, the remaining 22 coins are counted with **100% accuracy** (`9 × 1.00 + 10 × 0.50 + 3 × 0.25 = 14.75 EGP`).

### 2. Synthetic Benchmark Suite (Baseline vs. Improved)

| Scenario | Baseline Count | Baseline Acc | Baseline Err (EGP) | Improved Count | Improved Acc | Improved Err (EGP) |
|---|---:|---:|---:|---:|---:|---:|
| `easy_clean` | `9/9` | `100.0%` | `+0.00` | `9/9` | **`100.0%`** | **`+0.00`** |
| `uneven_lighting_warm` | `12/12` | `100.0%` | `+0.00` | `12/12` | **`100.0%`** | **`+0.00`** |
| `cluttered_bimetallic_stress` | `13/13` | `100.0%` | `+0.00` | `13/13` | **`100.0%`** | **`+0.00`** |
| `size_drift_ambiguity` | `11/11` | `18.2%` | `+1.75` | `11/11` | **`100.0%`** | **`+0.00`** |

- **Average Classification Accuracy:** `79.5%` (Baseline) → **`100.0%`** (Improved, **`+20.5 pts`**)
- **Average Absolute Value Error:** `0.44 EGP` (Baseline) → **`0.00 EGP`** (Improved)

---

## How to Run

### Option 1: Google Colab (Recommended)
1. Upload `egyptian_coin_counter_sorter-v2.ipynb` to [Google Colab](https://colab.research.google.com/).
2. In **Step 2 (`CONFIG`)**, choose your input mode:
   - `"synthetic"` — Runs immediately on the built-in test bench with ground truth.
   - `"upload"` — Prompts you to upload your own overhead coin photo.
   - `"path"` — Loads an image from `CONFIG["image_path"]` (e.g., Google Drive).
3. Click **Runtime → Run all**. All figures, tables, and exported files are generated automatically in `coin_project_outputs/`.

### Option 2: Local Jupyter
```bash
pip install opencv-python numpy matplotlib pandas jupyter
jupyter notebook egyptian_coin_counter_sorter-v2.ipynb
```

---

## Future Improvements (Roadmap)
* **Holed Coin Class (`25_PT_HOLED`):** Promote the `is_holed` detector into a registered denomination so older holed 25 Piastres coins contribute automatically to the total (`15.25 EGP` on `coins6.jpeg`).
* **Touching-Coin Separation:** Add `Otsu/adaptive segmentation → Distance Transform → cv2.watershed` to handle tightly packed coin piles.
* **Web Demo:** Wrap the pipeline in a lightweight **Gradio** or **Streamlit** app for instant browser-based counting.
