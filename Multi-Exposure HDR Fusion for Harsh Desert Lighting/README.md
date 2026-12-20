# ☀️ Multi-Exposure HDR Fusion for Harsh Desert Lighting

> **Computer Vision Portfolio Project · Python · OpenCV · NumPy · Google Colab**  
> **Difficulty:** Tier 2 (Solo-Friendly, ~3 Weeks) · **Stretch Goal:** Reference-Based Ghost Removal ✅

![Before/After HDR Hero Banner](hdr_outputs/before_after_hero.png)

## 1. Project Overview

Outdoor Egyptian scenes — sunlit limestone courtyards, desert horizons, temple colonnades, and narrow shaded archways at noon — frequently span **12–15+ EV stops** of brightness in a single glance. Standard 8-bit smartphone cameras can only capture **~8–9 EV stops**, forcing a single photo to either **blow out the blinding sun and sky into pure white** or **crush shaded interiors into noisy pitch black**.

This project implements a complete, explainable, classical **High Dynamic Range (HDR) imaging pipeline** in Google Colab (`Multi_Exposure_HDR_Desert_Lighting.ipynb`). Given a 3–5 frame exposure bracket (`.JPG`, `.PNG`, or iPhone `.HEIC`), it aligns frames across massive brightness gaps, recovers the camera's true response function, merges linear log-irradiance with zero-weight saturation guards, removes moving ghosts between exposures, and tone-maps the floating-point scene radiance back into a crisp, displayable 8-bit image.

### End-to-End Pipeline

```text
3–5 Exposure Bracket (.JPG / .PNG / .HEIC)
   └─► EXIF Effective Exposure Extraction  (t_eff = t · ISO / N²)  + Auto-EV Sorting
          └─► Exposure-Invariant Alignment (AlignMTB) + Overlap Border Auto-Crop
                 └─► Linearization (Debevec-Malik CRF / Robertson / IEC sRGB / Gamma 2.2)
                        └─► Weighted Log-Radiance Merge (Hat/Gaussian + Zero-Weight Guard)
                               └─► [Stretch Goal] Reference-Based Deghosting (Soft Masks)
                                      └─► Tone Mapping (Durand Bilateral / Drago / Reinhard / Mantiuk / Mertens)
                                             └─► Optional Desert Polish (LAB-CLAHE + Soft WB) & Evaluation
```

---

## 2. Key Challenges & How I Solved Them

| Challenge | Why Standard Approaches Fail | Solution Implemented |
| :--- | :--- | :--- |
| **Extreme brightness gaps break alignment** | Standard feature matchers (ORB/SIFT) struggle when matching a `-3 EV` shot against a `+3 EV` shot because pixel intensities and gradients shift dramatically. | Used **Greg Ward's Median Threshold Bitmap (`cv2.createAlignMTB`)** via explicit `calculateShift()` + `shiftMat()` calls, verified with before/after Canny **Edge-IoU**. |
| **Black borders after shift correction** | Shifted frames leave invalid/replicated padding strips along edges that corrupt CRF calibration, histograms, and local tone mapping. | Computed the exact **common valid-overlap bounding box** across all aligned frames and automatically cropped every frame to that region. |
| **Unpredictable EXIF & smartphone formats** | `cv2.imread()` silently fails on iPhone `.HEIC` files, ignores EXIF rotation, and simple shutter-speed sorting breaks if auto-ISO or aperture drifts (or if messaging apps strip EXIF). | Integrated `pillow-heif` + `ImageOps.exif_transpose()`, parsed `IFD.Exif (0x8769)` for effective exposure $t_{\text{eff}} = \frac{t \cdot \text{ISO}}{N^2}$, and added a **median linearized luminance fallback**. |
| **`NaN` / `Inf` holes in clipped regions** | Pixels clipped at `0` (deep shadow) or `255` (blinding sun core) in *every* frame receive zero merge weight, causing division-by-zero holes in naive HDR math. | Added a **zero-weight saturation recovery guard** that anchors all-clipped highlights/shadows to valid percentile/exposure bounds (`0 NaNs` across `3,739` guarded pixels). |
| **Moving subjects create translucent "ghosts"** | Pedestrians, birds, or swaying palms shift positions across frames; naive HDR merging superimposes semi-transparent copies. | Built a **reference-based photometric deghosting module** in $\log_2$ EV space with `3×3` Gaussian pre-blur, **global median EV bias removal** (eliminating static false positives), morphological cleanup (`OPEN → CLOSE → DILATE`), and Gaussian feathering for seamless blending. |
| **Flat or halo-prone tone mapping** | Simple global gamma crushes shadows, while aggressive local filters produce unnatural halos around high-contrast desert silhouettes. | Implemented **Durand & Dorsey (2002) Fast Bilateral Log-Luminance Decomposition** from scratch in pure OpenCV (`cv2.bilateralFilter`), compressing only the illumination base layer while preserving full texture detail. |

---

## 3. Extra Improvements Built Beyond Base Requirements

Beyond the core project specification (capture bracket → linearize → merge → tone-map + simple ghost removal), I added several engineering and portfolio upgrades:

1. **Built-in ~15 EV Synthetic Harsh-Desert Benchmark:** If fewer than 3 real images are uploaded in `input_brackets/`, the notebook automatically synthesizes a physically grounded Egyptian desert scene (blazing solar disk + Mie halo, pyramids with masonry texture, rippled dunes, deeply shadowed archway hiding a carved door/lantern/mosaic, handheld translation jitter, and a moving traveler + falcon) so the entire pipeline is reproducible in one click.
2. **From-Scratch Vectorized Debevec Merge & Weighting Comparison:** Implemented the log-irradiance merge directly in NumPy (supporting both **Hat** and **Gaussian** weights), cross-checked against `cv2.createMergeDebevec()` and benchmarked against **Mertens Exposure Fusion** (`cv2.createMergeMertens`).
3. **4 Linearization Modes with Automatic Safety Fallback:** Supports **Debevec-Malik CRF recovery**, **Robertson iterative CRF**, exact piecewise **IEC 61966-2-1 sRGB EOTF**, and **Gamma 2.2** — with a monotonicity check that automatically falls back to sRGB if a real bracket is too noisy.
4. **Pure-OpenCV Durand Bilateral Tone Mapper + 5-Way Benchmark:** Compares **Naive Global Gamma**, **Drago**, **Reinhard**, **Mantiuk**, **Durand Bilateral (Ours)**, and **Mertens Fusion** side by side without requiring `opencv-contrib`.
5. **Desert-Safe Post-Processing Toggles:** Optional gentle **LAB-space `L`-channel CLAHE** (lifts limestone/shadow micro-contrast without distorting sand/sky hues) and soft **50%-blended Gray-World White Balance**.
6. **Genuine 32-bit Radiance `.hdr` Export:** Saves `desert_scene.hdr` in RGBE format, openable in Photoshop, Lightroom, Blender, or Photomatix.
7. **Automated Portfolio Asset Bundle (`hdr_portfolio_outputs.zip`):** Exports the 50/50 split hero banner, zoomed highlight/shadow detail crops, alignment Edge-IoU proof, CRF plots, $\log_2$ EV heatmap, parameter-sensitivity sweep, and `metrics_summary.csv`.

---

## 4. Results (Verified Benchmark Run)

Results below were verified end to end on the built-in synthetic ~15 EV harsh Egyptian desert benchmark (OpenCV `4.9.0`, Python `3.10`).

### Pipeline Verification Highlights
* **Dynamic Range Recovered:** `14.40 EV` ground truth → **`13.89 EV` recovered** (`0.2%–99.8%`, **`15,148:1` luminance ratio**; `14.09 EV` at `0.1%–99.9%`).
* **Alignment (`AlignMTB`):** Worst-case shifted frame Edge-IoU improved from **`0.049` → `0.447`** (crisp structural overlap).
* **CRF Calibration:** `0/255` non-monotonic steps recovered.
* **Deghosting Static-Scene Sanity Check:** **`[0.0%, 0.0%, 0.0%, 0.0%, 0.0%]`** false positives across all 5 frames.
* **Zero-Weight Saturation Guard:** `0 NaNs` across `3,739` all-clipped sun/crevice pixels.

### Quantitative Comparison Table

| Method | Entropy (bits) | Dark Clip % (≤10) | Bright Clip % (≥245) | Shadow Grad | Highlight Grad | Colorfulness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single -3.0 EV (Ref) | 6.71 | 22.67 | 0.34 | 14.18 | 20.65 | 15.1 |
| Single +3.0 EV | 3.87 | 0.00 | 56.02 | 21.60 | 12.62 | 18.3 |
| HDR Naive Gamma | 6.40 | 28.08 | 0.49 | 6.97 | 29.34 | 26.7 |
| HDR Drago | 6.66 | 2.05 | 0.00 | 17.09 | 20.30 | 42.3 |
| HDR Reinhard | 6.63 | 8.38 | 0.37 | 12.67 | 23.30 | 26.8 |
| HDR Mantiuk | 6.46 | 0.00 | 0.29 | 11.65 | 18.60 | 37.7 |
| **HDR Durand Bilateral (Ours)** | **6.95** | **0.00** | **0.47** | **16.05** | **34.04** | **35.3** |
| Mertens Exposure Fusion | 6.78 | 1.95 | 0.36 | 13.19 | 22.90 | 14.4 |

> **Key Takeaway:** **Durand Bilateral (Ours)** achieves the highest tonal richness (**`6.95 bits`** entropy), eliminates crushed shadows (**`0.00%`** dark clipping vs. `22.67%` in the single `-3.0 EV` shot), keeps blown highlights below **`0.5%`** (vs. `56.02%` in the single `+3.0 EV` shot), and delivers the strongest recovered highlight detail (**`34.04`** smoothed Sobel gradient).

### Generated Visual Artifacts (`hdr_outputs/`)
* `before_after_hero.png` — 50/50 split-screen comparison banner for the README header
* `tone_mapping_grid.png` — 2×3 side-by-side comparison of all 6 tone-mapping / fusion methods
* `detail_recovery_crops.png` — Zoomed sun/sky highlights vs. deep archway shadow recovery
* `deghosting_comparison.png` — 4-panel proof of reference-based ghost detection & soft removal
* `alignment_check.png` — Before/after Canny Edge-IoU structural alignment overlay
* `crf_calibration_curves.png` — Recovered R/G/B log-inverse CRF vs. Gamma 2.2 and sRGB EOTF
* `radiance_map_log_heatmap.png` — False-color $\log_2$ EV dynamic range map & histogram
* `parameter_sweep.png` — Durand contrast ratio (`20:1`, `80:1`, `220:1`) and `LAB-CLAHE` sweep
* `metrics_charts.png` & `metrics_summary.csv` — Objective dual-extreme gradient and clipping charts
* `desert_scene.hdr` — Exported 32-bit float Radiance HDR image

---

## 5. How to Run

### Option A: Google Colab (Recommended)
1. Upload `Multi_Exposure_HDR_Desert_Lighting.ipynb` to [Google Colab](https://colab.research.google.com/).
2. *(Optional)* Upload 3–5 bracketed photos (`.JPG`, `.PNG`, or `.HEIC`) into `/content/input_brackets/` — keep EXIF metadata intact (transfer via Drive/USB/AirDrop, not WhatsApp).
3. Click **Runtime → Run all**. If `input_brackets/` has fewer than 3 photos, the notebook automatically runs on the built-in ~15 EV synthetic desert benchmark.
4. *(Tip for real brackets)* Set `"REF_FRAME_IDX": 2` (the middle exposure) in `CONFIG` for balanced deghosting and hero comparison, and tune `"GHOST_TAU_STOPS"` (`0.45–0.85 EV`) if moving subjects leave faint edges.

### Option B: Local Jupyter
```bash
pip install opencv-python numpy pandas matplotlib pillow pillow-heif
jupyter notebook Multi_Exposure_HDR_Desert_Lighting.ipynb
```

---

## 6. Capture Guide for Real Egyptian Brackets

* **Bracket Spacing:** 3–5 frames spaced `±1.5` to `±2.0 EV` apart.
* **Lock Everything Except Shutter Speed:** Keep focus, white balance, and ISO locked (`ISO 50–100` in daylight). On iPhone 8 (iOS 16), use a manual camera app like **Yamera** and set **Settings → Camera → Formats → Most Compatible** (JPEG) or rely on the notebook's built-in `.HEIC` loader.
* **Stability:** Brace the phone on a ledge or tripod so `AlignMTB` auto-crop stays minimal.
* **Stretch-Goal Testing:** Capture **Set A (static)** to confirm `0.0%` false-positive ghosting, and **Set B (walking person)** from the exact same spot to showcase real-world motion removal.
