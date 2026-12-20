# Pilgrim ID & Luggage-Tag Rectifier (Hajj/Umrah Outdoor Lighting ISP Pipeline)

An end-to-end computer vision, image signal processing (ISP), and OCR evaluation pipeline built to rectify, color-correct, and enhance photographs of pilgrim ID cards and luggage tags captured under harsh, uneven outdoor lighting—such as midday sun, hard building/awning shadows, warm-vs-cool mixed color casts, and laminate glare—so text and routing codes are reliably readable for both human inspection and off-the-shelf OCR.

---

## End-to-End Pipeline Architecture

```text
EXIF-Safe Load -> Multi-Cue Card/Tag Detection (BGR/LAB/HSV + Banner Promotion + Hough Fallback)
               -> Homography Perspective Rectification (ISO ID-1 option + 1.2% Border Trim)
               -> ISP Stage A: Specular Glare Check & Soft Roll-Off + Neutral-Trimmed Shades-of-Gray AWB
               -> ISP Stage B: L*-Channel Shadow Division + Noise-Adaptive LAB CLAHE + Denoise/Sharpen
               -> Dual Export: Enhanced Color | Normalized Grayscale | Sauvola Local Binarization
               -> Lighting Diagnostics + Optional Tesseract OCR (OSD + CER / Accuracy / Field Exact-Match)
               -> 6-Stage Ablation Benchmark + README-Ready Figures & CSV/JSON Exports
```

---

## Project Description

The notebook (`Pilgrim_ID_Luggage_Tag_Rectifier.ipynb`) supports three execution modes controlled centrally via `DATA_MODE`:

1. **`"synthetic"` *(default)*:** Generates 4 realistic harsh-outdoor test scenes with exact ground-truth corners (`TRUE_CORNERS`), text, and structured routing fields (`outputs/ground_truth_synthetic.csv`):
   * `01_id_diagonal_shadow.jpg` — Green-header Pilgrim ID on dark asphalt with a sharp diagonal shadow and warm-sun vs. cool-sky color cast.
   * `02_luggage_tag_glare.jpg` — Navy-header luggage routing tag with barcode on woven bag fabric, rotated perspective, deep shadow, and specular laminate glare.
   * `03_id_low_contrast_sand.jpg` — Red-header medical/group pass on sunlit beige sandstone at a steep tilt angle and diagonal shadow.
   * `04_badge_extreme_mixed.jpg` — Teal-header Umrah escort badge on warm wood with extreme mixed color temperature and a glare hotspot.
2. **`"upload"`:** Lets you upload smartphone photos directly in Google Colab via `files.upload()` into `input_images/` (with an optional ground-truth CSV template generator in Section 12).
3. **`"folder"`:** Batch-processes all images inside `INPUT_DIR` (e.g., a mounted Google Drive folder).

---

## Engineering Improvements Over the Base Specification

| Stage | Base Specification | Improvement Added in This Notebook | Why It Matters Outdoors |
| :--- | :--- | :--- | :--- |
| **1. Detection & Homography** | Edge + contour warp | Multi-cue detector fusing **per-channel BGR Canny**, illumination-normalized $L^*$, HSV saturation (`m_sat`), corner-minimum LAB chroma mask, **`RETR_LIST`** extraction, **outer-card banner promotion**, `HoughLinesP` fallback, `MANUAL_CORNERS` override, ISO ID-1 (`1.586:1`) preset, and `1.2%` border trim | Dark colored headers (green/navy/teal) vanish against dark asphalt/fabric in grayscale; warm-sun vs. cool-sky shadows create false $b^*$ edges across the card interior |
| **2. White Balance** | Standard white balance | Side-by-side comparison of **Gray-World**, **Shades-of-Gray ($p=6$)**, and **Robust Neutral-Trimmed Shades-of-Gray** (masks out shadows, clipped glare, and top-15% most saturated accent bars; clips gains to `[0.55, 1.85]`) | Colored header bars and blown-out glare skew naive AWB; clipping prevents extreme tint amplification |
| **3. Lighting & Contrast** | CLAHE local contrast | **Glare diagnostic + soft roll-off** (with optional Telea inpainting toggle), **morphological/Gaussian background-division shadow removal strictly on $L^*$**, **noise-adaptive LAB CLAHE**, bilateral denoising, and gentle unsharp masking | Fixes both global sun-vs-shadow step edges and fine text sharpness without shifting badge colors or amplifying shadow grain |
| **4. OCR Readiness** | Off-the-shelf Tesseract | 3 tailored outputs (`isp_color`, `isp_gray`, vectorized `boxFilter` **Sauvola binarization**), optional OSD orientation auto-fix (`0°/90°/180°/270°`), and safe graceful fallback if Tesseract or the `ara` language pack is absent | Tesseract LSTM excels on clean luminance gray; Sauvola handles extreme local shadows far better than global Otsu |
| **5. Evaluation & Diagnostics** | Report character accuracy | **6-stage ablation benchmark** (`01_raw` → `02_rectified_only` → `03_base_gw_clahe` → `04_full_isp_color` → `05_full_isp_gray` → `06_full_isp_sauvola`) reporting **CER, Char Accuracy %, WER, exact structured field match** (`ID`, `Flight`, `Camp`, `Gate`, `Bag`) plus label-free **$\Delta L$ shadow gap**, uniformity CV, color-cast distance, glare %, and sharpness | Gives rigorous, reproducible quantitative metrics and side-by-side visuals ready for reports and GitHub |

---

## Challenges & How I Faced Them

### 1. Dark Colored Headers Disappearing in Grayscale Shadows
* **Problem:** On outdoor backgrounds like dark asphalt or bag fabric, dark green/navy/teal ID headers inside shadow had near-identical grayscale brightness to the background, causing single-cue grayscale Canny contours to crop off the header and snap only to the white card body.
* **Solution:** Built a multi-cue detector combining per-channel BGR Canny, illumination-normalized $L^*$, HSV saturation, border-median and corner-minimum LAB chroma masks (`RETR_LIST`), plus **outer-card banner promotion** (promoting larger convex quads enclosing $\ge 3$ corners of the inner white body when strongly supported on all 4 sides) and a `HoughLinesP` intersection fallback.

### 2. Mixed Outdoor Illuminant Casts & Glare Skewing White Balance
* **Problem:** Warm direct sunlight next to cool blue sky-lit shadow created strong yellow-blue shifts, while bright colored headers and specular glare dots biased naive Gray-World white balance.
* **Solution:** Added **Neutral-Trimmed Shades-of-Gray ($p=6$)** white balance that masks out deep shadows ($L^* < 25$), clipped glare ($V > 248, S < 20$), and the top-15% most saturated accent pixels before estimating illuminant gains, paired with a soft-knee highlight roll-off (and optional Telea inpainting toggle) to protect thin text strokes from smearing.

### 3. `KeyError: 'char_acc_pct'` in Upload Mode (No Ground Truth)
* **Problem:** Running in `"upload"` mode on custom smartphone photos (e.g., `IMG_5842.jpg`, `IMG_5850.jpg`) without a ground-truth CSV (`Ground-truth entries loaded: 0`) left `char_acc_pct` filled with `NaN`. Because `df_ablation["char_acc_pct"].notna().any()` evaluated to `False`, `char_acc_pct` was excluded from `agg_cols` and missing from `df_summary`, causing the downstream plotting cell to raise a `KeyError` when indexing `df_summary["char_acc_pct"]`.
* **Solution:** Updated the plotting guard to safely check column presence before access:
  ```python
  if HAS_PYTESSERACT and "char_acc_pct" in df_summary.columns and df_summary["char_acc_pct"].notna().any():
      # Safe to plot df_summary["char_acc_pct"]
  ```

### 4. Uploaded Images Not Selected in Mixed `input_images/` Directories
* **Problem:** Uploading a new photo (e.g., `IMG_5850.jpg`) into `input_images/` alongside the synthetic benchmark images (`01_*.jpg`–`04_*.jpg`) caused index-based selection (`sorted(files)[0]` / `image_paths[0]`) to run on `01_id_diagonal_shadow.jpg` instead of the uploaded photo because digits (`0–9`) sort before uppercase letters (`A–Z`).
* **Solution:** Either clear the synthetic images from `input_images/` when testing real uploads, or explicitly target the uploaded filename from `uploaded.keys()` before running inspection and diagnostic cells.

### 5. EXIF Orientation & Non-Uniform Noise Amplification
* **Problem:** Smartphone photos store rotation in EXIF metadata ignored by `cv2.imread()`, and amplifying shadow brightness can boost background sensor grain.
* **Solution:** Implemented `load_image_exif_safe()` using `PIL.ImageOps.exif_transpose()`, estimated sensor noise on flat background pixels via Median Absolute Deviation (`estimate_noise_mad()`), and fed it into noise-adaptive LAB CLAHE followed by gentle bilateral denoising and mild unsharp masking.

---

## Results

All pipeline tables, JSON reports, and visual contact sheets are automatically exported under `outputs/`:

| Artifact Path | Description |
| :--- | :--- |
| `outputs/ablation_results.csv` | Per-image, per-stage lighting and OCR metrics across all 6 pipeline stages |
| `outputs/ablation_summary.csv` | Aggregated mean metrics grouped by stage |
| `outputs/lighting_diagnostics.csv` | Label-free $\Delta L$ shadow gap, color-cast distance, uniformity CV, sharpness, and glare % |
| `outputs/evaluation_report.json` | Machine-readable run configuration and summary metrics |
| `outputs/visuals/detection_diagnostic.png` | Detected quad, per-channel BGR Canny, corner-min LAB chroma mask, and rectified card |
| `outputs/visuals/awb_comparison.png` | Side-by-side comparison of Gray-World, Shades-of-Gray, and Neutral-Trimmed SoG |
| `outputs/visuals/isp_pipeline_strip.png` | Full ISP transformation strip and Otsu vs. Gaussian Adaptive vs. Sauvola binarization |
| `outputs/visuals/lighting_diagnostics.png` | Before/after CIE $L^*$ histogram and $\Delta L$ reduction chart |
| `outputs/visuals/ablation_summary.png` | 6-stage ablation bar chart (OCR Character Accuracy % or $\Delta L$ gap) |
| `outputs/visuals/Result.png` | Full contact sheet showing Detected Quad → Rectified Raw → Full ISP Output |

### 6-Stage Ablation Summary

> *Paste your actual exported numbers from `outputs/ablation_summary.csv` into the table below after running the notebook in Google Colab.*

| Stage | Char Accuracy (%) | CER | WER | Field Match (%) | $\Delta L$ Shadow Gap | Uniformity CV | Color Cast | Sharpness (LapVar) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_raw` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `02_rectified_only` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `03_base_gw_clahe` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `04_full_isp_color` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `05_full_isp_gray` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `06_full_isp_sauvola` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Usage & Quick Start

1. Open `Pilgrim_ID_Luggage_Tag_Rectifier.ipynb` in **Google Colab** (Section 2 automatically installs `tesseract-ocr`, `tesseract-ocr-ara`, and `pytesseract`).
2. Configure `DATA_MODE` in Section 3 (`"synthetic"`, `"upload"`, or `"folder"`), plus optional flags (`CARD_PRESET`, `ENABLE_GLARE_INPAINT`, `AWB_METHOD`, `OCR_LANG`).
3. Run Sections 4–11 to generate rectified cards, ISP outputs, lighting diagnostics, OCR accuracy metrics, and the 6-stage ablation benchmark.
4. For custom real photos with tricky clutter, run `show_coordinate_grid("your_photo.jpg")` from Section 12 and paste `[TL, TR, BR, BL]` into `MANUAL_CORNERS`.
5. Run `export_outputs_zip()` to download `pilgrim_rectifier_outputs.zip` containing all figures and CSV/JSON exports.
