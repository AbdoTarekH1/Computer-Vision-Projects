# Document & ID Card OCR Evaluation Pipeline

An end-to-end computer vision and OCR pipeline designed to process, evaluate, and benchmark document and ID card images under challenging real-world lighting and visual conditions (such as diagonal shadows, glare, low contrast, and mixed illumination).

---

## Project Description

This project provides a flexible Google Colab workflow for testing and ablating OCR pipelines across two modes:

1. **Synthetic Benchmark Mode:** Evaluates performance against generated test images with known visual degradations and ground-truth text annotations.
   - `01_id_diagonal_shadow.jpg` — ID card with a diagonal shadow across text fields.
   - `02_luggage_tag_glare.jpg` — Luggage tag exhibiting specular glare.
   - `03_id_low_contrast_sand.jpg` — Low-contrast ID card against a sand-colored background.
   - `04_badge_extreme_mixed.jpg` — Badge captured under extreme mixed lighting.
2. **Custom Upload Mode:** Allows users to upload real-world photos directly (e.g., `IMG_5842.jpg`, `IMG_5849.jpg`, `IMG_5850.jpg`) via `google.colab.files.upload()` for immediate visual inspection and inference without requiring pre-labeled ground truth.

The pipeline aggregates experiment metrics into a structured pandas DataFrame (`df_ablation` and `df_summary`) and generates comparative visualizations across ablation runs.

---

## Project Structure

```text
.
├── input_images/
│   ├── 01_id_diagonal_shadow.jpg
│   ├── 02_luggage_tag_glare.jpg
│   ├── 03_id_low_contrast_sand.jpg
│   ├── 04_badge_extreme_mixed.jpg
│   └── <uploaded_custom_images>.jpg
├── <notebook>.ipynb
└── README.md
```

---

## Usage

1. Open the notebook in Google Colab.
2. Run the setup and image loading cells.
3. Choose your execution mode:
   - **Synthetic Benchmark:** Keep the generated `01_*.jpg`–`04_*.jpg` images in `input_images/` and ensure ground-truth annotations are loaded.
   - **Custom Upload Mode:** Upload your own JPEG/PNG images into `input_images/` and set `target_path` to the uploaded filename (or clear the synthetic images from `input_images/` if selecting by index).
4. Run the ablation and summary cells to view processed outputs and aggregated metrics.

---

## Challenges & How I Faced Them

### 1. `KeyError: 'char_acc_pct'` in Upload Mode (No Ground Truth)
* **Problem:** When running the pipeline on custom uploaded images without accompanying ground-truth text annotations (`gt_text` empty, `Ground-truth entries loaded: 0`), every row in the `char_acc_pct` (Character Accuracy %) column evaluated to `NaN`. Because of this, the condition `df_ablation["char_acc_pct"].notna().any()` returned `False`, excluding `char_acc_pct` from `agg_cols`. When `df_summary = df_ablation.groupby(...)[agg_cols].mean()` was created, the column no longer existed, causing downstream visualization and summary steps accessing `df_summary["char_acc_pct"]` to crash with a `KeyError`.
* **Solution:** Added defensive column-existence checks before accessing ground-truth-dependent metrics in `df_summary`, ensuring the script gracefully skips accuracy plotting when no annotations are available:
  ```python
  if "char_acc_pct" in df_summary.columns and df_summary["char_acc_pct"].notna().any():
      # Safe to plot or read df_summary["char_acc_pct"]
  ```

### 2. Uploaded Image Not Being Selected During Execution
* **Problem:** After uploading a custom image (e.g., `IMG_5850.jpg`) into `input_images/`, the directory still contained the 4 synthetic test images (`01_id_diagonal_shadow.jpg` through `04_badge_extreme_mixed.jpg`) and previous uploads (`IMG_5849.jpg`). Because digits (`0–9`) sort alphabetically before uppercase letters (`A–Z`) in Python, any logic selecting `sorted(files)[0]` or displaying `results[0]` defaulted to `01_id_diagonal_shadow.jpg` instead of the newly uploaded image.
* **Solution:** Resolved this by either explicitly tracking the newly uploaded filename via `uploaded.keys()` as `target_path` before calling `cv2.imread(target_path)`, or clearing the synthetic images from `input_images/` when testing custom uploads.

---

## Extra Features Added Beyond Core Requirements

* **Dual-Mode Execution (Benchmark vs. Unannotated Upload):** Extended the notebook to support both synthetic ground-truth benchmarking and ad-hoc real-world image uploads with zero code crashes when labels are absent.
* **Resilient Summary Aggregation:** Implemented safe metric guarding so the ablation summary table and plots adapt dynamically based on which metrics have valid (non-`NaN`) values.
* **Challenging Synthetic Test Suite:** Included four distinct real-world degradation scenarios (diagonal shadow, glare, low contrast, extreme mixed lighting) to systematically stress-test preprocessing and OCR robustness.

---

## Results

### Summary Metrics

> *Update the table below with your actual numbers from `df_summary` after running your benchmark.*

| Condition / Image | Ground Truth Available | Character Accuracy (`char_acc_pct`) | Notes |
| :--- | :---: | :---: | :--- |
| `01_id_diagonal_shadow.jpg` | Yes | *TBD %* | Synthetic diagonal shadow test |
| `02_luggage_tag_glare.jpg` | Yes | *TBD %* | Synthetic glare test |
| `03_id_low_contrast_sand.jpg` | Yes | *TBD %* | Synthetic low-contrast test |
| `04_badge_extreme_mixed.jpg` | Yes | *TBD %* | Synthetic mixed-lighting test |
| `IMG_5850.jpg` (Custom Upload) | No | N/A (Gracefully skipped) | Verified upload & inference without `KeyError` |

### Key Takeaways
* The pipeline handles missing ground-truth annotations cleanly without interrupting visualization or summary generation.
* Explicit `target_path` selection ensures reliable execution on newly uploaded images in mixed directories.

---

## Future Improvements

* Add a dedicated CLI or notebook widget selector for choosing the active image from `input_images/` and toggling benchmark vs. upload mode.
* Apply the same `in df_summary.columns` guard across any additional ground-truth-only metrics (e.g., word accuracy, CER, WER) and guard against an empty `agg_cols` list.
* Add an interactive option to supply `gt_text` directly inside Colab when uploading a custom photo for instant accuracy scoring.
