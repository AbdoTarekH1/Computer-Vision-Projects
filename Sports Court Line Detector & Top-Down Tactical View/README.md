# Automated Bubble-Sheet Exam Grader (Classical OMR)

![Python](https://img.shields.io/badge/Python-Classical%20CV-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green)
![Google Colab](https://img.shields.io/badge/Environment-Google%20Colab-orange)
![Explainable](https://img.shields.io/badge/Pipeline-Explainable%20%2F%20No%20Black--Box%20ML-lightgrey)

An explainable, end-to-end Optical Mark Recognition (OMR) system built in **Python** and **OpenCV** (Google Colab) to grade smartphone-photographed multiple-choice exam sheets. Designed to stay transparent and deterministic without requiring deep-learning training data, the pipeline transforms noisy handheld photos into verified student grades, zoomed TA review queues, and department-ready psychometric item-analysis reports.

---

## Project Description

This project automates the grading workflow for a standardized, printable **A4 multiple-choice answer sheet** (canonical rectified resolution: **1240 × 1754 px**) containing:

* **20 multiple-choice questions** with **4 options (`A`–`D`)** per question
* **6-digit Student ID bubble grid**
* **Exam Form version selector (`A`, `B`, `C`)** matched to version-specific answer keys

The notebook (`Automated_Bubble_Sheet_Exam_Grader.ipynb`) is documented with **15 explanatory Markdown cells** and **13 structured code cells**, covering every baseline project requirement:

1. **Image Ingestion & Rectification:** Loading smartphone photographs, correcting orientation, and applying four-corner homography perspective warping to a canonical A4 canvas.
2. **Preprocessing & Thresholding:** Normalizing illumination and applying adaptive thresholding to isolate pencil and pen marks.
3. **Bubble Detection & Scoring:** Extracting bubble contours, measuring filled-bubble ratios, decoding Student ID digits and Exam Form versions, and comparing responses against the answer key.
4. **Reporting & Analysis:** Exporting per-student scores, visual overlays, and statistical item-analysis reports.

Rather than relying on an opaque CNN classifier, the pipeline uses classical computer vision so every grading decision can be audited visually via annotated sheet overlays and per-bubble fill metrics.

---

## Pipeline Architecture

```text
Smartphone Photo (PNG / JPG)
        │
        ▼
[1] EXIF-Safe Loading & Quality Gate (Laplacian Variance ≥ 55.0)
        │  └── Rejects blurry / out-of-focus scans automatically
        ▼
[2] Nested Fiducial Detection (cv2.RETR_TREE) & Homography Warp → 1240 × 1754 px
        │
        ▼
[3] Auto-Orientation Check (90° Fiducial Aspect Ratio / 180° Top Orientation Bar)
        │
        ▼
[4] 4× Downsampled Flat-Field Illumination Correction + Adaptive Gaussian Thresholding
        │
        ▼
[5] Hybrid Residual Grid Alignment (Median Drift from Circular Contours)
        │
        ▼
[6] Eroded Inner-Core Sampling & Per-Sheet Blank-Paper Baseline Calibration
        │
        ▼
[7] 5-State Ambiguity Engine (SINGLE | BLANK | MULTIPLE_MARKS | AMBIGUOUS_ERASE | FAINT_MARK)
        │
        ├── Student ID (6-digit) & Form Version (A/B/C) Decoding + Answer-Key Grading
        ├── Zoomed TA Review Strip Crops (flagged edge cases)
        └── Psychometric Item Analysis (p, D, r_pb, Distractors, KR-20) & Export Bundle
```

---

## Challenges Faced & How They Were Solved

| Challenge | Impact | Engineering Solution |
| :--- | :--- | :--- |
| **`cv2.error` in `cv2.getPerspectiveTransform`** | Synthetic dataset generation crashed when point arrays did not match the expected 4-point shape/dimensions required by OpenCV. | Added explicit validation of the 4-point coordinate vectors and dimensions before invoking `cv2.getPerspectiveTransform`. |
| **Cluttered Desks & Perspective Tilt** | Naive largest-contour page detection misfires when sheets are photographed off-axis on busy backgrounds. | Replaced plain page edges with **concentric nested square fiducial markers**, verified via `cv2.RETR_TREE` contour hierarchy and concentricity checks. |
| **Sideways, Upside-Down & EXIF-Rotated Photos** | Phone cameras often store orientation inside EXIF tags, and scans arrive rotated 90° or flipped 180°. | Built **EXIF-safe image loading** combined with **fiducial aspect-ratio checks** (90° correction) and a **top orientation bar check** (180° flip detection). |
| **Harsh Shadows, Low Light & Overhead Glare** | Uneven lighting washes out bright regions and darkens shadows, causing adaptive thresholds to misclassify empty bubbles. | Implemented **4× downsampled morphological-closing flat-field background division** before adaptive Gaussian thresholding to flatten lighting efficiently. |
| **Blurry / Out-of-Focus Inputs** | Motion blur silently smears faint marks and corrupts Student ID decoding. | Added a **Laplacian variance blur quality gate** (threshold: `55.0`) to reject ungradable photos upfront with a clear status flag. |
| **Printer Scaling & Residual Paper Drift** | Minor printer margins or residual warp errors nudge nominal template coordinates slightly off printed circles. | Added **hybrid residual grid alignment**, measuring median positional drift from detected circular printed contours and shifting the sampling grid accordingly. |
| **Printed Circle Borders & Mixed Writing Tools** | Thick printed outlines inflate fill ratios, light pencils sit close to blank paper values, and partial erasures cause silent errors. | Combined **eroded inner-core mask sampling** (ignoring borders), **per-sheet blank-paper baseline calibration**, and a **5-state ambiguity classifier** routing uncertain rows to human review. |
| **Classical CV vs. Deep Learning Trade-Off** | A CNN would add training-data overhead and reduce explainability for academic grading audits. | Kept the entire pipeline classical and deterministic so every decision maps directly to calibrated fill metrics and visual crop evidence. |

---

## Extra Features Beyond Project Requirements

In addition to the core grading and homography pipeline, the following production-oriented features were engineered:

* **Concentric Nested Square Fiducial System (`RETR_TREE`):** Eliminates background clutter false positives during corner detection.
* **EXIF-Safe Auto-Orientation Engine:** Automatically resolves EXIF rotation tags, 90° sideways captures, and 180° upside-down sheets.
* **Automatic Blur Quality Gate:** Filters out-of-focus photos using Laplacian variance (`threshold = 55.0`) before scoring.
* **Fast Flat-Field Illumination Correction:** 4× downsampled morphological-closing background division removes shadows and uneven desk lighting prior to binarization.
* **Hybrid Residual Grid Alignment:** Self-corrects minor printing and homography drift via median contour center offsets.
* **Eroded Inner-Core Sampling & Per-Sheet Baseline Calibration:** Prevents printed bubble outlines from biasing fill measurements and adapts thresholds dynamically to each sheet's paper tone and ink contrast.
* **5-State Ambiguity Classifier & Zoomed TA Review Queues:** Categorizes every response row as `SINGLE`, `BLANK`, `MULTIPLE_MARKS`, `AMBIGUOUS_ERASE`, or `FAINT_MARK`, including flagging double-bubbled Student ID digits, and exports zoomed crop strips for fast manual verification.
* **Multi-Form Support & 6-Digit Student ID Decoding:** Automatically routes grading to the matching answer key for Exam Form `A`, `B`, or `C`.
* **Psychometric Item Analysis Suite:** Generates academic assessment statistics beyond basic scores:
  * **Facility Index ($p$-value):** Item difficulty
  * **Kelley Discrimination Index ($D$):** Separation between high- and low-scoring cohorts
  * **Point-Biserial Correlation ($r_{pb}$):** Item-to-total score correlation
  * **Distractor Breakdown:** Option-level selection distribution across `A`–`D`
  * **Kuder-Richardson 20 (KR-20):** Internal consistency reliability of the exam
* **17-Case Synthetic Smartphone Stress-Test Benchmark:** Generates reproducible test scans covering clean pen, blue pen, and pencil sheets, perspective skew, standard and extreme shadows, 90°/180° rotations, multiple marks, erased smudges, faint pencil marks, blank questions, a double-bubbled Student ID digit, extreme shadow + tilt, and an intentionally blurry scan.
* **Full Department Export Bundle & Audit Trail:** Packages grades, item statistics, dashboards, printable A4 templates (PDF/PNG), annotated graded sheets, zoomed TA review strips, audit logs, and configuration snapshots into a single ZIP archive.

---

## Results & Benchmark Evaluation

The pipeline was evaluated on a **17-scan synthetic smartphone stress-test suite** designed to replicate realistic capture defects (perspective skew, heavy shadows, low light, 90° and 180° rotations, pen/pencil variations, double marks, erased smudges, faint pencil marks, a double-bubbled Student ID digit with blank answers, extreme shadow + tilt, and an out-of-focus blurry image).

### Quantitative Performance

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Synthetic Test Scans** | 17 | Diverse capture, rotation, lighting, and marking edge cases |
| **Blur Gate Rejection** | 1 / 1 rejected | Laplacian variance threshold `55.0` (16 valid sheets graded) |
| **Student ID Exact-Match Accuracy** | **100.0%** | 6-digit grid decoding including multi-mark flagging |
| **Exam Form Accuracy** | **100.0%** | Form versions `A`, `B`, and `C` |
| **Clean Question Accuracy** | **99.76%** | Across non-ambiguous benchmark items |
| **Ambiguity Flag Precision** | **1.000** | Zero false alarms on flagged states |
| **Ambiguity Flag Recall** | **1.000** | Caught all injected edge cases (double, faint, erase, blank) |
| **Ambiguity Flag F1-Score** | **1.000** | Balanced detection across ambiguity classes |
| **Psychometric Reliability (KR-20)** | **0.628** | Computed automatically by the item-analysis module |
| **Average Processing Speed** | **~50.8 ms / valid sheet** | Core per-sheet grading time on valid scans |

### Generated Deliverables

All runtime outputs are written cleanly inside `omr_workspace/outputs/`:

```text
omr_workspace/
└── outputs/
    ├── grades_summary.csv           # Per-student decoded ID, form, score, and review flags
    ├── item_analysis.csv            # p-value, Kelley D, r_pb, distractor stats, and KR-20
    ├── answer_key_example.csv       # Reference multi-form answer key template (A/B/C)
    ├── item_analysis_dashboard.png  # Summary visualization of scores & item diagnostics
    ├── omr_grading_outputs.zip      # Complete department bundle (reports, logs, visuals)
    ├── Printable A4 PDF / PNG       # Blank answer sheet template with nested fiducials
    ├── Annotated Graded Sheets      # Color-coded verification overlays per student scan
    ├── Zoomed TA Review Strips      # Cropped evidence strips for flagged ambiguous items
    └── Audit Logs & Config Snapshot # JSON traceability records for grading reproducibility
```

---

## How to Run

1. Open `Automated_Bubble_Sheet_Exam_Grader.ipynb` in **Google Colab**.
2. Run the notebook cells sequentially:
   * **Template Generation:** Generates the printable A4 answer sheet (PDF/PNG) with nested fiducial markers and example multi-form answer key CSV (`answer_key_example.csv`).
   * **Synthetic Stress-Test Benchmark (Default Demo):** Creates all 17 simulated smartphone scans, runs the full grading and quality-gate pipeline, and prints evaluation metrics and psychometric diagnostics.
   * **Grading Your Own Sheets:** Upload clear smartphone photos (JPG/PNG) of printed and filled template sheets into the workspace input directory, update `answer_key_example.csv` with your exam's answer keys for Forms A/B/C, and re-run the grading and export cells.
3. Download `omr_workspace/outputs/omr_grading_outputs.zip` to collect all CSV tables, visual overlays, zoomed TA review strips, item-analysis dashboard charts, and audit logs.

---

## Current Limitations & Next Steps

* **Real-World Physical Validation:** Stress-test results above reflect the 17-image synthetic benchmark; the next milestone is capturing and benchmarking **10–20 real printed and hand-filled sheets** across different phones, lighting environments, and printer settings.
* **Template Coupling:** The current grid geometry targets the project's custom 20-question, 4-option (`A`–`D`) A4 template; supporting arbitrary question counts or 5-option (`A`–`E`) layouts can be added via externalized layout JSON profiles.
* **Interactive Review Interface:** Exported TA review strips can be wrapped into a lightweight web review UI to resolve flagged bubbles in one click and update `grades_summary.csv` automatically.

---

## Author

**Abdelrahman Tarek Haggag** (`AbdoTarekH1`)  
Computer Systems Engineering Student — Modern Sciences and Arts University (MSA University)  
Part of the **Computer-Vision-Projects** portfolio repository.
