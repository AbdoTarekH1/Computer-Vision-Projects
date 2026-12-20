<div align="center">

# Computer Vision Projects

**A portfolio of end-to-end computer vision pipelines, mostly classical (OpenCV), built in Python and Google Colab.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Transfer%20Learning-FF6F00?logo=tensorflow&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?logo=googlecolab&logoColor=white)

</div>

---

## About

This repository collects my computer vision projects, built as part of my Computer Vision coursework at MSA University. Each project takes a real-world problem, such as a skewed phone photo of a document, a harsh desert sun, or a dashcam clip on the Cairo Ring Road, and solves it with an explainable, step-by-step pipeline.

Most projects are **classical computer vision** (geometry, filtering, feature matching, thresholding) and need **no GPU and no pretrained weights**. One project uses **transfer learning** with a CNN.

Every project folder is self-contained and has:

- A **Google Colab / Jupyter notebook** with the full, runnable pipeline
- Its own **README** covering the problem, pipeline, challenges faced, extras built beyond the brief, and results
- Sample data or outputs where applicable

---

## Projects at a Glance

| # | Project | What it does | Key techniques |
|---|---------|--------------|----------------|
| 1 | [Automatic Document & ID Scanner](./Automatic%20Document%20%26%20ID%20Scanner) | Turns angled phone photos of pages and ID cards into flat, shadow-free scans and searchable Arabic/English PDFs | Contour + Hough corner detection, homography, shadow removal, Tesseract OCR (`ara+eng`) |
| 2 | [Automated Bubble-Sheet Exam Grader](./Automated%20Bubble-Sheet%20Exam%20Grader) | Scans, aligns, and grades multiple-choice bubble sheets and exports scores | Perspective warp, adaptive thresholding, pixel-density bubble detection, OMR |
| 3 | [Egyptian Currency Coin Counter & Sorter](./Egyptian%20Currency%20Coin%20Counter%20%26%20Sorter) | Detects, measures, classifies, and totals scattered 25 PT, 50 PT, and 1 EGP coins from one photo | Reference-card calibration, HoughCircles, bimetallic color analysis, confidence scoring |
| 4 | [Landmark & Campus Panorama Stitcher](./Landmark%20%26%20Campus%20Panorama%20Stitcher%20) | Stitches 3+ unordered overlapping photos into a seamless, auto-cropped panorama | SIFT/ORB, MAGSAC++ homography, match-graph ordering, multi-band blending |
| 5 | [Multi-Exposure HDR Fusion for Harsh Desert Lighting](./Multi-Exposure%20HDR%20Fusion%20for%20Harsh%20Desert%20Lighting) | Merges an exposure bracket into one HDR image and tone-maps it for display | AlignMTB, Debevec CRF recovery, deghosting, Durand bilateral tone mapping |
| 6 | [Pilgrim ID & Luggage-Tag Rectifier](./Pilgrim%20ID%20%26%20Luggage-Tag%20Rectifier) | Rectifies and color-corrects ID cards and luggage tags shot under harsh outdoor light for reliable OCR | Multi-cue detection, shadow and glare handling, white balance, Sauvola binarization |
| 7 | [Ring-Road Lane & Vehicle-Edge Detector](./Ring-Road%20Lane%20%26%20Vehicle-Edge%20Detector) | Tracks the ego lane and estimates leading-vehicle proximity in dashcam video, day or night | HLS/HSV masks, Hough lines, bird's-eye polynomial fit, temporal tracking |
| 8 | [Smart Parking Occupancy Counter](./Smart%20Parking%20Occupancy%20Counter) | Marks each parking bay FREE or OCCUPIED from a fixed camera and logs arrivals, departures, and dwell times | Bird's-eye homography, multi-cue fusion, shadow-aware MOG2, EMA + hysteresis |
| 9 | [Sports Court Line Detector & Top-Down Tactical View](./Sports%20Court%20Line%20Detector%20%26%20Top-Down%20Tactical%20View) | Detects court lines, warps to a metric top-down view, and computes team spacing and space control | Hough + line merging, template matching, ICP-RANSAC homography, Voronoi analytics |
| 10 | [Medical Imaging Screening Classifier](./Medical%20Imaging%20Screening%20Classifier) | Classifies chest X-rays as NORMAL or PNEUMONIA with careful, leakage-safe evaluation | MobileNetV2 transfer learning, fine-tuning, Grad-CAM, occlusion maps, bootstrap CIs |

---

## Project Highlights

### 1. Automatic Document & ID Scanner
A CamScanner-style pipeline. It fixes EXIF rotation, finds page corners (with a Hough-line fallback when glare or fingers break the edge), flattens the page, and offers five enhancement modes. A whole folder of photos can be exported as a single searchable PDF with an embedded Arabic + English OCR layer.

### 2. Automated Bubble-Sheet Exam Grader
Straightens a photographed answer sheet, detects filled bubbles by pixel density, and compares them to an answer key. Extras include color-coded feedback overlays, batch processing, CSV export, and flagging of double-marked answers instead of guessing.

### 3. Egyptian Currency Coin Counter & Sorter
Upgrades the naive "HoughCircles then bin by diameter" approach into a hybrid geometric and photometric pipeline that handles tilt, lighting casts, shadows, and the bimetallic 1 EGP coin. On its real-world test photo it produced an annotated dashboard totalling **14.75 EGP across 24 coins**.

### 4. Landmark & Campus Panorama Stitcher
Goes beyond a black-box stitcher by exposing every stage: automatic image ordering via a pairwise match graph, optional cylindrical pre-warp, exposure gain compensation, multi-band blending, and a maximal-inscribed-rectangle auto-crop. Includes a SIFT vs. ORB ablation and a benchmark against OpenCV's built-in `cv2.Stitcher`.

### 5. Multi-Exposure HDR Fusion
A complete, explainable HDR pipeline with a built-in synthetic ~15 EV desert scene so it runs with no uploads. Includes reference-based ghost removal and a from-scratch Durand bilateral tone mapper benchmarked against Drago, Reinhard, Mantiuk, and Mertens. On the verified synthetic benchmark it recovered **13.89 EV** of a 14.40 EV scene.

### 6. Pilgrim ID & Luggage-Tag Rectifier
An ISP-plus-OCR pipeline for hard outdoor conditions: dark card headers vanishing into shadow, mixed warm and cool lighting, and laminate glare. It includes a 6-stage ablation benchmark reporting character error rate and field-level exact match. It supports synthetic, upload, and folder modes.

### 7. Ring-Road Lane & Vehicle-Edge Detector
Resolution-independent lane tracking for Cairo Ring Road-style footage. It classifies lighting (day, dusk, night), tracks lanes with straight-line and curved bird's-eye fits, coasts through paint dropouts, and logs every frame to an auditable CSV. It also estimates a leading vehicle's proximity state. It offers five selectable HUD render styles.

### 8. Smart Parking Occupancy Counter
Fuses four classical cues (edges, adaptive threshold density, shadow-suppressed foreground, color change) into an occupancy score, then debounces with EMA and hysteresis. It includes a 5-stage ablation study, event and dwell-time logs, and a daily analytics dashboard.

### 9. Sports Court Line Detector & Top-Down Tactical View
Supports **FIBA basketball** (28 × 15 m) and **FIFA futsal** (40 × 20 m) in full-court and half-court shots. After projecting players and the ball to metric coordinates, it computes Voronoi space control, team convex-hull spacing, zone classification, and passing-lane checks.

### 10. Medical Imaging Screening Classifier
The one deep-learning project. A frozen-then-fine-tuned MobileNetV2 classifies chest X-rays, with the focus on **trustworthy evaluation**: leakage-safe splits, imbalance-aware metrics, validation-chosen thresholds, and confidence intervals. The fine-tuned model reached **ROC-AUC 0.971 (95% CI 0.958 to 0.982)** on the official 624-image test set, with 99.2% recall and 71.8% specificity.
> **Disclaimer:** a learning and research project only. It is not a medical device and must not be used for diagnosis.

---

## Tech Stack

| Area | Tools |
|------|-------|
| Language | Python 3 |
| Core CV | OpenCV (`cv2`), NumPy |
| Data and plots | Pandas, Matplotlib |
| Deep learning | TensorFlow / Keras (MobileNetV2) |
| ML utilities | scikit-learn |
| OCR | Tesseract via `pytesseract`, `pypdf` |
| Imaging | Pillow (EXIF handling, optional HEIC via `pillow-heif`) |
| Environment | Google Colab / Jupyter |

---

## Getting Started

### Run in Google Colab (recommended)

1. Open any project folder and choose its `.ipynb` notebook.
2. Upload it to [Google Colab](https://colab.research.google.com/) (or open it from GitHub via *File → Open notebook → GitHub*).
3. Run the cells top to bottom. Most notebooks install their own dependencies and include a built-in synthetic demo, so they work even without your own images.

### Run locally

```bash
# Clone the repository
git clone https://github.com/AbdoTarekH1/Computer-Vision-Projects.git
cd Computer-Vision-Projects

# Install the common dependencies
pip install opencv-python numpy pandas matplotlib pillow scikit-learn jupyter

# Project-specific extras
pip install pytesseract pypdf        # Document & ID Scanner (also install the Tesseract engine)
pip install tensorflow               # Medical Imaging Screening Classifier
pip install pillow-heif              # Optional: iPhone HEIC support (HDR, Panorama)

# Launch Jupyter and open a project's notebook
jupyter notebook
```

> Each project's own README lists its exact requirements and configuration options.

---

## Repository Structure

```text
Computer-Vision-Projects/
├── Automatic Document & ID Scanner/
├── Automated Bubble-Sheet Exam Grader/
├── Egyptian Currency Coin Counter & Sorter/
├── Landmark & Campus Panorama Stitcher/
├── Multi-Exposure HDR Fusion for Harsh Desert Lighting/
├── Pilgrim ID & Luggage-Tag Rectifier/
├── Ring-Road Lane & Vehicle-Edge Detector/
├── Smart Parking Occupancy Counter/
├── Sports Court Line Detector & Top-Down Tactical View/
├── Medical Imaging Screening Classifier/
└── README.md
```

Each folder typically contains a notebook, a project README, and, where relevant, test data (`Test-Data/`, `test_data/`) and exported results (`Results/`, `output/`).

---

## Common Themes

A few ideas show up across the projects:

- **Explainable over black-box:** each pipeline stage is visible and testable.
- **Robustness to real-world conditions:** shadows, glare, tilt, uneven lighting, EXIF rotation, and occlusion.
- **Beyond the brief:** each project adds extras such as ablation studies, benchmarks, batch modes, and CSV or JSON exports.
- **Reproducibility:** synthetic demos and one-click Colab notebooks let anyone verify the results.

---

## Author

**Abdelrahman Tarek**
Computer Systems Engineering student, MSA University (dual degree with the University of Greenwich)

GitHub: [@AbdoTarekH1](https://github.com/AbdoTarekH1)

---

<div align="center">
<sub>If you find these projects useful, consider giving the repo a ⭐</sub>
</div>
