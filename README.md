<div align="center">

# 👁️ Computer Vision Projects

### Twelve projects that turn real-world images into answers

*From Cairo Ring Road dashcam clips to chest X-rays, mostly classical OpenCV, built in Python and Google Colab.*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Transfer%20Learning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

**[About](#-about)** • **[Projects](#-projects-by-category)** • **[Tech Stack](#-tech-stack)** • **[Get Started](#-getting-started)** • **[Author](#-author)**

</div>

---

## 📌 About

This repository collects my computer vision projects, built as part of my Computer Vision coursework at MSA University. Each project takes a real-world problem, such as a skewed phone photo of a document, a harsh desert sun, or a dashcam clip on the Cairo Ring Road, and solves it with an explainable, step-by-step pipeline.

Most projects are **classical computer vision** (geometry, filtering, feature matching, thresholding) and need **no GPU and no pretrained weights**. Where deep learning is used, it is **transfer learning** with a CNN.

Every project folder is self-contained and has:

- 📓 A **Google Colab / Jupyter notebook** with the full, runnable pipeline
- 📖 Its own **README** covering the problem, pipeline, challenges faced, extras built beyond the brief, and results
- 🖼️ Sample data or outputs where applicable

### 🏆 Headline Results

| 🫁 Chest X-ray ROC-AUC | 🏜️ HDR range recovered | 🪙 Coins totalled from one photo |
|:--:|:--:|:--:|
| **0.971** | **13.89 EV** of 14.40 EV | **14.75 EGP** across 24 coins |
| Official 624-image test set | Synthetic benchmark | Real-world test photo |

---

## 🚀 Projects by Category

| Category | Projects |
|---|---|
| [**📄 Document Analysis & OCR**](#-document-analysis--ocr) | [**Automatic Document & ID Scanner**](./Automatic%20Document%20%26%20ID%20Scanner) · [**Automated Bubble-Sheet Exam Grader**](./Automated%20Bubble-Sheet%20Exam%20Grader) · [**Pilgrim ID & Luggage-Tag Rectifier**](./Pilgrim%20ID%20%26%20Luggage-Tag%20Rectifier) |
| [**🔢 Object Detection & Counting**](#-object-detection--counting) | [**Egyptian Currency Coin Counter & Sorter**](./Egyptian%20Currency%20Coin%20Counter%20%26%20Sorter) · [**Smart Parking Occupancy Counter**](./Smart%20Parking%20Occupancy%20Counter) |
| [**🚗 Road & Sports Analytics**](#-road--sports-analytics) | [**Ring-Road Lane & Vehicle-Edge Detector**](./Ring-Road%20Lane%20%26%20Vehicle-Edge%20Detector) · [**Sports Court Line Detector & Top-Down Tactical View**](./Sports%20Court%20Line%20Detector%20%26%20Top-Down%20Tactical%20View) |
| [**📷 Computational Photography**](#-computational-photography) | [**Landmark & Campus Panorama Stitcher**](./Landmark%20%26%20Campus%20Panorama%20Stitcher%20) · [**Multi-Exposure HDR Fusion for Harsh Desert Lighting**](./Multi-Exposure%20HDR%20Fusion%20for%20Harsh%20Desert%20Lighting) · [**Build-Your-Own-ISP Demo**](./Build-Your-Own-ISP%20Demo) |
| [**🧠 Deep Learning & Classification**](#-deep-learning--classification) | [**Medical Imaging Screening Classifier**](./Medical%20Imaging%20Screening%20Classifier) · [**Egyptian Crop Leaf-Disease Classifier**](./Egyptian%20Crop%20Leaf-Disease%20Classifier) |

---

## 📄 Document Analysis & OCR

### 🪪 [**Automatic Document & ID Scanner**](./Automatic%20Document%20%26%20ID%20Scanner)

A CamScanner-style pipeline. It fixes EXIF rotation, finds page corners (with a Hough-line fallback when glare or fingers break the edge), flattens the page, and offers five enhancement modes. A whole folder of photos can be exported as a single searchable PDF with an embedded Arabic + English OCR layer.

**Key techniques:** Contour + Hough corner detection, homography, shadow removal, Tesseract OCR (`ara+eng`)

### 📝 [**Automated Bubble-Sheet Exam Grader**](./Automated%20Bubble-Sheet%20Exam%20Grader)

Straightens a photographed answer sheet, detects filled bubbles by pixel density, and compares them to an answer key. Extras include color-coded feedback overlays, batch processing, CSV export, and flagging of double-marked answers instead of guessing.

**Key techniques:** Perspective warp, adaptive thresholding, pixel-density bubble detection, OMR

### 🧳 [**Pilgrim ID & Luggage-Tag Rectifier**](./Pilgrim%20ID%20%26%20Luggage-Tag%20Rectifier)

An ISP-plus-OCR pipeline for hard outdoor conditions: dark card headers vanishing into shadow, mixed warm and cool lighting, and laminate glare. It includes a 6-stage ablation benchmark reporting character error rate and field-level exact match. It supports synthetic, upload, and folder modes.

**Key techniques:** Multi-cue detection, shadow and glare handling, white balance, Sauvola binarization

---

## 🔢 Object Detection & Counting

### 🪙 [**Egyptian Currency Coin Counter & Sorter**](./Egyptian%20Currency%20Coin%20Counter%20%26%20Sorter)

Upgrades the naive "HoughCircles then bin by diameter" approach into a hybrid geometric and photometric pipeline that handles tilt, lighting casts, shadows, and the bimetallic 1 EGP coin. On its real-world test photo it produced an annotated dashboard totalling **14.75 EGP across 24 coins**.

**Key techniques:** Reference-card calibration, HoughCircles, bimetallic color analysis, confidence scoring

### 🅿️ [**Smart Parking Occupancy Counter**](./Smart%20Parking%20Occupancy%20Counter)

Fuses four classical cues (edges, adaptive threshold density, shadow-suppressed foreground, color change) into an occupancy score, then debounces with EMA and hysteresis. It includes a 5-stage ablation study, event and dwell-time logs, and a daily analytics dashboard.

**Key techniques:** Bird's-eye homography, multi-cue fusion, shadow-aware MOG2, EMA + hysteresis

---

## 🚗 Road & Sports Analytics

### 🛣️ [**Ring-Road Lane & Vehicle-Edge Detector**](./Ring-Road%20Lane%20%26%20Vehicle-Edge%20Detector)

Resolution-independent lane tracking for Cairo Ring Road-style footage. It classifies lighting (day, dusk, night), tracks lanes with straight-line and curved bird's-eye fits, coasts through paint dropouts, and logs every frame to an auditable CSV. It also estimates a leading vehicle's proximity state and offers five selectable HUD render styles.

**Key techniques:** HLS/HSV masks, Hough lines, bird's-eye polynomial fit, temporal tracking

### 🏀 [**Sports Court Line Detector & Top-Down Tactical View**](./Sports%20Court%20Line%20Detector%20%26%20Top-Down%20Tactical%20View)

Supports **FIBA basketball** (28 × 15 m) and **FIFA futsal** (40 × 20 m) in full-court and half-court shots. After projecting players and the ball to metric coordinates, it computes Voronoi space control, team convex-hull spacing, zone classification, and passing-lane checks.

**Key techniques:** Hough + line merging, template matching, ICP-RANSAC homography, Voronoi analytics

---

## 📷 Computational Photography

### 🏛️ [**Landmark & Campus Panorama Stitcher**](./Landmark%20%26%20Campus%20Panorama%20Stitcher%20)

Goes beyond a black-box stitcher by exposing every stage: automatic image ordering via a pairwise match graph, optional cylindrical pre-warp, exposure gain compensation, multi-band blending, and a maximal-inscribed-rectangle auto-crop. Includes a SIFT vs. ORB ablation and a benchmark against OpenCV's built-in `cv2.Stitcher`.

**Key techniques:** SIFT/ORB, MAGSAC++ homography, match-graph ordering, multi-band blending

### 🏜️ [**Multi-Exposure HDR Fusion for Harsh Desert Lighting**](./Multi-Exposure%20HDR%20Fusion%20for%20Harsh%20Desert%20Lighting)

A complete, explainable HDR pipeline with a built-in synthetic ~15 EV desert scene so it runs with no uploads. Includes reference-based ghost removal and a from-scratch Durand bilateral tone mapper benchmarked against Drago, Reinhard, Mantiuk, and Mertens. On the verified synthetic benchmark it recovered **13.89 EV** of a 14.40 EV scene.

**Key techniques:** AlignMTB, Debevec CRF recovery, deghosting, Durand bilateral tone mapping

### 🎞️ [**Build-Your-Own-ISP Demo**](./Build-Your-Own-ISP%20Demo)

A hands-on look at the image signal processor (ISP), the chain of steps inside a camera that turns raw sensor data into a viewable picture, built up as a demo you can follow.

**Key techniques:** Image signal processing pipeline

---

## 🧠 Deep Learning & Classification

### 🫁 [**Medical Imaging Screening Classifier**](./Medical%20Imaging%20Screening%20Classifier)

A frozen-then-fine-tuned MobileNetV2 classifies chest X-rays, with the focus on **trustworthy evaluation**: leakage-safe splits, imbalance-aware metrics, validation-chosen thresholds, and confidence intervals. The fine-tuned model reached **ROC-AUC 0.971 (95% CI 0.958 to 0.982)** on the official 624-image test set, with 99.2% recall and 71.8% specificity.

> ⚠️ **Disclaimer:** a learning and research project only. It is not a medical device and must not be used for diagnosis.

**Key techniques:** MobileNetV2 transfer learning, fine-tuning, Grad-CAM, occlusion maps, bootstrap CIs

### 🌿 [**Egyptian Crop Leaf-Disease Classifier**](./Egyptian%20Crop%20Leaf-Disease%20Classifier)

Identifies disease from photos of crop leaves, comparing a kNN baseline on colour and texture features with a transfer-learned CNN, using PlantVillage-style data and locally captured leaves.

**Key techniques:** Colour and texture features, kNN, CNN transfer learning

---

## 🛠️ Tech Stack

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

## 🏁 Getting Started

### ☁️ Run in Google Colab (recommended)

1. Open any project folder and choose its `.ipynb` notebook.
2. Upload it to [Google Colab](https://colab.research.google.com/) (or open it from GitHub via *File → Open notebook → GitHub*).
3. Run the cells top to bottom. Most notebooks install their own dependencies and include a built-in synthetic demo, so they work even without your own images.

### 💻 Run locally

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

## 📂 Repository Structure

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
├── Build-Your-Own-ISP Demo/
├── Egyptian Crop Leaf-Disease Classifier/
└── README.md
```

Each folder typically contains a notebook, a project README, and, where relevant, test data (`Test-Data/`, `test_data/`) and exported results (`Results/`, `output/`).

---

## 💡 Common Themes

- **Explainable over black-box:** each pipeline stage is visible and testable.
- **Robustness to real-world conditions:** shadows, glare, tilt, uneven lighting, EXIF rotation, and occlusion.
- **Beyond the brief:** each project adds extras such as ablation studies, benchmarks, batch modes, and CSV or JSON exports.
- **Reproducibility:** synthetic demos and Colab-ready notebooks let anyone verify the results.

---

## 👤 Author

**Abdelrahman Tarek**<br>
Computer Systems Engineering student, MSA University (dual degree with the University of Greenwich)

[![GitHub](https://img.shields.io/badge/GitHub-AbdoTarekH1-181717?style=for-the-badge&logo=github)](https://github.com/AbdoTarekH1)

---

<div align="center">

⭐ **If you find these projects useful, consider giving the repo a star** ⭐

</div>
