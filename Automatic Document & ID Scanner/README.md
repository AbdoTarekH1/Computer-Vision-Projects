<div align="center">

# Automatic Document & ID Scanner

**Turn angled phone photos of pages, notes, and ID cards into flat, shadow-free scans and searchable Arabic/English PDFs.**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![Tesseract OCR](https://img.shields.io/badge/OCR-Tesseract%20(ara%2Beng)-2C3E50?style=for-the-badge)

[Overview](#overview) •
[Features](#key-features) •
[Pipeline](#pipeline-architecture) •
[Enhancement Modes](#scan-enhancement-modes) •
[Challenges](#challenges--how-i-solved-them) •
[Extras](#extras-beyond-core-requirements) •
[Results](#results) •
[Quick Start](#quick-start) •
[Usage](#usage--api-reference) •
[Roadmap](#dataset--3-week-roadmap)

</div>

---

## Overview

Taking quick photos of textbook pages, handwritten notes, or ID cards with a phone usually leaves you with perspective skew, uneven shadows, and distracting backgrounds. This project solves the classic **CamScanner problem** using classical computer vision in **Python + OpenCV** — running end-to-end in **Google Colab** with no deep learning weights or GPU required.

Built as **Project 1** of a computer vision portfolio series, it is designed both for everyday student digitization and for **academic department workflows** such as archiving **Arabic textbook material** into clean, searchable PDFs.

---

## Key Features

- **EXIF-Aware Loading:** Automatically fixes sideways phone camera photos using EXIF metadata (`ImageOps.exif_transpose`) before processing.
- **Dual-Stage Corner Detection (Automatic):** Combines fast contour approximation (`approxPolyDP`) with a **Hough-line intersection fallback** that recovers page corners even when glare, fingers, or low contrast break the outer edge.
- **Projective Rectification:** Orders the 4 detected corners consistently and flattens the document with `cv2.findHomography` and `cv2.warpPerspective`.
- **5 Scan Enhancement Modes:** Switch between untouched color, shadow-removed color, high-contrast "magic color", OCR-friendly shadow-flattened grayscale, and classic black-and-white thresholding.
- **Batch Folder → Searchable PDF:** Converts a whole folder of photos into a single multi-page PDF with an embedded, selectable **Arabic + English (`ara+eng`)** OCR layer using Tesseract and `pypdf`.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[Phone Photo] --> B[EXIF Fix &<br/>Resize 800px]
    B --> C[Bilateral Filter &<br/>Auto-Canny + Close]
    C --> D{Contour Quad<br/>Detected?}
    D -- Yes --> F[Order 4 Corners<br/>TL, TR, BR, BL]
    D -- No --> E[Hough-Line Intersection<br/>k-means Fallback]
    E --> F
    F --> G[findHomography +<br/>warpPerspective]
    G --> H[Enhance Scan<br/>bw / gray / color]
    H --> I[Tesseract OCR<br/>ara+eng]
    I --> J[Searchable PDF]
```

| Stage | Technique | Purpose |
| :--- | :--- | :--- |
| **1. Preprocessing** | Resize (`height = 800 px`) + Bilateral Filter (`d=9`) | Speeds up detection while smoothing text noise and preserving sharp page edges |
| **2. Edge Extraction** | Median-based Auto-Canny (`sigma=0.33`) + Morphological Close | Adapts automatically to dark or bright lighting and seals small gaps in borders |
| **3. Primary Detection** | `cv2.findContours` + `approxPolyDP` (`eps = 0.02–0.05`) | Finds convex 4-corner quads occupying `15%–98%` of the frame; epsilon sweep handles rounded ID card corners |
| **4. Hough Fallback** | `cv2.HoughLines` + k-means on `(cos 2θ, sin 2θ)` | Clusters dominant lines into 2 perpendicular families without `0 / π` wrap-around and intersects opposite edges |
| **5. Rectification** | `cv2.findHomography` → `cv2.warpPerspective` | Maps the tilted quadrilateral to a flat top-down rectangle at full original resolution |
| **6. Post-Processing** | Background normalization or adaptive thresholding | Removes shadows and prepares pages for reading or Tesseract OCR |

---

## Scan Enhancement Modes

Pass any of the five modes to `enhance_scan(warped_bgr, mode=...)` or `batch_scan_to_searchable_pdf(..., enhance_mode=...)`:

| Mode | Color? | How It Works | Best For |
| :--- | :---: | :--- | :--- |
| `original` | Yes | Returns the perspective-rectified photo untouched | **ID cards, photos, and clean lighting** where exact colors matter |
| `soft_color` | Yes | Normalizes shadows on the **
