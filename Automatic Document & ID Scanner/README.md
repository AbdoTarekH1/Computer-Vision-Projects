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
| `soft_color` | Yes | Normalizes shadows on the **LAB lightness (`L`)** channel only, blended 50/50 with original lightness | **Highlighted notes & colored textbook diagrams** (natural hues, fewer shadows) |
| `magic_color` | Yes | Per-channel dilation + median blur background normalization | **High-contrast ink/marker notes** with a bright white-paper look |
| `enhanced_gray` | No | Gaussian background division on grayscale | **Arabic textbook OCR** — avoids eroding small dots and diacritics (*tashkeel*) |
| `bw` | No | Adaptive Gaussian thresholding (`block_size=21, c_val=11`) | **Classic CamScanner black-and-white** printouts and crisp English text |

---

## Sample Results

> **Tip:** Replace this note with a side-by-side image from your notebook (original photo → detected quad → rectified scan → enhanced output) by uploading it to an `assets/` folder and linking it below.

<!-- Uncomment once you add images to assets/
| Original Photo | Detected Corners | Rectified & Enhanced |
| :---: | :---: | :---: |
| ![Original](assets/original.jpg) | ![Detected](assets/detected.jpg) | ![Scanned](assets/scanned.jpg) |
-->

---

## Quick Start

### Option A — Google Colab (Recommended)

1. Open `document_scanner.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run **Cell 1** to install Tesseract, the Arabic language pack, and Python packages:
   ```bash
   !apt-get -qq update && apt-get -qq install -y tesseract-ocr tesseract-ocr-ara
   !pip install -q pytesseract pillow pypdf
   ```
3. Run **Cells 2–4** to load the detection, homography, and enhancement utilities.
4. Run **Cell 5** to upload a single test photo and inspect all pipeline stages visually.
5. For **batch PDF export**, open the **Files** sidebar in Colab, upload your images (`.jpg`, `.jpeg`, `.png`, `.webp`) into `/content/docs`, and run:
   ```python
   from google.colab import files

   pdf_path = batch_scan_to_searchable_pdf(
       "/content/docs",
       "/content/arabic_notes_searchable.pdf",
       enhance_mode="soft_color",   # or "enhanced_gray" for OCR, "original" for IDs
       lang="ara+eng",
   )
   files.download(pdf_path)
   ```

### Option B — Local Environment

1. Install **Tesseract OCR** along with the Arabic traineddata pack (`tesseract-ocr-ara`) for your OS:
   - **Ubuntu / Debian:** `sudo apt-get install tesseract-ocr tesseract-ocr-ara`
   - **macOS (Homebrew):** `brew install tesseract tesseract-lang`
   - **Windows:** Install from the UB Mannheim Tesseract build and check the **Arabic** language pack during setup.
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage & API Reference

### `detect_document_corners(image_bgr)`
Returns `(corners_full_res, method_used, debug_dict)`, where `method_used` is `"contour"`, `"hough"`, or `"failed"`.

### `four_point_transform(image, pts, min_side=50)`
Warps the detected quadrilateral into a flat top-down view. Returns `(warped_image, ordered_rect, homography_matrix)`.

### `batch_scan_to_searchable_pdf(...)`

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `input_dir` | *(required)* | Folder containing input images (`.jpg`, `.jpeg`, `.png`, `.webp`) |
| `output_pdf` | `"scanned_bundle.pdf"` | Output path for the merged searchable PDF |
| `enhance_mode` | `"enhanced_gray"` | One of `"original"`, `"soft_color"`, `"magic_color"`, `"enhanced_gray"`, `"bw"` |
| `lang` | `"ara+eng"` | Tesseract language string (e.g., `"ara"`, `"eng"`, or `"ara+eng"`) |
| `fallback_keep_original` | `True` | Keeps the uncropped image if both contour and Hough detection fail instead of skipping |

---

## Repository Structure

```text
document-id-scanner/
├── document_scanner.ipynb   # Main Google Colab notebook (pipeline + batch OCR)
├── requirements.txt         # Python dependencies for local runs
├── samples/                 # Non-sensitive mock/test images (optional)
├── assets/                  # Pipeline screenshots for this README (optional)
└── README.md                # Project documentation
```

---

## Dataset & 3-Week Roadmap

To rigorously evaluate performance beyond ideal desk shots, collect **30–50 self-captured photos** across four stress-test categories:

- **10 clean shots:** High-contrast dark desk behind white paper, moderate tilt ($15^\circ\text{–}35^\circ$).
- **10 harsh lighting shots:** Diagonal lamp shadows, glare, and dim indoor lighting.
- **10 cluttered / hard shots:** Light-colored wood backgrounds, fingers slightly overlapping an edge, curved book spines.
- **10 ID-sized cards:** Mock student cards or blank business cards (rounded corners, tighter aspect ratios).
- *(Optional)* **5–10 Arabic textbook pages:** Compare Tesseract Character Error Rate (CER) on raw photos vs. `bw` vs. `enhanced_gray`.

| Week | Milestone | Deliverable |
| :---: | :--- | :--- |
| **Week 1** | Data & Core Pipeline | 30–50 categorized images + working Canny → contour → homography → enhancement notebook |
| **Week 2** | Failure Analysis & Hough Fallback | Track failure cases on glare/clutter; tune Hough fallback and evaluate corner accuracy (e.g., IoU) |
| **Week 3** | Batch PDF & OCR Benchmark | End-to-end `batch_scan_to_searchable_pdf` run + summary comparing contour vs. Hough success rates and OCR quality |

---

## Privacy & Troubleshooting

> **Privacy Reminder:** Never commit photos of real ID cards, passports, or personal documents to a public repository. Because Google Colab embeds displayed images inside `.ipynb` files, run **Edit → Clear all outputs** before pushing to GitHub.

- **Sideways scans:** Always load images with `load_image_exif()` rather than `cv2.imread()`, which ignores phone EXIF orientation tags.
- **Broken or missing borders:** Place the document on a darker surface with slight margin around all 4 edges so the contour and Hough detectors can separate the page boundary from the background.
- **Washed-out colors in `magic_color`:** `magic_color` normalizes R, G, and B channels independently, which can shift skin tones or colored ID backgrounds — switch to `soft_color` or `original` instead.
- **Missing Arabic characters in PDF:** Confirm `tesseract-ocr-ara` is installed by checking `pytesseract.get_languages(config="")` contains `'ara'`.
- **Blank output on Cell 6:** Make sure the call to `batch_scan_to_searchable_pdf(...)` is uncommented and placed at top-level indentation (not inside the `def` block).

---

## Future Improvements

- Interactive manual 4-point corner override when both automatic detectors fail
- Page dewarping for curved open textbook spines
- Automatic image deskew / 90°-step text orientation detection (`pytesseract.image_to_osd`)
- Quantitative evaluation script logging detection success rate, corner IoU, and Arabic CER

## License

Add your preferred license (e.g., MIT) in a `LICENSE` file if sharing publicly.
