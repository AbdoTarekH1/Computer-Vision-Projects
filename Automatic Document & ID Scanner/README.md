## Challenges & How I Solved Them

| Challenge | Why It Mattered | How I Solved It |
| --- | --- | --- |
| **Corner detection in low contrast & clutter** | Standard Canny edge detection and largest-quad contour search break down when document borders blend into desks, shadows, or busy backgrounds. | Added **Auto-Canny** thresholding and a **dual-stage detector** that falls back to **Hough-line clustering and line-intersection geometry** when contour detection fails to find a valid quadrilateral. |
| **Uneven lighting and shadows** | Cast shadows and uneven brightness cause global thresholds to blot out text or drop faint characters before OCR. | Implemented shadow-flattening and adaptive filters inside `enhance_scan()`, including adaptive thresholding (`"bw"`), shadow-flattened grayscale (`"enhanced_gray"`), LAB lightness (`L`)-channel shadow normalization (`"soft_color"`), and per-channel normalization (`"magic_color"`). |
| **Sideways mobile photos (EXIF rotation)** | Phone cameras store orientation in EXIF metadata rather than rotating pixel arrays, so images can load sideways in OpenCV and break warping/OCR. | Added **EXIF-aware image loading** so orientation is normalized before running edge detection, homography, and OCR. |
| **Processing speed on high-res photos** | Running edge and contour detection directly on full-resolution smartphone images slows down batch runs. | **Downscaled** input frames during edge/corner detection before applying the four-point perspective transform (`four_point_transform`). |
| **Grayscale-only PDF export & BGR/RGB mismatch** | `enhance_scan()` defaults to `mode="bw"` (`cv2.COLOR_BGR2GRAY`), `"enhanced_gray"` is single-channel, and Cell 5 computed `scan_color` (`"magic_color"`) without displaying it in the preview grid. Additionally, OpenCV uses **BGR** while Pillow, matplotlib, and Tesseract expect **RGB**. | Explicitly switched the PDF export path to a color mode (`"soft_color"` or `"magic_color"`) and converted frames with `cv2.COLOR_BGR2RGB` before passing them to `Image.fromarray(...)` and `pytesseract.image_to_pdf_or_hocr(...)` (and used `cmap=None` when previewing color panels in matplotlib). |
| **Bilingual Arabic & English searchable PDFs** | Default Tesseract setups only cover English and raw image exports produce non-searchable PDFs. | Configured `tesseract-ocr-ara` with `pytesseract.image_to_pdf_or_hocr(..., extension="pdf", lang="ara+eng")` and merged individual PDF byte streams (`io.BytesIO` + `PdfReader`/`PdfWriter`) into a single multi-page searchable PDF. |

## Extras Beyond Core Project Requirements

The baseline requirement for the project is a classic "CamScanner"-style rectifier using Canny edge detection, contour detection, perspective warping/homography, and basic image enhancement for documents and ID cards. Beyond that core pipeline, I built:

* **Batch multi-page searchable PDF export** *(originally a stretch goal)*: Processes a folder of `.jpg`, `.jpeg`, `.png`, and `.webp` images into a single multi-page PDF with an invisible searchable text layer using `pytesseract` and `PdfReader`/`PdfWriter`.
* **Bilingual Arabic + English OCR**: Added `tesseract-ocr-ara` support (`lang="ara+eng"`) to generate searchable text across Arabic and English documents rather than English only.
* **Dual-stage corner detection with Hough fallback**: Extended basic contour detection with Auto-Canny thresholding and a Hough-line intersection fallback for difficult lighting and cluttered backgrounds.
* **Five-mode enhancement suite (`enhance_scan`)**: Supports `"bw"`, `"enhanced_gray"`, `"soft_color"` (LAB `L`-channel normalization to keep hues natural), `"magic_color"` (per-channel normalization for a whiter background), and `"original"` (unenhanced warp).
* **EXIF-aware loading & downscaled detection**: Correctly handles smartphone orientation metadata and accelerates corner detection on high-resolution photos.
* **Multi-panel diagnostic visualization grid**: Renders pipeline stages side-by-side in matplotlib to inspect detection and enhancement outputs inside the notebook.

## Results

### Functional Outcomes
* **End-to-end rectification:** Automatically detects document/ID quads, applies four-point homography (`four_point_transform`), and produces flattened, top-down scans of textbook pages and ID cards.
* **Flexible output appearance:** Supports crisp binary scans (`"bw"`), shadow-flattened OCR-oriented grayscale (`"enhanced_gray"`), and natural/high-contrast color scans (`"soft_color"`, `"magic_color"`), alongside unenhanced warps (`"original"`).
* **Color-preserving searchable PDFs:** After switching out of the default `"bw"` mode and applying `BGR -> RGB` conversion before Pillow/Tesseract, exported PDFs retain color with a selectable, searchable Arabic/English text layer.

### Evaluation Notes & Next Steps
* Quantitative benchmarks (such as contour-vs-Hough fallback rates, quad-detection success rate, OCR accuracy, and per-page runtime) are not yet logged in this README; the next evaluation step from the project roadmap is stress-testing across 30–50 photos under varied lighting and desk clutter to record those numbers.
