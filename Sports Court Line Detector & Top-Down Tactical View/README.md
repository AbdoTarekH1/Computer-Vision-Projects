# Sports Court Line Detector & Top-Down Tactical View (v2)

![Python](https://img.shields.io/badge/Python-Classical%20CV-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green)
![Google Colab](https://img.shields.io/badge/Environment-Google%20Colab-orange)
![Explainable](https://img.shields.io/badge/Pipeline-Explainable%20%2F%20No%20Black--Box%20ML-lightgrey)

An explainable, end-to-end classical computer vision system built in **Python** and **OpenCV** (Google Colab) that detects sports court markings from broadcast or smartphone photos, warps them into a metric top-down tactical diagram, and computes team-level spatial analytics for **FIBA Basketball** and **FIFA Futsal**—with no deep-learning training data required.

---

## Project Description

This project transforms angled court photographs into accurate **bird's-eye tactical views** and structured coaching telemetry. The **v2** notebook (`Sports_Court_Line_Detector_and_Tactical_View_v2.ipynb`) upgrades a basic line-detection and homography pipeline into a dual-sport, illumination-invariant geometry and analytics engine supporting both **full-court broadcast shots** and **half-court campus photos**.

### Built-In Court Standards

| Sport | Official Metric Dimensions | Supported Views |
| :--- | :---: | :--- |
| **FIBA Basketball** | `28.0 m × 15.0 m` | Full-court broadcast & half-court |
| **FIFA Futsal** | `40.0 m × 20.0 m` | Full-court broadcast & half-court |

### Core Requirements Covered

1. **Line Segmentation:** Color- and edge-based extraction of painted court markings.
2. **Hough Line Detection:** Detecting straight court boundary and lane segments.
3. **Homography & Template Matching:** Estimating perspective transformation matrices to align images with standardized court geometry.
4. **Top-Down Tactical Projection:** Warping detected courts into clean 2D bird's-eye tactical diagrams.
5. **Player & Ball Projection (Stretch Goal):** Manually placing players and the ball onto the ground plane and mapping them into metric world coordinates.

---

## Pipeline Architecture

```text
Broadcast / Smartphone Court Photo (Full or Half-Court)
        │
        ▼
[1] Illumination-Invariant Line Segmentation
    ├── CIE Lab chroma K-means playing-surface masking
    ├── Morphological white top-hat filtering (suppresses shadows & glare)
    └── CLAHE contrast enhancement + adaptive thresholding
        │
        ▼
[2] Robust Hough Line Extraction & Merging
    ├── Shape-safe cv2.HoughLinesP extraction
    └── Canonical polar-space clustering + length-weighted PCA merging
        │
        ▼
[3] Automated Dual-Sport Template Matching
    ├── Candidate convex quadrilateral filtering + cyclic orientation checks
    └── Composite overlap scoring (0.72 × F1 + 0.28 × Precision)
        │  └── Semi-automatic 4-corner fallback with sub-pixel line snap (for occlusions)
        ▼
[4] ICP-RANSAC Homography Refinement
    └── Order-invariant distance-transform lookup table snapping interior markings
        │
        ▼
[5] Interactive Entity Projection & Tactical Analytics (colab_click_points)
    ├── HTML5 canvas picker for Team A, Team B, and Ball feet/ground-plane points
    ├── Voronoi space-control ownership (%) & convex-hull team spacing (m²)
    ├── Zone classification & passing-lane interception checks (OPEN / BLOCKED)
    └── Diagnostic PNGs, AR verification overlays & tactical_report.json
```

---

## Challenges Faced & How They Were Solved

| Challenge | Impact | Engineering Solution |
| :--- | :--- | :--- |
| **Arena Glare, Harsh Shadows & Uneven Lighting** | Simple RGB/grayscale thresholding washes out sunlit court lines or triggers false positives across dark shadows. | Combined **CIE Lab chroma K-means** floor masking with **morphological white top-hat filtering** and **CLAHE adaptive thresholding** to isolate white markings invariant to lighting shifts. |
| **`cv2.HoughLinesP` Array Shape Variability (`IndexError`)** | Different OpenCV builds or sparse edge maps can return nested or unexpected line array dimensions, crashing indexing logic. | Normalized all `cv2.HoughLinesP` outputs into a consistent `(N, 4)` shape before downstream filtering and angle computation. |
| **Fragmented & Jittery Court Lines** | Occlusions, players standing on lines, and lighting breaks split a single sideline into dozens of noisy micro-segments. | Converted segments into canonical polar form and merged collinear fragments using **length-weighted PCA clustering**. |
| **Viewpoint & Orientation Ambiguity** | Broadcast side views, end-zone angles, and half-court campus photos produce multiple valid corner combinations. | Filtered candidate convex quadrilaterals with **cyclic orientation checks** and automatically scored hypotheses against exact **FIBA/FIFA** metric templates using $0.72 \times \text{F1} + 0.28 \times \text{Precision}$. |
| **Interior Marking Drift & Partial Occlusion** | Initial outer-corner homographies leave subtle curvature/drift along paint boxes, arcs, and center circles, or fail if a corner is blocked. | Applied **ICP-RANSAC homography refinement** with an order-invariant **distance-transform lookup table** over densely sampled interior lines, paired with a **manual 4-corner sub-pixel line-snap fallback** for heavily occluded frames. |
| **Colab Team Selection Bug (`colab_click_points`)** | Re-running the interactive HTML5 canvas cell caused clicks to fail to register team members (`Team A` / `Team B` / `Ball`). | Built a self-contained drop-in replacement using **run-specific unique DOM IDs**, scoped `addEventListener` bindings, live per-team counters, Undo/Clear controls, and CSS-to-native canvas coordinate scaling. |

---

## Extra Features Beyond Project Requirements

Everything below extends the project beyond the baseline line-detection and perspective-warping assignment:

* **Dual-Sport & Half-Court Parametric Templates:** Exact metric layouts for both **FIBA Basketball (`28.0 m × 15.0 m`)** and **FIFA Futsal (`40.0 m × 20.0 m`)**, covering both full-court broadcast and half-court perspectives.
* **Illumination-Invariant Segmentation Pipeline:** Multi-stage Lab chroma K-means surface masking, white top-hat morphology, and CLAHE adaptive thresholding.
* **Length-Weighted PCA Polar Line Merging:** Suppresses segment fragmentation and angular jitter caused by players or broadcast overlays.
* **Automated Template Scoring with Cyclic Orientation Checks:** Evaluates candidate quadrilaterals automatically across side and end-zone viewpoints without manual initialization.
* **ICP-RANSAC Sub-Pixel Refinement:** Snaps densely sampled interior markings using a distance-transform lookup table for tighter world-space accuracy.
* **Semi-Automatic Fallback with Sub-Pixel Line Snap:** Keeps the pipeline usable on heavily occluded real-world frames where fewer than four outer corners are cleanly visible.
* **AR Verification Overlays:** Reprojects the matched metric template back onto the original broadcast frame so alignment accuracy can be audited visually.
* **Interactive Colab HTML5 Canvas Tool (`colab_click_points`):** Lets users click player feet and the ball directly on the frame with **Team A**, **Team B**, and **Ball** selectors.
* **Tactical Analytics Engine:**
  * **Voronoi Space-Control Ownership:** Computes the percentage of court area controlled by each team.
  * **Convex-Hull Team Spacing:** Measures team tactical spread in square meters (`m²`).
  * **Zone Classification:** Labels player/ball positions (e.g., `Inside Paint`, `Beyond 3-Point Arc` in Basketball; penalty-area zones in Futsal).
  * **Passing-Lane Interception Detection:** Flags candidate passes as `OPEN` or `BLOCKED` based on defender proximity to the lane using a blocking radius.
* **Synthetic Broadcast Benchmark Suite:** Generates reproducible synthetic test frames with known ground-truth corners and player/ball world coordinates to measure errors quantitatively in pixels and centimeters.
* **Portfolio-Ready Export Bundle:** Automatically saves staged diagnostics, tactical diagrams, and a machine-readable JSON telemetry report inside `outputs/`.

---

## Results & Benchmark Evaluation

### Evaluation Targets

| Metric | Definition | Target |
| :--- | :--- | :---: |
| **Template Score** | $0.72 \times \text{F1} + 0.28 \times \text{Precision}$ (projected template vs. white-line mask) | `>= 0.55` |
| **Median Chamfer Residual** | Median pixel distance from sampled template markings to nearest detected white line | `<= 2.5 px` |
| **Mean Corner Error (Synthetic)** | Mean Euclidean distance from detected corners to ground-truth corners | `<= 3.0 px` |
| **Localization Error (Synthetic)** | Mean world-space error across projected players and ball | `<= 20 cm` |

### Quantitative Synthetic Benchmark Results

| Metric | FIBA Basketball (`28.0 m × 15.0 m`) | FIFA Futsal (`40.0 m × 20.0 m`) | Target |
| :--- | :---: | :---: | :---: |
| **Template Score** | **0.791** | **0.761** | `>= 0.55` |
| **F1-Score** | `0.772` | `0.688` | — |
| **Precision** | `0.838` | `0.950` | — |
| **Recall** | `0.716` | `0.539` | — |
| **Mean Corner Error (Pre-ICP)** | `2.57 px` | `1.59 px` | `<= 3.0 px` |
| **Mean Corner Error (Post-ICP-RANSAC)** | **1.63 px** | **1.47 px** | `<= 3.0 px` |
| **Median Chamfer Residual (Post-ICP)** | **0.00 px** | **0.00 px** | `<= 2.5 px` |
| **Mean Player/Ball World Error** | **10.0 cm** | **9.9 cm** | `<= 20 cm` |

* **Sample Tactical Analytics Output (Basketball):**
  * **Voronoi Space Control:** Team A **`52.9%`** vs. Team B **`47.1%`**
  * **Spatial Diagnostics:** Convex-hull team spacing (`m²`), zone tags (e.g., `Inside Paint`, `Beyond 3-Point Arc`), and passing-lane status (`OPEN` / `BLOCKED`).
* **Real-World Testing:** The pipeline also supports custom uploads (such as real campus futsal/court photos at MSA University) with the manual 4-corner sub-pixel line-snap fallback when camera distortion or occlusions hide outer lines.

### Exported Outputs (`outputs/`)

```text
outputs/
├── 01_line_segmentation_diagnostics.png  # Lab mask, white top-hat, CLAHE & binary mask
├── 02_hough_and_merging.png              # Raw Hough segments vs. PCA-merged court lines
├── 03_ar_template_overlay.png            # Reprojected FIBA/FIFA template verification overlay
├── 04_topdown_orthophoto_vs_vector.png   # Warped orthophoto alongside clean 2D vector pitch
├── 05_tactical_diagram_final.png         # Final tactical board (players, Voronoi, spacing, lanes)
└── tactical_report.json                  # Telemetry, metrics, coordinates & analytics summary
```

*(All outputs can be bundled into a single ZIP archive directly from Colab for portfolio submission.)*

---

## Tech Stack & Dependencies

* **Environment:** Google Colab (Python 3)
* **Core Libraries:** `opencv-python` (`cv2`), `numpy`, `matplotlib`, `Pillow` (`PIL`), and standard library `json` (no heavy external frameworks or GPU training required)

---

## How to Run

1. Open **`Sports_Court_Line_Detector_and_Tactical_View_v2.ipynb`** in **Google Colab**.
2. Choose your sport (**FIBA Basketball** or **FIFA Futsal**) and view mode (**full-court** or **half-court**).
3. Run the notebook cells sequentially:
   * **Synthetic Benchmark Mode:** Generates synthetic court scenes, validates corner and world-space projection error against ground truth, and runs the full tactical analytics suite.
   * **Custom Photo Mode:** Upload a broadcast or smartphone court photo (JPG/PNG). If automatic matching misses an occluded corner, switch to the semi-automatic 4-corner fallback with sub-pixel line snapping.
4. Use the interactive **`colab_click_points`** canvas to mark **Team A**, **Team B**, and the **Ball**, then click **Done** to generate the final Voronoi control map, spacing hull, passing-lane analysis, and `outputs/tactical_report.json`.

---

## Current Limitations & Next Steps

* **Real-World Quantitative Ground Truth:** Benchmark errors above are measured on the synthetic suite; collecting a labeled set of real broadcast and campus photos across varied camera angles and surfaces is the next validation milestone.
* **Lens Distortion & Curved Fish-Eye Footage:** Extreme wide-angle smartphone or action-cam footage benefits from prior camera intrinsic calibration before homography estimation.
* **Automated Player Detection:** Extending manual `colab_click_points` marking with optional automated player/ball detection and multi-frame tracking would turn this single-frame tactical tool into a continuous video analytics pipeline.

---

## Author

**Abdelrahman Tarek Haggag** (`AbdoTarekH1`)  
Computer Systems Engineering Student — Modern Sciences and Arts University (MSA University)  
Part of the **Computer-Vision-Projects** portfolio repository.
