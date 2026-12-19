# Landmark & Campus Panorama Stitcher

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x%20%2F%205.x-5C3EE8?logo=opencv&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end classical computer vision pipeline that automatically stitches $N \ge 3$ **unordered**, overlapping photographs (~40–55% overlap) of an Egyptian landmark or the MSA University campus into a single wide, exposure-matched, seam-free, and auto-cropped panorama.

Built as a fully documented, reproducible **Google Colab notebook** (`landmark_campus_panorama_stitcher.ipynb`) using **Python**, **OpenCV**, **NumPy**, **Pillow**, and **Matplotlib**.

---

## Table of Contents
1. [Project Overview & Pipeline](#project-overview--pipeline)
2. [Improvements Beyond Base Requirements](#improvements-beyond-base-requirements)
3. [Challenges Faced & Engineering Solutions](#challenges-faced--engineering-solutions)
4. [Quantitative Results & Benchmarks](#quantitative-results--benchmarks)
5. [Repository Structure & Outputs](#repository-structure--outputs)
6. [How to Run](#how-to-run)
7. [Field Capture Checklist](#field-capture-checklist)

---

## Project Overview & Pipeline

Panoramic stitching transforms multiple overlapping images captured from a rotating camera center into one unified canvas. Unlike black-box stitchers, this repository exposes and evaluates every stage of the multi-view geometry pipeline:

```text
Load & EXIF Normalize
   └──► Optional Inverse Cylindrical Pre-Warp (cv2.remap)
           └──► SIFT / ORB Feature Extraction & Lowe's Ratio Test (0.75)
                   └──► USAC_MAGSAC (MAGSAC++) Homography + Geometric Sanity Checks
                           └──► Pairwise Match Graph + Largest Component + Prim's MST
                                   └──► Central Anchor BFS & Homography Chaining
                                           └──► Inverse Warping + Median-Ratio RGB Gain Compensation
                                                   └──► Multi-Band Laplacian Pyramid Blending (Voronoi Seams)
                                                           └──► Maximal Inscribed Rectangle Auto-Crop
                                                                   └──► Benchmark vs. cv2.Stitcher & ZIP Export
```

---

## Improvements Beyond Base Requirements

The original project specification asked for `SIFT/ORB → ratio test → RANSAC homography → inverse warping → feather or multi-band blending across 3+ images` with a stretch goal of automatic ordering. I extended the pipeline with several production-grade upgrades:

| Area | Base Specification | Implemented Upgrade | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Ordering (Stretch Goal)** | Manual or fixed left-to-right sequence | **Pairwise Match Graph + Largest Connected Component + Prim's MST + Central Anchor** | Handles shuffled or right-to-left shots, safely drops unrelated/blurry frames, and halves chained perspective drift by anchoring in the middle. |
| **Projection** | Planar homography only | Toggleable **Inverse Cylindrical Pre-Warping** (`cv2.remap`) | Keeps vertical building walls parallel and prevents extreme bow-tie stretching on wide sweeps ($>90^\circ$ FOV). |
| **Feature Ablation** | Either SIFT or ORB | **Side-by-side SIFT (`FLANN`) vs. ORB (`BFMatcher`) ablation table** | Provides quantitative benchmarks (keypoints, inliers, inlier %, reprojection error, runtime) instead of an arbitrary choice. |
| **Homography Solver** | Vanilla `cv2.RANSAC` | **`cv2.USAC_MAGSAC` (MAGSAC++)** with convexity, area-ratio, and determinant filters | Adaptive noise-based scoring improves geometric accuracy and blocks degenerate warps before they consume excessive RAM. |
| **Exposure & Blending** | Single blender (feather or multi-band) | **Median-ratio RGB Gain Compensation** + **4-way seam blending shootout** | Fixes outdoor auto-exposure shifts across sun/shadow zones and prevents dark canvas halos during pyramid downsampling. |
| **Post-Processing & Validation** | Raw warped canvas | **$O(H \cdot W)$ Maximal Inscribed Rectangle Auto-Crop** + **`cv2.Stitcher` benchmark** | Produces a clean, border-free rectangle (`0.000%` void pixels) and compares directly against OpenCV's built-in stitcher. |
| **Data & Mobile Support** | Standard image load | **EXIF orientation fix**, optional **HEIC/HEIF support**, and a **rotating-camera synthetic demo** | Prevents sideways mobile portrait stitches and lets anyone verify the full pipeline immediately without uploading photos. |

---

## Challenges Faced & Engineering Solutions

### 1. Extreme Perspective Distortion ("Bow-Tie" Stretching)
* **Challenge:** Chaining planar homographies across 3+ wide-angle frames stretches outer images vertically and horizontally as the camera rotates away from the reference plane.
* **Solution:** Added **inverse cylindrical projection** ($\theta = \frac{u - c_x}{f}$, $h = \frac{v - c_y}{f}$) using `cv2.remap`, turning pure yaw rotations into clean horizontal translations while keeping vertical building lines parallel.

### 2. Unordered Photos & Chained Drift
* **Challenge:** Real photo series are not always sorted spatially, and anchoring on the first image (`index 0`) chains $N - 1$ homographies in one direction, amplifying skew and reprojection error.
* **Solution:** Built a full pairwise inlier graph, isolated the **largest connected component** (dropping disconnected frames safely), extracted **Prim's Maximum Spanning Tree (MST)**, and selected the **graph center** (minimum eccentricity) as the anchor—cutting maximum chain length in half.

### 3. Ambiguous Keypoints on Repetitive Architecture
* **Challenge:** Campus buildings and historical landmarks contain repeating arches, columns, and windows that confuse naive descriptor matching.
* **Solution:** Combined **Lowe's ratio test** ($\text{dist}_1 < 0.75 \times \text{dist}_2$) with **`USAC_MAGSAC`** robust estimation and strict geometric sanity guards (convexity, warped quad area ratio in $[0.15, 6.5]$, and $\det(H_{2\times 2}) > 0.05$).

### 4. Outdoor Auto-Exposure Shifts & Black-Border Halos
* **Challenge:** Camera auto-exposure changes noticeably between shaded arches and bright sky, creating harsh vertical seams. Additionally, naive Gaussian/Laplacian pyramids let black `(0, 0, 0)` canvas pixels bleed inward across valid regions.
* **Solution:** Implemented **per-channel median-ratio RGB gain compensation** strictly over well-exposed overlapping pixels ($10 < I < 245$) and built a **normalized masked Gaussian/Laplacian pyramid** driven by Voronoi seam ownership masks, completely eliminating void-border bleed.

### 5. Jagged Black Borders After Warping
* **Challenge:** Standard bounding-box cropping preserves black triangular corners left behind by perspective and cylindrical warping.
* **Solution:** Implemented an $O(H \cdot W)$ **largest inscribed axis-aligned rectangle** search using a histogram + monotonic stack over a 1-px-eroded downsampled mask, guaranteeing `0.000%` black void pixels in the final exported image.

---

## Quantitative Results & Benchmarks

Verified end-to-end on the built-in **4-frame shuffled rotating-camera synthetic campus demo** (`[2, 0, 3, 1]` load order, ~55% overlap, planted exposure drift `[0.88, 1.00, 1.13, 0.94]`, OpenCV `4.9.0` CPU on Google Colab).

### 1. Feature Extractor Ablation (Best Overlapping Pair)
| Method | MAGSAC++ Inliers | Inlier Ratio (%) | Mean Reproj. Error (px) | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **SIFT + FLANN** | 279 | **41.3%** | **0.32 px** | 344.8 ms |
| **ORB + BFMatcher** | **377** | 39.8% | 0.88 px | **157.4 ms** |

*Takeaway:* ORB is **~2.2× faster**, while **SIFT delivers nearly 3× lower reprojection error**, making SIFT the stronger default for high-precision architectural stitching.

### 2. Automatic MST Ordering Recovery
* **Input order (shuffled):** `[demo_view_2, demo_view_0, demo_view_3, demo_view_1]`
* **Recovered central anchor:** `demo_view_1.jpg`
* **Recovered tree:** `demo_view_0 — demo_view_1 — demo_view_2 — demo_view_3` (**240–278 inliers**, **0.32–0.37 px** mean error across all MST edges)

### 3. Overlap Exposure Gain Compensation
| Frame Transition | Estimated Gain Multiplier | Overlap MAE Before | Overlap MAE After |
| :--- | :---: | :---: | :---: |
| `demo_view_2` → anchor | `0.882 – 0.885` | 20.45 | **4.34** |
| `demo_view_0` → anchor | `1.135 – 1.140` | 20.34 | **4.24** |
| `demo_view_3` → `view_2` | `1.053 – 1.064` | 9.00 | **3.50** |

### 4. Seam Blending Shootout & Reference Comparison
| Blending Method | Cross-Seam Step ↓ (Lower = Smoother) |
| :--- | :---: |
| Hard Paste (Raw Exposure) | 23.78 |
| Hard Paste (+ Gain Comp) | 5.60 |
| Distance-Transform Feather (+ Gain Comp) | **4.05** |
| Multi-Band Laplacian Pyramid (5L, + Gain Comp) | 5.04 |

* **Final Auto-Cropped Output:** `1946 × 609 px` (`86.3%` valid canvas area retained, **`0.000%` void pixels**).
* **OpenCV `cv2.Stitcher` Baseline:** Status **`OK`** (`389.1 ms`).

---

## Repository Structure & Outputs

Running the notebook exports all visual and tabular artifacts into `/content/pano_outputs/` and packages them into `/content/panorama_stitcher_outputs.zip`:

```text
├── landmark_campus_panorama_stitcher.ipynb   # Full step-by-step Google Colab notebook
├── README.md                                 # Project documentation & results
└── pano_outputs/                             # Generated automatically on run
    ├── 01_inputs_loaded.png                  # Loaded (potentially shuffled) inputs
    ├── 02_cylindrical_check.png              # Planar vs. cylindrical pre-warp & valid mask
    ├── 03_ablation_sift_vs_orb.png           # Green inlier correspondence lines (SIFT vs. ORB)
    ├── 04_mst_ordering_graph.png             # Pairwise inlier heatmap + MST anchor graph
    ├── 05_blending_comparison.png            # 4-way blending comparison + zoomed seam crop
    ├── 06_final_vs_opencv_stitcher.png       # Custom pipeline vs. cv2.Stitcher baseline
    ├── panorama_final.jpg                    # Final auto-cropped panorama (JPG, Q=95)
    ├── panorama_uncropped.jpg                # Full warped canvas before auto-crop
    ├── panorama_opencv_stitcher.jpg          # Built-in OpenCV reference output
    ├── ablation_sift_vs_orb.csv              # Feature ablation metrics
    ├── exposure_gains.csv                    # RGB gains & Overlap MAE before/after
    └── blending_metrics.csv                  # Cross-seam smoothness scores
```

---

## How to Run

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **File → Upload notebook** and select `landmark_campus_panorama_stitcher.ipynb`.
3. Run **Step 0** to verify your OpenCV/NumPy versions and create `/content/pano_photos` and `/content/pano_outputs`.
4. **Choose your input source:**
   * **Synthetic Demo (instant):** Leave `/content/pano_photos` empty and run all cells.
   * **Your Own Photos:** Drag 3+ overlapping `.jpg`/`.png`/`.heic` photos into `/content/pano_photos` in the Colab Files sidebar (or set `CONFIG["interactive_upload"] = True` in Step 0).
5. Click **Runtime → Run all** to generate all plots, CSV benchmarks, and the downloadable ZIP archive.

---

## Field Capture Checklist

For best results when photographing the MSA campus or an Egyptian landmark:
* **Pivot in place:** Rotate around the camera lens rather than stepping sideways to keep parallax near zero.
* **40–50% overlap:** Ensure prominent landmarks (domes, columns, signs) appear in consecutive frames.
* **Lock AE/AF:** Tap and hold on a mid-bright facade to lock exposure and focus before panning.
* **Shoot portrait orientation:** Vertical frames preserve much more sky and ground after the final maximal-rectangle auto-crop.
* **Keep the horizon level:** Minimizes vertical tilt correction and preserves more valid canvas area.
