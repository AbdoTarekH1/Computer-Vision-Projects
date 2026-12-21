# Build-Your-Own ISP

An interactive, tested **Image Signal Processor (ISP)** written from scratch in Python, NumPy and OpenCV. Upload a RAW-like image and step through every stage that turns a sensor mosaic into a finished photo (black level, demosaic, white balance, colour matrix, tone curve) with a slider in a Gradio web app.

> **Computer Vision portfolio project** · Python · OpenCV · NumPy · scikit-image · Gradio · Google Colab

<!-- Add after publishing:
**Live demo:** <link to your Hugging Face Space / Gradio share link>
![App screenshot](docs/app_screenshot.png)
![Pipeline stages](docs/pipeline_stages.png)
-->

---

## Table of contents

1. [Project description](#1-project-description)
2. [Pipeline](#2-pipeline)
3. [Quick start](#3-quick-start)
4. [Repository layout](#4-repository-layout)
5. [Challenges and how I faced them](#5-challenges-and-how-i-faced-them)
6. [Extras beyond the project requirements](#6-extras-beyond-the-project-requirements)
7. [Results](#7-results)
8. [Limitations](#8-limitations)
9. [Future work](#9-future-work)

---

## 1. Project description

Every phone photo starts as a **RAW mosaic**: one number per pixel, each pixel sitting behind a single red, green or blue filter (the Bayer pattern). It looks dark, greenish and checkered. The ISP is the chain of stages that reconstructs the picture you actually see.

This project turns the mini-ISP from Lab 9 (black level → demosaic → white balance → gamma) into a small, well-engineered system:

- a **modular Python package** (`isp/`) with a unit-test suite,
- a **simulated sensor** that produces RAW data *with a known ground truth*, so every stage can be measured instead of judged by eye,
- an **interactive Gradio app** with a stage slider, an all-stages gallery, histograms, quality metrics, and a side-by-side comparison against a phone-style JPEG.

The goal is a portfolio piece that shows an understanding of the **whole system**, not only of individual algorithms.

### Original requirements (and status)

| Requirement | Status |
|---|---|
| Package the Lab 9 pipeline (black level → demosaic → white balance → gamma) | Done, plus a colour-matrix stage |
| Streamlit/Gradio interface with a slider to step through stages | Done (Gradio) |
| A handful of RAW or simulated-Bayer samples bundled with the repo | Done: 4 samples, each with a different Bayer layout and light source |
| Stretch: side-by-side comparison against the phone's own JPEG | Done (tested with mock phone JPEGs; real DNG + JPEG pairs supported) |

---

## 2. Pipeline

```
RAW mosaic ─► black level ─► demosaic ─► white balance ─► colour matrix ─► tone curve ─► sRGB image
 (stage 0)     (stage 1)     (stage 2)     (stage 3)         (stage 4)       (stage 5)
```

| Stage | What it does | Implementation |
|---|---|---|
| 1. Black level | Removes the sensor's pedestal and scales to linear [0, 1] | `black_level_correct` |
| 2. Demosaic | Interpolates the two missing colours at every pixel | Bilinear and Malvar-He-Cutler (own implementation, any Bayer layout), OpenCV bilinear and edge-aware |
| 3. White balance | Removes the light source's colour cast | `as_shot`, `gray_world`, `white_patch`, `manual` (falls back to gray-world if metadata is missing) |
| 4. Colour matrix (CCM) | Maps camera colours to sRGB primaries | 3×3 matrix; read from the file for real DNGs |
| 5. Tone curve | Encodes linear light for display | Exact sRGB curve or power law, plus exposure compensation |

`run_isp()` keeps **every intermediate image**, which is what the slider in the app steps through.

---

## 3. Quick start

The easiest way is the notebook **`Project11_Build_Your_Own_ISP.ipynb`** in Google Colab. Run it top to bottom: it generates the samples, builds the `isp/` package, runs the tests, launches the app and zips the repo.

Or run it locally from the generated repo:

```bash
pip install -r requirements.txt
python app.py                     # opens the Gradio app
python -m pytest -q tests         # runs the unit tests
```

Use the package directly:

```python
from isp import load_raw, run_isp, ISPConfig, STAGE_NAMES

raw = load_raw("samples/coffee_shade.npy")            # or a .dng, a 16-bit .png, or any photo
stages, info = run_isp(raw, ISPConfig(wb_mode="as_shot", demosaic="opencv_ea"))
final = stages[STAGE_NAMES[-1]]                       # float32 sRGB image in [0, 1]
```

**What you can upload to the app:** a `.npy` mosaic, a camera RAW (`.dng`, `.nef`, `.cr2`, ...), a 16-bit single-channel `.png`, or any ordinary photo (a sensor is then simulated from it).

---

## 4. Repository layout

```
build-your-own-isp/
├── isp/
│   ├── raw.py          # RAW container, Bayer mosaicing, sensor simulation, RAW loaders
│   ├── pipeline.py     # the ISP stages, ISPConfig, run_isp()
│   └── metrics.py      # PSNR / SSIM / ΔE, phone-JPEG comparison
├── samples/            # 4 simulated RAWs (+ .json metadata, ground truth, mock phone JPEG)
├── tests/test_isp.py   # 21 unit tests
├── app.py              # Gradio app
└── requirements.txt
```

---

## 5. Challenges and how I faced them

**1. OpenCV's Bayer naming is misleading.**
OpenCV's `COLOR_BayerBG2RGB` decodes an **RGGB** sensor, not a BGGR one. Instead of trusting memory, I calibrated the mapping numerically (try every constant on a known mosaic, keep the one with the lowest error), stored it in one lookup table, and added tests that run all four Bayer layouts through every demosaicer.

**2. Supporting every Bayer layout without hard-coding RGGB.**
For each pixel in the 2×2 tile the code only needs to know which colour sits horizontally and vertically next to it, which it looks up from the pattern string. Borders use reflect-101 padding, which keeps the colour-filter parity intact at the image edge. As a check, my bilinear demosaicer matches OpenCV's bilinear to within rounding error for all four layouts.

**3. The first end-to-end quality was disappointingly low (about 22-26 dB, even without noise).**
I did not guess. I diagnosed it stage by stage and found the pipeline itself was exact: feeding the true sensor values through white balance and the colour matrix reproduced the ground truth. The error came from demosaicing very sharp photos, with the white-balance gains and the colour matrix amplifying the chroma errors. The sample photos were sharper than anything a real lens produces, so I added an **optical low-pass filter** step to the simulator and defined the ground truth as the image the lens projects onto the sensor. That made the benchmark representative of real cameras.

**4. My Malvar-He-Cutler demosaicer lost to plain bilinear.**
I checked for bugs: kernel weights sum to 1, swapping the horizontal/vertical kernels collapses quality (so the assignment is right), replacing each kernel one at a time with its bilinear counterpart pinpointed the green estimate as the weak spot, and on gray images (perfectly correlated channels) it beats bilinear by about 6 dB. So the implementation behaves as designed; its assumption about inter-channel correlation holds less well in *linear* light. I then ran a **lens-sharpness sensitivity study** and let the data choose the default (OpenCV edge-aware), instead of defaulting to the algorithm I expected to win.

**5. Automatic white balance is unreliable.**
Gray-world was off by up to 30° on a brown-dominated scene, and white-patch failed on a scene without a true white. I kept both as selectable modes, documented where each fails, and made `as_shot` the default with an automatic fallback when metadata is missing (e.g. uploaded photos).

**6. The colour matrix improves colours but amplifies noise.**
The ablation showed ΔE improving while SSIM got worse. I kept the CCM, reported both metrics honestly, and documented the trade-off (real ISPs denoise around it).

**7. Linear data looks wrong on screen.**
Stages 0-4 are linear light, so they look dark and green. I show them truthfully by default and added a display-only **"brighten linear stages"** checkbox, so people can see both what the data really is and what each stage changes.

**8. Keeping the notebook and the package in sync.**
Copy-pasting code between a notebook and a repo invites drift. I wrote a small cell magic (`%%isp_module`) that executes a cell and writes its source into `isp/*.py`, then added a check that the imported package reproduces the notebook's output **bit for bit**.

**9. No real phone data available.**
For the stretch goal I generated clearly labelled **mock phone JPEGs** (S-curve, saturation boost, warmth, sharpening) and built the comparison tooling and real-RAW loader so that a real DNG + JPEG pair works unchanged.

**10. A responsive demo.**
Pipeline results are cached (`lru_cache`), so dragging the stage slider does not recompute anything, and images sent to the browser are size-capped.

---

## 6. Extras beyond the project requirements

- **Sensor simulator with ground truth:** lens blur, Bayer mosaic, shot + read noise, black-level pedestal, 10-bit quantisation, per-sample light source and Bayer layout.
- **Four Bayer layouts** handled by one generic code path.
- **Four demosaic methods** (two written from scratch) and a **sensitivity study** against lens sharpness.
- **Four white-balance modes** with graceful fallback and white-balance error measured as an angular error.
- **Colour correction matrix stage** (not in the original Lab 9 chain), including conversion of a real DNG's colour matrix.
- **Exact sRGB transfer function** (with its linear toe) and exposure compensation.
- **Real camera RAW support** through `rawpy` (black/white level, Bayer layout, as-shot white balance, colour matrix read from the file).
- **Quantitative evaluation:** PSNR, SSIM and CIE76 ΔE against ground truth.
- **Ablation study** (8 variants) and a **per-stage performance benchmark**.
- **Unit-test suite** (21 tests): pedestal mapping, sRGB round trip, 4 layouts × 3 demosaicers, white-balance fallback, end-to-end quality floor.
- **Packaged repo** with `requirements.txt`, ready for Hugging Face Spaces.
- **Gradio app extras:** stage descriptions, all-stages gallery, per-channel histograms, metrics tab, manual white-balance sliders, exposure control, upload of your own RAW or photo, and the phone-JPEG comparison tab.

---

## 7. Results

All numbers come from the four bundled simulated samples (shot + read noise, 10-bit). Values are from one run; small differences can appear with other library versions.

### 7.1 Demosaicing (noise-free, mean of 4 images, lens blur σ = 0.5 px)

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Bilinear (own) | 34.48 | 0.9568 |
| Malvar-He-Cutler (own) | 33.39 | 0.9399 |
| OpenCV bilinear | 34.44 | 0.9567 |
| **OpenCV edge-aware (default)** | **34.51** | **0.9567** |

Our bilinear matches OpenCV's bilinear for all four Bayer layouts.

**Sensitivity to lens sharpness (mean PSNR, dB):**

| Lens blur σ (px) | Bilinear | Malvar (own) | OpenCV edge-aware |
|---|---|---|---|
| 0.0 (unrealistically sharp) | 30.52 | **30.72** | 30.60 |
| 0.5 | 34.47 | 33.39 | **34.55** |
| 0.8 | 40.07 | 37.07 | **40.21** |
| 1.2 | 45.10 | 40.58 | **45.24** |

The best demosaicer depends on the data: Malvar's sharpening-style correction helps only on pixel-perfect detail.

### 7.2 White balance (angular error of estimated gains vs the true light, degrees)

| Image (light) | Gray-world | White-patch | As-shot |
|---|---|---|---|
| astronaut (daylight) | 10.9 | 1.1 | 0 |
| chelsea (tungsten) | 11.3 | 3.5 | 0 |
| coffee (shade) | 30.2 | 3.0 | 0 |
| rocket (fluorescent) | 10.5 | 15.5 | 0 |

### 7.3 Ablation study (mean of 4 images vs ground truth)

| Variant | PSNR (dB) ↑ | SSIM ↑ | ΔE ↓ |
|---|---|---|---|
| **Full pipeline (default)** | **28.25** | 0.693 | **7.80** |
| Skip black-level subtraction | 14.96 | 0.672 | 26.18 |
| Bilinear demosaic | 28.43 | 0.702 | 7.43 |
| Malvar demosaic (own) | 26.88 | 0.697 | 7.59 |
| No white balance | 16.17 | 0.599 | 34.66 |
| Gray-world white balance | 20.76 | 0.675 | 21.11 |
| Skip colour matrix (CCM) | 25.90 | **0.797** | 11.21 |
| Power-law gamma 2.2 (not sRGB) | 27.93 | 0.689 | 8.06 |
| No tone curve (linear output) | 13.49 | 0.469 | 25.16 |

Takeaways:
- Every stage matters. The tone curve, white balance and black level are the most damaging to skip.
- The remaining error of the full pipeline (28 dB) is mostly sensor noise and quantisation, which no ISP can recover.
- The colour matrix trades noise for colour accuracy (best ΔE with it, best SSIM without it).
- The demosaic choice moves the result by about 0.2-1.5 dB, much less than the other stages.

### 7.4 Performance (0.27 MP image, CPU, single run of the benchmark cell)

| Step | Time |
|---|---|
| Black level | 0.3 ms |
| Demosaic, OpenCV edge-aware (default) | 1.5 ms |
| Demosaic, Malvar (own, NumPy/OpenCV filters) | 2.6 ms |
| White-balance gains (apply) | 2.1 ms |
| Colour matrix | 1.4 ms |
| Tone curve (sRGB) | 4.1 ms |
| **Whole `run_isp` including 6 stage images** | **≈ 13 ms (about 45 ms per megapixel)** |

Fast enough that the slider in the web app feels instant. Absolute times depend on the machine.

### 7.5 Phone-JPEG comparison (stretch goal)

On the bundled **mock** phone JPEG: PSNR ≈ 22.0 dB, mean ΔE ≈ 12.6, phone/ours brightness ratio 0.97, saturation ratio 0.96. Global exposure and saturation are similar; the differences concentrate on edges (sharpening), the mid-tone contrast curve and noise in flat areas. This is expected: this ISP aims to be *faithful*, a phone aims to be *pleasing*. Results for a real phone pair will differ and would also show local tone mapping and denoising.

### 7.6 Tests

`python -m pytest -q tests` → **21 passed**.

---

## 8. Limitations

- The bundled data is **simulated**. The sensor model is simple: no lens shading, no defective pixels, one global black level, one global colour matrix.
- No **denoising**, **sharpening** or **local tone mapping**, which commercial ISPs have and which explain much of the gap to a phone JPEG.
- Automatic white balance uses classical assumptions (gray-world, white-patch), not learned methods.
- Highlights are hard-clipped after white balance (no highlight recovery).
- The phone comparison was validated with mock JPEGs; real DNG + JPEG pairs are supported but were not part of the measured results.

## 9. Future work

- Denoising before demosaic and an edge-enhancement stage.
- Lens-shading correction and per-channel black levels.
- Local tone mapping and a learned auto-white-balance.
- Evaluate on several real DNGs from different phones and report the comparison with their JPEGs.
- Publish the app as a Hugging Face Space.

---

## Author

**Abdelrahman**: Computer Systems Engineering, MSA University (dual degree with the University of Greenwich).
Part of a series of Computer Vision projects built in Google Colab with Python and OpenCV.

<!-- Add a LICENSE file (e.g. MIT) and link it here. -->
