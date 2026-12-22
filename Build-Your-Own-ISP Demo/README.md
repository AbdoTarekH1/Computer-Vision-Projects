<div align="center">

# 📷 Build-Your-Own ISP

### Watch a raw camera sensor become a photo, one stage at a time.

An interactive, tested **Image Signal Processor** written from scratch in Python, NumPy and OpenCV, with a Gradio app where a slider steps through every stage of the pipeline.

<br>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-computer%20vision-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-array%20math-013243?logo=numpy&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-web%20app-FF7C00?logo=gradio&logoColor=white)
![Tests](https://img.shields.io/badge/tests-21%20passed-2ea44f)
![Colab](https://img.shields.io/badge/Google%20Colab-ready-F9AB00?logo=googlecolab&logoColor=white)

<!-- After publishing, add:
[**▶ Live demo**](YOUR_LINK_HERE) · [**Open in Colab**](YOUR_COLAB_LINK_HERE)
-->

<br>

<img src="docs/pipeline_stages.png" alt="The six stages of the ISP, from raw mosaic to final image" width="100%">

<sub><b>From a dark, checkerboarded RAW mosaic (left) to the finished photo (right).</b> Linear stages are brightened here for viewing only.</sub>

</div>

---

## ✨ At a glance

| 🧩 **5** pipeline stages | 🔬 **4** demosaic methods | 🎨 **4** white-balance modes | 🧪 **21** unit tests |
|:---:|:---:|:---:|:---:|
| black level → demosaic → white balance → colour matrix → tone curve | 2 written from scratch + 2 from OpenCV | as-shot, gray-world, white-patch, manual | all 4 Bayer layouts covered |

| ⚡ **~13 ms** per 0.27 MP image | 📐 **PSNR · SSIM · ΔE** | 🌐 **Gradio** app | 📱 **Phone JPEG** comparison |
|:---:|:---:|:---:|:---:|
| about 45 ms per megapixel on a CPU | every stage measured against ground truth | stage slider, gallery, histograms, metrics | stretch goal, side by side |

---

## 📚 Contents

[Description](#-project-description) · [Pipeline](#-the-pipeline) · [Quick start](#-quick-start) · [Layout](#-repository-layout) · [Challenges](#-challenges-and-how-i-faced-them) · [Extras](#-extras-beyond-the-requirements) · [Results](#-results) · [Limitations](#-limitations) · [Future work](#-future-work)

---

## 🎯 Project description

Every phone photo starts as a **RAW mosaic**: one number per pixel, each pixel sitting behind a single red, green or blue filter (the *Bayer pattern*). It looks dark, greenish and checkered. The **ISP** is the chain of stages that reconstructs the picture you actually see.

This project turns the mini-ISP from Lab 9 (black level → demosaic → white balance → gamma) into a small, well-engineered system:

- 📦 a **modular Python package** (`isp/`) with a unit-test suite,
- 🎛️ a **simulated sensor** that produces RAW data *with a known ground truth*, so every stage is **measured instead of judged by eye**,
- 🖥️ an **interactive Gradio app** with a stage slider, an all-stages gallery, histograms, quality metrics, and a comparison against a phone-style JPEG.

> **The goal:** a portfolio piece that shows an understanding of the *whole system*, not only of individual algorithms.

<details>
<summary><b>✅ Original requirements and status</b></summary>

<br>

| Requirement | Status |
|---|---|
| Package the Lab 9 pipeline (black level → demosaic → white balance → gamma) | ✅ Done, plus a colour-matrix stage |
| Streamlit/Gradio interface with a slider to step through stages | ✅ Done (Gradio) |
| A handful of RAW or simulated-Bayer samples bundled with the repo | ✅ 4 samples, each with a different Bayer layout and light source |
| Stretch: side-by-side comparison against the phone's own JPEG | ✅ Done (validated on mock phone JPEGs; real DNG + JPEG pairs supported) |

</details>

<div align="center">
<img src="docs/samples.png" alt="The four bundled samples: ground truth next to the simulated RAW mosaic" width="90%">
<br><sub><b>The four bundled samples.</b> Each has its own Bayer layout and light source (daylight, tungsten, shade, fluorescent).</sub>
</div>

---

## 🔧 The pipeline

```mermaid
flowchart LR
    A["📥 RAW mosaic<br/>stage 0"] --> B["⬛ Black level<br/>stage 1"]
    B --> C["🧩 Demosaic<br/>stage 2"]
    C --> D["⚖️ White balance<br/>stage 3"]
    D --> E["🎨 Colour matrix<br/>stage 4"]
    E --> F["🌗 Tone curve<br/>stage 5"]
    F --> G["🖼️ sRGB image"]
```

| # | Stage | What it does | Implementation |
|:-:|---|---|---|
| 1 | **Black level** | Removes the sensor's pedestal and scales to linear [0, 1] | `black_level_correct` |
| 2 | **Demosaic** | Interpolates the two missing colours at every pixel | Bilinear and Malvar-He-Cutler (own code, any Bayer layout) + OpenCV bilinear and edge-aware |
| 3 | **White balance** | Removes the light source's colour cast | `as_shot` · `gray_world` · `white_patch` · `manual` (falls back to gray-world without metadata) |
| 4 | **Colour matrix** | Maps camera colours to sRGB primaries | 3×3 matrix, read from the file for real DNGs |
| 5 | **Tone curve** | Encodes linear light for display | Exact sRGB curve or power law, plus exposure compensation |

`run_isp()` keeps **every intermediate image**; that is what the slider in the app steps through.

<div align="center">
<img src="docs/bayer_layouts.png" alt="The four Bayer layouts" width="80%">
<br><sub><b>One generic code path handles all four Bayer layouts.</b> Nothing is hard-coded to RGGB.</sub>
</div>

---

## 🚀 Quick start

### Option A: Google Colab (easiest)
Open **`Project11_Build_Your_Own_ISP.ipynb`** and run it top to bottom. It generates the samples, builds the `isp/` package, runs the tests, launches the app and zips the repo.

### Option B: run locally

```bash
pip install -r requirements.txt
python app.py                     # opens the Gradio app
python -m pytest -q tests         # runs the unit tests
```

### Use the package in your own code

```python
from isp import load_raw, run_isp, ISPConfig, STAGE_NAMES

raw = load_raw("samples/coffee_shade.npy")      # or a .dng, a 16-bit .png, or any photo
stages, info = run_isp(raw, ISPConfig(wb_mode="as_shot", demosaic="opencv_ea"))
final = stages[STAGE_NAMES[-1]]                 # float32 sRGB image in [0, 1]
```

> 💡 **What you can upload to the app:** a `.npy` mosaic, a camera RAW (`.dng`, `.nef`, `.cr2`, …), a 16-bit single-channel `.png`, or any ordinary photo (a sensor is then simulated from it).

---

## 🗂️ Repository layout

```
build-your-own-isp/
├── isp/
│   ├── raw.py          # RAW container, Bayer mosaicing, sensor simulation, RAW loaders
│   ├── pipeline.py     # the ISP stages, ISPConfig, run_isp()
│   └── metrics.py      # PSNR / SSIM / ΔE, phone-JPEG comparison
├── samples/            # 4 simulated RAWs (+ .json metadata, ground truth, mock phone JPEG)
├── tests/test_isp.py   # 21 unit tests
├── docs/               # figures used in this README
├── app.py              # Gradio app
└── requirements.txt
```

---

## 🧗 Challenges and how I faced them

Real engineering is mostly debugging. These are the ten problems that taught me the most:

<details>
<summary><b>1️⃣ OpenCV's Bayer naming is misleading</b></summary>

<br>

OpenCV's `COLOR_BayerBG2RGB` decodes an **RGGB** sensor, not a BGGR one. Instead of trusting memory, I **calibrated the mapping numerically** (try every constant on a known mosaic, keep the one with the lowest error), stored it in one lookup table, and added tests that run all four layouts through every demosaicer.

</details>

<details>
<summary><b>2️⃣ Supporting every Bayer layout without hard-coding RGGB</b></summary>

<br>

For each pixel in the 2×2 tile the code only needs to know which colour sits horizontally and vertically next to it, which it looks up from the pattern string. Borders use **reflect-101 padding**, which keeps the colour-filter parity intact at the image edge. As a check, my bilinear demosaicer matches OpenCV's to within rounding error for all four layouts.

</details>

<details>
<summary><b>3️⃣ The first end-to-end quality was disappointingly low (22–26 dB, even without noise)</b></summary>

<br>

I did not guess; I **diagnosed stage by stage**. The pipeline itself was exact: feeding the true sensor values through white balance and the colour matrix reproduced the ground truth. The error came from demosaicing very sharp photos, with the white-balance gains and the colour matrix amplifying the chroma errors. The sample photos were sharper than anything a real lens produces, so I added an **optical low-pass filter** step to the simulator and defined the ground truth as the image the lens projects onto the sensor. That made the benchmark representative of real cameras.

</details>

<details>
<summary><b>4️⃣ My Malvar-He-Cutler demosaicer lost to plain bilinear</b></summary>

<br>

I hunted for bugs and found none:
- the kernel weights sum to 1,
- swapping the horizontal/vertical kernels collapses quality (so the assignment is right),
- replacing each kernel with its bilinear counterpart pinpointed the green estimate as the weak spot,
- on gray images (perfectly correlated channels) it beats bilinear by ~6 dB.

So the implementation behaves as designed; its assumption about inter-channel correlation holds less well in *linear* light. I then ran a **lens-sharpness sensitivity study** and let the data choose the default (OpenCV edge-aware) instead of picking the algorithm I expected to win.

</details>

<details>
<summary><b>5️⃣ Automatic white balance is unreliable</b></summary>

<br>

Gray-world was off by up to 30° on a brown-dominated scene, and white-patch failed on a scene without a true white. I kept both as selectable modes, documented where each fails, and made `as_shot` the default with an automatic fallback when metadata is missing (e.g. uploaded photos).

</details>

<details>
<summary><b>6️⃣ The colour matrix improves colours but amplifies noise</b></summary>

<br>

The ablation showed ΔE improving while SSIM got worse. I kept the CCM, reported both metrics honestly, and documented the trade-off (real ISPs denoise around it).

</details>

<details>
<summary><b>7️⃣ Linear data looks wrong on screen</b></summary>

<br>

Stages 0–4 are linear light, so they look dark and green. I show them truthfully by default and added a display-only **"brighten linear stages"** checkbox, so people can see both what the data really is and what each stage changes.

</details>

<details>
<summary><b>8️⃣ Keeping the notebook and the package in sync</b></summary>

<br>

Copy-pasting code between a notebook and a repo invites drift. I wrote a small cell magic (`%%isp_module`) that executes a cell and writes its source into `isp/*.py`, then added a check that the imported package reproduces the notebook's output **bit for bit**.

</details>

<details>
<summary><b>9️⃣ No real phone data available</b></summary>

<br>

For the stretch goal I generated clearly labelled **mock phone JPEGs** (S-curve, saturation boost, warmth, sharpening) and built the comparison tooling and the real-RAW loader so that a real DNG + JPEG pair works unchanged.

</details>

<details>
<summary><b>🔟 A responsive demo</b></summary>

<br>

Pipeline results are cached (`lru_cache`), so dragging the stage slider recomputes nothing, and the images sent to the browser are size-capped.

</details>

---

## ⭐ Extras beyond the requirements

| Area | What I added |
|---|---|
| 🎛️ **Data** | Sensor simulator with ground truth: lens blur, Bayer mosaic, shot + read noise, black-level pedestal, 10-bit quantisation, per-sample light source and Bayer layout |
| 🧩 **Pipeline** | One generic code path for **4 Bayer layouts**; **4 demosaic methods** (two from scratch); a **colour correction matrix** stage that was not in the original Lab 9 chain; exact sRGB curve and exposure control |
| ⚖️ **White balance** | 4 modes with graceful fallback, measured as an angular error |
| 📷 **Real RAW** | `rawpy` loader reading black/white level, Bayer layout, as-shot white balance and colour matrix from `.dng`/`.nef`/`.cr2` |
| 📐 **Evaluation** | PSNR, SSIM and CIE76 ΔE vs ground truth; an **8-variant ablation study**; a **lens-sharpness sensitivity study**; a **per-stage benchmark** |
| 🧪 **Engineering** | 21 unit tests, a packaged repo with `requirements.txt`, ready for Hugging Face Spaces |
| 🖥️ **App** | Stage descriptions, all-stages gallery, per-channel histograms, metrics tab, manual white-balance sliders, exposure control, upload of your own RAW or photo, phone-JPEG comparison tab |

---

## 📊 Results

All numbers come from the four bundled simulated samples (shot + read noise, 10-bit) from one run; other library versions may shift them slightly.

### 🔍 Every stage matters (ablation study)

<div align="center">
<img src="docs/ablation_gallery.png" alt="Ablation: removing one stage at a time on the tungsten-lit sample" width="85%">
<br><sub><b>Removing one stage at a time.</b> Skipping the black level washes out the image, skipping white balance leaves an orange-yellow cast, skipping the tone curve leaves it far too dark.</sub>
</div>

<br>

| Variant | PSNR (dB) ↑ | SSIM ↑ | ΔE ↓ |
|---|:---:|:---:|:---:|
| 🏆 **Full pipeline (default)** | **28.25** | 0.693 | **7.80** |
| Skip black-level subtraction | 14.96 | 0.672 | 26.18 |
| Bilinear demosaic | 28.43 | 0.702 | 7.43 |
| Malvar demosaic (own) | 26.88 | 0.697 | 7.59 |
| No white balance | 16.17 | 0.599 | 34.66 |
| Gray-world white balance | 20.76 | 0.675 | 21.11 |
| Skip colour matrix (CCM) | 25.90 | **0.797** | 11.21 |
| Power-law gamma 2.2 (not sRGB) | 27.93 | 0.689 | 8.06 |
| No tone curve (linear output) | 13.49 | 0.469 | 25.16 |

**Takeaways**
- The tone curve, white balance and black level are the most damaging stages to skip.
- The remaining error of the full pipeline (28 dB) is mostly **sensor noise and quantisation**, which no ISP can recover.
- The colour matrix trades noise for colour accuracy: best ΔE with it, best SSIM without it.
- The demosaic choice moves the result by only about 0.2–1.5 dB, far less than the other stages.

<div align="center">
<img src="docs/ablation_metrics.png" alt="Ablation metrics as bar charts" width="95%">
</div>

### 🧩 Demosaicing

<div align="center">
<img src="docs/demosaic_zoom.png" alt="Zoom on a detailed patch for each demosaic method" width="95%">
<br><sub><b>Zoomed patch, noise-free input.</b> The differences are small to the eye, matching the numbers below.</sub>
</div>

<br>

Noise-free, mean of 4 images, lens blur σ = 0.5 px:

| Method | PSNR (dB) | SSIM |
|---|:---:|:---:|
| Bilinear (own) | 34.48 | 0.9568 |
| Malvar-He-Cutler (own) | 33.39 | 0.9399 |
| OpenCV bilinear | 34.44 | 0.9567 |
| 🏆 **OpenCV edge-aware (default)** | **34.51** | 0.9567 |

Our bilinear matches OpenCV's bilinear for all four Bayer layouts.

<table>
<tr>
<td width="50%">

**The best demosaicer depends on lens sharpness** (mean PSNR, dB)

| Lens blur σ (px) | Bilinear | Malvar | OpenCV EA |
|---|:---:|:---:|:---:|
| 0.0 (unrealistic) | 30.52 | **30.72** | 30.60 |
| 0.5 | 34.47 | 33.39 | **34.55** |
| 0.8 | 40.07 | 37.07 | **40.21** |
| 1.2 | 45.10 | 40.58 | **45.24** |

</td>
<td width="50%" align="center">
<img src="docs/demosaic_sensitivity.png" alt="Demosaic PSNR vs lens blur" width="100%">
</td>
</tr>
</table>

### ⚖️ White balance

<div align="center">
<img src="docs/white_balance.png" alt="Each sample with no white balance, gray-world, white-patch and as-shot" width="85%">
</div>

<br>

Angular error of the estimated gains vs the true light source (degrees, lower is better):

| Image (light) | Gray-world | White-patch | As-shot |
|---|:---:|:---:|:---:|
| astronaut (daylight) | 10.9 | 1.1 | 0 |
| chelsea (tungsten) | 11.3 | 3.5 | 0 |
| coffee (shade) | 30.2 | 3.0 | 0 |
| rocket (fluorescent) | 10.5 | 15.5 | 0 |

Each automatic assumption works on some scenes and breaks on others, which is why real cameras record the as-shot gains in the RAW metadata.

### 📱 Phone-JPEG comparison (stretch goal)

<div align="center">
<img src="docs/phone_comparison.png" alt="Our ISP next to a phone-style JPEG with a difference map" width="95%">
</div>

<br>

On the bundled **mock** phone JPEG: PSNR ≈ 22.0 dB, mean ΔE ≈ 12.6, phone/ours brightness ratio 0.97, saturation ratio 0.96. Global exposure and saturation are similar; the differences concentrate on **edges** (sharpening), the **mid-tone contrast curve** and **noise in flat areas**. That is expected: this ISP aims to be *faithful*, a phone aims to be *pleasing*. Real phone pairs will differ and would also show local tone mapping and denoising.

### ⚡ Performance (0.27 MP image, CPU)

| Step | Time |
|---|:---:|
| Black level | 0.3 ms |
| Demosaic, OpenCV edge-aware (default) | 1.5 ms |
| Demosaic, Malvar (own) | 2.6 ms |
| White-balance gains (apply) | 2.1 ms |
| Colour matrix | 1.4 ms |
| Tone curve (sRGB) | 4.1 ms |
| **Whole `run_isp`, including 6 stage images** | **≈ 13 ms (~45 ms per megapixel)** |

Fast enough that the slider in the web app feels instant. Absolute times depend on the machine.

### ✅ Tests

```
$ python -m pytest -q tests
21 passed
```

---

## ⚠️ Limitations

- The bundled data is **simulated**. The sensor model is simple: no lens shading, no defective pixels, one global black level, one global colour matrix.
- No **denoising**, **sharpening** or **local tone mapping**, which commercial ISPs have and which explain much of the gap to a phone JPEG.
- Automatic white balance uses classical assumptions, not learned methods.
- Highlights are hard-clipped after white balance (no highlight recovery).
- The phone comparison was validated with mock JPEGs; real DNG + JPEG pairs are supported but are not part of the measured results.

## 🔮 Future work

- [ ] Denoising before demosaic and an edge-enhancement stage
- [ ] Lens-shading correction and per-channel black levels
- [ ] Local tone mapping and a learned auto-white-balance
- [ ] Evaluate on several real DNGs from different phones, compared with their JPEGs
- [ ] Publish the app as a Hugging Face Space

---

<div align="center">

### 👤 Author

**Abdelrahman** · Computer Systems Engineering, MSA University (dual degree with the University of Greenwich)

Part of a series of Computer Vision projects built in Google Colab with Python and OpenCV.

<sub>⭐ If you found this useful, consider starring the repo.</sub>

</div>

<!-- Add a LICENSE file (e.g. MIT) and link it here. -->
