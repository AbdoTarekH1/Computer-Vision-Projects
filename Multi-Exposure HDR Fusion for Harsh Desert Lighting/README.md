<div align="center">

# 🏜️ HDR Fusion for Harsh Desert Lighting

### Recovering detail from blinding sun and deep shadow in a single scene

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?logo=googlecolab&logoColor=white)

![Single exposure compared with HDR fusion](results/before_after.jpg)

*Simulated desert scene: one exposure (left) and our HDR fusion (right)*

[Overview](#-overview) • [Features](#-beyond-the-requirements) • [Results](#-results) • [Challenges](#-challenges-and-solutions) • [Run it](#-quick-start)

</div>

---

## 📌 Overview

Outdoor Egyptian scenes often put bright sun and deep shadow in the same frame. One photo cannot keep both: the sky turns white or the shadows turn black.

This project combines **3–5 exposures** into one High Dynamic Range radiance map, then tone-maps it into an image any screen can show.

```mermaid
flowchart LR
    A[Exposure bracket] --> B[Align] --> C[Remove ghosts] --> D[Linearize] --> E[Weighted merge] --> F[Tone-map] --> G[Evaluate]
```

### The input: one scene, five exposures

![Five exposures from dark to bright](results/bracket.jpg)

## ✨ Beyond the Requirements

| Addition | What it does |
|---|---|
| 🎯 **Perspective alignment** | Corrects shift, rotation and perspective from handheld shooting |
| 👻 **Improved ghost removal** | Predicts what each pixel should look like and rejects moving content |
| 📷 **RAW input** | Accepts linear 16-bit sensor data such as DNG |
| 📈 **Camera response estimation** | Debevec calibration compared with the sRGB curve |
| ⚖️ **Noise-aware weighting** | Compared with a plain hat weight |
| 🎨 **Custom tone mappers** | Global Reinhard and local bilateral, compared with Drago, Mantiuk and Mertens |
| 🧪 **Ground-truth testing** | A synthetic desert scene to measure accuracy |
| 🗂️ **Multi-scene processing** | Runs every scene folder and reports a table |
| 🇪🇬 **Egyptian photo test** | Builds simulated brackets from real Wikimedia Commons photos |

## 📊 Results

> Measured on the **synthetic scene**: 5 exposures from 1/1000 s to 1/4 s, with a walking person.

### Ghost removal

![Ghost removal comparison](results/ghost_removal.jpg)

| Method | Error, all pixels | Error, moving region |
|---|:---:|:---:|
| No ghost removal | 0.27 | 0.92 |
| Basic ghost removal | 0.10 | 0.09 |
| Improved ghost removal (default) | 0.10 | 0.07 |
| **Improved + noise-aware weighting** | **0.08** | **0.03** |
| Improved + Debevec response | 0.75 | 0.94 |

*Error is measured in stops against the true radiance. Lower is better.*

### Tone mapping

![Comparison of tone mapping methods](results/tone_mappers.jpg)

| Image | Crushed % | Blown % | Entropy | Local contrast |
|---|:---:|:---:|:---:|:---:|
| Middle exposure | 0.00 | 41.55 | 3.86 | 6.06 |
| Reinhard (ours) | 4.88 | 0.81 | 5.27 | 3.90 |
| Local bilateral (ours) | 0.00 | 7.48 | 5.99 | 5.98 |
| Drago | 0.00 | 0.00 | 5.29 | 3.99 |
| Mantiuk | 0.00 | 0.81 | 5.06 | 3.03 |
| Mertens fusion | 5.26 | 0.01 | 6.28 | 5.51 |

**Takeaways**
- Blown highlights fell from about 42% to between 0% and 7.5%.
- Local bilateral keeps shadow detail and contrast, with a light halo around the building.
- No single method wins every measure.

## 🧗 Challenges and Solutions

| Challenge | How I faced it | Outcome |
|---|---|---|
| OpenCV's `AlignMTB` reported shifts of up to 63 px on a still camera | Switched to ECC, after scaling the darker frame to match the brighter one | Shifts below 1 px |
| Unrestricted perspective alignment warped a static scene | Accepted it only when it scores better and stays close to the simpler result | False warps removed |
| The first ghost method skipped very dark and clipped pixels | Predicted a valid value range for every frame | Moving-region error 0.09 → 0.07 |
| Noise-aware weighting first performed worse | Retested it after improving the ghost masks | 0.08 vs 0.10 for the plain weight |
| Debevec calibration was less accurate than sRGB | Kept sRGB as default; the simulated camera is exactly sRGB, which favours it | Needs real-photo testing |
| OpenCV 5.0 could not draw text on a float image | Drew on an 8-bit mask first | Solved |

## 🚀 Quick Start

1. Open `10_HDR_Fusion_Desert_Lighting.ipynb` in Google Colab.
2. Choose a `DATA_SOURCE`:

| Value | Input |
|---|---|
| `"synthetic"` | Simulated desert scene (default) |
| `"memorial"` | Debevec's memorial church benchmark, via OpenCV |
| `"own"` | A zip with one folder of JPEG or RAW exposures per scene |

3. Select **Runtime → Run all**.

**Capture tips:** keep the phone steady, lock ISO, focus and white balance, and change only the shutter speed.

## 📁 Project Structure

```
├── 10_HDR_Fusion_Desert_Lighting.ipynb
├── README.md
└── results/
```

## ⚠️ Limitations

- The results above come from a simulated scene, not from captured photos.
- Alignment cannot correct parallax.
- Motion can be missed where the reference frame is clipped or black.
- RAW input was tested only with simulated linear data.

## 🔭 Roadmap

- [x] Perspective alignment
- [x] RAW input support
- [x] Improved ghost removal
- [ ] Report results on Egyptian outdoor photos
- [ ] Capture my own Egyptian exposure brackets
- [ ] Local alignment for parallax

---

<div align="center">

⭐ **If you find this project useful, consider giving it a star.**

</div>
