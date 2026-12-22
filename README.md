<div align="center">

# 👁️ Computer Vision Projects

**Ten hands-on projects that teach machines to see, from document scanning to medical image screening.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![Projects](https://img.shields.io/badge/Projects-10-2ea44f?style=for-the-badge)

[Explore the projects](#-project-gallery) • [Getting started](#-getting-started) • [Connect](#-author)

</div>

---

## ✨ About

This repository is a collection of practical computer vision solutions to real-world problems: reading exam sheets, counting Egyptian coins, spotting free parking spaces, analysing sports courts and more. Each project lives in its own folder.

## 🚀 Project Gallery

### 📄 Documents & Recognition

| Project | What it does |
|:--|:--|
| 📝 [**Automated Bubble-Sheet Exam Grader**](Automated%20Bubble-Sheet%20Exam%20Grader) | Reads filled answer bubbles and grades exams automatically. |
| 🪪 [**Automatic Document & ID Scanner**](Automatic%20Document%20%26%20ID%20Scanner) | Turns photos of documents and IDs into clean scans. |
| 🧳 [**Pilgrim ID & Luggage-Tag Rectifier**](Pilgrim%20ID%20%26%20Luggage-Tag%20Rectifier) | Straightens skewed ID cards and luggage tags for easier reading. |
| 🪙 [**Egyptian Currency Coin Counter & Sorter**](Egyptian%20Currency%20Coin%20Counter%20%26%20Sorter) | Detects, sorts and counts Egyptian coins. |

### 🚗 Roads, Parking & Sports

| Project | What it does |
|:--|:--|
| 🛣️ [**Ring-Road Lane & Vehicle-Edge Detector**](Ring-Road%20Lane%20%26%20Vehicle-Edge%20Detector) | Finds lane markings and vehicle edges in road scenes. |
| 🅿️ [**Smart Parking Occupancy Counter**](Smart%20Parking%20Occupancy%20Counter) | Counts occupied and free parking spaces. |
| 🏀 [**Sports Court Line Detector & Top-Down Tactical View**](Sports%20Court%20Line%20Detector%20%26%20Top-Down%20Tactical%20View) | Detects court lines and maps the scene to a bird's-eye view. |

### 📷 Computational Photography

| Project | What it does |
|:--|:--|
| 🏛️ [**Landmark & Campus Panorama Stitcher**](Landmark%20%26%20Campus%20Panorama%20Stitcher%20) | Combines overlapping photos into a wide panorama. |
| 🏜️ [**Multi-Exposure HDR Fusion for Harsh Desert Lighting**](Multi-Exposure%20HDR%20Fusion%20for%20Harsh%20Desert%20Lighting) | Merges bracketed exposures to recover detail in bright sun and deep shadow. |

### 🩺 Medical AI

| Project | What it does |
|:--|:--|
| 🫁 [**Medical Imaging Screening Classifier**](Medical%20Imaging%20Screening%20Classifier) | Screens chest X-rays for signs of pneumonia. |

## 🌟 Spotlight: Chest X-Ray Screening

A transfer-learning pipeline built on **MobileNetV2**, with attention to honest evaluation and explainability:

- **Patient-grouped data split** to prevent leakage between sets
- **CLAHE preprocessing** experiments with OpenCV
- **Fine-tuning** compared against a frozen baseline
- **Bootstrap confidence intervals** and subtype breakdowns
- **Occlusion maps and Grad-CAM** to see what the model looks at

> ⚠️ This is an educational project and is not intended for clinical diagnosis.

## 🏁 Getting Started

```bash
git clone https://github.com/AbdoTarekH1/Computer-Vision-Projects.git
cd Computer-Vision-Projects
```

Then open any project folder. Notebooks can be uploaded to [Google Colab](https://colab.research.google.com/) and run in the browser.

## 👤 Author

**Abdelrahman** · [@AbdoTarekH1](https://github.com/AbdoTarekH1)

---

<div align="center">

⭐ **If you find these projects useful, consider giving the repository a star!** ⭐

</div>
