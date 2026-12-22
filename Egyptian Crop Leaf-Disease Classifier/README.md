<div align="center">

# 🌿 Egyptian Crop Leaf-Disease Classifier

### From a leaf photo to a diagnosis, with a model that can say *"I'm not sure"*

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-kNN-F7931E?logo=scikitlearn&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/status-training%20pending-yellow)

[Overview](#-project-description) • [Pipeline](#-pipeline) • [Challenges](#-challenges-and-solutions) • [Extras](#-beyond-the-requirements) • [Results](#-results) • [Run it](#-how-to-run)

</div>

---

## 📖 Project description

A sick plant needs a quick first opinion. This project classifies photos of **tomato leaves** as healthy or diseased, and asks a clear question: **how much does transfer learning improve on classical computer vision?**

| | 🔬 Classical baseline | 🧠 Transfer learning |
|---|---|---|
| **Features** | HSV colour + LBP texture | Learned by MobileNetV2 (ImageNet) |
| **Classifier** | k-Nearest Neighbours | New classification head, optional fine-tuning |

**Data:** tomato colour images from PlantVillage (`abdallahalidev/plantvillage-dataset` on Kaggle). They are studio-style photos, not collected in Egypt.

## ⚙️ Pipeline

```mermaid
flowchart TD
    A[📷 Leaf images] --> B[✂️ OpenCV leaf segmentation]
    B --> C[🔒 Group near-duplicates and split 70/15/15]
    C --> D[🔬 Colour + texture + kNN]
    C --> E[🧠 MobileNetV2: plain vs field augmentation]
    E --> F[🎯 Fine-tuning if validation improves]
    D --> G[📊 Test comparison]
    F --> G
    G --> H[🔥 Grad-CAM, stress tests, demo]
```

## 🧗 Challenges and solutions

| Challenge | How it is addressed |
|---|---|
| 👯 Near-identical photos can leak into the test set | Difference-hash grouping keeps each group in one split |
| 🖼️ Studio backgrounds may reveal the class | 8-border-pixel experiment and background replacement |
| 📱 Phone photos differ from studio photos | Blur, lighting, colour and JPEG augmentation, plus stress tests |
| ⚖️ Classes may be imbalanced | Class weights and macro-F1 |
| ⚠️ A confident wrong diagnosis is costly | "Not sure" threshold chosen on validation |
| 💳 New Gradio Spaces on Hugging Face need a paid plan | Temporary Colab link, with `app.py` saved for later |

## ⭐ Beyond the requirements

- 🔒 **Leakage-aware split**
- 🕵️ **Background-bias experiment**
- 🌤️ **Field-style augmentation**, compared against plain augmentation
- 🎯 **Fine-tuning stage**
- 🧪 **Robustness tests** under simulated field conditions
- 🔥 **Grad-CAM**, with the share of heat that falls on the leaf
- 🤔 **"Not sure" option** for low-confidence predictions

## 📊 Results

> ⏳ The full training run is pending. **TBD** values will be replaced with measured results.

| Model | Accuracy | Macro-F1 |
|---|:---:|:---:|
| kNN baseline | TBD | TBD |
| CNN, plain augmentation | TBD | TBD |
| CNN, field-style augmentation | TBD | TBD |
| CNN, fine-tuned (only if selected) | TBD | TBD |

**📈 Accuracy delta (final CNN − kNN):** TBD (95% CI: TBD)

| Check | Result |
|---|:---:|
| Background-only accuracy vs majority guess (validation) | TBD vs TBD |
| Weakest simulated condition | TBD |
| "Not sure": share answered / accuracy on answered | TBD / TBD |
| Grad-CAM heat on leaf vs leaf area | TBD vs TBD |
| Self-captured local leaves | Not tested yet |

## 🚀 How to run

1. Open `13_leaf_disease_classifier.ipynb` in Google Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run all cells and paste your Kaggle API token when asked.

> 💡 `QUICK_RUN = True` gives a fast debugging pass. Its numbers are not real results.

## 🚧 Limitations

- Tomato only, limited to the diseases in the dataset.
- Simulated conditions do not replace real field photos.
- Duplicate grouping may miss the same leaf seen from another angle.
- A student project, not a substitute for an agricultural expert.

## 🔭 Future work

- [ ] Collect and label local Egyptian leaf photos
- [ ] Add more crops, such as date palm
- [ ] Deploy a permanent public demo
