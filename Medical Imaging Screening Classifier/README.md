<h1 align="center">🩻 Medical Imaging Screening Classifier</h1>

<p align="center">
  <b>Chest X-ray pneumonia detection with transfer learning, honest evaluation and explainable AI</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
  <img alt="Google Colab" src="https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white">
  <img alt="Model" src="https://img.shields.io/badge/Model-MobileNetV2-1F7A6D">
  <img alt="ROC-AUC" src="https://img.shields.io/badge/Test%20ROC--AUC-0.971-brightgreen">
  <img alt="Recall" src="https://img.shields.io/badge/Recall-99.2%25-brightgreen">
  <img alt="Status" src="https://img.shields.io/badge/Status-Complete-blue">
</p>

<table align="center">
  <tr>
    <td align="center"><h2>0.971</h2>Test ROC-AUC<br><sub>95% CI 0.958 to 0.982</sub></td>
    <td align="center"><h2>99.2%</h2>Pneumonia detected<br><sub>387 of 390 cases</sub></td>
    <td align="center"><h2>71.8%</h2>Normal images cleared<br><sub>168 of 234 images</sub></td>
    <td align="center"><h2>3</h2>Missed pneumonia cases<br><sub>on 624 test images</sub></td>
  </tr>
</table>

> [!WARNING]
> This is a learning and research project. It is **not a medical device**, makes no clinical claims, and must not be used for diagnosis.

---

## ✨ Highlights

- 🧠 **Transfer learning** with MobileNetV2, first with a frozen backbone, then with partial fine-tuning.
- 🛡️ **Leakage-safe evaluation:** a patient-grouped split built after catching 264 false patient-ID overlaps.
- ⚖️ **Imbalance-aware reporting:** recall, specificity, precision, balanced accuracy, ROC-AUC, PR-AUC, with bootstrap confidence intervals.
- 🔬 **An honest negative result:** CLAHE contrast enhancement did *not* help, and validation scores overestimated test performance.
- 🔍 **Explainability:** occlusion maps and Grad-CAM, including a control experiment that exposed an artifact in the occlusion method.
- 📈 **Fine-tuning helped on every test metric** (paired bootstrap, all intervals exclude zero).

## 📑 Table of contents

1. [Project description](#-project-description)
2. [Results](#-results)
3. [Methodology](#-methodology)
4. [Challenges and how they were handled](#-challenges-and-how-they-were-handled)
5. [Extras beyond the project requirements](#-extras-beyond-the-project-requirements)
6. [Limitations](#-limitations)
7. [Notebook structure](#-notebook-structure)
8. [Reproducing the results](#-reproducing-the-results)
9. [Possible next steps](#-possible-next-steps)
10. [Data source and credits](#-data-source-and-credits)

---

## 🎯 Project description

**Problem.** Classify medical images as normal or abnormal, in the style of a screening tool. This project uses chest X-rays, and the abnormal
class is pneumonia. Medical data is almost always class-imbalanced, so accuracy alone is misleading and evaluation has to be done carefully.

**Task definition.** Binary classification with pneumonia as the positive class. In a screening setting the costly error is a **missed
pneumonia case** (low recall), but too many false alarms (low specificity) make a screening tool impractical, so both are reported.

### Project brief and how each requirement was met

| Requirement | Status | Where |
|---|---|---|
| Transfer-learned CNN: frozen pretrained backbone + new head | ✅ MobileNetV2, ImageNet weights, 1,281 trainable parameters | Section 5 |
| Confusion matrix and precision / recall reporting, given class imbalance | ✅ Plus specificity, F1, balanced accuracy, ROC-AUC, PR-AUC | Sections 6, 7, 10 |
| Optional: occlusion-map interpretability | ✅ Plus Grad-CAM | Section 9 |
| Public medical-imaging dataset | ✅ Kaggle Chest X-Ray Images (Pneumonia), 5,856 images | Section 1 |
| Stretch goal: results stratified by a second variable | ✅ Results split by pneumonia subtype (bacterial vs viral) | Section 10 |

### Pipeline at a glance

```mermaid
flowchart LR
    A["Kaggle chest X-ray data"] --> B["Patient-grouped split"]
    B --> C["OpenCV preprocessing<br/>grayscale, resize, CLAHE"]
    C --> D["tf.data pipeline<br/>+ augmentation"]
    D --> E["Frozen MobileNetV2<br/>+ new head"]
    E --> F["Partial fine-tuning"]
    F --> G["Threshold chosen<br/>on validation"]
    G --> H["Test evaluation<br/>+ bootstrap CIs"]
    H --> I["Occlusion maps<br/>+ Grad-CAM"]
```

---

## 📊 Results

Everything below is on the **official held-out test set** (624 images: 234 normal, 390 pneumonia). Decision thresholds were chosen on the
**validation** set only (Youden's J), so the test set is used for reporting.

<p align="center">
  <img src="figures/model_comparison.png" alt="Model comparison on the test set" width="85%">
</p>

### Model comparison (test set)

| Model | Threshold | Recall | Specificity | Precision | Balanced acc. | ROC-AUC (95% CI) | PR-AUC | Missed / false alarms |
|---|---|---|---|---|---|---|---|---|
| Frozen backbone, raw images | 0.491 | 0.977 | 0.645 | 0.821 | 0.811 | 0.951 (0.934 to 0.965) | 0.969 | 9 / 83 |
| Frozen backbone, CLAHE images | 0.759 | 0.969 | 0.585 | 0.796 | 0.777 | 0.929 (0.908 to 0.948) | 0.954 | 12 / 97 |
| **Fine-tuned, raw images (primary)** | 0.652 | **0.992** | **0.718** | **0.854** | **0.855** | **0.971 (0.958 to 0.982)** | **0.981** | **3 / 66** |

**Paired bootstrap on the test set (2,000 resamples)**

| Comparison | Difference | 95% CI |
|---|---|---|
| ROC-AUC, fine-tuned minus frozen (raw) | +0.021 | +0.013 to +0.028 |
| Specificity, fine-tuned minus frozen (raw) | +0.072 | +0.031 to +0.114 |
| Recall, fine-tuned minus frozen (raw) | +0.016 | +0.005 to +0.029 |
| ROC-AUC, raw minus CLAHE (frozen) | +0.022 | +0.012 to +0.032 |

### Stratified by pneumonia subtype (stretch goal)

Fraction of test images classified correctly (specificity for normal, recall for bacterial and viral pneumonia):

| Model | Normal (n=234) | Bacterial (n=242) | Viral (n=148) |
|---|---|---|---|
| Frozen, raw | 0.645 | 0.971 | 0.986 |
| Frozen, CLAHE | 0.585 | 0.959 | 0.986 |
| **Fine-tuned, raw** | **0.718** | **0.988** | **1.000** (rounded) |

The weak class is **normal**, not a particular type of pneumonia.

### The main finding: validation overestimates test performance

<p align="center">
  <img src="figures/validation_vs_test.png" alt="Validation versus test performance" width="85%">
</p>

> [!IMPORTANT]
> Validation scores greatly overestimate how the model behaves on the official test set, mostly through false alarms on normal images
> (fine-tuned model: specificity 0.974 on validation vs 0.718 on test). The patient-grouped split rules out patient leakage and no
> threshold chosen on validation closes the gap. The cause is **not established**.

### Key findings

- **Fine-tuning helped on every test metric**, and the paired intervals exclude zero. The gap was narrowed, not closed.
- **CLAHE did not help.** It matched raw images on validation ranking quality and was significantly worse on the test set.
- **Score distributions** show that normal test images receive scattered, often high pneumonia scores, while pneumonia scores stay near 1.
- **Interpretability.** Grad-CAM shows pneumonia-supporting contribution mainly over the lung fields and lower chest, and normal evidence
  over the lungs in true negatives. False positives show the same kind of evidence as true positives, only weaker.

<!--
Optional: add more figures from the notebook, saved with plt.savefig("figures/<name>.png", dpi=150), for example:
<p align="center"><img src="figures/confusion_roc_pr.png" width="95%" alt="Confusion matrix, ROC and PR curves"></p>
<p align="center"><img src="figures/gradcam.png" width="95%" alt="Grad-CAM examples"></p>
-->

---

## 🧪 Methodology

1. **Data and EDA.** 5,856 images (official split: 5,216 train, 16 val, 624 test). Pneumonia images are labelled bacterial or viral in the file
   name. The train set is 74% pneumonia, the test set 62.5%. Normal images are larger on average than pneumonia images, and some images
   contain side markers or text.
2. **Leakage-safe re-split.** Patient IDs were inferred from file names. Official train and val were pooled and split ~80/20 by patient with
   `StratifiedGroupKFold` (stratified by subtype): 4,239 train and 993 validation images, with the official test set untouched.
   Pneumonia share: 74.4% train, 73.3% validation, 62.5% test.
3. **OpenCV preprocessing.** Grayscale, resize to 224x224 (`INTER_AREA`), and an optional CLAHE version (clip limit 2.0, 8x8 tiles). Both versions
   are cached once as uint8 arrays.
4. **Input pipeline.** `tf.data`, grayscale replicated to 3 channels, augmentation inside the model (small rotation, shift, zoom, brightness and
   contrast; **no horizontal flips**, because side markers and heart position make flipped X-rays unrealistic). Class weights from the training set
   only (normal 1.96, pneumonia 0.67).
5. **Model.** ImageNet-pretrained MobileNetV2, global average pooling, dropout 0.3, one sigmoid unit.
   - *Frozen stage:* only the head trains (1,281 parameters), Adam 1e-3, early stopping on validation PR-AUC (raw: 15 epochs; CLAHE: 13 epochs).
   - *Fine-tuning stage:* last 30 backbone layers unfrozen (batch-norm layers kept frozen, 1,512,001 trainable parameters), Adam 1e-5, 8 epochs, the epoch
     with the lowest validation loss (epoch 7) kept.
6. **Evaluation.** Confusion matrix, recall, specificity, precision, F1, balanced accuracy, ROC-AUC, PR-AUC, bootstrap confidence intervals, and a
   per-subtype breakdown. Thresholds are chosen on validation (Youden's J, or recall >= 0.95).
7. **Interpretability.** Occlusion maps (in logit space) and Grad-CAM on true positives, false positives and true negatives.

---

## 🧗 Challenges and how they were handled

| Challenge | How it was handled |
|---|---|
| ⚖️ **Class imbalance** (74% pneumonia in train): an always-pneumonia classifier already scores ~74% accuracy | Class weights from the training set; reporting recall, specificity, precision, balanced accuracy and PR-AUC instead of accuracy alone |
| 🗂️ **The official validation set was unusable** (16 images, no viral cases) | Pooled official train and val and built a new 993-image validation set containing all three subtypes |
| 🔒 **Risk of patient leakage** (several images per patient) | Inferred patient IDs from file names and split by patient. The first ID rule produced 264 false train/test overlaps (for example `IM-0117` vs `NORMAL2-IM-0117`); the refined rule (series for normal files, subtype for pneumonia files) gave 4,097 unique IDs and zero overlap between train, validation and test. Remaining uncertainty is documented as a limitation |
| 🧩 **Systematic differences between classes** (image size, side markers, text labels) | Resized everything to one size, avoided horizontal flips, documented the risk, and used interpretability to look for shortcuts |
| 📉 **Validation did not predict test performance** (specificity 0.955 on validation vs 0.645 on test for the frozen model) | Diagnosed in steps: ruled out patient leakage, tested validation-chosen thresholds (the gap persisted), plotted score distributions (normal test images scatter towards high scores), inspected the most confident false positives, then tried partial fine-tuning, which narrowed the gap. The cause is reported as **not established** rather than guessed |
| 🎛️ **CLAHE looked promising but did not help** | Ran a controlled ablation (identical settings) and reported the result honestly: no benefit on validation ranking, worse on test. Raw images were kept |
| 🎲 **Small test set, noisy comparisons** | Bootstrap confidence intervals and **paired** bootstrap comparisons between models, so small differences are not over-claimed |
| 🌫️ **Occlusion maps misled at first**: probability saturates for confident predictions, and colours were not comparable between images | Switched to logit-space maps on a shared, signed colour scale, and verified that the reconstructed logit matches the model's probability |
| 🩹 **A flat-gray occlusion patch itself inflated the pneumonia score** | A control experiment (hiding whole image bands) showed every band raises the score, so occlusion's "top-band" importance was an artifact. Grad-CAM, which has no patch, was added as a cross-check and disagreed with occlusion on exactly that point |
| 💻 **Practical constraints on Colab** (secrets, session length, repeatedly re-reading 5,856 large JPEGs) | Kaggle token entered through `getpass` (never stored in the notebook); images preprocessed once and cached as arrays (~588 MB); model checkpoints saved during training; fixed random seeds |

---

## 🚀 Extras beyond the project requirements

Things built that the original brief did not ask for:

- 🛡️ **Patient-grouped re-split with a leakage audit**, including diagnosing and fixing the false patient-ID collisions.
- 🗂️ **A new validation set** with all three subtypes, replacing the 16-image official one.
- 🎛️ **CLAHE ablation** (contrast enhancement vs raw images) under identical training settings.
- 🎚️ **Threshold tuning on validation** with two rules (Youden's J and recall >= 0.95), plus score-distribution plots to diagnose the validation-to-test shift.
- 📏 **Bootstrap confidence intervals and paired model comparisons** on the test set.
- 🔎 **Error analysis** of the most confident false positives.
- 🔧 **Partial fine-tuning** of the top 30 backbone layers (the brief specified a frozen backbone), compared against the frozen baseline in a one-time test evaluation.
- 🔥 **Grad-CAM** in addition to occlusion maps, plus a **control experiment** exposing the flat-fill artifact of occlusion.
- 🧬 **Per-subtype (bacterial / viral) analysis** (the brief's stretch goal, completed).
- 📝 **Documentation:** a Result cell after every notebook step and this README with limitations stated openly.

---

## ⚠️ Limitations

- Patient IDs are inferred from file names, so some patient overlap cannot be fully excluded.
- The cause of the validation-to-test gap (distribution shift, acquisition differences, label noise or something else) is **not established**.
  Specificity on the test set remains modest (0.718): about 28% of normal test images are flagged.
- Single training run and seed; confidence intervals reflect test-set sampling only, not training variance.
- CLAHE was compared only for the frozen-backbone model.
- One dataset only, so there is no external validation. Image size differs systematically between classes, and side markers and text labels were not tested directly as shortcuts.
- No lung masks, so region statistics in the interpretability analysis are approximate; Grad-CAM resolution is coarse (7x7).
- No clinical validation or radiologist review. Some false positives may be ambiguous or mislabelled images.

---

## 🗒️ Notebook structure

<details>
<summary><b>Click to expand the section map</b></summary>

| Section | Content |
|---|---|
| 0 | Setup and reproducibility (seeds, library versions, GPU check) |
| 1 | Data download via the Kaggle API |
| 2 | Exploratory data analysis (class balance, image sizes, samples) |
| 3 | Patient-grouped re-split and OpenCV preprocessing (grayscale, resize, CLAHE) |
| 4 | `tf.data` pipeline, class weights and augmentation |
| 5 | Model: frozen MobileNetV2 backbone + new head (raw and CLAHE variants) |
| 6 | Evaluation at the default threshold |
| 7 | Threshold tuning on validation, score distributions, confusion matrix and ROC / PR curves |
| 8 | Partial fine-tuning and the one-time comparison against the frozen baseline |
| 9 | Interpretability: occlusion maps and Grad-CAM |
| 10 | Stratified analysis (subtypes), bootstrap confidence intervals and conclusions |

</details>

---

## 🔁 Reproducing the results

1. Open the notebook in Google Colab and select a **T4 GPU** (Runtime, then Change runtime type).
2. Create a Kaggle API token and paste it when `getpass` asks (it is not saved in the notebook).
3. Run the cells in order. Random seed 42 is set for Python, NumPy and TensorFlow; library versions are printed in Section 0.
4. Training time on a T4: roughly 4 to 5 minutes per epoch for the frozen head and 5 to 6 minutes per epoch for fine-tuning.
   Copy the saved models in `/content/models` to Google Drive if the session may disconnect.

---

## 🔭 Possible next steps

- Test the fine-tuned model on an **external chest X-ray dataset** to measure the distribution shift directly.
- Repeat training with several seeds, and with CLAHE after fine-tuning.
- Add lung segmentation to mask non-lung regions, and test side-marker and text shortcuts directly.
- Calibration analysis, and comparison with a larger or different backbone.

---

## 🙏 Data source and credits

Dataset: *Chest X-Ray Images (Pneumonia)*, hosted on Kaggle by Paul Timothy Mooney
(`paultimothymooney/chest-xray-pneumonia`), based on data published by Kermany et al. (2018). Please check the dataset page for its license and
citation terms before redistributing any images or results derived from it.

<p align="center"><sub>Built with Python, TensorFlow/Keras and OpenCV in Google Colab.</sub></p>
