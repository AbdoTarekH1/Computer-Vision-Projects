# Project 18: Medical Imaging Screening Classifier (chest X-ray, pneumonia vs normal)

Transfer-learned CNN (MobileNetV2) that classifies chest X-rays as **NORMAL** or **PNEUMONIA**, with leakage-safe
evaluation, confusion-matrix / precision-recall reporting, an ablation on CLAHE preprocessing, partial fine-tuning,
and interpretability (occlusion maps and Grad-CAM). Built in Google Colab with Python, TensorFlow/Keras and OpenCV.

> **This is a learning / research project, not a medical device.** It makes no clinical claims and must not be used for diagnosis.

## Headline result

On the official held-out test set (624 images, 62.5% pneumonia), the fine-tuned model reaches **ROC-AUC 0.971
(95% CI 0.958 to 0.982)**, catching **99.2%** of pneumonia cases (recall) but only **71.8%** of normal images
(specificity). Validation performance was much higher (specificity 0.974), so the model **does not generalise as well
to the test set as validation suggests**. The cause of this validation-to-test gap was not established.

| Model (test set, threshold chosen on validation) | Threshold | Recall | Specificity | Precision | Balanced acc. | ROC-AUC (95% CI) | PR-AUC | Missed / false alarms |
|---|---|---|---|---|---|---|---|---|
| Frozen backbone, raw images | 0.491 | 0.977 | 0.645 | 0.821 | 0.811 | 0.951 (0.934-0.965) | 0.969 | 9 / 83 |
| Frozen backbone, CLAHE images | 0.759 | 0.969 | 0.585 | 0.796 | 0.777 | 0.929 (0.908-0.948) | 0.954 | 12 / 97 |
| **Fine-tuned, raw images (primary)** | 0.652 | **0.992** | **0.718** | **0.854** | **0.855** | **0.971 (0.958-0.982)** | **0.981** | 3 / 66 |

Paired bootstrap on the test set (2,000 resamples): fine-tuned minus frozen ROC-AUC = +0.021 (95% CI +0.013 to +0.028);
frozen raw minus frozen CLAHE ROC-AUC = +0.022 (+0.012 to +0.032).

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) from Kaggle:
5,856 images (official split: 5,216 train, 16 val, 624 test). Pneumonia images are further labelled bacterial or viral in
the file name, which is used for stratification and for per-subtype reporting.

## Pipeline

1. **EDA.** The data is imbalanced (74% pneumonia in train, 62.5% in test). Image sizes differ systematically between
   classes (normal images are larger on average) and some images contain side markers or text, which are limitations
   (possible shortcuts). The official validation folder has only 16 images and no viral cases.
2. **Leakage-safe re-split.** Patient IDs are inferred from file names. A first rule produced 264 false train/test overlaps;
   a refined rule (image series for normal files, subtype for pneumonia files) gives 4,097 unique IDs and zero overlap. Official
   train and val were pooled and re-split by patient with `StratifiedGroupKFold` (stratified by subtype):
   4,239 train / 993 validation images, with the official test set untouched.
3. **OpenCV preprocessing.** Grayscale, resize to 224x224 (`INTER_AREA`), optional CLAHE (clip limit 2.0, 8x8 tiles).
   Both versions are cached and compared.
4. **Training pipeline.** `tf.data`, grayscale replicated to 3 channels, mild augmentation (rotation, shift, zoom,
   brightness, contrast, no horizontal flips) inside the model, class weights from the training set only
   (normal 1.96, pneumonia 0.67).
5. **Model.** ImageNet-pretrained MobileNetV2 backbone, global average pooling, dropout 0.3, one sigmoid unit.
   - *Frozen stage:* only the head trains (1,281 parameters), Adam 1e-3, early stopping on validation PR-AUC.
   - *Fine-tuning stage:* last 30 backbone layers unfrozen (batch-norm layers kept frozen, 1,512,001 trainable parameters),
     Adam 1e-5, 8 epochs, the epoch with the lowest validation loss (epoch 7) kept.
6. **Evaluation.** Confusion matrix, recall, specificity, precision, F1, balanced accuracy, ROC-AUC and PR-AUC. Decision
   thresholds are chosen on the **validation** set only (Youden's J, or recall >= 0.95); the test set is used for reporting.
   Bootstrap confidence intervals and a per-subtype breakdown on the test set.
7. **Interpretability.** Occlusion maps (in logit space) and Grad-CAM on true positives, false positives and true negatives.

## Improvements made along the way (and what each one changed)

| Step | Why | Effect |
|---|---|---|
| Patient-grouped split with refined patient IDs | Several images can come from one patient; a random split inflates validation scores | Zero patient overlap between train, validation and test |
| Own validation split instead of the official 16-image one | Official val was too small and had no viral cases | Validation with 993 images and all three subtypes |
| CLAHE ablation | Test whether local contrast enhancement helps | **No benefit:** same validation ranking quality, significantly worse on test |
| Thresholds chosen on validation, not test | Keeps the test set unbiased | Showed that no validation-based threshold closes the validation-to-test gap |
| Partial fine-tuning of the top 30 backbone layers | Specificity on test was the weak point | ROC-AUC 0.951 to 0.971, specificity 0.645 to 0.718, recall 0.977 to 0.992 |
| Logit-space occlusion + Grad-CAM | Probability-space occlusion saturates for confident predictions | Revealed an artifact of the flat-gray fill and gave a more reliable second view |

## Key findings

- **The weak class is NORMAL, not a pneumonia subtype.** Fraction classified correctly on the test set (fine-tuned model):
  normal 0.718, bacterial 0.988, viral 1.000 (rounded; frozen raw model: 0.645 / 0.971 / 0.986).
- **Validation overestimates test performance.** Score histograms show that normal test images receive scattered,
  often high pneumonia scores, while pneumonia scores stay near 1. The most confident false positives are visually varied
  (hazy or low-contrast, tilted or unusually framed images); some may be genuinely ambiguous or mislabelled.
- **Fine-tuning helped on every test metric**, and the paired bootstrap intervals exclude zero. The gap is narrowed, not closed.
- **Interpretability.** Grad-CAM shows pneumonia-supporting contribution mainly over the lung fields and lower chest, and
  normal evidence (negative contribution) over the lungs in true negatives. False positives show the same kind of
  evidence as true positives, only weaker. Occlusion with a flat gray fill is unreliable for this model: hiding *any* image band
  raises the pneumonia score, most strongly for normal images, so occlusion's "top-band" importance was an artifact
  that Grad-CAM does not show.

## Limitations

- Patient IDs are inferred from file names, so some patient overlap cannot be fully excluded.
- The cause of the validation-to-test gap (distribution shift, image acquisition, label noise or something else) is **not established**.
- Single training run and seed; confidence intervals reflect test-set sampling only, not training variance.
- CLAHE was compared only for the frozen-backbone model, not after fine-tuning.
- Only one dataset: no external validation. Image size differs systematically between classes, and the side markers and text labels were not tested directly as shortcuts.
- No lung masks, so all region statistics in the interpretability section are approximate. Grad-CAM resolution is coarse (7x7).
- Not clinically validated; not for diagnostic use.

## Reproducing

Open the notebook in Google Colab with a T4 GPU, create a Kaggle API token, and run the cells in order (the token is entered through
`getpass`). Random seed 42 is set for Python, NumPy and TensorFlow; library versions are printed in Section 0.
Training takes roughly 4 to 5 minutes per epoch for the frozen head and 5 to 6 minutes per epoch for fine-tuning on a T4.

## Possible next steps

- Test the fine-tuned model on an external chest X-ray dataset to measure the shift directly.
- Repeat with several seeds, and with CLAHE after fine-tuning.
- Lung segmentation to mask non-lung regions, and direct tests of side-marker or text shortcuts.
- Calibration analysis and a larger or different backbone.
