# Tomato Leaf-Disease Classifier

Classifies 10 tomato leaf classes from photos (Python, OpenCV, TensorFlow).

## Pipeline
1. OpenCV leaf segmentation and near-duplicate grouping
2. Baseline: HSV colour + LBP texture + kNN
3. MobileNetV2 transfer learning (frozen, then fine-tuned if it helped on validation)

## Test results
|               |   accuracy |   macro_f1 |
|:--------------|-----------:|-----------:|
| knn           |     0.8965 |     0.8636 |
| cnn_plain     |     0.9046 |     0.8755 |
| cnn_field     |     0.8817 |     0.8465 |
| cnn_finetuned |     0.9267 |     0.9047 |

**Accuracy delta (final CNN - kNN): +3.0 points** (95% CI +1.6 to +4.4)

## Robustness (simulated)
|                |   cnn_plain |   cnn_field |   cnn_finetuned |
|:---------------|------------:|------------:|----------------:|
| clean          |       0.905 |       0.882 |           0.927 |
| new background |       0.478 |       0.792 |           0.861 |
| blur           |       0.564 |       0.805 |           0.868 |
| dark           |       0.839 |       0.843 |           0.899 |
| bright         |       0.895 |       0.881 |           0.922 |
| jpeg           |       0.783 |       0.811 |           0.878 |
| noise          |       0.78  |       0.76  |           0.816 |

## Improvements over the original brief
- Leakage-aware split using difference hashes
- Background-bias check: 8 border pixels reach 45.1% (majority guess 29.5%)
- Field-style augmentation, compared with plain augmentation
- Robustness stress tests
- Grad-CAM interpretability
- "Not sure" threshold (0.79): answers 85.5% of test images at 97.6% accuracy

## Limitations
- PlantVillage is a studio-style, non-Egyptian dataset.
- Local photo accuracy: not tested yet.
- Only tomato; the model cannot recognise other crops or unlisted diseases.

## Analysis
TODO: write your own observations (confused classes, Grad-CAM, failure cases).

## Run
Open the notebook in Colab (T4 GPU) and run all cells.
