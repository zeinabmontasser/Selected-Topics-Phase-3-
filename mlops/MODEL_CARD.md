# Model card — pneumonia classifier (B-c756c8fea6a3)

**Model:** B. CNN from scratch: Mini-DenseNet · stage: champion · artifact `B_final.keras` (sha256 `c756c8fea6a37425…`)
**Built in:** this notebook (TensorFlow 2.21.0, Keras 3.13.2) · card generated 2026-12-25T16:50:16+00:00

## Intended use
Research and teaching: flag adult frontal chest X-rays (AP/PA) that are likely to show pneumonia-like lung opacity, as a second reader. **Not** a medical device; it does not localize findings and must not be used for diagnosis.

## Data
RSNA Pneumonia Detection Challenge (stage 2 training set; NIH ChestX-ray14 images, labels by radiologists). 20,000 cleaned images, stratified 80/10/10 split by patient (16,000 / 2,000 / 2,000), 22.5% pneumonia. Inputs: DICOM → 224×224 → quality check and fixes.

## Decision rule
Sigmoid probability ≥ 0.6122 → "Pneumonia" (threshold maximizing validation macro F1).

## Performance (test set, used once; 95% bootstrap CI)
Macro F1: 0.745 [0.723, 0.767] | Pneumonia recall: 0.696 [0.657, 0.742] | Specificity: 0.839 [0.821, 0.857] | ROC-AUC: 0.853 [0.835, 0.874] | AUPRC: 0.646 [0.601, 0.695]
Baseline to beat (Usman et al. 2025, re-run on the same split): test macro F1 0.744, ROC-AUC 0.858.

## Subgroups (test set)
| group | value | n | pneumonia rate | macro F1 | recall | specificity |
|---|---|---|---|---|---|---|
| view | AP | 952 | 37.1% | 0.703 | 0.802 | 0.651 |
| view | PA | 1048 | 9.4% | 0.654 | 0.316 | 0.957 |
| sex | F | 860 | 20.9% | 0.741 | 0.706 | 0.837 |
| sex | M | 1140 | 23.8% | 0.747 | 0.690 | 0.840 |
| age band | 40-60 | 893 | 21.1% | 0.728 | 0.670 | 0.837 |
| age band | <40 | 602 | 24.3% | 0.770 | 0.781 | 0.825 |
| age band | >60 | 504 | 23.2% | 0.737 | 0.632 | 0.858 |

## Monitoring (simulated windows; reference = training inputs / validation scores)
| window | score PSI | data drift | prediction drift | macro F1 |
|---|---|---|---|---|
| W1 random (in-distribution) | 0.04 | none | none | 0.752 |
| W2 AP views only | 0.42 | major | major | 0.695 |
| W3 PA views only | 0.56 | major | major | 0.632 |
| W4 prevalence shift (50% pneumonia) | 0.16 | none | moderate | 0.785 |
| W5 acquisition shift (simulated) | 0.12 | major | moderate | 0.715 |

## Checks
- Reproducibility test: 16/16 logged metrics reproduced (tolerance 0.002).
- Train/serve consistency: PASS on 50 test DICOMs.
- Data integrity: all checks pass (see `data_manifest.json`).

## Limitations
- One public dataset from one hospital system; performance on other scanners or populations is unknown (see the W5 drift test).
- Performance differs between AP and PA views and by detailed class; see the subgroup table and Phase 12.6.
- Labels are radiologist reads of opacity, not confirmed clinical pneumonia.
- Explanations (Grad-CAM, SHAP) are approximations; see Part 3 for how well they agree with the radiologists' boxes.
