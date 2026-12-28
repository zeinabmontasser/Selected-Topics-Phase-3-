# Pneumonia Classification on Chest X-rays (Phase 3)

Classical, from-scratch and transfer-learning models compared with a published baseline (Usman et al., *Algorithms* 2025, 18(2), 82) on 20,000 RSNA chest X-rays, split by patient into 16,000 / 2,000 / 2,000.

## Results
| Model | Validation macro F1 | Test macro F1 | Test AUROC | Test AUPRC |
|---|---|---|---|---|
| Baseline: frozen ResNet-50 | 0.739 | 0.744 | 0.858 | 0.660 |
| A. Gradient Boosting on hand-crafted features | 0.730 | 0.700 | 0.821 | 0.572 |
| **B. Mini-DenseNet from scratch (deployed)** | **0.755** | 0.745 | 0.853 | 0.646 |
| C. ResNet-50, last block fine-tuned | 0.737 | 0.759 | 0.871 | 0.683 |

The deployed model is chosen by validation macro F1. The test set is only used for reporting.

## Folders
| Path | Content |
|---|---|
| `notebooks/` | the full notebook with its outputs |
| `results/` | result tables and figures |
| `mlops/` | configuration, environment, data fingerprints, model registry, prediction log, model card |
| `data/`, `models/` | the split, and DVC pointers to the large data files and models |
| `serve.py`, `Dockerfile` | the prediction service |
| `.github/workflows/ci.yml`, `ci_checks.py` | the checks run on every push |

## Reproduce
1. Run the notebook on Kaggle with the RSNA Pneumonia Detection Challenge data, a T4 GPU and internet on (about 5 h 20 min).
2. Compare the SHA-256 fingerprints with `mlops/data_manifest.json` and `mlops/model_registry.json`.

The DVC store is local, so the large files are not downloadable from GitHub. They are produced by the notebook.

## Run the Docker image
Put DICOM files in `samples/`. The model file must be in `models/`.

```bash
docker build -t rsna-pneumonia-phase3 .
docker run --rm -v "$PWD/samples:/data" -v "$PWD/logs:/app/logs" rsna-pneumonia-phase3 /data
```

Research and teaching only. Not a medical device.
