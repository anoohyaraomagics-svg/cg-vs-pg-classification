# CG vs PG Classification with MobileNetV2

## Overview

This project classifies images as either:

- `CG`: computer generated
- `PG`: photographic

The current version uses one MobileNetV2 transfer-learning model end to end. It includes:

- a Flask web interface for training and prediction
- a command-line training and prediction entrypoint
- saved model artifacts and metrics
- generated plots for training history, confusion matrix, and ROC curve
- training safeguards to reduce overfitting and underfitting risk

## Project Structure

```text
CG-VS-PG/
├── app.py
├── run_frontend.py
├── requirements.txt
├── requirements_compatible.txt
├── config/
│   └── config.yaml
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── main.py
├── templates/
├── static/
├── models/
├── results/
├── data/
└── DATASET-2-CLASS/
```

## Install

```bash
pip install -r requirements.txt
```

## Run the Web App

```bash
python run_frontend.py
```

Then open `http://127.0.0.1:5000`.

## Train from the Command Line

```bash
python src/main.py --cg_dir DATASET-2-CLASS/CG --pg_dir DATASET-2-CLASS/PG
```

## Predict One Image

```bash
python src/main.py --predict path/to/image.jpg
```

## Outputs

Training stores:

- `models/mobilenet_v2_cg_pg.keras`
- `models/mobilenet_v2_cg_pg_metadata.json`
- `models/mobilenet_v2_cg_pg_checkpoint.keras`
- `results/training_history.png`
- `results/confusion_matrix.png`
- `results/roc_curve.png`
- `results/classification_report.txt`

## Notes

- The app expects TensorFlow CPU and runs a single MobileNetV2 model.
- The included `DATASET-2-CLASS` folders are the recommended training source.
- Training time depends on dataset size and machine performance.
- The training pipeline uses augmentation, dropout, early stopping, learning-rate reduction, checkpointing, and class-weight balancing.
