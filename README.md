# MobileNetEnhanced for 5-Class Diabetic Retinopathy Grading

PyTorch implementation of a lightweight MobileNetEnhanced model for five-class diabetic retinopathy grading using ordinal loss and lesion-preserving CropWeak augmentation.

## Project Overview

This project classifies fundus images into five diabetic retinopathy grades.

| ID | Class |
|---:|---|
| 0 | Healthy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative |

## Final Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.7583 |
| Macro F1 | 0.7335 |
| QWK | 0.8376 |

## Class-wise Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Healthy | 0.7738 | 0.9750 | 0.8628 | 200 |
| Mild | 0.8161 | 0.5108 | 0.6283 | 139 |
| Moderate | 0.7072 | 0.8533 | 0.7734 | 184 |
| Severe | 0.8608 | 0.5763 | 0.6904 | 118 |
| Proliferative | 0.7094 | 0.7155 | 0.7124 | 116 |

## Final Configuration

- Model: MobileNetEnhanced
- Number of classes: 5
- Input size: 384 x 384
- Batch size: 32
- Number of workers: 2
- Dropout: 0.5
- Maximum epochs: 60
- Early stopping patience: 6
- Best checkpoint metric: Validation Macro F1
- Class weights: Enabled
- Weighted sampler: Disabled
- Label smoothing: Disabled
- CLAHE: Disabled
- Ben Graham preprocessing: Disabled

## Loss Function

The model uses an ordinal loss that combines cross-entropy loss with a distance-based ordinal penalty.

- Ordinal lambda: 0.35
- Ordinal power: 2.0

The ordinal penalty assigns a larger penalty when the predicted DR grade is farther from the ground-truth grade.

## Data Augmentation

The final model uses lesion-preserving CropWeak augmentation.

- RandomResizedCrop
  - Scale: (0.90, 1.0)
  - Ratio: (0.97, 1.03)
- RandomHorizontalFlip: p=0.5
- RandomRotation: 10 degrees
- RandomAffine
  - Translation: (0.03, 0.03)
  - Scale: (0.95, 1.05)
- ColorJitter
  - Brightness: 0.20
  - Contrast: 0.20
  - Saturation: 0.15
  - Hue: 0.03
- ToTensor

Validation and test images are resized to 384 x 384 and converted to tensors without random augmentation.

## Repository Structure

```text
mobilenet-enhanced-dr-grading/
├── api/
│   ├── __init__.py
│   └── app.py
├── checkpoints/
│   └── README.md
├── configs/
│   └── final_config.json
├── docs/
├── results/
│   ├── confusion_matrix_final.png
│   ├── history.json
│   ├── test_metrics.json
│   └── training_curves_4panel.png
├── scripts/
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset Structure

The original fundus image dataset is not included in this repository.

Expected directory structure:

```text
dataset/
├── train/
│   ├── 0_healthy/
│   ├── 1_mild/
│   ├── 2_moderate/
│   ├── 3_sever/
│   └── 4_proliferate/
├── val/
│   ├── 0_healthy/
│   ├── 1_mild/
│   ├── 2_moderate/
│   ├── 3_sever/
│   └── 4_proliferate/
└── test/
    ├── 0_healthy/
    ├── 1_mild/
    ├── 2_moderate/
    ├── 3_sever/
    └── 4_proliferate/
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd mobilenet-enhanced-dr-grading
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Model Checkpoint

Place the final checkpoint at:

```text
checkpoints/best_model.pt
```

The final checkpoint is excluded from Git tracking by default. A GitHub Release, Git LFS, or an external download link can be used to distribute the model file.

## Run the API

Run the FastAPI server from the repository root:

```bash
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

## Results

### Training Curves

results/training_curves_4panel.png

### Confusion Matrix

results/confusion_matrix_final.png

## Limitations

- Mild recall remains lower than the other classes.
- External validation on an independent dataset is required.
- Model performance may vary across imaging devices and acquisition conditions.
- The model should not be interpreted as a clinical diagnostic system.

## Disclaimer

This project is intended for research and educational purposes only.
It is not a medical diagnostic system.
